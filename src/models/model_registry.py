"""
Local model registry for managing ML model artifacts.

Stores model artifacts (weights, config, metrics) in an organized
directory structure:

    models/
      {model_type}/
        v{major}.{minor}.{patch}/
          encoder.pt
          markers.pkl
          reference_embeddings.npz
          metadata.json
          model.onnx  (if exported)

Provides:
- Version tracking and auto-increment
- Save/load model metadata as JSON
- ONNX export helper
- Artifact integrity verification
"""

import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import structlog

logger = structlog.get_logger()


class ModelRegistry:
    """Local filesystem model registry."""

    def __init__(self, base_path: str = "models"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Version management
    # ------------------------------------------------------------------

    def list_versions(self, model_type: str) -> List[str]:
        """List all versions for a model type, sorted newest first."""
        type_dir = self.base_path / model_type
        if not type_dir.exists():
            return []

        versions = []
        for d in type_dir.iterdir():
            if d.is_dir() and d.name.startswith("v"):
                versions.append(d.name[1:])  # strip "v" prefix

        # Sort by semantic version descending
        versions.sort(key=lambda v: self._parse_version(v), reverse=True)
        return versions

    def latest_version(self, model_type: str) -> Optional[str]:
        """Get the latest version string for a model type."""
        versions = self.list_versions(model_type)
        return versions[0] if versions else None

    def next_version(self, model_type: str) -> str:
        """Calculate the next patch version."""
        latest = self.latest_version(model_type)
        if latest is None:
            return "1.0.0"

        parts = self._parse_version(latest)
        return f"{parts[0]}.{parts[1]}.{parts[2] + 1}"

    def version_path(self, model_type: str, version: str) -> Path:
        """Get the directory path for a specific version."""
        return self.base_path / model_type / f"v{version}"

    # ------------------------------------------------------------------
    # Model registration
    # ------------------------------------------------------------------

    def register_trained_model(
        self,
        model_type: str,
        metrics: Optional[Dict] = None,
        source_path: Optional[str] = None,
    ) -> str:
        """
        Register a newly trained model.

        If source_path is provided, copies artifacts from there.
        Otherwise assumes artifacts are in the default models/ directory.

        Returns the new version string.
        """
        version = self.next_version(model_type)
        dest = self.version_path(model_type, version)
        dest.mkdir(parents=True, exist_ok=True)

        # Copy artifacts from source or default location
        if source_path:
            src = Path(source_path)
        else:
            src = self.base_path

        artifact_files = [
            "encoder.pt",
            "markers.pkl",
            "reference_embeddings.npz",
            "metadata.json",
        ]

        for fname in artifact_files:
            src_file = src / fname
            if src_file.exists():
                shutil.copy2(src_file, dest / fname)

        # Save/update metadata
        metadata = self.load_metadata(model_type, version) or {}
        metadata.update(
            {
                "model_type": model_type,
                "version": version,
                "status": "training",
                "created_at": datetime.utcnow().isoformat(),
                "metrics": metrics or {},
            }
        )
        self.save_metadata(model_type, version, metadata)

        logger.info(
            "Model registered",
            model_type=model_type,
            version=version,
            path=str(dest),
        )

        return version

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def save_metadata(self, model_type: str, version: str, metadata: Dict) -> None:
        """Save model metadata as JSON."""
        path = self.version_path(model_type, version)
        path.mkdir(parents=True, exist_ok=True)

        meta_file = path / "metadata.json"
        with open(meta_file, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

    def load_metadata(self, model_type: str, version: str) -> Optional[Dict]:
        """Load model metadata from JSON."""
        meta_file = self.version_path(model_type, version) / "metadata.json"
        if not meta_file.exists():
            return None

        try:
            with open(meta_file, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(
                "Failed to load metadata",
                model_type=model_type,
                version=version,
                error=str(e),
            )
            return None

    def update_status(self, model_type: str, version: str, status: str) -> None:
        """Update the status field in model metadata."""
        meta = self.load_metadata(model_type, version) or {}
        meta["status"] = status
        meta["status_updated_at"] = datetime.utcnow().isoformat()
        self.save_metadata(model_type, version, meta)

    # ------------------------------------------------------------------
    # ONNX export
    # ------------------------------------------------------------------

    def export_onnx(self, model_type: str, version: str) -> Path:
        """
        Export a model version to ONNX format.

        Loads the PyTorch model and traces it with a dummy input to produce
        an ONNX file suitable for agent-side inference via onnxruntime.

        Returns the path to the exported ONNX file.
        """
        import torch

        version_dir = self.version_path(model_type, version)
        encoder_path = version_dir / "encoder.pt"

        if not encoder_path.exists():
            raise FileNotFoundError(
                f"Encoder weights not found: {encoder_path}"
            )

        onnx_path = version_dir / "model.onnx"

        # Load encoder
        from src.models.malware_smell.encoder import VGG19Encoder

        encoder = VGG19Encoder(latent_dim=256, pretrained=False)
        encoder.load_state_dict(torch.load(encoder_path, map_location="cpu"))
        encoder.eval()

        # Trace with dummy input (3-channel 64x64 image)
        dummy_input = torch.randn(1, 3, 64, 64)

        torch.onnx.export(
            encoder,
            dummy_input,
            str(onnx_path),
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["embedding"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "embedding": {0: "batch_size"},
            },
        )

        # Update metadata
        meta = self.load_metadata(model_type, version) or {}
        meta["onnx_exported"] = True
        meta["onnx_exported_at"] = datetime.utcnow().isoformat()
        meta["onnx_file_size"] = os.path.getsize(onnx_path)
        self.save_metadata(model_type, version, meta)

        logger.info(
            "ONNX export complete",
            model_type=model_type,
            version=version,
            path=str(onnx_path),
            size=os.path.getsize(onnx_path),
        )

        return onnx_path

    # ------------------------------------------------------------------
    # Artifact verification
    # ------------------------------------------------------------------

    def verify_artifacts(self, model_type: str, version: str) -> Dict[str, bool]:
        """Check which artifacts exist for a model version."""
        version_dir = self.version_path(model_type, version)

        expected = [
            "encoder.pt",
            "markers.pkl",
            "reference_embeddings.npz",
            "metadata.json",
        ]

        return {
            fname: (version_dir / fname).exists()
            for fname in expected
        }

    def get_artifact_sizes(self, model_type: str, version: str) -> Dict[str, int]:
        """Get file sizes of all artifacts for a model version."""
        version_dir = self.version_path(model_type, version)
        sizes = {}

        if version_dir.exists():
            for f in version_dir.iterdir():
                if f.is_file():
                    sizes[f.name] = f.stat().st_size

        return sizes

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def delete_version(self, model_type: str, version: str) -> bool:
        """Delete a model version and all its artifacts."""
        version_dir = self.version_path(model_type, version)
        if version_dir.exists():
            shutil.rmtree(version_dir)
            logger.info(
                "Model version deleted",
                model_type=model_type,
                version=version,
            )
            return True
        return False

    def prune_old_versions(self, model_type: str, keep: int = 5) -> List[str]:
        """Keep only the N most recent versions, deleting older ones."""
        versions = self.list_versions(model_type)
        to_delete = versions[keep:]

        deleted = []
        for v in to_delete:
            if self.delete_version(model_type, v):
                deleted.append(v)

        if deleted:
            logger.info(
                "Pruned old model versions",
                model_type=model_type,
                deleted=deleted,
                kept=keep,
            )

        return deleted

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_version(version: str) -> tuple:
        """Parse a version string into a sortable tuple."""
        try:
            parts = version.split(".")
            return tuple(int(p) for p in parts)
        except (ValueError, AttributeError):
            return (0, 0, 0)
