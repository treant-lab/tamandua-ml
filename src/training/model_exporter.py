"""
Model exporter for Tamandua ML Service.

Provides functionality to:
- Export trained PyTorch models to ONNX format
- Generate model metadata (version, accuracy, SHA-256 hash)
- Create model cards (JSON with training params, metrics, dataset info)
- Support both Malware-SMELL and ByteTransformer architectures

Usage:
    exporter = ModelExporter(models_dir="models")

    # Export SMELL model
    result = exporter.export_smell_onnx(version="v20260201_120000")

    # Export ByteTransformer model
    result = exporter.export_transformer_onnx(version="v20260201_120000")

    # Generate a model card
    card = exporter.generate_model_card(version="v20260201_120000", metrics={...})
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()
DEFAULT_SMELL_CONTRACT_REF = "docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json"


class ModelExporter:
    """
    Exports trained models to ONNX format and generates companion metadata.

    Supports the two model architectures used in the Tamandua ensemble:
    - Malware-SMELL (VGG-19 encoder + Cauchy S-Space markers)
    - ByteTransformer (byte-level transformer encoder)
    """

    def __init__(
        self,
        models_dir: str = "models",
        image_size: int = 64,
        latent_dim: int = 256,
        num_classes: int = 8,
        opset_version: int = 17,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.image_size = image_size
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.opset_version = opset_version

    # ------------------------------------------------------------------
    # SMELL export
    # ------------------------------------------------------------------

    def export_smell_onnx(
        self,
        version: str | None = None,
        model_dir: str | None = None,
        output_path: str | None = None,
        quantize: bool = False,
        pretrained: bool = True,
        contract_ref: str = DEFAULT_SMELL_CONTRACT_REF,
    ) -> dict[str, Any]:
        """
        Export the Malware-SMELL model to ONNX.

        Args:
            version: Model version tag (used in output filename if output_path is None).
            model_dir: Directory containing encoder.pt and markers.pkl.
                       Defaults to self.models_dir.
            output_path: Explicit path for the ONNX file.
            quantize: If True, also produce an INT8 quantized variant.
            pretrained: Use ImageNet VGG-19 weights before loading encoder.pt.

        Returns:
            Dict with export details (path, size, hash, metadata).
        """
        import numpy as np
        import torch

        from src.models.malware_smell.encoder import VGG19Encoder
        from src.models.malware_smell.markers import MarkerSet

        source_dir = Path(model_dir) if model_dir else self.models_dir

        # Resolve output path
        if output_path is None:
            tag = version or "latest"
            output_path = str(self.models_dir / f"malware_smell_{tag}.onnx")

        # Load encoder
        encoder = VGG19Encoder(latent_dim=self.latent_dim, pretrained=pretrained)
        encoder_weights = source_dir / "encoder.pt"
        if encoder_weights.exists():
            state = torch.load(encoder_weights, map_location="cpu")
            encoder.load_state_dict(state)
        encoder.eval()

        # Load markers
        marker_set = MarkerSet(
            latent_dim=self.latent_dim,
            num_similarity=3,
            num_dissimilarity=2,
        )
        markers_path = source_dir / "markers.pkl"
        if markers_path.exists():
            marker_set.load(markers_path)
        else:
            marker_set.initialize_random()

        sim_markers = torch.from_numpy(np.array(marker_set.similarity_markers, dtype=np.float32))
        dissim_markers = torch.from_numpy(np.array(marker_set.dissimilarity_markers, dtype=np.float32))

        # Build export wrapper
        export_model = _SMELLExportWrapper(
            encoder=encoder,
            similarity_markers=sim_markers,
            dissimilarity_markers=dissim_markers,
            num_classes=self.num_classes,
        )
        export_model.eval()

        dummy_input = torch.randn(1, 3, self.image_size, self.image_size)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            export_model,
            dummy_input,
            output_path,
            opset_version=self.opset_version,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            do_constant_folding=True,
        )

        file_hash = _sha256_file(output_path)
        file_size = os.path.getsize(output_path)

        metadata = self._smell_metadata(version, file_hash, file_size, pretrained, contract_ref)
        meta_path = Path(output_path).with_suffix(".json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        result: dict[str, Any] = {
            "model_type": "malware_smell",
            "version": version,
            "onnx_path": output_path,
            "metadata_path": str(meta_path),
            "file_size_bytes": file_size,
            "sha256": file_hash,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

        # Optional INT8 quantization
        if quantize:
            quant_path = str(Path(output_path).with_suffix("")) + "_int8.onnx"
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic

                quantize_dynamic(
                    model_input=output_path,
                    model_output=quant_path,
                    weight_type=QuantType.QInt8,
                )
                result["quantized_path"] = quant_path
                result["quantized_size_bytes"] = os.path.getsize(quant_path)
            except ImportError:
                logger.warning("onnxruntime.quantization not available, skipping quantization")

        logger.info(
            "SMELL model exported to ONNX",
            path=output_path,
            size_bytes=file_size,
            version=version,
        )
        return result

    # ------------------------------------------------------------------
    # ByteTransformer export
    # ------------------------------------------------------------------

    def export_transformer_onnx(
        self,
        version: str | None = None,
        model_path: str | None = None,
        output_path: str | None = None,
        max_length: int = 4096,
    ) -> dict[str, Any]:
        """
        Export the ByteTransformer model to ONNX.

        Args:
            version: Model version tag.
            model_path: Path to the .pt weights file.
            output_path: Explicit output path for the ONNX file.
            max_length: Maximum input sequence length.

        Returns:
            Dict with export details.
        """
        import torch

        if output_path is None:
            tag = version or "latest"
            output_path = str(self.models_dir / f"byte_transformer_{tag}.onnx")

        source = model_path or str(self.models_dir / "byte_transformer.pt")

        try:
            from src.models.byte_transformer.inference import ByteTransformerInference

            transformer = ByteTransformerInference(
                model_path=source,
                device="cpu",
            )
            transformer.load()
            model = transformer.model
        except (ImportError, FileNotFoundError):
            logger.warning(
                "ByteTransformer not available, exporting lightweight stand-in",
            )
            model = _SimpleTransformerForExport(max_length=max_length, num_classes=self.num_classes)

        model.eval()

        dummy_input = torch.randint(0, 256, (1, max_length)).float()

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            opset_version=self.opset_version,
            input_names=["raw_bytes"],
            output_names=["output"],
            dynamic_axes={"raw_bytes": {0: "batch_size"}, "output": {0: "batch_size"}},
            do_constant_folding=True,
        )

        file_hash = _sha256_file(output_path)
        file_size = os.path.getsize(output_path)

        metadata = self._transformer_metadata(version, file_hash, file_size, max_length)
        meta_path = Path(output_path).with_suffix(".json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            "ByteTransformer exported to ONNX",
            path=output_path,
            size_bytes=file_size,
            version=version,
        )

        return {
            "model_type": "byte_transformer",
            "version": version,
            "onnx_path": output_path,
            "metadata_path": str(meta_path),
            "file_size_bytes": file_size,
            "sha256": file_hash,
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

    # ------------------------------------------------------------------
    # Model card generation
    # ------------------------------------------------------------------

    def generate_model_card(
        self,
        version: str,
        model_type: str = "malware_smell",
        metrics: dict[str, Any] | None = None,
        training_config: dict[str, Any] | None = None,
        dataset_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Generate a model card (JSON document) summarizing a trained model.

        The card includes training parameters, evaluation metrics, and dataset
        information so that downstream consumers can assess suitability.

        Args:
            version: Model version string.
            model_type: One of 'malware_smell' or 'byte_transformer'.
            metrics: Optional evaluation metrics dict.
            training_config: Optional training configuration dict.
            dataset_info: Optional dataset information dict.

        Returns:
            The model card as a dictionary (also persisted to disk).
        """
        card: dict[str, Any] = {
            "schema_version": "1.0",
            "model_type": model_type,
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "framework": "PyTorch",
            "architecture": "VGG-19 + Cauchy S-Space" if model_type == "malware_smell" else "ByteTransformer",
            "task": "binary malware classification",
            "training": training_config or {},
            "evaluation": metrics or {},
            "dataset": dataset_info or {},
            "deployment": {
                "onnx_opset": self.opset_version,
                "input_format": (
                    f"image [{self.image_size}x{self.image_size}]"
                    if model_type == "malware_smell"
                    else "raw_bytes sequence"
                ),
                "output_format": f"{self.num_classes}-class probabilities",
                "target_platforms": ["windows", "linux", "macos"],
            },
            "limitations": [
                "Trained primarily on PE binaries; ELF/Mach-O coverage is limited.",
                "Zero-shot capability degrades for highly obfuscated samples.",
            ],
        }

        card_path = self.models_dir / f"model_card_{model_type}_{version}.json"
        with open(card_path, "w") as f:
            json.dump(card, f, indent=2)

        logger.info("Model card generated", path=str(card_path), version=version)
        return card

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _smell_metadata(
        self,
        version: str | None,
        file_hash: str,
        file_size: int,
        pretrained: bool = True,
        contract_ref: str = DEFAULT_SMELL_CONTRACT_REF,
    ) -> dict[str, Any]:
        return {
            "api_version": "tamandua.io/ml-model-contract/v1",
            "contract_ref": contract_ref,
            "model_type": "malware_smell",
            "model_contract_type": "malware_smell_onnx",
            "version": version,
            "image_size": self.image_size,
            "latent_dim": self.latent_dim,
            "num_classes": self.num_classes,
            "opset_version": self.opset_version,
            "pretrained": pretrained,
            "sha256": file_hash,
            "file_size_bytes": file_size,
            "input_name": "input",
            "output_name": "output",
            "input_shape": [1, 3, self.image_size, self.image_size],
            "input_format": "image_nchw",
            "input_dtype": "float32",
            "preprocessing_version": "binary_to_image_64_rgb_v1",
            "normalization": "byte_div_255",
            "channel_policy": "replicate_grayscale_to_rgb",
            "malicious_threshold": 0.7,
            "malicious_rule": "predicted_index_not_0_and_confidence_gte_threshold",
            "classes": _class_labels(self.num_classes),
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }

    def _transformer_metadata(
        self, version: str | None, file_hash: str, file_size: int, max_length: int
    ) -> dict[str, Any]:
        return {
            "model_type": "byte_transformer",
            "version": version,
            "max_length": max_length,
            "num_classes": self.num_classes,
            "opset_version": self.opset_version,
            "sha256": file_hash,
            "file_size_bytes": file_size,
            "input_name": "raw_bytes",
            "output_name": "output",
            "input_shape": [1, max_length],
            "classes": _class_labels(self.num_classes),
            "exported_at": datetime.now(timezone.utc).isoformat(),
        }


# ---------------------------------------------------------------------------
# Private helper models for ONNX export
# ---------------------------------------------------------------------------


class _SMELLExportWrapper:
    """Thin nn.Module wrapper for ONNX export of the SMELL pipeline."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        import torch.nn as nn

        class _Impl(nn.Module):
            def __init__(
                self,
                encoder: nn.Module,
                similarity_markers: Any,
                dissimilarity_markers: Any,
                num_classes: int = 8,
            ):
                super().__init__()
                self.encoder = encoder
                self.register_buffer("sim_markers", similarity_markers)
                self.register_buffer("dissim_markers", dissimilarity_markers)
                self.num_classes = num_classes

            def forward(self, x: Any) -> Any:
                import torch

                embedding = self.encoder(x)

                sim_diff = embedding.unsqueeze(1) - self.sim_markers.unsqueeze(0)
                sim_dist = 1.0 / (1.0 + (sim_diff**2).sum(dim=2))
                sim_score = sim_dist.sum(dim=1, keepdim=True)

                dissim_diff = embedding.unsqueeze(1) - self.dissim_markers.unsqueeze(0)
                dissim_dist = 1.0 / (1.0 + (dissim_diff**2).sum(dim=2))
                dissim_score = dissim_dist.sum(dim=1, keepdim=True)

                total = sim_score + dissim_score + 1e-8
                benign_prob = sim_score / total
                malicious_prob = dissim_score / total

                batch_size = x.size(0)
                if self.num_classes <= 2:
                    return torch.cat([benign_prob, malicious_prob], dim=1)
                extra = self.num_classes - 2
                per_class = malicious_prob / (extra + 1)
                return torch.cat(
                    [benign_prob, per_class, per_class.expand(batch_size, extra)],
                    dim=1,
                )

        return _Impl(*args, **kwargs)


class _SimpleTransformerForExport:
    """Lightweight transformer stand-in for ONNX export when the real model is missing."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        import torch
        import torch.nn as nn

        class _Impl(nn.Module):
            def __init__(self, max_length: int = 4096, num_classes: int = 8):
                super().__init__()
                d_model = 128
                self.embedding = nn.Embedding(256, d_model)
                self.pos_embedding = nn.Embedding(max_length, d_model)
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=4, batch_first=True
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
                self.classifier = nn.Linear(d_model, num_classes)
                self.max_length = max_length

            def forward(self, raw_bytes: torch.Tensor) -> torch.Tensor:
                byte_indices = raw_bytes.clamp(0, 255).long()
                batch_size, seq_len = byte_indices.shape
                if seq_len > self.max_length:
                    byte_indices = byte_indices[:, : self.max_length]
                    seq_len = self.max_length
                pos_ids = (
                    torch.arange(seq_len, device=byte_indices.device)
                    .unsqueeze(0)
                    .expand(batch_size, -1)
                )
                x = self.embedding(byte_indices) + self.pos_embedding(pos_ids)
                encoded = self.transformer(x)
                pooled = encoded.mean(dim=1)
                return self.classifier(pooled)

        return _Impl(*args, **kwargs)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _sha256_file(path: str) -> str:
    """Compute the SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _class_labels(num_classes: int) -> list[str]:
    """Return the canonical class label list."""
    labels = [
        "benign",
        "trojan",
        "ransomware",
        "spyware",
        "adware",
        "worm",
        "backdoor",
        "unknown_malware",
    ]
    return labels[:num_classes]
