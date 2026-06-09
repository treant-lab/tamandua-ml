"""MalConvGCT_nocat wrapper around the AAAI-2021 MalConv2 pre-trained checkpoint.

Reference:
    Raff, Fleshman, Zak, Anderson, Filar, Mclean.
    "Classifying Sequences of Extreme Length with Constant Memory Applied to
    Malware Detection." AAAI 2021. https://arxiv.org/abs/2012.09390

The checkpoint ``malconvGCT_nocat.checkpoint`` ships in the upstream repo
(`NeuromorphicComputationResearchProgram/MalConv2`). This wrapper:
    1. Adds the upstream repo to ``sys.path`` so the model class can be imported.
    2. Builds ``MalConvGCT(channels=256, window_size=256, stride=64)``.
    3. Loads the checkpoint with ``strict=False`` (per upstream README the
       checkpoint contains unused parameters).
    4. Exposes a ``predict(raw_bytes)`` method returning a dict compatible
       with ``models.ensemble.ModelAdapter``.

The model is binary (malware vs benign). Confidence is the sigmoid of the
positive-class logit.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import structlog

logger = structlog.get_logger(__name__)


DEFAULT_DATA_ROOT_ENV = "TAMANDUA_ML_DATA_ROOT"
DEFAULT_REPO_SUBPATH = Path("external_models") / "MalConv2"
DEFAULT_CHECKPOINT_NAME = "malconvGCT_nocat.checkpoint"


def _resolve_repo_path(repo_path: Optional[Path]) -> Path:
    if repo_path is not None:
        return Path(repo_path)
    root = os.environ.get(DEFAULT_DATA_ROOT_ENV)
    if not root:
        raise RuntimeError(
            f"{DEFAULT_DATA_ROOT_ENV} is not set; cannot locate MalConv2 repo."
        )
    return Path(root) / DEFAULT_REPO_SUBPATH


class MalConv2Predictor:
    """Lazy-loading wrapper around the pre-trained MalConvGCT model."""

    def __init__(
        self,
        repo_path: Optional[Path] = None,
        checkpoint_name: str = DEFAULT_CHECKPOINT_NAME,
        device: str = "cpu",
        max_bytes: int = 2_000_000,
    ) -> None:
        self.repo_path = _resolve_repo_path(repo_path)
        self.checkpoint_path = self.repo_path / checkpoint_name
        self.device = device
        self.max_bytes = max_bytes
        self._model: Any = None
        self._torch: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.repo_path.exists():
            raise FileNotFoundError(f"MalConv2 repo not found at {self.repo_path}")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"MalConv2 checkpoint not found at {self.checkpoint_path}"
            )
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for MalConv2") from exc
        self._torch = torch
        repo_str = str(self.repo_path)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        try:
            from MalConvGCT_nocat import MalConvGCT  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Could not import MalConvGCT from upstream MalConv2 repo."
            ) from exc
        model = MalConvGCT(channels=256, window_size=256, stride=64)
        state = torch.load(str(self.checkpoint_path), map_location=self.device)
        model.load_state_dict(state["model_state_dict"], strict=False)
        model.eval()
        model.to(self.device)
        self._model = model
        logger.info(
            "malconv2_loaded",
            repo=str(self.repo_path),
            checkpoint=str(self.checkpoint_path),
            device=self.device,
        )

    def predict(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Predict malware/benign on a single PE binary.

        Returns dict compatible with ``ModelAdapter(model_type="transformer")``:
            ``{"prediction": "malicious"|"benign", "confidence": float,
               "label": int, "logit": float}``.
        """
        self._ensure_loaded()
        torch = self._torch
        truncated = raw_bytes[: self.max_bytes]
        # MalConv input: byte values 0-255 mapped to embedding indices 1-256
        # (0 is padding). See upstream binaryLoader.py.
        byte_tensor = torch.tensor(
            [[b + 1 for b in truncated]], dtype=torch.long, device=self.device
        )
        with torch.no_grad():
            output = self._model(byte_tensor)
            if isinstance(output, tuple):
                logits = output[0]
            else:
                logits = output
            # Upstream uses 2-class softmax; positive class index is 1
            if logits.ndim == 2 and logits.size(-1) >= 2:
                probs = torch.softmax(logits, dim=-1)
                malicious_prob = float(probs[0, 1].item())
            else:
                malicious_prob = float(torch.sigmoid(logits.view(-1))[0].item())
        prediction = "malicious" if malicious_prob >= 0.5 else "benign"
        confidence = malicious_prob if prediction == "malicious" else 1.0 - malicious_prob
        return {
            "prediction": prediction,
            "confidence": confidence,
            "label": 1 if prediction == "malicious" else 0,
            "logit": malicious_prob,
            "per_window_scores": None,
        }
