"""
Static-latent SECONDARY scorer (optional ensemble leg, OFF by default).

What this is
------------
A thin wrapper that turns the frozen VGG-19 static latent (``encoder.pt``,
binary -> grayscale image -> 256-dim L2-normalized latent) into a
malicious-probability score by running a *pre-trained downstream probe*
(LogisticRegression / MLP) on top of that latent.

It reuses the EXACT static-latent pipeline used by:
  - ``src/models/malware_smell/model.py::_encode_image`` (production encoder)
  - ``scripts/ablation_static_latent.py`` (the held-out ablation)

i.e. raw bytes -> ``binary_to_image(size=64)`` -> tensor ``[1,1,64,64]``
-> repeat to ``[1,3,64,64]`` -> ``VGG19Encoder`` -> ``[1,256]`` latent.

HONEST SCOPE — this is a SUPPORT leg, not a primary detector
------------------------------------------------------------
The static-latent ablation (Ablation A) measured, on a leakage-controlled
held-out split:

    ROC-AUC 0.783 (MLP) / 0.724 (linear), but RECALL only ~0.59.

A recall of ~0.59 means this leg MISSES roughly 4 in 10 malware on its own.
It is therefore wired in strictly as a SECONDARY, small-weight leg that can
nudge the ensemble — never as a leg that can dominate or independently
condemn a sample. It is OFF by default and only loaded when explicitly
enabled AND a trained probe checkpoint is present on disk.

Remaining gap
-------------
The ablation trained its probe in-memory and discarded it. There is currently
NO probe checkpoint on disk. Until one is exported (see ``--out-probe`` note in
the ablation harness / TODO), this leg loads nothing and stays disabled even
when the flag is on (it logs a warning and is skipped). We do NOT fabricate a
probe: an untrained probe on these latents is no better than chance and would
only add false positives.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import structlog
import torch

from src.models.malware_smell.encoder import VGG19Encoder
from src.preprocessing.binary_to_image import binary_to_image

logger = structlog.get_logger()


class StaticLatentProbeMissing(FileNotFoundError):
    """Raised when the static-latent probe checkpoint is absent on disk.

    Used as a control-flow signal so the server loader can keep the leg
    disabled (rather than serving an untrained/random probe).
    """


class StaticLatentScorer:
    """Optional SECONDARY ensemble leg scoring the frozen VGG-19 static latent.

    Exposes ``predict(raw_bytes) -> dict`` with ``prediction`` and
    ``confidence`` keys so it plugs into the ensemble's existing
    passthrough adapter (see ``ensemble.ModelAdapter._predict_passthrough``).
    """

    def __init__(
        self,
        encoder_path: str = "models/encoder.pt",
        probe_path: str = "models/static_latent_probe.pkl",
        device: str = "auto",
        latent_dim: int = 256,
        image_size: int = 64,
    ):
        self.encoder_path = Path(encoder_path)
        self.probe_path = Path(probe_path)
        self.latent_dim = latent_dim
        self.image_size = image_size

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        self.encoder: Optional[VGG19Encoder] = None
        self.probe: Any = None  # sklearn estimator with predict_proba
        self._loaded = False

    def load(self) -> None:
        """Load the frozen encoder and the downstream probe.

        Raises:
            StaticLatentProbeMissing: if the probe checkpoint is absent. The
                encoder alone cannot produce a malicious probability, so we
                refuse to come up half-initialized.
        """
        # The probe is the hard requirement: without it we have no mapping
        # from latent -> malicious probability. Check it FIRST so we never
        # pay the encoder load cost when the leg cannot function anyway.
        if not self.probe_path.exists():
            raise StaticLatentProbeMissing(
                f"Static-latent probe checkpoint not found at {self.probe_path}. "
                "This SECONDARY leg stays disabled until a probe is exported "
                "from the static-latent ablation."
            )

        import joblib

        logger.info(
            "Loading static-latent probe (SECONDARY leg)",
            probe_path=str(self.probe_path),
        )
        self.probe = joblib.load(self.probe_path)
        if not hasattr(self.probe, "predict_proba"):
            raise ValueError(
                "Static-latent probe must expose predict_proba(); "
                f"loaded object of type {type(self.probe)!r} does not."
            )

        # Reuse the SAME encoder construction as the SMELL model so the latent
        # is byte-for-byte the one the ablation evaluated.
        self.encoder = VGG19Encoder(
            latent_dim=self.latent_dim, pretrained=True
        ).to(self.device)
        if self.encoder_path.exists():
            state = torch.load(self.encoder_path, map_location=self.device)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            # strict=False mirrors the ablation harness (head may differ).
            self.encoder.load_state_dict(state, strict=False)
            logger.info(
                "Static-latent encoder weights loaded",
                encoder_path=str(self.encoder_path),
            )
        else:
            logger.warning(
                "Static-latent encoder.pt not found; using pretrained VGG-19 "
                "backbone (matches untrained SMELL fallback).",
                encoder_path=str(self.encoder_path),
            )
        self.encoder.eval()
        self._loaded = True

    def _encode(self, raw_bytes: bytes) -> np.ndarray:
        """Raw bytes -> 256-dim latent. Mirrors model.py::_encode_image."""
        image = binary_to_image(raw_bytes, size=self.image_size)
        with torch.no_grad():
            tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
            tensor = tensor.repeat(1, 3, 1, 1).to(self.device)
            latent = self.encoder(tensor)
        return latent.cpu().numpy().reshape(1, -1)

    def predict(self, raw_bytes: bytes) -> Dict[str, Any]:
        """Score raw bytes; returns a passthrough-compatible result dict.

        ``confidence`` is the probe's probability of the *predicted* class
        (matching the convention used by the other legs), while the raw
        malicious probability is preserved under the result for introspection.
        """
        if not self._loaded:
            raise RuntimeError("StaticLatentScorer not loaded. Call load() first.")

        latent = self._encode(raw_bytes)
        # Class 1 == malicious (matches ablation labelling).
        mal_prob = float(self.probe.predict_proba(latent)[0, 1])

        if mal_prob >= 0.5:
            prediction = "malicious"
            confidence = mal_prob
        else:
            prediction = "benign"
            confidence = 1.0 - mal_prob

        return {
            "prediction": prediction,
            "confidence": confidence,
            "malicious_probability": mal_prob,
            "leg": "static_latent",
            # Honest reminder surfaced in the response payload for operators.
            "note": "SECONDARY support leg (held-out recall ~0.59); not a "
            "primary detector.",
        }
