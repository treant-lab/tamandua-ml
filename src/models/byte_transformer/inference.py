"""
High-level inference wrapper for the ByteTransformer model.

Handles model loading, device management, and provides a clean API
for single / batch prediction and attention-weight extraction.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import structlog
import numpy as np
import torch
import torch.nn.functional as F

from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.model import ByteTransformerModel
from src.models.byte_transformer.tokenizer import ByteTokenizer

logger = structlog.get_logger()


class ByteTransformerInference:
    """High-level inference wrapper for ByteTransformerModel."""

    def __init__(
        self,
        model_path: str,
        config: Optional[ByteTransformerConfig] = None,
        device: str = "auto",
        config_size: Optional[str] = None,
    ):
        """
        Args:
            model_path:  Path to directory containing ``byte_transformer.pt``
                         and ``byte_transformer_meta.json``, OR direct path to
                         a ``.pt`` checkpoint file.
            config:      Model configuration.  If ``None``, the wrapper tries
                         to load ``byte_transformer_meta.json`` from *model_path*
                         (or its parent directory).
            device:      ``"auto"`` | ``"cuda"`` | ``"cpu"``.
            config_size: Convenience shortcut: ``"small"`` or ``"base"``.
                         Ignored when *config* is explicitly provided.
        """
        self.model_path = Path(model_path)

        # Allow callers to pass config_size="small"|"base" as shorthand
        if config is None and config_size is not None:
            if config_size == "small":
                config = ByteTransformerConfig.small()
            else:
                config = ByteTransformerConfig.base()

        self._config = config
        self._device_str = device

        self.model: Optional[ByteTransformerModel] = None
        self.tokenizer: Optional[ByteTokenizer] = None
        self.device: Optional[torch.device] = None
        self.version: str = "0.0.0"
        self._loaded = False

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load model weights and metadata from disk."""
        # Resolve device
        if self._device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self._device_str)

        # Resolve paths
        if self.model_path.is_file():
            weights_path = self.model_path
            meta_dir = self.model_path.parent
        else:
            weights_path = self.model_path / "byte_transformer.pt"
            meta_dir = self.model_path

        meta_path = meta_dir / "byte_transformer_meta.json"

        # Load or build config
        config = self._config
        if config is None:
            config = self._load_config_from_meta(meta_path)
        if config is None:
            logger.warning(
                "No config found, using base defaults",
                meta_path=str(meta_path),
            )
            config = ByteTransformerConfig.base()

        # Instantiate model
        self.model = ByteTransformerModel(config).to(self.device)
        self.tokenizer = ByteTokenizer(config)

        # Load weights
        if weights_path.exists():
            logger.info("Loading ByteTransformer weights", path=str(weights_path))
            state_dict = torch.load(weights_path, map_location=self.device)
            # Handle checkpoint dict that wraps model_state_dict
            if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            self.model.load_state_dict(state_dict)
        else:
            logger.warning(
                "No trained weights found, using random initialization",
                expected_path=str(weights_path),
            )

        self.model.eval()

        # Read metadata
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            self.version = meta.get("version", self.version)

        self._loaded = True
        logger.info(
            "ByteTransformer loaded",
            device=str(self.device),
            config_variant=config.name,
            version=self.version,
        )

    def _load_config_from_meta(self, meta_path: Path) -> Optional[ByteTransformerConfig]:
        """Attempt to reconstruct a config from saved metadata JSON."""
        if not meta_path.exists():
            return None
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            return ByteTransformerConfig(
                d_model=meta.get("d_model", 512),
                n_heads=meta.get("n_heads", 8),
                n_layers=meta.get("n_layers", 6),
                d_ff=meta.get("d_ff", 2048),
                dropout=meta.get("dropout", 0.1),
                num_classes=meta.get("num_classes", 2),
                max_seq_len=meta.get("max_seq_len", 512),
                variant=meta.get("variant"),
            )
        except Exception as e:
            logger.warning("Failed to parse config from metadata", error=str(e))
            return None

    # ------------------------------------------------------------------
    # Single prediction
    # ------------------------------------------------------------------

    def predict(self, raw_bytes: bytes) -> Dict:
        """Predict malware/benign with confidence.

        Returns:
            dict with:
                prediction          : str    "malicious" | "benign"
                confidence          : float
                label               : int    0=benign, 1=malicious
                per_window_scores   : list[dict]
                class_probabilities : list[float]
        """
        self._ensure_loaded()
        return self.model.predict_file(raw_bytes, device=self.device)

    # ------------------------------------------------------------------
    # Batch prediction
    # ------------------------------------------------------------------

    def predict_batch(self, samples: List[bytes]) -> List[Dict]:
        """Batch prediction over multiple raw-byte samples.

        Each sample is processed independently through the sliding-window
        pipeline.  This method provides a uniform return type for batch
        callers.
        """
        self._ensure_loaded()
        return [self.predict(s) for s in samples]

    # ------------------------------------------------------------------
    # Attention weights (explainability)
    # ------------------------------------------------------------------

    def get_attention_weights(self, raw_bytes: bytes) -> Dict:
        """Return attention weights for the first window of the input.

        Returns:
            dict mapping ``"layer_0"`` .. ``"layer_{n-1}"`` to numpy arrays
            of shape ``[1, n_heads, S, S]``.
        """
        self._ensure_loaded()
        tokenized = self.tokenizer.tokenize(raw_bytes)
        ids = torch.tensor(tokenized["input_ids"], dtype=torch.long).unsqueeze(0)
        mask = torch.tensor(tokenized["attention_mask"], dtype=torch.long).unsqueeze(0)

        weights = self.model.get_attention_weights(ids, mask)
        return {k: v.numpy() for k, v in weights.items()}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            raise RuntimeError(
                "Model not loaded. Call load() before running inference."
            )
