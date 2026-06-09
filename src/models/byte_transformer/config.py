"""
Configuration for the Byte-level Transformer model.

Provides dataclass-based configuration with two presets:
- "small": 4 layers, d_model=256, ~8M parameters -- suitable for on-agent inference
- "base":  6 layers, d_model=512, ~29M parameters -- full server-side model
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ByteTransformerConfig:
    """Configuration for ByteTransformerModel.

    Vocabulary layout:
        0..255  -> raw byte values
        256     -> [CLS] token (prepended to every sequence)
        257     -> [PAD] token (used to pad sequences to max_seq_len)
        258     -> [MASK] token (used during MLM pre-training)
    """

    # Vocabulary
    vocab_size: int = 259  # 256 bytes + CLS + PAD + MASK
    cls_token_id: int = 256
    pad_token_id: int = 257
    mask_token_id: int = 258

    # Sequence
    max_seq_len: int = 512  # 512-byte subsequences

    # Transformer architecture
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1

    # Relative positional encoding
    max_relative_distance: int = 128

    # Classification
    num_classes: int = 2  # benign vs malicious, expandable

    # Sliding window (for files > max_seq_len)
    window_size: int = 512
    window_stride: int = 256
    max_windows: int = 100

    # Pre-training
    mlm_probability: float = 0.15  # fraction of tokens to mask during MLM

    # Optional label for display / logging
    variant: Optional[str] = None

    @classmethod
    def small(cls) -> "ByteTransformerConfig":
        """~8M-parameter variant suitable for on-agent ONNX inference."""
        return cls(
            d_model=256,
            n_heads=4,
            n_layers=4,
            d_ff=1024,
            variant="small",
        )

    @classmethod
    def base(cls) -> "ByteTransformerConfig":
        """~29M-parameter variant for server-side inference."""
        return cls(variant="base")

    @property
    def name(self) -> str:
        return self.variant or "custom"
