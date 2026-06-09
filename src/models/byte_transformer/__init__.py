"""
Byte-level Transformer for malware detection.

Inspired by ByteEnc (PLOS ONE 2025) with:
- Byte unigram tokenization (vocab_size=259: 256 byte values + CLS, PAD, MASK)
- Relative positional encoding (sinusoidal base + learned offsets)
- MLM + SSP pre-training objectives
- Fine-tuning classification head for binary malware/benign detection

Runs alongside the existing Malware-SMELL (VGG-19 CNN) model.
"""

from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.tokenizer import ByteTokenizer
from src.models.byte_transformer.model import ByteTransformerModel

# ByteTransformerInference depends on structlog which may not be installed
# in lightweight environments (e.g., training-only scripts).  Import it
# lazily so the rest of the package remains usable.
try:
    from src.models.byte_transformer.inference import ByteTransformerInference
except ImportError:
    ByteTransformerInference = None  # type: ignore[misc,assignment]

__all__ = [
    "ByteTransformerConfig",
    "ByteTokenizer",
    "ByteTransformerModel",
    "ByteTransformerInference",
]
