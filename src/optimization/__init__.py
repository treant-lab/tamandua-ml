"""
Model optimization utilities for ONNX models.

Provides:
- Quantization (INT8, FP16)
- Graph optimization (constant folding, operator fusion)
- Model compression
"""

from .quantizer import ONNXQuantizer, QuantizationType
from .graph_optimizer import ONNXGraphOptimizer

__all__ = ["ONNXQuantizer", "QuantizationType", "ONNXGraphOptimizer"]
