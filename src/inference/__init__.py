"""
Inference engines for Tamandua ML models.

Provides optimized inference using:
- ONNX Runtime (CPU and GPU providers)
- TensorRT (NVIDIA GPUs)
- OpenVINO (Intel CPUs)
- Dynamic batching
"""

from .onnx_runtime import ONNXRuntimeEngine

__all__ = ["ONNXRuntimeEngine"]
