"""
INT8 Quantization Module for Tamandua ML Models.

Provides comprehensive quantization support for:
- Malware-SMELL (VGG-19 CNN)
- ByteTransformer
- LSTM sequence models
- Ensemble models

Supports three quantization types:
1. Dynamic quantization: Runtime quantization of weights, activations stay FP32
2. Static quantization: Calibration-based quantization of weights and activations
3. Quantization-aware training (QAT): Trains with fake quantization ops

Benefits:
- 4x smaller model size
- 2-4x faster inference on CPU
- Reduced memory footprint
- Better edge deployment
"""

from src.quantization.quantizer import (
    ModelQuantizer,
    QuantizationType,
    QuantizationConfig,
)
from src.quantization.calibrator import CalibrationDataset, Calibrator
from src.quantization.validator import QuantizationValidator, ValidationMetrics
from src.quantization.qat_trainer import QATTrainer

__all__ = [
    "ModelQuantizer",
    "QuantizationType",
    "QuantizationConfig",
    "CalibrationDataset",
    "Calibrator",
    "QuantizationValidator",
    "ValidationMetrics",
    "QATTrainer",
]
