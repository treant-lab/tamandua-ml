"""
ONNX model quantization utilities.

Supports:
- Dynamic INT8 quantization (weights only)
- Static INT8 quantization (weights + activations, requires calibration data)
- FP16 quantization (for GPU inference)
"""

import os
import time
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any

import numpy as np
import structlog

logger = structlog.get_logger()


class QuantizationType(Enum):
    """Quantization type enumeration."""
    DYNAMIC_INT8 = "dynamic_int8"
    STATIC_INT8 = "static_int8"
    FP16 = "fp16"


class ONNXQuantizer:
    """
    ONNX model quantization with support for multiple quantization schemes.
    """

    def __init__(self):
        """Initialize quantizer."""
        try:
            from onnxruntime.quantization import (
                quantize_dynamic,
                quantize_static,
                QuantType,
                QuantFormat,
                CalibrationDataReader,
            )
            self.quantize_dynamic = quantize_dynamic
            self.quantize_static = quantize_static
            self.QuantType = QuantType
            self.QuantFormat = QuantFormat
            self.CalibrationDataReader = CalibrationDataReader

            # Check for FP16 converter
            try:
                from onnxruntime.transformers.float16 import convert_float_to_float16
                self.convert_fp16 = convert_float_to_float16
                self.fp16_available = True
            except ImportError:
                self.fp16_available = False
                logger.warning("FP16 conversion not available")

        except ImportError:
            raise ImportError(
                "onnxruntime quantization not available. "
                "Install with: pip install onnxruntime"
            )

    def quantize(
        self,
        model_path: str,
        output_path: str,
        quantization_type: QuantizationType = QuantizationType.DYNAMIC_INT8,
        calibration_data: Optional[np.ndarray] = None,
        per_channel: bool = True,
        reduce_range: bool = False,
    ) -> Dict[str, Any]:
        """
        Quantize ONNX model.

        Args:
            model_path: Path to input ONNX model
            output_path: Path to save quantized model
            quantization_type: Type of quantization to apply
            calibration_data: Calibration data for static quantization [N, C, H, W]
            per_channel: Use per-channel quantization (more accurate)
            reduce_range: Reduce quantization range (better for some hardware)

        Returns:
            Dictionary with quantization statistics
        """
        model_path = Path(model_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Starting model quantization",
            model_path=str(model_path),
            output_path=str(output_path),
            quantization_type=quantization_type.value,
        )

        start_time = time.time()

        if quantization_type == QuantizationType.DYNAMIC_INT8:
            results = self._quantize_dynamic_int8(
                model_path, output_path, per_channel, reduce_range
            )

        elif quantization_type == QuantizationType.STATIC_INT8:
            if calibration_data is None:
                raise ValueError("Calibration data required for static quantization")
            results = self._quantize_static_int8(
                model_path, output_path, calibration_data, per_channel, reduce_range
            )

        elif quantization_type == QuantizationType.FP16:
            results = self._quantize_fp16(model_path, output_path)

        else:
            raise ValueError(f"Unknown quantization type: {quantization_type}")

        quantization_time = time.time() - start_time

        # Calculate size statistics
        original_size = model_path.stat().st_size / (1024 * 1024)
        quantized_size = output_path.stat().st_size / (1024 * 1024)
        size_reduction = (1 - quantized_size / original_size) * 100

        results.update({
            "quantization_time": quantization_time,
            "original_size_mb": original_size,
            "quantized_size_mb": quantized_size,
            "size_reduction_percent": size_reduction,
        })

        logger.info(
            "Quantization complete",
            quantization_time=f"{quantization_time:.2f}s",
            original_size=f"{original_size:.2f}MB",
            quantized_size=f"{quantized_size:.2f}MB",
            reduction=f"{size_reduction:.1f}%",
        )

        return results

    def _quantize_dynamic_int8(
        self,
        model_path: Path,
        output_path: Path,
        per_channel: bool,
        reduce_range: bool,
    ) -> Dict[str, Any]:
        """
        Apply dynamic INT8 quantization (weights only).

        Dynamic quantization quantizes weights at model load time
        and activations dynamically at runtime.
        """
        logger.info("Applying dynamic INT8 quantization")

        self.quantize_dynamic(
            model_input=str(model_path),
            model_output=str(output_path),
            weight_type=self.QuantType.QInt8,
            per_channel=per_channel,
            reduce_range=reduce_range,
            optimize_model=True,
        )

        return {
            "quantization_type": "dynamic_int8",
            "per_channel": per_channel,
            "reduce_range": reduce_range,
        }

    def _quantize_static_int8(
        self,
        model_path: Path,
        output_path: Path,
        calibration_data: np.ndarray,
        per_channel: bool,
        reduce_range: bool,
    ) -> Dict[str, Any]:
        """
        Apply static INT8 quantization (weights + activations).

        Static quantization requires calibration data to determine
        optimal quantization parameters for activations.
        """
        logger.info(
            "Applying static INT8 quantization",
            calibration_samples=len(calibration_data),
        )

        # Create calibration data reader
        calibration_reader = CalibrationDataReaderImpl(
            calibration_data,
            input_name="input",
        )

        self.quantize_static(
            model_input=str(model_path),
            model_output=str(output_path),
            calibration_data_reader=calibration_reader,
            quant_format=self.QuantFormat.QDQ,
            per_channel=per_channel,
            reduce_range=reduce_range,
            activation_type=self.QuantType.QInt8,
            weight_type=self.QuantType.QInt8,
            optimize_model=True,
        )

        return {
            "quantization_type": "static_int8",
            "calibration_samples": len(calibration_data),
            "per_channel": per_channel,
            "reduce_range": reduce_range,
        }

    def _quantize_fp16(
        self,
        model_path: Path,
        output_path: Path,
    ) -> Dict[str, Any]:
        """
        Apply FP16 quantization.

        FP16 quantization converts FP32 weights to FP16,
        reducing model size by ~50% with minimal accuracy loss.
        Particularly useful for GPU inference.
        """
        if not self.fp16_available:
            raise RuntimeError("FP16 conversion not available")

        logger.info("Applying FP16 quantization")

        # Load model
        import onnx
        model = onnx.load(str(model_path))

        # Convert to FP16
        model_fp16 = self.convert_fp16(
            model,
            keep_io_types=True,  # Keep input/output as FP32
            disable_shape_infer=False,
        )

        # Save
        onnx.save(model_fp16, str(output_path))

        return {
            "quantization_type": "fp16",
            "keep_io_types": True,
        }

    def validate_quantized_model(
        self,
        original_model_path: str,
        quantized_model_path: str,
        test_data: np.ndarray,
        tolerance: float = 0.01,
    ) -> Dict[str, Any]:
        """
        Validate quantized model accuracy against original.

        Args:
            original_model_path: Path to original FP32 model
            quantized_model_path: Path to quantized model
            test_data: Test data for validation [N, C, H, W]
            tolerance: Acceptable relative error threshold

        Returns:
            Validation results with accuracy metrics
        """
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime not installed")

        logger.info(
            "Validating quantized model",
            test_samples=len(test_data),
            tolerance=tolerance,
        )

        # Load both models
        original_session = ort.InferenceSession(
            original_model_path,
            providers=["CPUExecutionProvider"],
        )
        quantized_session = ort.InferenceSession(
            quantized_model_path,
            providers=["CPUExecutionProvider"],
        )

        input_name = original_session.get_inputs()[0].name

        # Run inference on both models
        original_outputs = []
        quantized_outputs = []

        for sample in test_data:
            if len(sample.shape) == 3:
                sample = np.expand_dims(sample, axis=0)

            sample = sample.astype(np.float32)

            # Original model
            orig_out = original_session.run(None, {input_name: sample})[0]
            original_outputs.append(orig_out)

            # Quantized model
            quant_out = quantized_session.run(None, {input_name: sample})[0]
            quantized_outputs.append(quant_out)

        # Calculate accuracy metrics
        original_outputs = np.array(original_outputs)
        quantized_outputs = np.array(quantized_outputs)

        # Prediction agreement
        original_preds = np.argmax(original_outputs, axis=-1)
        quantized_preds = np.argmax(quantized_outputs, axis=-1)
        agreement = np.mean(original_preds == quantized_preds)

        # Numerical differences
        abs_diff = np.abs(original_outputs - quantized_outputs)
        max_abs_diff = abs_diff.max()
        mean_abs_diff = abs_diff.mean()

        rel_diff = np.abs(
            (original_outputs - quantized_outputs) / (original_outputs + 1e-8)
        )
        max_rel_diff = rel_diff.max()
        mean_rel_diff = rel_diff.mean()

        # Determine if validation passed
        passed = agreement >= (1.0 - tolerance) and mean_rel_diff < tolerance

        results = {
            "validation_passed": passed,
            "prediction_agreement": float(agreement),
            "max_abs_diff": float(max_abs_diff),
            "mean_abs_diff": float(mean_abs_diff),
            "max_rel_diff": float(max_rel_diff),
            "mean_rel_diff": float(mean_rel_diff),
            "test_samples": len(test_data),
        }

        logger.info(
            "Quantization validation complete",
            passed=passed,
            agreement=f"{agreement:.2%}",
            mean_rel_diff=f"{mean_rel_diff:.4f}",
        )

        return results


class CalibrationDataReaderImpl:
    """
    Calibration data reader for static quantization.
    """

    def __init__(self, calibration_data: np.ndarray, input_name: str = "input"):
        """
        Initialize calibration data reader.

        Args:
            calibration_data: Calibration data array [N, C, H, W]
            input_name: Name of input tensor
        """
        self.calibration_data = calibration_data.astype(np.float32)
        self.input_name = input_name
        self.current_index = 0

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        """Get next calibration sample."""
        if self.current_index >= len(self.calibration_data):
            return None

        sample = self.calibration_data[self.current_index]
        if len(sample.shape) == 3:
            sample = np.expand_dims(sample, axis=0)

        self.current_index += 1
        return {self.input_name: sample}

    def rewind(self):
        """Reset iterator to beginning."""
        self.current_index = 0
