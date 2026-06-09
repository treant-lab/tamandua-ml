"""
ONNX Exporter for PyTorch models.

Provides comprehensive ONNX export capabilities with:
- Dynamic axes support for flexible batch sizes
- Automatic graph optimization
- Model validation
- Metadata embedding
- Fallback handling for export failures
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import structlog

logger = structlog.get_logger()


class ONNXExporter:
    """
    Exports PyTorch models to ONNX format with comprehensive validation
    and optimization support.
    """

    def __init__(
        self,
        opset_version: int = 17,
        enable_optimization: bool = True,
        enable_validation: bool = True,
    ):
        """
        Initialize ONNX exporter.

        Args:
            opset_version: ONNX opset version (default: 17, supports through PyTorch 2.1+)
            enable_optimization: Enable graph optimization during export
            enable_validation: Validate exported model matches PyTorch output
        """
        self.opset_version = opset_version
        self.enable_optimization = enable_optimization
        self.enable_validation = enable_validation

    def export(
        self,
        model: nn.Module,
        output_path: str,
        dummy_input: torch.Tensor,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Export PyTorch model to ONNX format.

        Args:
            model: PyTorch model in eval mode
            output_path: Path to save ONNX model
            dummy_input: Example input tensor for tracing
            input_names: List of input tensor names
            output_names: List of output tensor names
            dynamic_axes: Dynamic axes specification for variable-size inputs
            metadata: Additional metadata to embed in model

        Returns:
            Dictionary with export statistics and validation results
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Default names
        if input_names is None:
            input_names = ["input"]
        if output_names is None:
            output_names = ["output"]

        # Default dynamic axes (batch size)
        if dynamic_axes is None:
            dynamic_axes = {
                input_names[0]: {0: "batch_size"},
                output_names[0]: {0: "batch_size"},
            }

        logger.info(
            "Starting ONNX export",
            output_path=str(output_path),
            opset_version=self.opset_version,
            input_names=input_names,
            output_names=output_names,
        )

        # Ensure model is in eval mode
        model.eval()

        # Get reference output for validation
        reference_output = None
        if self.enable_validation:
            with torch.no_grad():
                reference_output = model(dummy_input)
            logger.debug(
                "Reference output computed",
                shape=list(reference_output.shape),
                dtype=str(reference_output.dtype),
            )

        # Export to ONNX
        start_time = time.time()
        try:
            torch.onnx.export(
                model,
                dummy_input,
                str(output_path),
                opset_version=self.opset_version,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
                do_constant_folding=self.enable_optimization,
                verbose=False,
                training=torch.onnx.TrainingMode.EVAL,
            )

            export_time = time.time() - start_time
            model_size = output_path.stat().st_size / (1024 * 1024)

            logger.info(
                "ONNX export successful",
                export_time=f"{export_time:.2f}s",
                model_size=f"{model_size:.2f}MB",
            )

        except Exception as e:
            logger.error("ONNX export failed", error=str(e), exc_info=True)
            raise RuntimeError(f"ONNX export failed: {e}")

        # Validate exported model
        validation_results = {}
        if self.enable_validation and reference_output is not None:
            validation_results = self._validate_export(
                output_path,
                dummy_input,
                reference_output,
                input_names[0],
            )

        # Save metadata
        if metadata:
            self._save_metadata(output_path, metadata)

        return {
            "export_time": export_time,
            "model_size_mb": model_size,
            "opset_version": self.opset_version,
            "validation": validation_results,
        }

    def _validate_export(
        self,
        onnx_path: Path,
        dummy_input: torch.Tensor,
        reference_output: torch.Tensor,
        input_name: str,
    ) -> Dict[str, Any]:
        """
        Validate that ONNX model produces same outputs as PyTorch.

        Args:
            onnx_path: Path to ONNX model
            dummy_input: Input tensor used for export
            reference_output: Expected output from PyTorch
            input_name: Name of input tensor

        Returns:
            Validation results including accuracy metrics
        """
        try:
            import onnxruntime as ort
        except ImportError:
            logger.warning("onnxruntime not available, skipping validation")
            return {"validated": False, "reason": "onnxruntime not installed"}

        logger.info("Validating ONNX model", path=str(onnx_path))

        try:
            # Load ONNX model
            session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"],
            )

            # Run inference
            onnx_input = {input_name: dummy_input.cpu().numpy()}
            onnx_outputs = session.run(None, onnx_input)
            onnx_output = onnx_outputs[0]

            # Compare outputs
            reference_np = reference_output.detach().cpu().numpy()

            # Calculate metrics
            max_diff = np.abs(onnx_output - reference_np).max()
            mean_diff = np.abs(onnx_output - reference_np).mean()
            relative_error = np.abs(
                (onnx_output - reference_np) / (reference_np + 1e-8)
            ).mean()

            # Determine if validation passed
            passed = max_diff < 1e-4 and relative_error < 0.01

            results = {
                "validated": True,
                "passed": passed,
                "max_abs_diff": float(max_diff),
                "mean_abs_diff": float(mean_diff),
                "relative_error": float(relative_error),
            }

            if passed:
                logger.info(
                    "ONNX validation passed",
                    max_diff=f"{max_diff:.2e}",
                    relative_error=f"{relative_error:.2e}",
                )
            else:
                logger.warning(
                    "ONNX validation failed",
                    max_diff=f"{max_diff:.2e}",
                    relative_error=f"{relative_error:.2e}",
                )

            return results

        except Exception as e:
            logger.error("Validation failed", error=str(e), exc_info=True)
            return {
                "validated": False,
                "reason": str(e),
            }

    def _save_metadata(self, model_path: Path, metadata: Dict[str, Any]) -> None:
        """
        Save model metadata to JSON file alongside ONNX model.

        Args:
            model_path: Path to ONNX model
            metadata: Metadata dictionary
        """
        metadata_path = model_path.with_suffix(".json")

        # Add standard fields
        full_metadata = {
            "model_path": str(model_path.name),
            "opset_version": self.opset_version,
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **metadata,
        }

        with open(metadata_path, "w") as f:
            json.dump(full_metadata, f, indent=2)

        logger.info("Metadata saved", path=str(metadata_path))

    def export_with_fallback(
        self,
        model: nn.Module,
        output_path: str,
        dummy_input: torch.Tensor,
        **kwargs,
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Export model with automatic fallback strategies.

        Tries multiple export strategies if initial export fails:
        1. Full optimization enabled
        2. Optimization disabled
        3. Older opset version
        4. Script mode (torch.jit)

        Args:
            model: PyTorch model
            output_path: Output path
            dummy_input: Example input
            **kwargs: Additional export arguments

        Returns:
            Tuple of (success, results_dict)
        """
        strategies = [
            {"name": "default", "optimization": True, "opset": self.opset_version},
            {"name": "no_optimization", "optimization": False, "opset": self.opset_version},
            {"name": "older_opset", "optimization": True, "opset": 14},
            {"name": "simple", "optimization": False, "opset": 14},
        ]

        for strategy in strategies:
            logger.info(f"Attempting export with strategy: {strategy['name']}")

            try:
                # Update settings
                original_opt = self.enable_optimization
                original_opset = self.opset_version

                self.enable_optimization = strategy["optimization"]
                self.opset_version = strategy["opset"]

                # Try export
                results = self.export(model, output_path, dummy_input, **kwargs)
                results["strategy"] = strategy["name"]

                # Restore settings
                self.enable_optimization = original_opt
                self.opset_version = original_opset

                logger.info(f"Export succeeded with strategy: {strategy['name']}")
                return True, results

            except Exception as e:
                logger.warning(
                    f"Export failed with strategy: {strategy['name']}",
                    error=str(e),
                )
                continue

        logger.error("All export strategies failed")
        return False, None
