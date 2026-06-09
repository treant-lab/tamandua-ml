"""
Accuracy validation for quantized models.

Compares FP32 baseline model against INT8 quantized model to ensure:
- Accuracy degradation < 2%
- Inference speedup 2-4x on CPU
- Model size reduction ~4x

Metrics tracked:
- Accuracy, precision, recall, F1
- Inference latency (per-sample, batch)
- Model size comparison
- Memory usage
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
from torch.utils.data import DataLoader

logger = structlog.get_logger()


@dataclass
class ValidationMetrics:
    """Metrics comparing FP32 vs INT8 models."""

    # Accuracy metrics
    fp32_accuracy: float
    int8_accuracy: float
    accuracy_degradation: float

    fp32_precision: float
    int8_precision: float

    fp32_recall: float
    int8_recall: float

    fp32_f1: float
    int8_f1: float

    # Performance metrics
    fp32_latency_ms: float  # Average per-sample
    int8_latency_ms: float
    speedup_ratio: float

    # Size metrics
    fp32_size_mb: float
    int8_size_mb: float
    size_reduction_ratio: float

    # Agreement
    prediction_agreement: float  # % of samples where FP32 and INT8 agree

    def to_dict(self) -> Dict:
        """Convert to dict for serialization."""
        return {
            "accuracy": {
                "fp32": round(self.fp32_accuracy, 4),
                "int8": round(self.int8_accuracy, 4),
                "degradation": round(self.accuracy_degradation, 4),
                "degradation_pct": round(self.accuracy_degradation * 100, 2),
            },
            "precision": {
                "fp32": round(self.fp32_precision, 4),
                "int8": round(self.int8_precision, 4),
            },
            "recall": {
                "fp32": round(self.fp32_recall, 4),
                "int8": round(self.int8_recall, 4),
            },
            "f1": {
                "fp32": round(self.fp32_f1, 4),
                "int8": round(self.int8_f1, 4),
            },
            "performance": {
                "fp32_latency_ms": round(self.fp32_latency_ms, 2),
                "int8_latency_ms": round(self.int8_latency_ms, 2),
                "speedup": round(self.speedup_ratio, 2),
            },
            "size": {
                "fp32_mb": round(self.fp32_size_mb, 2),
                "int8_mb": round(self.int8_size_mb, 2),
                "reduction": round(self.size_reduction_ratio, 2),
            },
            "agreement": {
                "prediction_agreement_pct": round(self.prediction_agreement * 100, 2),
            },
        }

    def passes_threshold(self, accuracy_threshold: float = 0.02) -> bool:
        """Check if quantization meets accuracy threshold."""
        return self.accuracy_degradation <= accuracy_threshold

    def print_summary(self) -> None:
        """Print formatted metrics summary."""
        print("\n" + "=" * 70)
        print("QUANTIZATION VALIDATION RESULTS")
        print("=" * 70)

        print("\nACCURACY:")
        print(f"  FP32:        {self.fp32_accuracy:.4f}")
        print(f"  INT8:        {self.int8_accuracy:.4f}")
        print(f"  Degradation: {self.accuracy_degradation:.4f} ({self.accuracy_degradation * 100:.2f}%)")

        threshold_status = "✓ PASS" if self.passes_threshold() else "✗ FAIL"
        print(f"  Threshold:   < 2.00% ... {threshold_status}")

        print("\nPERFORMANCE:")
        print(f"  FP32 Latency:  {self.fp32_latency_ms:.2f} ms/sample")
        print(f"  INT8 Latency:  {self.int8_latency_ms:.2f} ms/sample")
        print(f"  Speedup:       {self.speedup_ratio:.2f}x")

        print("\nMODEL SIZE:")
        print(f"  FP32: {self.fp32_size_mb:.2f} MB")
        print(f"  INT8: {self.int8_size_mb:.2f} MB")
        print(f"  Reduction: {self.size_reduction_ratio:.2f}x")

        print("\nAGREEMENT:")
        print(f"  Prediction Agreement: {self.prediction_agreement * 100:.2f}%")

        print("\n" + "=" * 70 + "\n")


class QuantizationValidator:
    """
    Validates quantized model against FP32 baseline.

    Computes accuracy, latency, and size metrics.
    """

    def __init__(
        self,
        fp32_model: nn.Module,
        int8_model: nn.Module,
        test_loader: DataLoader,
        device: str = "cpu",
    ):
        """
        Initialize validator.

        Args:
            fp32_model: FP32 baseline model
            int8_model: INT8 quantized model
            test_loader: Test dataset
            device: Device for inference (must be CPU for INT8)
        """
        self.fp32_model = fp32_model.cpu().eval()
        self.int8_model = int8_model.cpu().eval()
        self.test_loader = test_loader
        self.device = device

        logger.info(
            "QuantizationValidator initialized",
            test_samples=len(test_loader.dataset),
        )

    def validate(self) -> ValidationMetrics:
        """
        Run full validation.

        Returns:
            ValidationMetrics with comparison results
        """
        logger.info("Starting quantization validation")

        # Collect predictions and labels
        fp32_preds, int8_preds, labels = self._collect_predictions()

        # Compute accuracy metrics
        fp32_acc = accuracy_score(labels, fp32_preds)
        int8_acc = accuracy_score(labels, int8_preds)
        acc_degradation = fp32_acc - int8_acc

        # Compute precision, recall, F1
        fp32_p, fp32_r, fp32_f1, _ = precision_recall_fscore_support(
            labels, fp32_preds, average="binary", zero_division=0
        )
        int8_p, int8_r, int8_f1, _ = precision_recall_fscore_support(
            labels, int8_preds, average="binary", zero_division=0
        )

        # Compute prediction agreement
        agreement = accuracy_score(fp32_preds, int8_preds)

        # Benchmark latency
        fp32_latency = self._benchmark_latency(self.fp32_model)
        int8_latency = self._benchmark_latency(self.int8_model)
        speedup = fp32_latency / int8_latency if int8_latency > 0 else 1.0

        # Measure model sizes
        fp32_size = self._get_model_size(self.fp32_model)
        int8_size = self._get_model_size(self.int8_model)
        size_reduction = fp32_size / int8_size if int8_size > 0 else 1.0

        metrics = ValidationMetrics(
            fp32_accuracy=fp32_acc,
            int8_accuracy=int8_acc,
            accuracy_degradation=acc_degradation,
            fp32_precision=fp32_p,
            int8_precision=int8_p,
            fp32_recall=fp32_r,
            int8_recall=int8_r,
            fp32_f1=fp32_f1,
            int8_f1=int8_f1,
            fp32_latency_ms=fp32_latency,
            int8_latency_ms=int8_latency,
            speedup_ratio=speedup,
            fp32_size_mb=fp32_size,
            int8_size_mb=int8_size,
            size_reduction_ratio=size_reduction,
            prediction_agreement=agreement,
        )

        logger.info(
            "Validation complete",
            accuracy_degradation=f"{acc_degradation * 100:.2f}%",
            speedup=f"{speedup:.2f}x",
            size_reduction=f"{size_reduction:.2f}x",
        )

        return metrics

    def _collect_predictions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run inference on test set with both models.

        Returns:
            (fp32_predictions, int8_predictions, true_labels)
        """
        fp32_preds = []
        int8_preds = []
        labels = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                # Handle different batch formats
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    inputs, batch_labels = batch
                elif isinstance(batch, dict):
                    inputs = batch.get("input", batch.get("image"))
                    batch_labels = batch.get("label", batch.get("target"))
                else:
                    # No labels available, skip
                    logger.warning("Batch missing labels, skipping")
                    continue

                # FP32 inference
                fp32_out = self.fp32_model(inputs)
                fp32_pred = self._extract_predictions(fp32_out)

                # INT8 inference
                int8_out = self.int8_model(inputs)
                int8_pred = self._extract_predictions(int8_out)

                fp32_preds.extend(fp32_pred)
                int8_preds.extend(int8_pred)
                labels.extend(batch_labels.numpy() if isinstance(batch_labels, torch.Tensor) else batch_labels)

                if (batch_idx + 1) % 10 == 0:
                    logger.debug(
                        "Prediction collection progress",
                        batch=batch_idx + 1,
                        total=len(self.test_loader),
                    )

        return (
            np.array(fp32_preds),
            np.array(int8_preds),
            np.array(labels),
        )

    def _extract_predictions(self, output: torch.Tensor) -> List[int]:
        """
        Extract class predictions from model output.

        Args:
            output: Model output tensor [B, num_classes]

        Returns:
            List of predicted class indices
        """
        # Handle different output formats
        if output.dim() == 2:
            # [B, num_classes] - classification logits
            preds = output.argmax(dim=1).cpu().numpy().tolist()
        elif output.dim() == 1:
            # [B] - binary predictions
            preds = (output > 0.5).cpu().numpy().astype(int).tolist()
        else:
            raise ValueError(f"Unexpected output shape: {output.shape}")

        return preds

    def _benchmark_latency(
        self,
        model: nn.Module,
        num_iterations: int = 100,
    ) -> float:
        """
        Benchmark inference latency.

        Args:
            model: Model to benchmark
            num_iterations: Number of iterations for averaging

        Returns:
            Average latency in milliseconds per sample
        """
        model.eval()

        # Create dummy input from first batch
        dummy_input = next(iter(self.test_loader))
        if isinstance(dummy_input, (list, tuple)):
            dummy_input = dummy_input[0]
        elif isinstance(dummy_input, dict):
            dummy_input = dummy_input.get("input", dummy_input.get("image"))

        # Take single sample
        dummy_input = dummy_input[:1]

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                model(dummy_input)

        # Benchmark
        latencies = []
        with torch.no_grad():
            for _ in range(num_iterations):
                start = time.perf_counter()
                model(dummy_input)
                end = time.perf_counter()
                latencies.append((end - start) * 1000)  # Convert to ms

        return float(np.mean(latencies))

    def _get_model_size(self, model: nn.Module) -> float:
        """
        Estimate model size in MB.

        Args:
            model: PyTorch model

        Returns:
            Size in MB
        """
        import io
        import pickle

        # Serialize model to bytes
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        size_bytes = buffer.tell()

        return size_bytes / (1024 * 1024)


def validate_quantization(
    fp32_model_path: Path,
    int8_model_path: Path,
    test_loader: DataLoader,
    accuracy_threshold: float = 0.02,
) -> Tuple[ValidationMetrics, bool]:
    """
    Convenience function to validate quantized model.

    Args:
        fp32_model_path: Path to FP32 model weights
        int8_model_path: Path to INT8 model weights
        test_loader: Test dataset
        accuracy_threshold: Maximum allowed accuracy degradation

    Returns:
        (metrics, passed) tuple
    """
    # Load models (model architecture must be defined elsewhere)
    fp32_model = torch.load(fp32_model_path, map_location="cpu")
    int8_model = torch.load(int8_model_path, map_location="cpu")

    validator = QuantizationValidator(fp32_model, int8_model, test_loader)
    metrics = validator.validate()

    passed = metrics.passes_threshold(accuracy_threshold)

    return metrics, passed
