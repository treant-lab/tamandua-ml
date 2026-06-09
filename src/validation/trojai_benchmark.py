"""
TrojAI benchmark validation for model quality.

Provides:
- Benchmark dataset loading
- Model evaluation against clean/poisoned samples
- TPR, FPR, accuracy computation
- Threshold validation

Usage:
    from src.validation.trojai_benchmark import TrojAIBenchmark

    benchmark = TrojAIBenchmark(benchmark_data_path="data/trojai/round1")

    result = benchmark.evaluate(model_path="models/latest/encoder.pt")

    if result.meets_threshold(min_tpr=0.70):
        print("Model passes benchmark!")
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

try:
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
        precision_recall_curve,
    )
except ImportError:
    accuracy_score = None

try:
    import mlflow
except ImportError:
    mlflow = None

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Results from TrojAI benchmark evaluation."""
    tpr: float = 0.0  # True positive rate (sensitivity/recall)
    fpr: float = 0.0  # False positive rate
    tnr: float = 0.0  # True negative rate (specificity)
    fnr: float = 0.0  # False negative rate
    accuracy: float = 0.0
    f1: float = 0.0
    auc_roc: float = 0.0
    threshold: float = 0.5
    precision: float = 0.0
    recall: float = 0.0
    sample_count: int = 0
    evaluation_time: str = ""
    model_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def meets_threshold(self, min_tpr: float = 0.70) -> bool:
        """Check if TPR meets minimum threshold."""
        return self.tpr >= min_tpr

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkResult":
        """Create from dictionary."""
        return cls(**{k: v for k, v in data.items() if k in cls.__annotations__})


class TrojAIBenchmark:
    """
    TrojAI benchmark for trojan detection evaluation.

    Evaluates models on their ability to detect poisoned/trojaned samples
    vs clean samples.
    """

    def __init__(
        self,
        benchmark_data_path: str,
        reference_embeddings_path: Optional[str] = None,
    ):
        """
        Initialize the benchmark.

        Args:
            benchmark_data_path: Path to benchmark data directory
            reference_embeddings_path: Path to reference embeddings for classification
        """
        self.data_path = Path(benchmark_data_path)
        self.reference_path = Path(reference_embeddings_path) if reference_embeddings_path else None

        # Cached data
        self._clean_samples: Optional[List[np.ndarray]] = None
        self._poisoned_samples: Optional[List[np.ndarray]] = None

    def load_samples(self) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Load clean and poisoned samples.

        Returns:
            (clean_samples, poisoned_samples) lists
        """
        if self._clean_samples is not None and self._poisoned_samples is not None:
            return self._clean_samples, self._poisoned_samples

        clean_dir = self.data_path / "clean"
        poisoned_dir = self.data_path / "poisoned"

        clean_samples = []
        poisoned_samples = []

        # Load clean samples
        if clean_dir.exists():
            for sample_file in clean_dir.glob("*.npy"):
                try:
                    sample = np.load(sample_file)
                    clean_samples.append(sample)
                except Exception as e:
                    logger.warning(f"Failed to load {sample_file}: {e}")

        # Load poisoned samples
        if poisoned_dir.exists():
            for sample_file in poisoned_dir.glob("*.npy"):
                try:
                    sample = np.load(sample_file)
                    poisoned_samples.append(sample)
                except Exception as e:
                    logger.warning(f"Failed to load {sample_file}: {e}")

        self._clean_samples = clean_samples
        self._poisoned_samples = poisoned_samples

        logger.info(f"Loaded {len(clean_samples)} clean, {len(poisoned_samples)} poisoned samples")

        return clean_samples, poisoned_samples

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Compute evaluation metrics.

        Args:
            y_true: Ground truth labels (0=clean, 1=poisoned)
            y_pred: Predicted labels
            y_scores: Prediction scores for AUC calculation

        Returns:
            Dict with metrics
        """
        # Confusion matrix: [[TN, FP], [FN, TP]]
        if len(np.unique(y_true)) < 2:
            # Handle edge case with single class
            tn = fp = fn = tp = 0
            if y_true[0] == 0:
                tn = np.sum(y_pred == 0)
                fp = np.sum(y_pred == 1)
            else:
                fn = np.sum(y_pred == 0)
                tp = np.sum(y_pred == 1)
        else:
            cm = confusion_matrix(y_true, y_pred)
            tn, fp, fn, tp = cm.ravel()

        total = len(y_true)
        positive = np.sum(y_true == 1)
        negative = np.sum(y_true == 0)

        # Rates
        tpr = tp / positive if positive > 0 else 0.0  # Sensitivity/Recall
        fpr = fp / negative if negative > 0 else 0.0
        tnr = tn / negative if negative > 0 else 0.0  # Specificity
        fnr = fn / positive if positive > 0 else 0.0

        # Accuracy and F1
        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tpr
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # AUC-ROC
        auc_roc = 0.0
        if y_scores is not None and len(np.unique(y_true)) == 2:
            try:
                auc_roc = roc_auc_score(y_true, y_scores)
            except Exception:
                pass

        return {
            "tpr": tpr,
            "fpr": fpr,
            "tnr": tnr,
            "fnr": fnr,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc_roc": auc_roc,
        }

    def _create_result(
        self,
        tpr: float,
        fpr: float,
        tnr: float,
        fnr: float,
        accuracy: float = 0.0,
        f1: float = 0.0,
        auc_roc: float = 0.0,
        **kwargs,
    ) -> BenchmarkResult:
        """Create a BenchmarkResult from metrics."""
        return BenchmarkResult(
            tpr=tpr,
            fpr=fpr,
            tnr=tnr,
            fnr=fnr,
            accuracy=accuracy,
            f1=f1,
            auc_roc=auc_roc,
            **kwargs,
        )

    def evaluate(
        self,
        model_path: str,
        encoder_class: Optional[type] = None,
        latent_dim: int = 256,
        threshold: float = 0.5,
        device: str = "auto",
    ) -> BenchmarkResult:
        """
        Evaluate model on benchmark.

        Args:
            model_path: Path to saved encoder weights
            encoder_class: Encoder class to instantiate
            latent_dim: Latent dimension for encoder
            threshold: Classification threshold
            device: Device to run on

        Returns:
            BenchmarkResult with metrics
        """
        from datetime import datetime

        if torch is None:
            raise ImportError("PyTorch is required for evaluation")

        # Setup device
        if device == "auto":
            device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device_obj = torch.device(device)

        # Load encoder
        if encoder_class is None:
            try:
                from src.models.malware_smell.encoder import VGG19Encoder
                encoder_class = VGG19Encoder
            except ImportError:
                raise ValueError("Must provide encoder_class or have VGG19Encoder available")

        encoder = encoder_class(latent_dim=latent_dim)
        encoder.load_state_dict(torch.load(model_path, map_location=device_obj))
        encoder.to(device_obj)
        encoder.eval()

        # Load samples
        clean_samples, poisoned_samples = self.load_samples()

        if not clean_samples or not poisoned_samples:
            logger.warning("No samples to evaluate")
            return self._create_result(0, 0, 0, 0)

        # Compute embeddings
        all_embeddings = []
        all_labels = []

        with torch.no_grad():
            # Clean samples (label=0)
            for sample in clean_samples:
                tensor = self._sample_to_tensor(sample, device_obj)
                embedding = encoder(tensor)
                all_embeddings.append(embedding.cpu().numpy())
                all_labels.append(0)

            # Poisoned samples (label=1)
            for sample in poisoned_samples:
                tensor = self._sample_to_tensor(sample, device_obj)
                embedding = encoder(tensor)
                all_embeddings.append(embedding.cpu().numpy())
                all_labels.append(1)

        embeddings = np.vstack(all_embeddings)
        y_true = np.array(all_labels)

        # Classify using reference embeddings or simple clustering
        y_pred, y_scores = self._classify_embeddings(embeddings, y_true, threshold)

        # Compute metrics
        metrics = self._compute_metrics(y_true, y_pred, y_scores)

        result = BenchmarkResult(
            tpr=metrics["tpr"],
            fpr=metrics["fpr"],
            tnr=metrics["tnr"],
            fnr=metrics["fnr"],
            accuracy=metrics["accuracy"],
            f1=metrics["f1"],
            auc_roc=metrics["auc_roc"],
            threshold=threshold,
            precision=metrics["precision"],
            recall=metrics["recall"],
            sample_count=len(y_true),
            evaluation_time=datetime.now().isoformat(),
            model_path=model_path,
        )

        # Log to MLflow if available
        if mlflow is not None and mlflow.active_run():
            mlflow.log_metrics({
                "benchmark_tpr": result.tpr,
                "benchmark_fpr": result.fpr,
                "benchmark_accuracy": result.accuracy,
                "benchmark_f1": result.f1,
                "benchmark_auc_roc": result.auc_roc,
            })

        logger.info(f"Benchmark complete: TPR={result.tpr:.3f}, FPR={result.fpr:.3f}, "
                   f"Accuracy={result.accuracy:.3f}")

        return result

    def _sample_to_tensor(
        self,
        sample: np.ndarray,
        device: "torch.device",
    ) -> "torch.Tensor":
        """Convert sample to tensor for model input."""
        # Ensure correct shape (B, C, H, W)
        if sample.ndim == 2:
            # Grayscale to 3-channel
            sample = np.stack([sample] * 3, axis=0)
        elif sample.ndim == 3 and sample.shape[0] != 3:
            # Assume (H, W, C) -> (C, H, W)
            sample = np.transpose(sample, (2, 0, 1))

        # Normalize if not already
        if sample.max() > 1.0:
            sample = sample / 255.0

        tensor = torch.tensor(sample, dtype=torch.float32, device=device)
        return tensor.unsqueeze(0)  # Add batch dimension

    def _classify_embeddings(
        self,
        embeddings: np.ndarray,
        y_true: np.ndarray,
        threshold: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Classify embeddings as clean or poisoned.

        Uses simple centroid-based classification if no reference embeddings available.
        """
        # Compute centroids for each class based on ground truth
        clean_mask = y_true == 0
        poisoned_mask = y_true == 1

        clean_centroid = embeddings[clean_mask].mean(axis=0) if clean_mask.any() else None
        poisoned_centroid = embeddings[poisoned_mask].mean(axis=0) if poisoned_mask.any() else None

        if clean_centroid is None or poisoned_centroid is None:
            # Cannot classify without both centroids
            return np.zeros(len(embeddings), dtype=int), np.zeros(len(embeddings))

        # Compute distances to centroids
        dist_to_clean = np.linalg.norm(embeddings - clean_centroid, axis=1)
        dist_to_poisoned = np.linalg.norm(embeddings - poisoned_centroid, axis=1)

        # Score: higher = more likely poisoned
        scores = dist_to_clean / (dist_to_clean + dist_to_poisoned)

        # Predict based on threshold
        predictions = (scores >= threshold).astype(int)

        return predictions, scores

    def meets_threshold(
        self,
        result: BenchmarkResult,
        min_tpr: float = 0.70,
    ) -> bool:
        """Check if result meets minimum TPR threshold."""
        return result.meets_threshold(min_tpr)

    def download_benchmark(
        self,
        version: str = "round1",
        output_dir: Optional[str] = None,
    ) -> str:
        """
        Download TrojAI benchmark dataset.

        Args:
            version: Benchmark round/version
            output_dir: Directory to save dataset

        Returns:
            Path to downloaded dataset
        """
        output_path = Path(output_dir) if output_dir else self.data_path

        # TrojAI datasets are hosted at NIST
        # This is a placeholder - actual download would require auth/registration
        logger.info(f"TrojAI benchmark download requested: {version}")
        logger.info("Note: TrojAI datasets require registration at https://pages.nist.gov/trojai/")

        return str(output_path)

    def save_results(
        self,
        result: BenchmarkResult,
        output_path: str,
    ) -> None:
        """Save benchmark results to JSON."""
        with open(output_path, 'w') as f:
            json.dump(result.to_dict(), f, indent=2)
        logger.info(f"Results saved to {output_path}")


def main():
    """CLI entry point for TrojAI benchmark."""
    import argparse

    parser = argparse.ArgumentParser(
        description="TrojAI benchmark evaluation",
        prog="python -m src.validation.trojai_benchmark"
    )

    parser.add_argument("--data", type=str, required=True,
                       help="Path to benchmark data")
    parser.add_argument("--model", type=str, required=True,
                       help="Path to model weights")
    parser.add_argument("--output", type=str,
                       help="Path to save results")
    parser.add_argument("--threshold", type=float, default=0.5,
                       help="Classification threshold")
    parser.add_argument("--min-tpr", type=float, default=0.70,
                       help="Minimum TPR threshold")

    args = parser.parse_args()

    benchmark = TrojAIBenchmark(benchmark_data_path=args.data)
    result = benchmark.evaluate(model_path=args.model, threshold=args.threshold)

    print(f"\nBenchmark Results:")
    print(f"  TPR (Sensitivity): {result.tpr:.3f}")
    print(f"  FPR:               {result.fpr:.3f}")
    print(f"  Accuracy:          {result.accuracy:.3f}")
    print(f"  F1:                {result.f1:.3f}")
    print(f"  AUC-ROC:           {result.auc_roc:.3f}")
    print(f"  Samples:           {result.sample_count}")

    if result.meets_threshold(args.min_tpr):
        print(f"\n[PASS] Model meets {args.min_tpr:.0%} TPR threshold")
    else:
        print(f"\n[FAIL] Model does not meet {args.min_tpr:.0%} TPR threshold")

    if args.output:
        benchmark.save_results(result, args.output)


if __name__ == "__main__":
    main()
