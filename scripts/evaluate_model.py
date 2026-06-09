#!/usr/bin/env python3
"""
Model Evaluation Script for Malware-SMELL.

Comprehensive evaluation including:
- Per-family accuracy metrics
- Zero-shot detection rate
- False positive analysis
- ROC/AUC curves
- Confusion matrix
- Inference timing

Usage:
    # Basic evaluation
    python evaluate_model.py --model models/ --test-data data/test

    # Full evaluation with all metrics
    python evaluate_model.py --model models/ --test-data data/test --full-report --output-dir reports/

    # Evaluate on specific families
    python evaluate_model.py --model models/ --test-data data/test --families emotet,wannacry,revil
"""

import argparse
import json
import logging
import os
import pickle
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
except ImportError:
    print("PyTorch required. Install with: pip install torch")
    sys.exit(1)

try:
    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
        roc_curve,
        auc,
        confusion_matrix,
        classification_report,
        precision_recall_curve,
        average_precision_score,
    )
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    print("sklearn and matplotlib required. Install with: pip install scikit-learn matplotlib seaborn")
    sys.exit(1)

# Add parent directory for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet
from src.training.dataset import MalwareDataset
from src.preprocessing.binary_to_image import binary_to_grayscale_image

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResults:
    """Container for evaluation results."""
    # Overall metrics
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    auc_roc: float = 0.0
    auc_pr: float = 0.0

    # Per-class metrics
    class_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Per-family metrics (malware only)
    family_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Zero-shot detection (families not seen in training)
    zero_shot_families: List[str] = field(default_factory=list)
    zero_shot_recall: float = 0.0
    zero_shot_count: int = 0

    # False positives
    false_positive_rate: float = 0.0
    false_positive_count: int = 0
    false_positive_samples: List[str] = field(default_factory=list)

    # False negatives
    false_negative_rate: float = 0.0
    false_negative_count: int = 0
    false_negative_samples: List[str] = field(default_factory=list)

    # Timing
    avg_inference_time_ms: float = 0.0
    total_samples: int = 0

    # Thresholds
    optimal_threshold: float = 0.5
    threshold_analysis: Dict[float, Dict[str, float]] = field(default_factory=dict)


class MalwareSMELLEvaluator:
    """
    Evaluator for Malware-SMELL model.

    Features:
    - Comprehensive metrics computation
    - Per-family analysis
    - Zero-shot evaluation
    - ROC/PR curve generation
    - Threshold optimization
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        latent_dim: int = 256,
    ):
        """
        Initialize the evaluator.

        Args:
            model_path: Path to model directory
            device: Device for inference
            latent_dim: Latent dimension of encoder
        """
        self.model_path = Path(model_path)
        self.latent_dim = latent_dim

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Load model
        self.encoder = None
        self.markers = None
        self.training_families: set = set()
        self._load_model()

    def _load_model(self) -> None:
        """Load encoder and markers."""
        # Load encoder
        encoder_path = self.model_path / "encoder.pt"
        if not encoder_path.exists():
            encoder_path = self.model_path / "encoder_weights.pt"

        self.encoder = VGG19Encoder(
            latent_dim=self.latent_dim,
            pretrained=True,
        ).to(self.device)

        if encoder_path.exists():
            state_dict = torch.load(encoder_path, map_location=self.device)
            # Handle checkpoint vs weights
            if "model_state_dict" in state_dict:
                state_dict = state_dict["model_state_dict"]
            self.encoder.load_state_dict(state_dict)
            logger.info(f"Loaded encoder from {encoder_path}")
        else:
            logger.warning("No encoder weights found, using pretrained VGG-19")

        self.encoder.eval()

        # Load markers
        markers_path = self.model_path / "markers.pkl"
        self.markers = MarkerSet(
            latent_dim=self.latent_dim,
            num_similarity=3,
            num_dissimilarity=2,
        )

        if markers_path.exists():
            self.markers.load(markers_path)
            logger.info(f"Loaded markers from {markers_path}")
        else:
            logger.warning("No markers found, using random initialization")
            self.markers.initialize_random()

        # Load training metadata for zero-shot evaluation
        metadata_path = self.model_path / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.training_families = set(metadata.get("training_families", []))

    def _encode_sample(self, data: bytes, image_size: int = 64) -> np.ndarray:
        """Encode a sample to latent space."""
        # Convert to image
        image = binary_to_grayscale_image(data, size=image_size)

        with torch.no_grad():
            tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
            tensor = tensor.repeat(1, 3, 1, 1)  # Expand to 3 channels
            tensor = tensor.to(self.device) / 255.0

            embedding = self.encoder(tensor)
            return embedding.cpu().numpy().flatten()

    def _classify_embedding(self, embedding: np.ndarray) -> Tuple[int, float]:
        """
        Classify an embedding using markers.

        Returns:
            (prediction, confidence)
        """
        sim_markers = self.markers.similarity_markers
        dissim_markers = self.markers.dissimilarity_markers

        # Compute Cauchy-based scores
        sim_distances = np.array([
            1.0 / (1.0 + np.sum((embedding - m) ** 2))
            for m in sim_markers
        ])

        dissim_distances = np.array([
            1.0 / (1.0 + np.sum((embedding - m) ** 2))
            for m in dissim_markers
        ])

        total = np.sum(sim_distances) + np.sum(dissim_distances)
        similarity_score = np.sum(sim_distances) / total
        dissimilarity_score = np.sum(dissim_distances) / total

        # Malware if closer to dissimilarity markers
        prediction = 1 if dissimilarity_score > similarity_score else 0
        confidence = max(similarity_score, dissimilarity_score)

        return prediction, confidence

    def evaluate_dataset(
        self,
        test_dir: str,
        metadata_file: Optional[str] = None,
        image_size: int = 64,
        max_samples: Optional[int] = None,
    ) -> EvaluationResults:
        """
        Evaluate model on a test dataset.

        Args:
            test_dir: Directory with malware/ and goodware/ subdirectories
            metadata_file: Optional JSON file with family labels
            image_size: Image size for preprocessing
            max_samples: Maximum samples to evaluate

        Returns:
            EvaluationResults
        """
        results = EvaluationResults()

        # Load metadata for family information
        family_labels = {}
        if metadata_file and os.path.exists(metadata_file):
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
                for sha256, info in metadata.items():
                    family_labels[sha256.lower()] = info.get("family", "unknown")

        # Collect predictions
        all_labels = []
        all_predictions = []
        all_confidences = []
        all_sha256s = []
        all_families = []
        inference_times = []

        test_path = Path(test_dir)

        # Process malware samples
        malware_dir = test_path / "malware"
        if malware_dir.exists():
            samples = list(malware_dir.glob("*.bin"))
            if max_samples:
                samples = samples[:max_samples // 2]

            for file_path in samples:
                sha256 = file_path.stem.lower()
                family = family_labels.get(sha256, "unknown")

                try:
                    with open(file_path, 'rb') as f:
                        data = f.read()

                    start_time = time.time()
                    embedding = self._encode_sample(data, image_size)
                    pred, conf = self._classify_embedding(embedding)
                    inference_time = (time.time() - start_time) * 1000

                    all_labels.append(1)
                    all_predictions.append(pred)
                    all_confidences.append(conf if pred == 1 else 1 - conf)
                    all_sha256s.append(sha256)
                    all_families.append(family)
                    inference_times.append(inference_time)

                except Exception as e:
                    logger.warning(f"Error processing {sha256}: {e}")

        # Process goodware samples
        goodware_dir = test_path / "goodware"
        if goodware_dir.exists():
            samples = list(goodware_dir.glob("*.bin"))
            if max_samples:
                samples = samples[:max_samples // 2]

            for file_path in samples:
                sha256 = file_path.stem.lower()

                try:
                    with open(file_path, 'rb') as f:
                        data = f.read()

                    start_time = time.time()
                    embedding = self._encode_sample(data, image_size)
                    pred, conf = self._classify_embedding(embedding)
                    inference_time = (time.time() - start_time) * 1000

                    all_labels.append(0)
                    all_predictions.append(pred)
                    all_confidences.append(conf if pred == 1 else 1 - conf)
                    all_sha256s.append(sha256)
                    all_families.append("goodware")
                    inference_times.append(inference_time)

                except Exception as e:
                    logger.warning(f"Error processing {sha256}: {e}")

        if not all_labels:
            logger.error("No samples processed")
            return results

        # Convert to arrays
        y_true = np.array(all_labels)
        y_pred = np.array(all_predictions)
        y_scores = np.array(all_confidences)

        results.total_samples = len(y_true)
        results.avg_inference_time_ms = np.mean(inference_times)

        # Overall metrics
        results.accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary', zero_division=0
        )
        results.precision = precision
        results.recall = recall
        results.f1_score = f1

        # ROC-AUC
        if len(np.unique(y_true)) > 1:
            fpr, tpr, thresholds = roc_curve(y_true, y_scores)
            results.auc_roc = auc(fpr, tpr)

            # Optimal threshold (Youden's J statistic)
            j_scores = tpr - fpr
            optimal_idx = np.argmax(j_scores)
            results.optimal_threshold = thresholds[optimal_idx]

            # PR-AUC
            results.auc_pr = average_precision_score(y_true, y_scores)

        # Per-class metrics
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        results.class_metrics = {
            "goodware": report.get("0", {}),
            "malware": report.get("1", {}),
        }

        # False positives/negatives
        for i, (true, pred, sha256) in enumerate(zip(y_true, y_pred, all_sha256s)):
            if true == 0 and pred == 1:  # False positive
                results.false_positive_count += 1
                results.false_positive_samples.append(sha256)
            elif true == 1 and pred == 0:  # False negative
                results.false_negative_count += 1
                results.false_negative_samples.append(sha256)

        goodware_count = np.sum(y_true == 0)
        malware_count = np.sum(y_true == 1)

        results.false_positive_rate = results.false_positive_count / goodware_count if goodware_count > 0 else 0
        results.false_negative_rate = results.false_negative_count / malware_count if malware_count > 0 else 0

        # Per-family metrics
        family_results = defaultdict(lambda: {"correct": 0, "total": 0, "predictions": []})

        for i, family in enumerate(all_families):
            if all_labels[i] == 1:  # Only for malware
                family_results[family]["total"] += 1
                family_results[family]["predictions"].append(all_predictions[i])
                if all_predictions[i] == 1:
                    family_results[family]["correct"] += 1

        for family, data in family_results.items():
            if data["total"] > 0 and family != "unknown":
                recall = data["correct"] / data["total"]
                results.family_metrics[family] = {
                    "recall": recall,
                    "total": data["total"],
                    "detected": data["correct"],
                }

        # Zero-shot evaluation
        if self.training_families:
            zero_shot_correct = 0
            zero_shot_total = 0

            for family, data in family_results.items():
                if family not in self.training_families and family != "unknown":
                    results.zero_shot_families.append(family)
                    zero_shot_total += data["total"]
                    zero_shot_correct += data["correct"]

            results.zero_shot_count = zero_shot_total
            if zero_shot_total > 0:
                results.zero_shot_recall = zero_shot_correct / zero_shot_total

        # Threshold analysis
        for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            y_pred_thresh = (y_scores >= threshold).astype(int)
            acc = accuracy_score(y_true, y_pred_thresh)
            prec, rec, f1, _ = precision_recall_fscore_support(
                y_true, y_pred_thresh, average='binary', zero_division=0
            )
            results.threshold_analysis[threshold] = {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }

        return results

    def generate_report(
        self,
        results: EvaluationResults,
        output_dir: str,
        include_plots: bool = True,
    ) -> str:
        """
        Generate evaluation report with plots.

        Args:
            results: EvaluationResults to report
            output_dir: Directory for report output
            include_plots: Whether to generate plots

        Returns:
            Path to report file
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save JSON report
        report_data = {
            "timestamp": datetime.now().isoformat(),
            "model_path": str(self.model_path),
            "total_samples": results.total_samples,
            "overall_metrics": {
                "accuracy": results.accuracy,
                "precision": results.precision,
                "recall": results.recall,
                "f1_score": results.f1_score,
                "auc_roc": results.auc_roc,
                "auc_pr": results.auc_pr,
            },
            "false_positive_rate": results.false_positive_rate,
            "false_negative_rate": results.false_negative_rate,
            "optimal_threshold": results.optimal_threshold,
            "avg_inference_time_ms": results.avg_inference_time_ms,
            "class_metrics": results.class_metrics,
            "family_metrics": results.family_metrics,
            "zero_shot": {
                "families": results.zero_shot_families,
                "recall": results.zero_shot_recall,
                "count": results.zero_shot_count,
            },
            "threshold_analysis": results.threshold_analysis,
        }

        report_file = output_path / "evaluation_report.json"
        with open(report_file, 'w') as f:
            json.dump(report_data, f, indent=2)

        # Generate plots
        if include_plots:
            self._generate_plots(results, output_path)

        # Generate text summary
        summary_file = output_path / "evaluation_summary.txt"
        with open(summary_file, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("Malware-SMELL Model Evaluation Report\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model: {self.model_path}\n")
            f.write(f"Total samples: {results.total_samples}\n\n")

            f.write("Overall Metrics\n")
            f.write("-" * 40 + "\n")
            f.write(f"Accuracy:     {results.accuracy:.4f}\n")
            f.write(f"Precision:    {results.precision:.4f}\n")
            f.write(f"Recall:       {results.recall:.4f}\n")
            f.write(f"F1 Score:     {results.f1_score:.4f}\n")
            f.write(f"AUC-ROC:      {results.auc_roc:.4f}\n")
            f.write(f"AUC-PR:       {results.auc_pr:.4f}\n\n")

            f.write("Error Analysis\n")
            f.write("-" * 40 + "\n")
            f.write(f"False Positive Rate: {results.false_positive_rate:.4f} ({results.false_positive_count} samples)\n")
            f.write(f"False Negative Rate: {results.false_negative_rate:.4f} ({results.false_negative_count} samples)\n\n")

            if results.zero_shot_families:
                f.write("Zero-Shot Detection\n")
                f.write("-" * 40 + "\n")
                f.write(f"Unseen families: {len(results.zero_shot_families)}\n")
                f.write(f"Zero-shot recall: {results.zero_shot_recall:.4f}\n")
                f.write(f"Samples: {results.zero_shot_count}\n\n")

            f.write("Performance\n")
            f.write("-" * 40 + "\n")
            f.write(f"Avg inference time: {results.avg_inference_time_ms:.2f} ms\n")

            if results.family_metrics:
                f.write("\nTop 20 Family Detection Rates\n")
                f.write("-" * 40 + "\n")
                sorted_families = sorted(
                    results.family_metrics.items(),
                    key=lambda x: x[1]["total"],
                    reverse=True
                )[:20]
                for family, metrics in sorted_families:
                    f.write(f"{family:30s} {metrics['recall']:.2f} ({metrics['detected']}/{metrics['total']})\n")

        logger.info(f"Report saved to {output_path}")
        return str(report_file)

    def _generate_plots(self, results: EvaluationResults, output_dir: Path) -> None:
        """Generate evaluation plots."""
        plt.style.use('seaborn-v0_8-whitegrid')

        # 1. ROC Curve (if we have the data)
        # Note: We'd need to store fpr/tpr during evaluation for this
        # For now, create a placeholder

        # 2. Confusion Matrix
        fig, ax = plt.subplots(figsize=(8, 6))
        # Recreate confusion matrix from results
        tn = results.total_samples // 2 - results.false_positive_count
        fp = results.false_positive_count
        fn = results.false_negative_count
        tp = results.total_samples // 2 - results.false_negative_count

        cm = np.array([[tn, fp], [fn, tp]])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Goodware', 'Malware'],
                   yticklabels=['Goodware', 'Malware'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix')
        plt.tight_layout()
        plt.savefig(output_dir / 'confusion_matrix.png', dpi=150)
        plt.close()

        # 3. Family detection rates
        if results.family_metrics:
            fig, ax = plt.subplots(figsize=(12, 8))
            sorted_families = sorted(
                results.family_metrics.items(),
                key=lambda x: x[1]["recall"],
                reverse=True
            )[:25]

            families = [f[0][:20] for f in sorted_families]
            recalls = [f[1]["recall"] for f in sorted_families]

            bars = ax.barh(families, recalls, color='steelblue')
            ax.set_xlabel('Detection Rate (Recall)')
            ax.set_title('Detection Rate by Malware Family (Top 25)')
            ax.set_xlim(0, 1.0)

            for bar, recall in zip(bars, recalls):
                ax.text(recall + 0.02, bar.get_y() + bar.get_height()/2,
                       f'{recall:.2f}', va='center')

            plt.tight_layout()
            plt.savefig(output_dir / 'family_detection_rates.png', dpi=150)
            plt.close()

        # 4. Threshold analysis
        if results.threshold_analysis:
            fig, ax = plt.subplots(figsize=(10, 6))
            thresholds = sorted(results.threshold_analysis.keys())
            metrics = ['accuracy', 'precision', 'recall', 'f1']
            colors = ['blue', 'green', 'red', 'purple']

            for metric, color in zip(metrics, colors):
                values = [results.threshold_analysis[t][metric] for t in thresholds]
                ax.plot(thresholds, values, marker='o', label=metric.capitalize(), color=color)

            ax.axvline(x=results.optimal_threshold, linestyle='--', color='gray',
                      label=f'Optimal ({results.optimal_threshold:.2f})')
            ax.set_xlabel('Classification Threshold')
            ax.set_ylabel('Metric Value')
            ax.set_title('Metrics vs Classification Threshold')
            ax.legend()
            ax.set_xlim(0.25, 0.95)
            ax.set_ylim(0, 1.05)
            plt.tight_layout()
            plt.savefig(output_dir / 'threshold_analysis.png', dpi=150)
            plt.close()

        logger.info("Plots generated")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Malware-SMELL model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic evaluation
    python evaluate_model.py --model models/ --test-data data/test

    # Full evaluation with report
    python evaluate_model.py --model models/ --test-data data/test --full-report --output-dir reports/

    # Limit samples
    python evaluate_model.py --model models/ --test-data data/test --max-samples 1000
        """
    )

    parser.add_argument("--model", "-m", type=str, required=True,
                        help="Path to model directory")
    parser.add_argument("--test-data", "-t", type=str, required=True,
                        help="Path to test data directory")
    parser.add_argument("--output-dir", "-o", type=str, default="evaluation_reports",
                        help="Output directory for reports")
    parser.add_argument("--metadata", type=str,
                        help="Path to metadata JSON file with family labels")
    parser.add_argument("--full-report", action="store_true",
                        help="Generate full report with plots")
    parser.add_argument("--max-samples", type=int,
                        help="Maximum samples to evaluate")
    parser.add_argument("--image-size", type=int, default=64,
                        help="Image size for preprocessing")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device for inference (auto, cuda, cpu)")

    args = parser.parse_args()

    evaluator = MalwareSMELLEvaluator(
        model_path=args.model,
        device=args.device,
    )

    results = evaluator.evaluate_dataset(
        test_dir=args.test_data,
        metadata_file=args.metadata,
        image_size=args.image_size,
        max_samples=args.max_samples,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Total samples:       {results.total_samples}")
    print(f"Accuracy:            {results.accuracy:.4f}")
    print(f"Precision:           {results.precision:.4f}")
    print(f"Recall:              {results.recall:.4f}")
    print(f"F1 Score:            {results.f1_score:.4f}")
    print(f"AUC-ROC:             {results.auc_roc:.4f}")
    print(f"False Positive Rate: {results.false_positive_rate:.4f}")
    print(f"False Negative Rate: {results.false_negative_rate:.4f}")
    print(f"Avg Inference Time:  {results.avg_inference_time_ms:.2f} ms")

    if results.zero_shot_families:
        print(f"\nZero-shot Detection:")
        print(f"  Families: {len(results.zero_shot_families)}")
        print(f"  Recall:   {results.zero_shot_recall:.4f}")

    print("=" * 60 + "\n")

    if args.full_report:
        evaluator.generate_report(results, args.output_dir)


if __name__ == "__main__":
    main()
