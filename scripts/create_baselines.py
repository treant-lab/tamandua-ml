"""
Create baseline distributions from training/validation data.

This script should be run after training a model to capture baseline
statistics for drift detection.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.monitoring import BaselineManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def create_baselines_from_validation_data(
    validation_predictions_file: str,
    validation_labels_file: str,
    validation_features_file: Optional[str],
    baseline_dir: str,
    model_version: str,
    feature_names: Optional[list] = None,
) -> None:
    """
    Create baselines from validation data.

    Args:
        validation_predictions_file: NPY file with model predictions
        validation_labels_file: NPY file with true labels
        validation_features_file: NPY file with feature vectors (optional)
        baseline_dir: Directory to save baselines
        model_version: Version identifier for the model
        feature_names: List of feature names (optional)
    """
    logger.info("Creating baselines from validation data")

    # Load validation data
    predictions = np.load(validation_predictions_file)
    labels = np.load(validation_labels_file)

    logger.info(f"Loaded {len(predictions)} validation samples")

    # Ensure binary predictions
    if predictions.ndim > 1:
        # Assume first column is confidence, second is class
        confidences = predictions[:, 0]
        pred_labels = (confidences > 0.5).astype(int)
    else:
        confidences = predictions
        pred_labels = (confidences > 0.5).astype(int)

    # Initialize baseline manager
    baseline_manager = BaselineManager(baseline_dir=baseline_dir)

    # Create model baseline
    logger.info(f"Creating model baseline for version {model_version}")

    # Calculate class distribution
    unique, counts = np.unique(labels, return_counts=True)
    class_distribution = {
        str(int(cls)): float(count / len(labels))
        for cls, count in zip(unique, counts)
    }

    model_baseline = baseline_manager.create_model_baseline(
        model_version=model_version,
        predictions=pred_labels,
        confidences=confidences,
        true_labels=labels,
        class_distribution=class_distribution,
    )

    logger.info(
        f"Model baseline created:\n"
        f"  Samples: {model_baseline.samples}\n"
        f"  Malicious ratio: {model_baseline.malicious_ratio:.4f}\n"
        f"  Accuracy: {model_baseline.accuracy:.4f}\n"
        f"  FPR: {model_baseline.fpr:.4f}\n"
        f"  FNR: {model_baseline.fnr:.4f}\n"
        f"  AUC-ROC: {model_baseline.auc_roc or 'N/A'}"
    )

    # Save model baseline
    baseline_manager.save_model_baseline(model_version)

    # Create feature baselines if features provided
    if validation_features_file:
        features = np.load(validation_features_file)
        logger.info(f"Loaded features with shape: {features.shape}")

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(features.shape[1])]

        logger.info(f"Creating baselines for {len(feature_names)} features")

        for i, feature_name in enumerate(feature_names):
            if i >= features.shape[1]:
                break

            feature_data = features[:, i]

            # Determine feature type (simple heuristic)
            unique_values = len(np.unique(feature_data))
            if unique_values == 2:
                feature_type = "binary"
            elif unique_values < 20:
                feature_type = "categorical"
            else:
                feature_type = "continuous"

            baseline = baseline_manager.create_feature_baseline(
                feature_name=feature_name,
                data=feature_data,
                feature_type=feature_type,
            )

            logger.info(
                f"  {feature_name}: type={feature_type}, "
                f"mean={baseline.mean or 'N/A'}, std={baseline.std or 'N/A'}"
            )

        # Save all feature baselines
        for feature_name in feature_names:
            if feature_name in baseline_manager.feature_baselines:
                baseline_manager.save_feature_baseline(feature_name)

    # Export summary
    summary_path = Path(baseline_dir) / "baseline_summary.json"
    baseline_manager.export_summary(summary_path)

    logger.info(f"Baselines created and saved to: {baseline_dir}")
    logger.info(f"Summary exported to: {summary_path}")


def create_baselines_from_predictions_json(
    predictions_json_file: str,
    baseline_dir: str,
    model_version: str,
) -> None:
    """
    Create baselines from a JSON file with prediction results.

    Expected format:
    {
        "predictions": [0, 1, 1, 0, ...],
        "confidences": [0.1, 0.9, 0.8, 0.2, ...],
        "labels": [0, 1, 1, 0, ...],  # optional
    }

    Args:
        predictions_json_file: JSON file with predictions
        baseline_dir: Directory to save baselines
        model_version: Version identifier for the model
    """
    logger.info(f"Creating baselines from JSON: {predictions_json_file}")

    with open(predictions_json_file, "r") as f:
        data = json.load(f)

    predictions = np.array(data["predictions"])
    confidences = np.array(data["confidences"])
    labels = np.array(data["labels"]) if "labels" in data else None

    logger.info(f"Loaded {len(predictions)} predictions from JSON")

    # Initialize baseline manager
    baseline_manager = BaselineManager(baseline_dir=baseline_dir)

    # Calculate class distribution if labels available
    class_distribution = None
    if labels is not None:
        unique, counts = np.unique(labels, return_counts=True)
        class_distribution = {
            str(int(cls)): float(count / len(labels))
            for cls, count in zip(unique, counts)
        }

    # Create model baseline
    model_baseline = baseline_manager.create_model_baseline(
        model_version=model_version,
        predictions=predictions,
        confidences=confidences,
        true_labels=labels,
        class_distribution=class_distribution,
    )

    logger.info(
        f"Model baseline created:\n"
        f"  Samples: {model_baseline.samples}\n"
        f"  Malicious ratio: {model_baseline.malicious_ratio:.4f}"
    )

    if model_baseline.accuracy:
        logger.info(
            f"  Accuracy: {model_baseline.accuracy:.4f}\n"
            f"  FPR: {model_baseline.fpr:.4f}\n"
            f"  FNR: {model_baseline.fnr:.4f}"
        )

    # Save baseline
    baseline_manager.save_model_baseline(model_version)

    # Export summary
    summary_path = Path(baseline_dir) / "baseline_summary.json"
    baseline_manager.export_summary(summary_path)

    logger.info(f"Baseline created and saved to: {baseline_dir}")


def create_synthetic_baselines_for_testing(
    baseline_dir: str,
    model_version: str,
    num_samples: int = 1000,
) -> None:
    """
    Create synthetic baselines for testing purposes.

    Args:
        baseline_dir: Directory to save baselines
        model_version: Version identifier
        num_samples: Number of synthetic samples to generate
    """
    logger.info(f"Creating synthetic baselines with {num_samples} samples")

    # Generate synthetic predictions
    np.random.seed(42)

    # 30% malicious, 70% benign
    labels = np.random.choice([0, 1], size=num_samples, p=[0.7, 0.3])

    # Confidences: higher for correct predictions
    confidences = np.zeros(num_samples)
    for i, label in enumerate(labels):
        if label == 1:
            # Malicious: high confidence
            confidences[i] = np.random.beta(8, 2)
        else:
            # Benign: low confidence
            confidences[i] = np.random.beta(2, 8)

    predictions = (confidences > 0.5).astype(int)

    # Initialize baseline manager
    baseline_manager = BaselineManager(baseline_dir=baseline_dir)

    # Create model baseline
    class_distribution = {
        "0": float(np.mean(labels == 0)),
        "1": float(np.mean(labels == 1)),
    }

    model_baseline = baseline_manager.create_model_baseline(
        model_version=model_version,
        predictions=predictions,
        confidences=confidences,
        true_labels=labels,
        class_distribution=class_distribution,
    )

    logger.info(
        f"Synthetic model baseline created:\n"
        f"  Samples: {model_baseline.samples}\n"
        f"  Accuracy: {model_baseline.accuracy:.4f}\n"
        f"  FPR: {model_baseline.fpr:.4f}\n"
        f"  FNR: {model_baseline.fnr:.4f}"
    )

    # Save baseline
    baseline_manager.save_model_baseline(model_version)

    # Create synthetic feature baselines
    feature_names = ["entropy", "file_size", "section_count", "imports", "exports"]

    for i, feature_name in enumerate(feature_names):
        # Generate synthetic feature data
        if feature_name == "entropy":
            # Entropy: 0-8, higher for malware
            data = np.where(
                labels == 1,
                np.random.beta(7, 2) * 8,  # Malware: high entropy
                np.random.beta(4, 4) * 8,  # Benign: medium entropy
            )
        elif feature_name == "file_size":
            # File size in KB
            data = np.random.lognormal(10, 2, num_samples)
        elif feature_name == "section_count":
            # Number of sections
            data = np.random.poisson(5, num_samples)
        elif feature_name == "imports":
            # Number of imports
            data = np.random.poisson(50, num_samples)
        elif feature_name == "exports":
            # Number of exports
            data = np.random.poisson(10, num_samples)
        else:
            data = np.random.randn(num_samples)

        baseline = baseline_manager.create_feature_baseline(
            feature_name=feature_name,
            data=data,
            feature_type="continuous",
        )

        logger.info(
            f"  {feature_name}: mean={baseline.mean:.2f}, std={baseline.std:.2f}"
        )

        baseline_manager.save_feature_baseline(feature_name)

    # Export summary
    summary_path = Path(baseline_dir) / "baseline_summary.json"
    baseline_manager.export_summary(summary_path)

    logger.info(f"Synthetic baselines saved to: {baseline_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Create baseline distributions for drift detection"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["validation", "json", "synthetic"],
        default="validation",
        help="Mode for baseline creation",
    )
    parser.add_argument(
        "--predictions",
        type=str,
        help="Path to predictions file (.npy or .json)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        help="Path to labels file (.npy)",
    )
    parser.add_argument(
        "--features",
        type=str,
        help="Path to features file (.npy)",
    )
    parser.add_argument(
        "--baseline-dir",
        type=str,
        default="baselines",
        help="Directory to save baselines",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="v1.0.0",
        help="Model version identifier",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of samples for synthetic mode",
    )

    args = parser.parse_args()

    if args.mode == "validation":
        if not args.predictions or not args.labels:
            parser.error("--predictions and --labels required for validation mode")

        create_baselines_from_validation_data(
            validation_predictions_file=args.predictions,
            validation_labels_file=args.labels,
            validation_features_file=args.features,
            baseline_dir=args.baseline_dir,
            model_version=args.model_version,
        )

    elif args.mode == "json":
        if not args.predictions:
            parser.error("--predictions required for json mode")

        create_baselines_from_predictions_json(
            predictions_json_file=args.predictions,
            baseline_dir=args.baseline_dir,
            model_version=args.model_version,
        )

    elif args.mode == "synthetic":
        create_synthetic_baselines_for_testing(
            baseline_dir=args.baseline_dir,
            model_version=args.model_version,
            num_samples=args.num_samples,
        )


if __name__ == "__main__":
    main()
