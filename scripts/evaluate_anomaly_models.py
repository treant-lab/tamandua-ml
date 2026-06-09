"""
Evaluation script for anomaly detection models.

Computes accuracy, precision, recall, F1, ROC-AUC on test set.

Usage:
    python scripts/evaluate_anomaly_models.py \
        --model-dir models/anomaly \
        --test-dir data/processed/test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import structlog

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.anomaly import AnomalyEnsemble
from src.preprocessing.binary_to_image import binary_to_image

logger = structlog.get_logger()


def load_test_dataset(test_dir: Path, max_samples: int = None):
    """Load test dataset."""
    logger.info("Loading test dataset", test_dir=str(test_dir))

    goodware_dir = test_dir / "goodware"
    malware_dir = test_dir / "malware"

    images = []
    labels = []

    # Load goodware
    if goodware_dir.exists():
        goodware_files = list(goodware_dir.glob("*.bin"))[:max_samples]
        logger.info("Loading test goodware", n_files=len(goodware_files))

        for file_path in goodware_files:
            try:
                with open(file_path, "rb") as f:
                    binary_data = f.read()
                image = binary_to_image(binary_data, size=64)
                images.append(image)
                labels.append(0)
            except Exception as e:
                logger.warning("Failed to load sample", file=file_path.name, error=str(e))

    # Load malware
    if malware_dir.exists():
        malware_files = list(malware_dir.glob("*.bin"))[:max_samples]
        logger.info("Loading test malware", n_files=len(malware_files))

        for file_path in malware_files:
            try:
                with open(file_path, "rb") as f:
                    binary_data = f.read()
                image = binary_to_image(binary_data, size=64)
                images.append(image)
                labels.append(1)
            except Exception as e:
                logger.warning("Failed to load sample", file=file_path.name, error=str(e))

    images = np.array(images)
    labels = np.array(labels)
    features = images.reshape(len(images), -1)

    logger.info(
        "Test dataset loaded",
        n_samples=len(images),
        n_goodware=np.sum(labels == 0),
        n_malware=np.sum(labels == 1),
    )

    return images, features, labels


def compute_metrics(predictions, labels, scores):
    """Compute classification metrics."""
    # Binary predictions
    preds = np.array([1 if p in ["malicious", "suspicious"] else 0 for p in predictions])

    # Confusion matrix
    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    tn = np.sum((preds == 0) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))

    # Metrics
    accuracy = (tp + tn) / len(labels) if len(labels) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # False positive rate
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # ROC-AUC (using anomaly scores)
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(labels, scores)
    except ImportError:
        auc = None

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "fpr": fpr,
        "auc": auc,
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        },
    }


def evaluate_ensemble(
    ensemble: AnomalyEnsemble,
    images: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
):
    """Evaluate ensemble on test set."""
    logger.info("Evaluating ensemble", n_samples=len(images))

    predictions = []
    anomaly_scores = []
    individual_model_scores = {
        "isolation_forest": [],
        "vae": [],
        "svm": [],
    }

    for i in range(len(images)):
        result = ensemble.predict(features=features[i], image=images[i])

        predictions.append(result["prediction"])
        anomaly_scores.append(result["ensemble_anomaly_score"])

        # Collect individual scores
        for model_name in individual_model_scores:
            if model_name in result["individual_scores"]:
                individual_model_scores[model_name].append(
                    result["individual_scores"][model_name]
                )

    # Compute ensemble metrics
    ensemble_metrics = compute_metrics(predictions, labels, anomaly_scores)

    # Compute per-model metrics
    model_metrics = {}
    for model_name, scores in individual_model_scores.items():
        if scores:
            # Convert scores to predictions
            model_preds = ["malicious" if s >= 0.5 else "benign" for s in scores]
            model_metrics[model_name] = compute_metrics(model_preds, labels, scores)

    return {
        "ensemble": ensemble_metrics,
        "individual_models": model_metrics,
        "predictions": predictions,
        "anomaly_scores": anomaly_scores,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate anomaly detection models")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing trained models",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help="Directory containing test data",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to evaluate per class",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file for results",
    )

    args = parser.parse_args()

    # Configure logging
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
    )

    # Load model
    logger.info("Loading anomaly ensemble", path=str(args.model_dir))
    ensemble = AnomalyEnsemble()
    ensemble.load(args.model_dir)

    # Load test data
    images, features, labels = load_test_dataset(args.test_dir, args.max_samples)

    # Evaluate
    results = evaluate_ensemble(ensemble, images, features, labels)

    # Print results
    print("\n" + "="*60)
    print("ANOMALY DETECTION EVALUATION RESULTS")
    print("="*60)

    print("\nEnsemble Metrics:")
    for metric, value in results["ensemble"].items():
        if metric == "confusion_matrix":
            continue
        if value is not None:
            print(f"  {metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    cm = results["ensemble"]["confusion_matrix"]
    print(f"  TP: {cm['tp']}, FP: {cm['fp']}")
    print(f"  TN: {cm['tn']}, FN: {cm['fn']}")

    print("\nIndividual Model Metrics:")
    for model_name, metrics in results["individual_models"].items():
        print(f"\n  {model_name}:")
        for metric, value in metrics.items():
            if metric == "confusion_matrix":
                continue
            if value is not None:
                print(f"    {metric}: {value:.4f}")

    # Save results
    if args.output:
        # Remove non-serializable data
        save_results = {
            "ensemble": results["ensemble"],
            "individual_models": results["individual_models"],
        }

        with open(args.output, "w") as f:
            json.dump(save_results, f, indent=2)

        logger.info("Results saved", file=str(args.output))


if __name__ == "__main__":
    main()
