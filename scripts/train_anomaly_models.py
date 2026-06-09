"""
Training pipeline for unsupervised anomaly detection models.

Trains Isolation Forest, VAE, and One-Class SVM on benign-only dataset,
then calibrates ensemble on mixed validation set.

Usage:
    python scripts/train_anomaly_models.py --data-dir data/processed --output-dir models/anomaly

    # With hyperparameter tuning
    python scripts/train_anomaly_models.py --data-dir data/processed --output-dir models/anomaly --tune

    # Train individual model only
    python scripts/train_anomaly_models.py --data-dir data/processed --output-dir models/anomaly --model vae
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import structlog

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.anomaly import (
    IsolationForestDetector,
    VAEDetector,
    OneClassSVMDetector,
    AnomalyEnsemble,
)
from src.preprocessing.binary_to_image import binary_to_image

logger = structlog.get_logger()


def load_dataset(
    data_dir: Path,
    max_samples: int = None,
) -> tuple:
    """
    Load goodware and malware datasets.

    Args:
        data_dir: Directory containing train/val/test splits
        max_samples: Maximum samples to load per class (None = all)

    Returns:
        Tuple of (goodware_images, goodware_features, val_images, val_features, val_labels)
    """
    logger.info("Loading dataset", data_dir=str(data_dir))

    # Load training data (goodware only)
    train_dir = data_dir / "train" / "goodware"
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")

    goodware_files = list(train_dir.glob("*.bin"))[:max_samples]
    logger.info("Loading goodware samples", n_files=len(goodware_files))

    goodware_images = []
    for file_path in goodware_files:
        try:
            with open(file_path, "rb") as f:
                binary_data = f.read()
            image = binary_to_image(binary_data, size=64)
            goodware_images.append(image)
        except Exception as e:
            logger.warning("Failed to load sample", file=file_path.name, error=str(e))

    goodware_images = np.array(goodware_images)
    goodware_features = goodware_images.reshape(len(goodware_images), -1)

    logger.info(
        "Goodware dataset loaded",
        n_samples=len(goodware_images),
        image_shape=goodware_images.shape,
        features_shape=goodware_features.shape,
    )

    # Load validation data (mixed: goodware + malware)
    val_goodware_dir = data_dir / "val" / "goodware"
    val_malware_dir = data_dir / "val" / "malware"

    val_images = []
    val_labels = []

    # Load validation goodware
    if val_goodware_dir.exists():
        val_goodware_files = list(val_goodware_dir.glob("*.bin"))[:max_samples]
        logger.info("Loading validation goodware", n_files=len(val_goodware_files))

        for file_path in val_goodware_files:
            try:
                with open(file_path, "rb") as f:
                    binary_data = f.read()
                image = binary_to_image(binary_data, size=64)
                val_images.append(image)
                val_labels.append(0)  # 0 = benign
            except Exception as e:
                logger.warning("Failed to load sample", file=file_path.name, error=str(e))

    # Load validation malware
    if val_malware_dir.exists():
        val_malware_files = list(val_malware_dir.glob("*.bin"))[:max_samples]
        logger.info("Loading validation malware", n_files=len(val_malware_files))

        for file_path in val_malware_files:
            try:
                with open(file_path, "rb") as f:
                    binary_data = f.read()
                image = binary_to_image(binary_data, size=64)
                val_images.append(image)
                val_labels.append(1)  # 1 = malicious
            except Exception as e:
                logger.warning("Failed to load sample", file=file_path.name, error=str(e))

    val_images = np.array(val_images) if val_images else np.array([])
    val_labels = np.array(val_labels) if val_labels else np.array([])
    val_features = val_images.reshape(len(val_images), -1) if len(val_images) > 0 else np.array([])

    logger.info(
        "Validation dataset loaded",
        n_samples=len(val_images),
        n_goodware=np.sum(val_labels == 0),
        n_malware=np.sum(val_labels == 1),
    )

    return goodware_images, goodware_features, val_images, val_features, val_labels


def train_isolation_forest(
    features: np.ndarray,
    output_dir: Path,
    params: dict = None,
) -> dict:
    """Train Isolation Forest model."""
    logger.info("Training Isolation Forest")

    params = params or {}
    detector = IsolationForestDetector(**params)

    stats = detector.train(features, compute_feature_importance=True)

    # Save model
    detector.save(output_dir)

    return stats


def train_vae(
    images: np.ndarray,
    output_dir: Path,
    params: dict = None,
) -> dict:
    """Train VAE model."""
    logger.info("Training VAE")

    params = params or {}
    detector = VAEDetector(**params)

    stats = detector.train(images)

    # Save model
    detector.save(output_dir)

    return stats


def train_svm(
    features: np.ndarray,
    output_dir: Path,
    params: dict = None,
) -> dict:
    """Train One-Class SVM model."""
    logger.info("Training One-Class SVM")

    params = params or {}
    detector = OneClassSVMDetector(**params)

    stats = detector.train(features)

    # Save model
    detector.save(output_dir)

    return stats


def train_ensemble(
    goodware_images: np.ndarray,
    goodware_features: np.ndarray,
    val_images: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    output_dir: Path,
    if_params: dict = None,
    vae_params: dict = None,
    svm_params: dict = None,
) -> dict:
    """Train ensemble of all anomaly models."""
    logger.info("Training anomaly ensemble")

    ensemble = AnomalyEnsemble()

    # Train all models
    train_stats = ensemble.train(
        features=goodware_features,
        images=goodware_images,
        if_params=if_params,
        vae_params=vae_params,
        svm_params=svm_params,
    )

    # Calibrate on validation set if available
    calibration_stats = None
    if len(val_images) > 0:
        logger.info("Calibrating ensemble on validation set")
        calibration_stats = ensemble.calibrate(
            features_val=val_features,
            images_val=val_images,
            labels_val=val_labels,
        )

    # Save ensemble
    ensemble.save(output_dir)

    return {
        "training": train_stats,
        "calibration": calibration_stats,
    }


def tune_hyperparameters(
    goodware_images: np.ndarray,
    goodware_features: np.ndarray,
    val_images: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    n_trials: int = 20,
) -> dict:
    """
    Hyperparameter tuning using Optuna.

    Args:
        goodware_images: Training images
        goodware_features: Training features
        val_images: Validation images
        val_features: Validation features
        val_labels: Validation labels
        n_trials: Number of Optuna trials

    Returns:
        Best hyperparameters for each model
    """
    try:
        import optuna
    except ImportError:
        logger.error("Optuna not installed. Install with: pip install optuna")
        return {}

    logger.info("Starting hyperparameter tuning", n_trials=n_trials)

    best_params = {}

    # Tune Isolation Forest
    def objective_if(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_samples": trial.suggest_int("max_samples", 128, 512),
            "contamination": trial.suggest_float("contamination", 0.001, 0.1),
            "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        }

        detector = IsolationForestDetector(**params)
        detector.train(goodware_features, compute_feature_importance=False)

        # Evaluate on validation set
        val_preds = detector.predict(val_features)
        scores = np.array([p["anomaly_score"] for p in val_preds["predictions"]])

        # F1 score at threshold 0.5
        predictions = (scores >= 0.5).astype(int)
        tp = np.sum((predictions == 1) & (val_labels == 1))
        fp = np.sum((predictions == 1) & (val_labels == 0))
        fn = np.sum((predictions == 0) & (val_labels == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return f1

    if len(val_labels) > 0:
        study_if = optuna.create_study(direction="maximize", study_name="isolation_forest")
        study_if.optimize(objective_if, n_trials=n_trials, show_progress_bar=True)
        best_params["isolation_forest"] = study_if.best_params
        logger.info("Isolation Forest best params", **study_if.best_params)

    # Tune VAE
    def objective_vae(trial):
        params = {
            "latent_dim": trial.suggest_categorical("latent_dim", [64, 128, 256]),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "beta": trial.suggest_float("beta", 0.5, 2.0),
        }

        detector = VAEDetector(**params)
        detector.train(goodware_images, epochs=20, batch_size=64)

        # Evaluate on validation set
        val_preds = detector.predict(val_images)
        scores = np.array([p["anomaly_score"] for p in val_preds["predictions"]])

        predictions = (scores >= 0.5).astype(int)
        tp = np.sum((predictions == 1) & (val_labels == 1))
        fp = np.sum((predictions == 1) & (val_labels == 0))
        fn = np.sum((predictions == 0) & (val_labels == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return f1

    if len(val_labels) > 0:
        study_vae = optuna.create_study(direction="maximize", study_name="vae")
        study_vae.optimize(objective_vae, n_trials=n_trials // 2, show_progress_bar=True)
        best_params["vae"] = study_vae.best_params
        logger.info("VAE best params", **study_vae.best_params)

    # Tune One-Class SVM
    def objective_svm(trial):
        params = {
            "nu": trial.suggest_float("nu", 0.01, 0.2),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }

        detector = OneClassSVMDetector(**params)
        detector.train(goodware_features)

        # Evaluate on validation set
        val_preds = detector.predict(val_features)
        scores = np.array([p["anomaly_score"] for p in val_preds["predictions"]])

        predictions = (scores >= 0.5).astype(int)
        tp = np.sum((predictions == 1) & (val_labels == 1))
        fp = np.sum((predictions == 1) & (val_labels == 0))
        fn = np.sum((predictions == 0) & (val_labels == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return f1

    if len(val_labels) > 0:
        study_svm = optuna.create_study(direction="maximize", study_name="svm")
        study_svm.optimize(objective_svm, n_trials=n_trials, show_progress_bar=True)
        best_params["svm"] = study_svm.best_params
        logger.info("SVM best params", **study_svm.best_params)

    return best_params


def main():
    parser = argparse.ArgumentParser(
        description="Train unsupervised anomaly detection models"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing train/val/test splits",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/anomaly"),
        help="Output directory for trained models",
    )
    parser.add_argument(
        "--model",
        choices=["isolation_forest", "vae", "svm", "ensemble"],
        default="ensemble",
        help="Which model to train (default: ensemble)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples to load per class (for testing)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning with Optuna",
    )
    parser.add_argument(
        "--tune-trials",
        type=int,
        default=20,
        help="Number of Optuna trials for tuning",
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

    start_time = time.time()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    goodware_images, goodware_features, val_images, val_features, val_labels = (
        load_dataset(args.data_dir, max_samples=args.max_samples)
    )

    # Hyperparameter tuning
    best_params = {}
    if args.tune:
        best_params = tune_hyperparameters(
            goodware_images,
            goodware_features,
            val_images,
            val_features,
            val_labels,
            n_trials=args.tune_trials,
        )

        # Save best params
        params_file = args.output_dir / "best_params.json"
        with open(params_file, "w") as f:
            json.dump(best_params, f, indent=2)
        logger.info("Best hyperparameters saved", file=str(params_file))

    # Train models
    if args.model == "isolation_forest":
        if_params = best_params.get("isolation_forest", {})
        stats = train_isolation_forest(goodware_features, args.output_dir, if_params)
        logger.info("Isolation Forest training completed", **stats)

    elif args.model == "vae":
        vae_params = best_params.get("vae", {})
        stats = train_vae(goodware_images, args.output_dir, vae_params)
        logger.info("VAE training completed", **stats)

    elif args.model == "svm":
        svm_params = best_params.get("svm", {})
        stats = train_svm(goodware_features, args.output_dir, svm_params)
        logger.info("SVM training completed", **stats)

    elif args.model == "ensemble":
        if_params = best_params.get("isolation_forest", {})
        vae_params = best_params.get("vae", {})
        svm_params = best_params.get("svm", {})

        stats = train_ensemble(
            goodware_images,
            goodware_features,
            val_images,
            val_features,
            val_labels,
            args.output_dir,
            if_params=if_params,
            vae_params=vae_params,
            svm_params=svm_params,
        )

        # Save training stats
        stats_file = args.output_dir / "training_stats.json"
        with open(stats_file, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info("Training stats saved", file=str(stats_file))

    total_time = time.time() - start_time
    logger.info(
        "Training pipeline completed",
        total_time_seconds=round(total_time, 2),
        output_dir=str(args.output_dir),
    )


if __name__ == "__main__":
    main()
