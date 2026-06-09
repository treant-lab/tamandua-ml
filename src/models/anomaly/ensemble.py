"""
Ensemble anomaly detector combining multiple anomaly detection models.

Combines Isolation Forest, VAE, and One-Class SVM predictions using
weighted voting to produce a robust anomaly score. Each model captures
different aspects of the data distribution:

- Isolation Forest: Isolation-based (fast, handles high-dim data)
- VAE: Reconstruction-based (captures complex patterns)
- One-Class SVM: Boundary-based (robust to outliers)

The ensemble aggregates predictions and provides confidence scores.
"""

import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import structlog

from src.models.anomaly.isolation_forest import IsolationForestDetector
from src.models.anomaly.autoencoder import VAEDetector
from src.models.anomaly.one_class_svm import OneClassSVMDetector

logger = structlog.get_logger()


class AnomalyEnsemble:
    """
    Ensemble of anomaly detection models for robust malware detection.

    Combines three complementary approaches with weighted voting.
    Default weights favor Isolation Forest and VAE for better zero-day
    detection while using SVM as a baseline.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        threshold_malicious: float = 0.7,
        threshold_suspicious: float = 0.5,
    ):
        """
        Initialize anomaly ensemble.

        Args:
            weights: Model weights for voting. Default:
                     {"isolation_forest": 0.4, "vae": 0.4, "svm": 0.2}
            threshold_malicious: Anomaly score threshold for "malicious"
            threshold_suspicious: Anomaly score threshold for "suspicious"
        """
        self.weights = weights or {
            "isolation_forest": 0.4,
            "vae": 0.4,
            "svm": 0.2,
        }

        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v / total_weight for k, v in self.weights.items()}

        self.threshold_malicious = threshold_malicious
        self.threshold_suspicious = threshold_suspicious

        # Initialize models (will be created during training/loading)
        self.isolation_forest: Optional[IsolationForestDetector] = None
        self.vae: Optional[VAEDetector] = None
        self.svm: Optional[OneClassSVMDetector] = None

        self.is_fitted: bool = False
        self.training_samples: int = 0

        logger.info(
            "Anomaly ensemble initialized",
            weights=self.weights,
            threshold_malicious=threshold_malicious,
            threshold_suspicious=threshold_suspicious,
        )

    def train(
        self,
        features: np.ndarray,
        images: np.ndarray,
        if_params: Optional[Dict[str, Any]] = None,
        vae_params: Optional[Dict[str, Any]] = None,
        svm_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Train all ensemble models on benign data.

        Args:
            features: Flattened image features (n_samples, 4096) for IF/SVM
            images: Binary images (n_samples, 64, 64) for VAE
            if_params: Isolation Forest hyperparameters
            vae_params: VAE hyperparameters
            svm_params: One-Class SVM hyperparameters

        Returns:
            Combined training statistics
        """
        if features.shape[0] != images.shape[0]:
            raise ValueError("Features and images must have same number of samples")

        n_samples = features.shape[0]
        self.training_samples = n_samples

        logger.info(
            "Training anomaly ensemble",
            n_samples=n_samples,
            models=["isolation_forest", "vae", "svm"],
        )

        start_time = time.time()
        stats = {}

        # Train Isolation Forest
        if_params = if_params or {}
        logger.info("Training Isolation Forest component")
        self.isolation_forest = IsolationForestDetector(**if_params)
        if_stats = self.isolation_forest.train(
            features,
            compute_feature_importance=True,
        )
        stats["isolation_forest"] = if_stats

        # Train VAE
        vae_params = vae_params or {}
        logger.info("Training VAE component")
        self.vae = VAEDetector(**vae_params)
        vae_stats = self.vae.train(images)
        stats["vae"] = vae_stats

        # Train One-Class SVM
        svm_params = svm_params or {}
        logger.info("Training One-Class SVM component")
        self.svm = OneClassSVMDetector(**svm_params)
        svm_stats = self.svm.train(features)
        stats["svm"] = svm_stats

        total_time = time.time() - start_time
        self.is_fitted = True

        ensemble_stats = {
            "ensemble_training_time_seconds": round(total_time, 2),
            "n_samples": n_samples,
            "weights": self.weights,
            "models": stats,
        }

        logger.info(
            "Anomaly ensemble training completed",
            total_time_seconds=round(total_time, 2),
            n_samples=n_samples,
        )

        return ensemble_stats

    def predict(
        self,
        features: np.ndarray,
        image: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Predict anomaly score using ensemble voting.

        Args:
            features: Flattened image features (4096,) for IF/SVM
            image: Binary image (64, 64) for VAE

        Returns:
            Dict with ensemble prediction and individual model results
        """
        if not self.is_fitted:
            raise RuntimeError("Ensemble not fitted. Call train() first.")

        start_time = time.time()

        # Collect predictions from all models
        model_results = {}
        anomaly_scores = {}

        # Isolation Forest
        if self.isolation_forest is not None:
            if_result = self.isolation_forest.predict(features)
            model_results["isolation_forest"] = if_result
            anomaly_scores["isolation_forest"] = if_result["anomaly_score"]

        # VAE
        if self.vae is not None:
            vae_result = self.vae.predict(image)
            model_results["vae"] = vae_result
            anomaly_scores["vae"] = vae_result["anomaly_score"]

        # One-Class SVM
        if self.svm is not None:
            svm_result = self.svm.predict(features)
            model_results["svm"] = svm_result
            anomaly_scores["svm"] = svm_result["anomaly_score"]

        # Compute weighted ensemble score
        ensemble_score = self._compute_weighted_score(anomaly_scores)

        # Determine ensemble prediction
        if ensemble_score >= self.threshold_malicious:
            prediction = "malicious"
            confidence = ensemble_score
        elif ensemble_score >= self.threshold_suspicious:
            prediction = "suspicious"
            confidence = ensemble_score
        else:
            prediction = "benign"
            confidence = 1.0 - ensemble_score

        # Check agreement among models
        predictions = [r["prediction"] for r in model_results.values()]
        agreement = len(set(predictions)) == 1

        latency_ms = (time.time() - start_time) * 1000

        return {
            "prediction": prediction,
            "confidence": confidence,
            "ensemble_anomaly_score": ensemble_score,
            "agreement": agreement,
            "individual_scores": anomaly_scores,
            "individual_results": model_results,
            "latency_ms": latency_ms,
        }

    def predict_batch(
        self,
        features_batch: np.ndarray,
        images_batch: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        Batch ensemble prediction.

        Args:
            features_batch: Batch of features (n_samples, 4096)
            images_batch: Batch of images (n_samples, 64, 64)

        Returns:
            List of prediction dicts
        """
        if features_batch.shape[0] != images_batch.shape[0]:
            raise ValueError("Features and images batch sizes must match")

        results = []
        for features, image in zip(features_batch, images_batch):
            result = self.predict(features, image)
            results.append(result)

        return results

    def calibrate(
        self,
        features_val: np.ndarray,
        images_val: np.ndarray,
        labels_val: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Calibrate ensemble weights on validation set.

        Optimizes weights to maximize detection accuracy on a mixed
        dataset (benign + malware).

        Args:
            features_val: Validation features (n_samples, 4096)
            images_val: Validation images (n_samples, 64, 64)
            labels_val: Ground truth labels (0=benign, 1=malicious)

        Returns:
            Calibration statistics and updated weights
        """
        if not self.is_fitted:
            raise RuntimeError("Ensemble not fitted. Call train() first.")

        logger.info(
            "Calibrating ensemble weights",
            n_samples=len(labels_val),
        )

        # Collect predictions from all models
        all_scores = {
            "isolation_forest": [],
            "vae": [],
            "svm": [],
        }

        for features, image in zip(features_val, images_val):
            if self.isolation_forest:
                if_res = self.isolation_forest.predict(features)
                all_scores["isolation_forest"].append(if_res["anomaly_score"])

            if self.vae:
                vae_res = self.vae.predict(image)
                all_scores["vae"].append(vae_res["anomaly_score"])

            if self.svm:
                svm_res = self.svm.predict(features)
                all_scores["svm"].append(svm_res["anomaly_score"])

        # Convert to arrays
        scores_matrix = np.array([
            all_scores["isolation_forest"],
            all_scores["vae"],
            all_scores["svm"],
        ]).T  # Shape: (n_samples, 3)

        # Grid search for optimal weights
        best_weights, best_f1 = self._optimize_weights(
            scores_matrix,
            labels_val,
        )

        # Update weights
        old_weights = self.weights.copy()
        self.weights = {
            "isolation_forest": best_weights[0],
            "vae": best_weights[1],
            "svm": best_weights[2],
        }

        # Compute metrics with new weights
        metrics = self._compute_metrics(scores_matrix, labels_val, best_weights)

        calibration_stats = {
            "old_weights": old_weights,
            "new_weights": self.weights,
            "best_f1_score": round(best_f1, 4),
            "accuracy": round(metrics["accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1_score": round(metrics["f1_score"], 4),
        }

        logger.info("Ensemble calibration completed", **calibration_stats)

        return calibration_stats

    def save(self, path: Path) -> None:
        """
        Save ensemble and all component models.

        Args:
            path: Directory to save models
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save individual models
        if self.isolation_forest:
            self.isolation_forest.save(path)

        if self.vae:
            self.vae.save(path)

        if self.svm:
            self.svm.save(path)

        # Save ensemble metadata
        import json

        metadata_file = path / "ensemble_metadata.json"
        metadata = {
            "weights": self.weights,
            "threshold_malicious": self.threshold_malicious,
            "threshold_suspicious": self.threshold_suspicious,
            "is_fitted": self.is_fitted,
            "training_samples": self.training_samples,
        }

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            "Anomaly ensemble saved",
            path=str(path),
        )

    def load(self, path: Path) -> None:
        """
        Load ensemble and all component models.

        Args:
            path: Directory containing model files
        """
        path = Path(path)

        # Load ensemble metadata
        import json

        metadata_file = path / "ensemble_metadata.json"
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

        with open(metadata_file, "r") as f:
            metadata = json.load(f)

        self.weights = metadata["weights"]
        self.threshold_malicious = metadata["threshold_malicious"]
        self.threshold_suspicious = metadata["threshold_suspicious"]
        self.is_fitted = metadata["is_fitted"]
        self.training_samples = metadata["training_samples"]

        # Load individual models
        try:
            self.isolation_forest = IsolationForestDetector()
            self.isolation_forest.load(path)
        except FileNotFoundError:
            logger.warning("Isolation Forest model not found, skipping")
            self.isolation_forest = None

        try:
            self.vae = VAEDetector()
            self.vae.load(path)
        except FileNotFoundError:
            logger.warning("VAE model not found, skipping")
            self.vae = None

        try:
            self.svm = OneClassSVMDetector()
            self.svm.load(path)
        except FileNotFoundError:
            logger.warning("One-Class SVM model not found, skipping")
            self.svm = None

        logger.info(
            "Anomaly ensemble loaded",
            path=str(path),
            training_samples=self.training_samples,
            models_loaded=[
                m for m, obj in [
                    ("isolation_forest", self.isolation_forest),
                    ("vae", self.vae),
                    ("svm", self.svm),
                ]
                if obj is not None
            ],
        )

    def _compute_weighted_score(
        self,
        anomaly_scores: Dict[str, float],
    ) -> float:
        """
        Compute weighted ensemble anomaly score.

        Args:
            anomaly_scores: Dict of model_name -> anomaly_score

        Returns:
            Weighted average anomaly score
        """
        total_score = 0.0
        total_weight = 0.0

        for model_name, score in anomaly_scores.items():
            weight = self.weights.get(model_name, 0.0)
            total_score += weight * score
            total_weight += weight

        if total_weight == 0:
            return 0.5  # Default uncertain score

        return total_score / total_weight

    def _optimize_weights(
        self,
        scores_matrix: np.ndarray,
        labels: np.ndarray,
        n_trials: int = 50,
    ) -> Tuple[np.ndarray, float]:
        """
        Optimize ensemble weights using grid search.

        Args:
            scores_matrix: Model scores (n_samples, n_models)
            labels: Ground truth labels (0=benign, 1=malicious)
            n_trials: Number of random weight combinations to try

        Returns:
            (best_weights, best_f1_score) tuple
        """
        best_weights = np.array([0.4, 0.4, 0.2])
        best_f1 = 0.0

        # Try random weight combinations
        for _ in range(n_trials):
            # Generate random weights that sum to 1
            weights = np.random.dirichlet([1, 1, 1])

            metrics = self._compute_metrics(scores_matrix, labels, weights)
            f1 = metrics["f1_score"]

            if f1 > best_f1:
                best_f1 = f1
                best_weights = weights

        return best_weights, best_f1

    def _compute_metrics(
        self,
        scores_matrix: np.ndarray,
        labels: np.ndarray,
        weights: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute classification metrics for given weights.

        Args:
            scores_matrix: Model scores (n_samples, n_models)
            labels: Ground truth labels (0=benign, 1=malicious)
            weights: Ensemble weights

        Returns:
            Dict with accuracy, precision, recall, f1_score
        """
        # Compute weighted ensemble scores
        ensemble_scores = np.dot(scores_matrix, weights)

        # Classify using threshold
        predictions = (ensemble_scores >= self.threshold_suspicious).astype(int)

        # Compute metrics
        tp = np.sum((predictions == 1) & (labels == 1))
        fp = np.sum((predictions == 1) & (labels == 0))
        tn = np.sum((predictions == 0) & (labels == 0))
        fn = np.sum((predictions == 0) & (labels == 1))

        accuracy = (tp + tn) / len(labels) if len(labels) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
        }

    @property
    def available_models(self) -> List[str]:
        """Get list of loaded models."""
        models = []
        if self.isolation_forest is not None:
            models.append("isolation_forest")
        if self.vae is not None:
            models.append("vae")
        if self.svm is not None:
            models.append("svm")
        return models
