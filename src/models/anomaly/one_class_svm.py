"""
One-Class SVM for anomaly-based malware detection.

One-Class SVM learns a decision boundary around the normal (benign) data
distribution. Samples falling outside this boundary are classified as
anomalies (potential malware).

Key advantages:
- Robust to outliers during training
- Non-parametric (no distribution assumptions)
- Kernel-based (captures complex patterns)
- Well-studied theoretical properties

Training: Benign samples only (goodware dataset)
Inference: Distance to decision boundary as anomaly score
"""

import pickle
import time
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np
import structlog
from sklearn.svm import OneClassSVM

logger = structlog.get_logger()


class OneClassSVMDetector:
    """
    One-Class SVM anomaly detector for malware detection.

    Uses RBF kernel to learn a tight boundary around benign software
    features. Malware samples fall outside this boundary.
    """

    def __init__(
        self,
        kernel: str = "rbf",
        nu: float = 0.05,
        gamma: str = "scale",
        cache_size: int = 2000,
        max_iter: int = -1,
    ):
        """
        Initialize One-Class SVM detector.

        Args:
            kernel: Kernel type (rbf, linear, poly, sigmoid)
            nu: Upper bound on fraction of outliers and lower bound on
                fraction of support vectors (0 < nu <= 1)
            gamma: Kernel coefficient (scale, auto, or float)
            cache_size: Kernel cache size in MB
            max_iter: Maximum iterations (-1 = no limit)
        """
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma
        self.cache_size = cache_size
        self.max_iter = max_iter

        self.model = OneClassSVM(
            kernel=kernel,
            nu=nu,
            gamma=gamma,
            cache_size=cache_size,
            max_iter=max_iter,
            shrinking=True,
            tol=1e-3,
        )

        self.training_samples: int = 0
        self.training_time: float = 0.0
        self.is_fitted: bool = False
        self.n_support_vectors_: int = 0

        logger.info(
            "One-Class SVM detector initialized",
            kernel=kernel,
            nu=nu,
            gamma=gamma,
        )

    def train(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Train One-Class SVM on benign samples only.

        Args:
            features: Feature matrix (n_samples, n_features) from goodware

        Returns:
            Training statistics dict
        """
        if features.ndim != 2:
            raise ValueError(f"Expected 2D features, got shape {features.shape}")

        start_time = time.time()
        n_samples, n_features = features.shape

        logger.info(
            "Training One-Class SVM",
            n_samples=n_samples,
            n_features=n_features,
            nu=self.nu,
        )

        # Fit the model
        self.model.fit(features)

        self.training_samples = n_samples
        self.training_time = time.time() - start_time
        self.is_fitted = True
        self.n_support_vectors_ = len(self.model.support_vectors_)

        # Compute baseline statistics on training data
        train_scores = self.model.decision_function(features)
        train_anomaly_scores = self._decision_to_anomaly_score(train_scores)
        train_predictions = self.model.predict(features)
        n_outliers = np.sum(train_predictions == -1)

        stats = {
            "n_samples": n_samples,
            "n_features": n_features,
            "n_support_vectors": self.n_support_vectors_,
            "support_vector_ratio": round(self.n_support_vectors_ / n_samples, 3),
            "kernel": self.kernel,
            "nu": self.nu,
            "gamma": str(self.gamma),
            "training_time_seconds": round(self.training_time, 2),
            "train_score_mean": float(np.mean(train_scores)),
            "train_score_std": float(np.std(train_scores)),
            "train_anomaly_score_mean": float(np.mean(train_anomaly_scores)),
            "train_outliers": int(n_outliers),
            "train_outlier_ratio": round(n_outliers / n_samples, 3),
        }

        logger.info("One-Class SVM training completed", **stats)

        return stats

    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """
        Predict anomaly score for samples.

        Args:
            features: Feature vector (n_features,) or batch (n_samples, n_features)

        Returns:
            Dict with prediction, anomaly_score, and confidence
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call train() first.")

        # Handle single sample
        if features.ndim == 1:
            features = features.reshape(1, -1)

        start_time = time.time()

        # Get decision function scores (higher = more normal, negative = anomaly)
        decision_scores = self.model.decision_function(features)

        # Get binary predictions (-1 = anomaly, 1 = normal)
        predictions = self.model.predict(features)

        # Convert to anomaly scores [0, 1] where higher = more anomalous
        anomaly_scores = self._decision_to_anomaly_score(decision_scores)

        latency_ms = (time.time() - start_time) * 1000

        # Single sample result
        if len(features) == 1:
            anomaly_score = float(anomaly_scores[0])
            is_anomaly = predictions[0] == -1

            # Determine prediction based on anomaly score
            if anomaly_score >= 0.7:
                prediction = "malicious"
                confidence = anomaly_score
            elif anomaly_score >= 0.5:
                prediction = "suspicious"
                confidence = anomaly_score
            else:
                prediction = "benign"
                confidence = 1.0 - anomaly_score

            return {
                "prediction": prediction,
                "anomaly_score": anomaly_score,
                "confidence": confidence,
                "is_anomaly": bool(is_anomaly),
                "decision_score": float(decision_scores[0]),
                "latency_ms": latency_ms,
            }

        # Batch results
        results = []
        for i in range(len(features)):
            anomaly_score = float(anomaly_scores[i])
            is_anomaly = predictions[i] == -1

            if anomaly_score >= 0.7:
                prediction = "malicious"
                confidence = anomaly_score
            elif anomaly_score >= 0.5:
                prediction = "suspicious"
                confidence = anomaly_score
            else:
                prediction = "benign"
                confidence = 1.0 - anomaly_score

            results.append({
                "prediction": prediction,
                "anomaly_score": anomaly_score,
                "confidence": confidence,
                "is_anomaly": bool(is_anomaly),
                "decision_score": float(decision_scores[i]),
            })

        return {
            "predictions": results,
            "latency_ms": latency_ms,
        }

    def save(self, path: Path) -> None:
        """
        Save model to disk using pickle.

        Args:
            path: Directory to save model files
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        model_file = path / "one_class_svm.pkl"

        state = {
            "model": self.model,
            "kernel": self.kernel,
            "nu": self.nu,
            "gamma": self.gamma,
            "cache_size": self.cache_size,
            "max_iter": self.max_iter,
            "training_samples": self.training_samples,
            "training_time": self.training_time,
            "is_fitted": self.is_fitted,
            "n_support_vectors": self.n_support_vectors_,
        }

        with open(model_file, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info(
            "One-Class SVM model saved",
            path=str(model_file),
            size_bytes=model_file.stat().st_size,
        )

    def load(self, path: Path) -> None:
        """
        Load model from disk.

        Args:
            path: Directory containing model files
        """
        path = Path(path)
        model_file = path / "one_class_svm.pkl"

        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        with open(model_file, "rb") as f:
            state = pickle.load(f)

        self.model = state["model"]
        self.kernel = state["kernel"]
        self.nu = state["nu"]
        self.gamma = state["gamma"]
        self.cache_size = state["cache_size"]
        self.max_iter = state["max_iter"]
        self.training_samples = state["training_samples"]
        self.training_time = state["training_time"]
        self.is_fitted = state["is_fitted"]
        self.n_support_vectors_ = state["n_support_vectors"]

        logger.info(
            "One-Class SVM model loaded",
            path=str(model_file),
            training_samples=self.training_samples,
            support_vectors=self.n_support_vectors_,
        )

    def _decision_to_anomaly_score(self, decision_scores: np.ndarray) -> np.ndarray:
        """
        Convert decision function scores to anomaly scores [0, 1].

        Decision scores are signed distances to the separating hyperplane.
        Negative = outside boundary (anomaly), positive = inside (normal).

        Args:
            decision_scores: Raw decision function output

        Returns:
            Anomaly scores in range [0, 1]
        """
        # Apply sigmoid transformation (invert so negative -> high score)
        # Scale factor chosen empirically for good separation
        anomaly_scores = 1.0 / (1.0 + np.exp(decision_scores * 5))

        return np.clip(anomaly_scores, 0.0, 1.0)
