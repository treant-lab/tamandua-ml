"""
Isolation Forest anomaly detection for malware detection.

Isolation Forest is an unsupervised learning algorithm that detects anomalies
by randomly partitioning the feature space. Anomalies are isolated closer to
the root of the tree, requiring fewer splits.

Key advantages:
- Fast training and inference
- Works well with high-dimensional data
- No assumptions about data distribution
- Feature importance extraction
- Low memory footprint

Training: Benign samples only (goodware dataset)
Inference: Higher anomaly scores indicate potential malware
"""

import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import structlog
from sklearn.ensemble import IsolationForest

logger = structlog.get_logger()


class IsolationForestDetector:
    """
    Isolation Forest-based anomaly detector for malware detection.

    Uses binary image features extracted from executables to detect
    anomalies that deviate from benign software patterns.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: int = 256,
        contamination: float = 0.01,
        max_features: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        """
        Initialize Isolation Forest detector.

        Args:
            n_estimators: Number of isolation trees in the forest
            max_samples: Number of samples to draw for each tree
            contamination: Expected proportion of outliers (used for threshold)
            max_features: Features to draw for each tree (fraction or count)
            random_state: Random seed for reproducibility
            n_jobs: Number of parallel jobs (-1 = all cores)
        """
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs,
            warm_start=False,
            bootstrap=False,
        )

        self.feature_importances_: Optional[np.ndarray] = None
        self.training_samples: int = 0
        self.training_time: float = 0.0
        self.is_fitted: bool = False

        logger.info(
            "IsolationForest detector initialized",
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
        )

    def train(
        self,
        features: np.ndarray,
        compute_feature_importance: bool = True,
    ) -> Dict[str, Any]:
        """
        Train Isolation Forest on benign samples only.

        Args:
            features: Feature matrix (n_samples, n_features) from goodware
            compute_feature_importance: Whether to compute feature importance

        Returns:
            Training statistics dict
        """
        if features.ndim != 2:
            raise ValueError(f"Expected 2D features, got shape {features.shape}")

        start_time = time.time()
        n_samples, n_features = features.shape

        logger.info(
            "Training Isolation Forest",
            n_samples=n_samples,
            n_features=n_features,
        )

        # Fit the model
        self.model.fit(features)
        self.training_samples = n_samples
        self.training_time = time.time() - start_time
        self.is_fitted = True

        # Compute feature importance using permutation
        if compute_feature_importance:
            self.feature_importances_ = self._compute_feature_importance(features)

        # Compute baseline statistics on training data
        train_scores = self.model.score_samples(features)
        train_anomaly_scores = self._decision_to_anomaly_score(
            self.model.decision_function(features)
        )

        stats = {
            "n_samples": n_samples,
            "n_features": n_features,
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "training_time_seconds": round(self.training_time, 2),
            "offset": float(self.model.offset_),
            "threshold": float(self.model.threshold_),
            "train_score_mean": float(np.mean(train_scores)),
            "train_score_std": float(np.std(train_scores)),
            "train_anomaly_score_mean": float(np.mean(train_anomaly_scores)),
            "train_anomaly_score_max": float(np.max(train_anomaly_scores)),
        }

        logger.info(
            "Isolation Forest training completed",
            **stats,
        )

        return stats

    def predict(
        self,
        features: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Predict anomaly score for a single sample.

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

        # Get decision function scores (higher = more normal)
        decision_scores = self.model.decision_function(features)

        # Get binary predictions (-1 = anomaly, 1 = normal)
        predictions = self.model.predict(features)

        # Convert to anomaly scores [0, 1] where higher = more anomalous
        anomaly_scores = self._decision_to_anomaly_score(decision_scores)

        latency_ms = (time.time() - start_time) * 1000

        # For single sample, return single result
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

        # For batch, return list of results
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

    def get_feature_importance(self) -> Optional[np.ndarray]:
        """
        Get feature importance scores.

        Returns:
            Array of feature importance scores, or None if not computed
        """
        return self.feature_importances_

    def save(self, path: Path) -> None:
        """
        Save model to disk using pickle.

        Args:
            path: Directory to save model files
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        model_file = path / "isolation_forest.pkl"

        state = {
            "model": self.model,
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
            "max_features": self.max_features,
            "random_state": self.random_state,
            "feature_importances": self.feature_importances_,
            "training_samples": self.training_samples,
            "training_time": self.training_time,
            "is_fitted": self.is_fitted,
        }

        with open(model_file, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

        logger.info(
            "Isolation Forest model saved",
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
        model_file = path / "isolation_forest.pkl"

        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        with open(model_file, "rb") as f:
            state = pickle.load(f)

        self.model = state["model"]
        self.n_estimators = state["n_estimators"]
        self.max_samples = state["max_samples"]
        self.contamination = state["contamination"]
        self.max_features = state["max_features"]
        self.random_state = state["random_state"]
        self.feature_importances_ = state.get("feature_importances")
        self.training_samples = state["training_samples"]
        self.training_time = state["training_time"]
        self.is_fitted = state["is_fitted"]

        logger.info(
            "Isolation Forest model loaded",
            path=str(model_file),
            training_samples=self.training_samples,
        )

    def _decision_to_anomaly_score(self, decision_scores: np.ndarray) -> np.ndarray:
        """
        Convert decision function scores to anomaly scores [0, 1].

        Decision scores are centered around 0 with negative values
        indicating anomalies. We normalize to [0, 1] range where
        higher scores = more anomalous.

        Args:
            decision_scores: Raw decision function output

        Returns:
            Anomaly scores in range [0, 1]
        """
        # Decision scores typically range from ~-0.5 to ~0.5
        # Negative = anomaly, positive = normal
        # We use sigmoid-like transformation for smooth [0, 1] mapping

        # Shift so threshold is at 0
        shifted = decision_scores - self.model.offset_

        # Apply sigmoid transformation (invert so negative -> high score)
        anomaly_scores = 1.0 / (1.0 + np.exp(shifted * 10))

        return np.clip(anomaly_scores, 0.0, 1.0)

    def _compute_feature_importance(
        self,
        features: np.ndarray,
        n_repeats: int = 5,
    ) -> np.ndarray:
        """
        Compute feature importance using permutation method.

        Args:
            features: Training features
            n_repeats: Number of permutation repeats

        Returns:
            Feature importance scores
        """
        logger.info("Computing feature importance (permutation method)")

        # Baseline score
        baseline_scores = self.model.score_samples(features)
        baseline_mean = np.mean(baseline_scores)

        n_features = features.shape[1]
        importances = np.zeros(n_features)

        # Permute each feature and measure score degradation
        for feat_idx in range(n_features):
            permuted_scores = []

            for _ in range(n_repeats):
                # Create copy and permute feature
                features_permuted = features.copy()
                np.random.shuffle(features_permuted[:, feat_idx])

                # Score with permuted feature
                scores = self.model.score_samples(features_permuted)
                permuted_scores.append(np.mean(scores))

            # Importance = baseline - permuted (higher = more important)
            importances[feat_idx] = baseline_mean - np.mean(permuted_scores)

        # Normalize to sum to 1
        importances = np.abs(importances)
        if np.sum(importances) > 0:
            importances = importances / np.sum(importances)

        logger.info(
            "Feature importance computed",
            top_5_scores=importances[:5].tolist(),
        )

        return importances
