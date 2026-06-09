"""
Out-of-Distribution (OOD) Sample Detection for ML inference.

Detects individual samples that are far from the training distribution,
providing early warning when model predictions may be unreliable.

Detection Techniques:
- Mahalanobis distance from training distribution centroid
- Energy-based OOD detection (LogSumExp of logits)
- Softmax entropy analysis
- Embedding density estimation (KDE)
- K-nearest neighbor distance in embedding space

Use Cases:
- Flag inference inputs where model predictions are unreliable
- Detect novel attack patterns not seen during training
- Provide confidence calibration for downstream decision-making
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union
import time

import numpy as np
from prometheus_client import Counter, Histogram, Gauge
import structlog

logger = structlog.get_logger()


# Prometheus metrics
ood_check_counter = Counter(
    "ood_check_total",
    "Total OOD checks performed",
    ["method", "result"],
)

ood_detection_counter = Counter(
    "ood_detected_total",
    "Total OOD samples detected",
    ["severity", "method"],
)

ood_check_duration = Histogram(
    "ood_check_duration_seconds",
    "Duration of OOD check by method",
    ["method"],
)

ood_score_gauge = Gauge(
    "ood_score_current",
    "Current OOD score",
    ["model_id", "method"],
)

ood_rate_gauge = Gauge(
    "ood_rate",
    "Rolling OOD detection rate",
    ["model_id"],
)


class OODMethod(str, Enum):
    """OOD detection methods."""
    MAHALANOBIS = "mahalanobis"
    ENERGY = "energy"
    ENTROPY = "entropy"
    KDE = "kde"
    KNN = "knn"
    ENSEMBLE = "ensemble"


class OODSeverity(str, Enum):
    """OOD severity levels."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class OODResult:
    """Result of OOD detection for a single sample."""

    is_ood: bool
    ood_score: float  # 0.0 = in-distribution, 1.0 = far out-of-distribution
    severity: OODSeverity
    method: OODMethod
    calibrated_confidence: Optional[float] = None
    raw_confidence: Optional[float] = None
    details: Dict = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "is_ood": self.is_ood,
            "ood_score": self.ood_score,
            "severity": self.severity.value,
            "method": self.method.value,
            "calibrated_confidence": self.calibrated_confidence,
            "raw_confidence": self.raw_confidence,
            "details": self.details,
            "timestamp": self.timestamp,
        }


@dataclass
class OODBaseline:
    """Baseline statistics for OOD detection from training data."""

    # Mahalanobis baseline
    mean: Optional[np.ndarray] = None
    covariance: Optional[np.ndarray] = None
    inv_covariance: Optional[np.ndarray] = None

    # Energy baseline
    energy_threshold: Optional[float] = None
    energy_mean: Optional[float] = None
    energy_std: Optional[float] = None

    # Entropy baseline
    entropy_threshold: Optional[float] = None
    entropy_mean: Optional[float] = None
    entropy_std: Optional[float] = None

    # KDE baseline
    kde_bandwidth: Optional[float] = None
    kde_samples: Optional[np.ndarray] = None

    # KNN baseline
    knn_reference_embeddings: Optional[np.ndarray] = None
    knn_k: int = 5
    knn_threshold: Optional[float] = None

    # Metadata
    samples_used: int = 0
    created_at: str = ""
    embedding_dim: int = 0


@dataclass
class OODConfig:
    """Configuration for OOD detection."""

    # Thresholds (higher = more permissive)
    mahalanobis_threshold: float = 10.0  # Chi-squared critical value
    energy_threshold: float = 3.0  # Standard deviations from mean
    entropy_threshold: float = 0.8  # Max normalized entropy
    knn_threshold: float = 3.0  # Standard deviations from mean distance
    kde_threshold: float = 0.001  # Minimum density

    # Severity mapping
    low_score_threshold: float = 0.3
    medium_score_threshold: float = 0.5
    high_score_threshold: float = 0.7
    critical_score_threshold: float = 0.9

    # Confidence calibration
    calibration_alpha: float = 0.5  # Weight for OOD in calibration

    # Ensemble weights
    ensemble_weights: Dict[str, float] = field(default_factory=lambda: {
        "mahalanobis": 0.3,
        "energy": 0.25,
        "entropy": 0.2,
        "knn": 0.15,
        "kde": 0.1,
    })


class OODDetector:
    """
    Out-of-Distribution sample detector.

    Detects inputs that are far from the training distribution,
    indicating that model predictions may be unreliable.

    Supports multiple detection methods:
    - Mahalanobis distance: Statistical distance from training centroid
    - Energy-based: LogSumExp of output logits
    - Entropy: Softmax entropy as uncertainty measure
    - KDE: Kernel density estimation on embeddings
    - KNN: K-nearest neighbor distance in embedding space
    """

    def __init__(
        self,
        config: Optional[OODConfig] = None,
        baseline: Optional[OODBaseline] = None,
        model_id: str = "default",
    ):
        """
        Initialize OOD detector.

        Args:
            config: Detection configuration
            baseline: Pre-computed baseline from training data
            model_id: Identifier for the model being monitored
        """
        self.config = config or OODConfig()
        self.baseline = baseline or OODBaseline()
        self.model_id = model_id

        # Statistics tracking
        self._stats = {
            "total_checks": 0,
            "ood_detected": 0,
            "by_severity": {s.value: 0 for s in OODSeverity},
            "by_method": {m.value: 0 for m in OODMethod},
            "recent_scores": [],  # Rolling window of recent scores
        }

        self._recent_window_size = 100

        logger.info(
            "OODDetector initialized",
            model_id=model_id,
            has_baseline=baseline is not None and baseline.mean is not None,
        )

    @property
    def stats(self) -> Dict:
        """Return detection statistics."""
        ood_rate = (
            sum(1 for s in self._stats["recent_scores"] if s > self.config.medium_score_threshold)
            / max(len(self._stats["recent_scores"]), 1)
        )
        return {
            **self._stats,
            "ood_rate": ood_rate,
            "recent_scores_count": len(self._stats["recent_scores"]),
        }

    def build_baseline(
        self,
        training_embeddings: np.ndarray,
        training_logits: Optional[np.ndarray] = None,
        max_samples: int = 10000,
    ) -> OODBaseline:
        """
        Build baseline distribution from training data.

        Args:
            training_embeddings: Embeddings from training samples [N, D]
            training_logits: Model logits for training samples [N, C] (optional)
            max_samples: Maximum samples to use for baseline

        Returns:
            OODBaseline with computed statistics
        """
        if len(training_embeddings) == 0:
            logger.warning("Empty training embeddings provided")
            return OODBaseline(created_at=datetime.now().isoformat())

        # Subsample if needed
        if len(training_embeddings) > max_samples:
            indices = np.random.choice(
                len(training_embeddings), size=max_samples, replace=False
            )
            training_embeddings = training_embeddings[indices]
            if training_logits is not None:
                training_logits = training_logits[indices]

        baseline = OODBaseline(
            samples_used=len(training_embeddings),
            created_at=datetime.now().isoformat(),
            embedding_dim=training_embeddings.shape[1],
        )

        # Mahalanobis baseline
        baseline.mean = np.mean(training_embeddings, axis=0)
        baseline.covariance = np.cov(training_embeddings, rowvar=False)

        # Regularize covariance for numerical stability
        reg_factor = 1e-6 * np.trace(baseline.covariance) / baseline.covariance.shape[0]
        baseline.covariance += reg_factor * np.eye(baseline.covariance.shape[0])

        try:
            baseline.inv_covariance = np.linalg.inv(baseline.covariance)
        except np.linalg.LinAlgError:
            logger.warning("Covariance matrix singular, using pseudo-inverse")
            baseline.inv_covariance = np.linalg.pinv(baseline.covariance)

        # Energy baseline (if logits provided)
        if training_logits is not None:
            energies = -self._compute_energy(training_logits)
            baseline.energy_mean = float(np.mean(energies))
            baseline.energy_std = float(np.std(energies))
            baseline.energy_threshold = baseline.energy_mean - self.config.energy_threshold * baseline.energy_std

            # Entropy baseline
            entropies = self._compute_entropy(training_logits)
            baseline.entropy_mean = float(np.mean(entropies))
            baseline.entropy_std = float(np.std(entropies))
            baseline.entropy_threshold = baseline.entropy_mean + self.config.entropy_threshold * baseline.entropy_std

        # KDE baseline (store subset for density estimation)
        kde_sample_size = min(1000, len(training_embeddings))
        kde_indices = np.random.choice(
            len(training_embeddings), size=kde_sample_size, replace=False
        )
        baseline.kde_samples = training_embeddings[kde_indices]

        # Estimate bandwidth using Scott's rule
        n = len(baseline.kde_samples)
        d = baseline.kde_samples.shape[1]
        baseline.kde_bandwidth = n ** (-1.0 / (d + 4))

        # KNN baseline
        knn_sample_size = min(5000, len(training_embeddings))
        knn_indices = np.random.choice(
            len(training_embeddings), size=knn_sample_size, replace=False
        )
        baseline.knn_reference_embeddings = training_embeddings[knn_indices]

        # Compute typical KNN distances for threshold
        knn_distances = []
        for i in range(min(100, len(baseline.knn_reference_embeddings))):
            dists = np.linalg.norm(
                baseline.knn_reference_embeddings - baseline.knn_reference_embeddings[i],
                axis=1
            )
            dists = np.sort(dists)[1:baseline.knn_k + 1]  # Exclude self
            knn_distances.append(np.mean(dists))

        knn_distances = np.array(knn_distances)
        baseline.knn_threshold = float(
            np.mean(knn_distances) + self.config.knn_threshold * np.std(knn_distances)
        )

        self.baseline = baseline

        logger.info(
            "OOD baseline built",
            samples=baseline.samples_used,
            embedding_dim=baseline.embedding_dim,
            has_energy=baseline.energy_mean is not None,
        )

        return baseline

    def detect_ood(
        self,
        embedding: np.ndarray,
        logits: Optional[np.ndarray] = None,
        raw_confidence: Optional[float] = None,
        method: OODMethod = OODMethod.ENSEMBLE,
    ) -> OODResult:
        """
        Detect if a single input is out-of-distribution.

        Args:
            embedding: Input embedding vector [D]
            logits: Model output logits [C] (optional)
            raw_confidence: Original model confidence (optional)
            method: Detection method to use

        Returns:
            OODResult with detection outcome
        """
        start_time = time.time()
        self._stats["total_checks"] += 1

        # Validate input
        embedding = np.asarray(embedding).flatten()

        if method == OODMethod.ENSEMBLE:
            result = self._detect_ensemble(embedding, logits, raw_confidence)
        elif method == OODMethod.MAHALANOBIS:
            result = self._detect_mahalanobis(embedding)
        elif method == OODMethod.ENERGY:
            result = self._detect_energy(logits)
        elif method == OODMethod.ENTROPY:
            result = self._detect_entropy(logits)
        elif method == OODMethod.KDE:
            result = self._detect_kde(embedding)
        elif method == OODMethod.KNN:
            result = self._detect_knn(embedding)
        else:
            raise ValueError(f"Unknown OOD method: {method}")

        # Apply confidence calibration
        if raw_confidence is not None:
            result.raw_confidence = raw_confidence
            result.calibrated_confidence = self.calibrate_confidence(
                raw_confidence, result.ood_score
            )

        # Determine severity
        result.severity = self._score_to_severity(result.ood_score)

        # Update statistics
        self._update_stats(result)

        # Update Prometheus metrics
        latency_ms = (time.time() - start_time) * 1000

        ood_check_counter.labels(
            method=result.method.value,
            result="ood" if result.is_ood else "id"
        ).inc()

        if result.is_ood:
            ood_detection_counter.labels(
                severity=result.severity.value,
                method=result.method.value
            ).inc()

        ood_score_gauge.labels(
            model_id=self.model_id,
            method=result.method.value
        ).set(result.ood_score)

        result.details["latency_ms"] = latency_ms
        result.timestamp = datetime.now().isoformat()

        return result

    def calculate_ood_score(self, embedding: np.ndarray) -> float:
        """
        Calculate simple OOD score using Mahalanobis distance.

        Args:
            embedding: Input embedding vector

        Returns:
            OOD score (0.0 = in-distribution, 1.0 = far OOD)
        """
        if self.baseline.mean is None or self.baseline.inv_covariance is None:
            return 0.0

        embedding = np.asarray(embedding).flatten()
        mahal_dist = self._mahalanobis_distance(embedding)

        # Convert to score [0, 1] using sigmoid-like transformation
        score = 1.0 - np.exp(-mahal_dist / (2 * self.config.mahalanobis_threshold))
        return float(np.clip(score, 0.0, 1.0))

    def calibrate_confidence(
        self,
        raw_confidence: float,
        ood_score: float,
    ) -> float:
        """
        Adjust model confidence based on OOD score.

        Args:
            raw_confidence: Original model confidence [0, 1]
            ood_score: OOD score [0, 1]

        Returns:
            Calibrated confidence [0, 1]
        """
        # High OOD score should reduce confidence
        alpha = self.config.calibration_alpha
        calibrated = raw_confidence * (1.0 - alpha * ood_score)
        return float(np.clip(calibrated, 0.0, 1.0))

    def _detect_ensemble(
        self,
        embedding: np.ndarray,
        logits: Optional[np.ndarray],
        raw_confidence: Optional[float],
    ) -> OODResult:
        """Ensemble detection combining multiple methods."""
        scores = {}
        details = {}

        # Mahalanobis
        if self.baseline.mean is not None:
            mahal_result = self._detect_mahalanobis(embedding)
            scores["mahalanobis"] = mahal_result.ood_score
            details["mahalanobis"] = mahal_result.details

        # Energy (if logits available)
        if logits is not None and self.baseline.energy_mean is not None:
            energy_result = self._detect_energy(logits)
            scores["energy"] = energy_result.ood_score
            details["energy"] = energy_result.details

        # Entropy (if logits available)
        if logits is not None and self.baseline.entropy_mean is not None:
            entropy_result = self._detect_entropy(logits)
            scores["entropy"] = entropy_result.ood_score
            details["entropy"] = entropy_result.details

        # KNN
        if self.baseline.knn_reference_embeddings is not None:
            knn_result = self._detect_knn(embedding)
            scores["knn"] = knn_result.ood_score
            details["knn"] = knn_result.details

        # KDE
        if self.baseline.kde_samples is not None:
            kde_result = self._detect_kde(embedding)
            scores["kde"] = kde_result.ood_score
            details["kde"] = kde_result.details

        if not scores:
            return OODResult(
                is_ood=False,
                ood_score=0.0,
                severity=OODSeverity.NONE,
                method=OODMethod.ENSEMBLE,
                details={"error": "No baseline available"},
            )

        # Weighted average
        weights = self.config.ensemble_weights
        total_weight = sum(weights.get(m, 0.0) for m in scores.keys())

        if total_weight > 0:
            ensemble_score = sum(
                scores[m] * weights.get(m, 0.0)
                for m in scores.keys()
            ) / total_weight
        else:
            ensemble_score = np.mean(list(scores.values()))

        is_ood = ensemble_score > self.config.medium_score_threshold

        return OODResult(
            is_ood=is_ood,
            ood_score=float(ensemble_score),
            severity=OODSeverity.NONE,  # Will be set by caller
            method=OODMethod.ENSEMBLE,
            details={
                "individual_scores": scores,
                "individual_details": details,
                "weights_used": {k: weights.get(k, 0.0) for k in scores.keys()},
            },
        )

    def _detect_mahalanobis(self, embedding: np.ndarray) -> OODResult:
        """Detect OOD using Mahalanobis distance."""
        if self.baseline.mean is None or self.baseline.inv_covariance is None:
            return self._no_baseline_result(OODMethod.MAHALANOBIS)

        mahal_dist = self._mahalanobis_distance(embedding)
        score = self._distance_to_score(mahal_dist, self.config.mahalanobis_threshold)
        is_ood = mahal_dist > self.config.mahalanobis_threshold

        return OODResult(
            is_ood=is_ood,
            ood_score=score,
            severity=OODSeverity.NONE,
            method=OODMethod.MAHALANOBIS,
            details={
                "mahalanobis_distance": float(mahal_dist),
                "threshold": self.config.mahalanobis_threshold,
            },
        )

    def _detect_energy(self, logits: Optional[np.ndarray]) -> OODResult:
        """Detect OOD using energy-based detection."""
        if logits is None or self.baseline.energy_mean is None:
            return self._no_baseline_result(OODMethod.ENERGY)

        logits = np.asarray(logits).flatten()
        energy = -self._compute_energy(logits)

        # Z-score based detection
        z_score = (self.baseline.energy_mean - energy) / max(self.baseline.energy_std, 1e-8)
        score = self._zscore_to_score(z_score)
        is_ood = energy < self.baseline.energy_threshold

        return OODResult(
            is_ood=is_ood,
            ood_score=score,
            severity=OODSeverity.NONE,
            method=OODMethod.ENERGY,
            details={
                "energy": float(energy),
                "baseline_mean": self.baseline.energy_mean,
                "baseline_std": self.baseline.energy_std,
                "z_score": float(z_score),
            },
        )

    def _detect_entropy(self, logits: Optional[np.ndarray]) -> OODResult:
        """Detect OOD using softmax entropy."""
        if logits is None or self.baseline.entropy_mean is None:
            return self._no_baseline_result(OODMethod.ENTROPY)

        logits = np.asarray(logits).flatten()
        entropy = self._compute_entropy(logits)

        # Z-score based detection
        z_score = (entropy - self.baseline.entropy_mean) / max(self.baseline.entropy_std, 1e-8)
        score = self._zscore_to_score(z_score)
        is_ood = entropy > self.baseline.entropy_threshold

        return OODResult(
            is_ood=is_ood,
            ood_score=score,
            severity=OODSeverity.NONE,
            method=OODMethod.ENTROPY,
            details={
                "entropy": float(entropy),
                "normalized_entropy": float(entropy / np.log(len(logits))),
                "baseline_mean": self.baseline.entropy_mean,
                "baseline_std": self.baseline.entropy_std,
                "z_score": float(z_score),
            },
        )

    def _detect_kde(self, embedding: np.ndarray) -> OODResult:
        """Detect OOD using kernel density estimation."""
        if self.baseline.kde_samples is None:
            return self._no_baseline_result(OODMethod.KDE)

        density = self._estimate_density(embedding)
        score = 1.0 - min(density / self.config.kde_threshold, 1.0)
        is_ood = density < self.config.kde_threshold

        return OODResult(
            is_ood=is_ood,
            ood_score=float(np.clip(score, 0.0, 1.0)),
            severity=OODSeverity.NONE,
            method=OODMethod.KDE,
            details={
                "density": float(density),
                "threshold": self.config.kde_threshold,
            },
        )

    def _detect_knn(self, embedding: np.ndarray) -> OODResult:
        """Detect OOD using K-nearest neighbor distance."""
        if self.baseline.knn_reference_embeddings is None:
            return self._no_baseline_result(OODMethod.KNN)

        distances = np.linalg.norm(
            self.baseline.knn_reference_embeddings - embedding, axis=1
        )
        knn_distances = np.sort(distances)[:self.baseline.knn_k]
        mean_distance = float(np.mean(knn_distances))

        score = self._distance_to_score(mean_distance, self.baseline.knn_threshold)
        is_ood = mean_distance > self.baseline.knn_threshold

        return OODResult(
            is_ood=is_ood,
            ood_score=score,
            severity=OODSeverity.NONE,
            method=OODMethod.KNN,
            details={
                "mean_knn_distance": mean_distance,
                "k": self.baseline.knn_k,
                "threshold": self.baseline.knn_threshold,
                "knn_distances": knn_distances.tolist(),
            },
        )

    def _mahalanobis_distance(self, x: np.ndarray) -> float:
        """Compute Mahalanobis distance from baseline mean."""
        diff = x - self.baseline.mean
        left = np.dot(diff, self.baseline.inv_covariance)
        mahal_sq = np.dot(left, diff)
        return float(np.sqrt(max(mahal_sq, 0.0)))

    def _compute_energy(self, logits: np.ndarray) -> float:
        """Compute energy score (negative log-sum-exp)."""
        # LogSumExp for numerical stability
        max_logit = np.max(logits)
        energy = max_logit + np.log(np.sum(np.exp(logits - max_logit)))
        return float(energy)

    def _compute_entropy(self, logits: np.ndarray) -> float:
        """Compute softmax entropy."""
        # Softmax with numerical stability
        max_logit = np.max(logits)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / np.sum(exp_logits)

        # Entropy
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return float(entropy)

    def _estimate_density(self, x: np.ndarray) -> float:
        """Estimate density using Gaussian KDE."""
        if self.baseline.kde_samples is None:
            return 0.0

        n, d = self.baseline.kde_samples.shape
        h = self.baseline.kde_bandwidth

        # Gaussian kernel
        diffs = self.baseline.kde_samples - x
        sq_dists = np.sum(diffs ** 2, axis=1)
        kernels = np.exp(-sq_dists / (2 * h ** 2))

        density = np.mean(kernels) / ((2 * np.pi * h ** 2) ** (d / 2))
        return float(density)

    def _distance_to_score(self, distance: float, threshold: float) -> float:
        """Convert distance to score [0, 1] using sigmoid."""
        score = 1.0 - np.exp(-distance / (2 * threshold))
        return float(np.clip(score, 0.0, 1.0))

    def _zscore_to_score(self, z_score: float) -> float:
        """Convert z-score to score [0, 1] using sigmoid."""
        score = 1.0 / (1.0 + np.exp(-z_score + 2))
        return float(np.clip(score, 0.0, 1.0))

    def _score_to_severity(self, score: float) -> OODSeverity:
        """Convert OOD score to severity level."""
        if score >= self.config.critical_score_threshold:
            return OODSeverity.CRITICAL
        elif score >= self.config.high_score_threshold:
            return OODSeverity.HIGH
        elif score >= self.config.medium_score_threshold:
            return OODSeverity.MEDIUM
        elif score >= self.config.low_score_threshold:
            return OODSeverity.LOW
        else:
            return OODSeverity.NONE

    def _no_baseline_result(self, method: OODMethod) -> OODResult:
        """Return result when baseline not available."""
        return OODResult(
            is_ood=False,
            ood_score=0.0,
            severity=OODSeverity.NONE,
            method=method,
            details={"error": "No baseline available for this method"},
        )

    def _update_stats(self, result: OODResult) -> None:
        """Update internal statistics."""
        if result.is_ood:
            self._stats["ood_detected"] += 1

        self._stats["by_severity"][result.severity.value] += 1
        self._stats["by_method"][result.method.value] += 1

        # Update rolling window
        self._stats["recent_scores"].append(result.ood_score)
        if len(self._stats["recent_scores"]) > self._recent_window_size:
            self._stats["recent_scores"].pop(0)

        # Update Prometheus gauge
        ood_rate = (
            sum(1 for s in self._stats["recent_scores"] if s > self.config.medium_score_threshold)
            / max(len(self._stats["recent_scores"]), 1)
        )
        ood_rate_gauge.labels(model_id=self.model_id).set(ood_rate)


# Singleton instance
_ood_detector: Optional[OODDetector] = None


def get_ood_detector(
    config: Optional[OODConfig] = None,
    model_id: str = "default",
) -> OODDetector:
    """Get singleton OOD detector instance."""
    global _ood_detector
    if _ood_detector is None:
        _ood_detector = OODDetector(config=config, model_id=model_id)
    return _ood_detector
