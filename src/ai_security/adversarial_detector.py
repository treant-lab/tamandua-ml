"""
Adversarial input detection for ML inference.

Implements multi-layer detection strategy:
- Layer 1: Statistical bounds checking (<5ms)
- Layer 2: Feature distribution anomaly (<50ms)
- Layer 3: Perturbation signature detection (<200ms)

Detects common adversarial attack patterns:
- L_inf bounded perturbations (FGSM, PGD)
- Sparse perturbations
- Semantic perturbations
- Distribution shift attacks
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Tuple
import time

import numpy as np
from prometheus_client import Counter, Histogram
import structlog

from src.monitoring.baseline_manager import FeatureBaseline

logger = structlog.get_logger()


# Prometheus metrics
adversarial_check_counter = Counter(
    "adversarial_check_total",
    "Total adversarial input checks",
    ["layer", "result"],
)

adversarial_detection_counter = Counter(
    "adversarial_detected_total",
    "Total adversarial inputs detected",
    ["detection_type", "severity"],
)

adversarial_check_duration = Histogram(
    "adversarial_check_duration_seconds",
    "Duration of adversarial check by layer",
    ["layer"],
)


class DetectionLayer(str, Enum):
    """Detection layers with increasing depth and latency."""
    BOUNDS = "bounds"           # Layer 1: <5ms
    ANOMALY = "anomaly"         # Layer 2: <50ms
    SIGNATURE = "signature"     # Layer 3: <200ms


class AdversarialType(str, Enum):
    """Types of adversarial attacks detected."""
    LINF_PERTURBATION = "linf_perturbation"      # FGSM, PGD style
    SPARSE_PERTURBATION = "sparse_perturbation"  # Few features changed
    DISTRIBUTION_SHIFT = "distribution_shift"    # OOD input
    FEATURE_ANOMALY = "feature_anomaly"          # Abnormal feature values
    NONE = "none"


@dataclass
class AdversarialResult:
    """Result of adversarial detection."""

    is_adversarial: bool
    adversarial_type: AdversarialType
    confidence: float  # 0.0-1.0
    detection_layer: DetectionLayer
    details: Dict = field(default_factory=dict)
    latency_ms: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "is_adversarial": self.is_adversarial,
            "adversarial_type": self.adversarial_type.value,
            "confidence": self.confidence,
            "detection_layer": self.detection_layer.value,
            "details": self.details,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
        }


@dataclass
class AdversarialConfig:
    """Configuration for adversarial detection thresholds."""

    # Layer 1: Bounds
    bounds_enabled: bool = True
    bounds_margin: float = 0.1  # Allow 10% beyond training range

    # Layer 2: Anomaly
    anomaly_enabled: bool = True
    zscore_threshold: float = 3.0  # Standard deviations
    anomaly_feature_threshold: float = 0.3  # 30% of features anomalous

    # Layer 3: Signature
    signature_enabled: bool = True
    linf_epsilon: float = 0.1  # Maximum per-feature change
    sparsity_threshold: float = 0.3  # 30% of features perturbed
    uniformity_threshold: float = 0.9  # Detect uniform perturbations


class AdversarialDetector:
    """
    Multi-layer adversarial input detector.

    Uses layered approach for fast rejection of obvious attacks
    while providing thorough analysis for edge cases.
    """

    def __init__(
        self,
        config: Optional[AdversarialConfig] = None,
        feature_baselines: Optional[Dict[str, FeatureBaseline]] = None,
    ):
        """
        Initialize adversarial detector.

        Args:
            config: Detection configuration
            feature_baselines: Pre-computed feature baselines from training data
        """
        self.config = config or AdversarialConfig()
        self.feature_baselines = feature_baselines or {}

        self._stats = {
            "total_checks": 0,
            "adversarial_detected": 0,
            "layer1_rejections": 0,
            "layer2_rejections": 0,
            "layer3_rejections": 0,
        }

        logger.info("AdversarialDetector initialized", config=self.config)

    @property
    def stats(self) -> Dict:
        """Return detection statistics."""
        return dict(self._stats)

    def set_baselines(self, baselines: Dict[str, FeatureBaseline]) -> None:
        """Set feature baselines for detection."""
        self.feature_baselines = baselines
        logger.info("Baselines updated", features=len(baselines))

    def detect(
        self,
        input_features: np.ndarray,
        reference_input: Optional[np.ndarray] = None,
        run_all_layers: bool = False,
    ) -> AdversarialResult:
        """
        Detect adversarial inputs.

        Args:
            input_features: Input feature vector to check
            reference_input: Optional clean reference for perturbation detection
            run_all_layers: Run all layers even if early rejection occurs

        Returns:
            AdversarialResult with detection outcome
        """
        start_time = time.time()
        self._stats["total_checks"] += 1

        # Layer 1: Bounds check (fast)
        if self.config.bounds_enabled:
            with adversarial_check_duration.labels(layer="bounds").time():
                result = self._check_bounds(input_features)

            if result.is_adversarial and not run_all_layers:
                self._stats["layer1_rejections"] += 1
                self._stats["adversarial_detected"] += 1
                result.latency_ms = (time.time() - start_time) * 1000
                adversarial_check_counter.labels(layer="bounds", result="rejected").inc()
                adversarial_detection_counter.labels(
                    detection_type=result.adversarial_type.value,
                    severity="high"
                ).inc()
                return result

        adversarial_check_counter.labels(layer="bounds", result="passed").inc()

        # Layer 2: Feature anomaly (medium)
        if self.config.anomaly_enabled:
            with adversarial_check_duration.labels(layer="anomaly").time():
                result = self._check_anomaly(input_features)

            if result.is_adversarial and not run_all_layers:
                self._stats["layer2_rejections"] += 1
                self._stats["adversarial_detected"] += 1
                result.latency_ms = (time.time() - start_time) * 1000
                adversarial_check_counter.labels(layer="anomaly", result="rejected").inc()
                adversarial_detection_counter.labels(
                    detection_type=result.adversarial_type.value,
                    severity="medium"
                ).inc()
                return result

        adversarial_check_counter.labels(layer="anomaly", result="passed").inc()

        # Layer 3: Perturbation signature (thorough)
        if self.config.signature_enabled and reference_input is not None:
            with adversarial_check_duration.labels(layer="signature").time():
                result = self._check_perturbation_signature(
                    input_features, reference_input
                )

            if result.is_adversarial:
                self._stats["layer3_rejections"] += 1
                self._stats["adversarial_detected"] += 1
                result.latency_ms = (time.time() - start_time) * 1000
                adversarial_check_counter.labels(layer="signature", result="rejected").inc()
                adversarial_detection_counter.labels(
                    detection_type=result.adversarial_type.value,
                    severity="high"
                ).inc()
                return result

        adversarial_check_counter.labels(layer="signature", result="passed").inc()

        # All layers passed
        latency_ms = (time.time() - start_time) * 1000

        return AdversarialResult(
            is_adversarial=False,
            adversarial_type=AdversarialType.NONE,
            confidence=0.0,
            detection_layer=DetectionLayer.SIGNATURE,
            details={"all_layers_passed": True},
            latency_ms=latency_ms,
            timestamp=datetime.now().isoformat(),
        )

    def _check_bounds(self, features: np.ndarray) -> AdversarialResult:
        """
        Layer 1: Statistical bounds checking.

        Rejects inputs with features outside training range.
        Target latency: <5ms
        """
        if not self.feature_baselines:
            return self._no_detection(DetectionLayer.BOUNDS)

        violations = []
        feature_names = list(self.feature_baselines.keys())

        for i, feature_name in enumerate(feature_names):
            if i >= len(features):
                break

            baseline = self.feature_baselines[feature_name]
            if baseline.min is None or baseline.max is None:
                continue

            # Calculate allowed range with margin
            range_size = baseline.max - baseline.min
            margin = range_size * self.config.bounds_margin

            min_allowed = baseline.min - margin
            max_allowed = baseline.max + margin

            if features[i] < min_allowed or features[i] > max_allowed:
                violations.append({
                    "feature": feature_name,
                    "value": float(features[i]),
                    "allowed_range": [float(min_allowed), float(max_allowed)],
                })

        if violations:
            confidence = min(1.0, len(violations) / len(features))
            return AdversarialResult(
                is_adversarial=True,
                adversarial_type=AdversarialType.DISTRIBUTION_SHIFT,
                confidence=confidence,
                detection_layer=DetectionLayer.BOUNDS,
                details={"violations": violations[:5], "total_violations": len(violations)},
                timestamp=datetime.now().isoformat(),
            )

        return self._no_detection(DetectionLayer.BOUNDS)

    def _check_anomaly(self, features: np.ndarray) -> AdversarialResult:
        """
        Layer 2: Feature distribution anomaly detection.

        Detects inputs with abnormal feature values using z-scores.
        Target latency: <50ms
        """
        if not self.feature_baselines:
            return self._no_detection(DetectionLayer.ANOMALY)

        z_scores = []
        anomalous_features = []
        feature_names = list(self.feature_baselines.keys())

        for i, feature_name in enumerate(feature_names):
            if i >= len(features):
                break

            baseline = self.feature_baselines[feature_name]
            if baseline.mean is None or baseline.std is None or baseline.std < 1e-8:
                continue

            z = abs(features[i] - baseline.mean) / baseline.std
            z_scores.append(z)

            if z > self.config.zscore_threshold:
                anomalous_features.append({
                    "feature": feature_name,
                    "value": float(features[i]),
                    "z_score": float(z),
                    "mean": float(baseline.mean),
                    "std": float(baseline.std),
                })

        if not z_scores:
            return self._no_detection(DetectionLayer.ANOMALY)

        anomaly_ratio = len(anomalous_features) / len(z_scores)
        mean_z = np.mean(z_scores)

        if anomaly_ratio > self.config.anomaly_feature_threshold:
            confidence = min(1.0, anomaly_ratio / self.config.anomaly_feature_threshold)
            return AdversarialResult(
                is_adversarial=True,
                adversarial_type=AdversarialType.FEATURE_ANOMALY,
                confidence=confidence,
                detection_layer=DetectionLayer.ANOMALY,
                details={
                    "anomaly_ratio": float(anomaly_ratio),
                    "mean_z_score": float(mean_z),
                    "anomalous_features": anomalous_features[:5],
                    "total_anomalous": len(anomalous_features),
                },
                timestamp=datetime.now().isoformat(),
            )

        return self._no_detection(DetectionLayer.ANOMALY)

    def _check_perturbation_signature(
        self,
        features: np.ndarray,
        reference: np.ndarray,
    ) -> AdversarialResult:
        """
        Layer 3: Perturbation signature detection.

        Detects characteristic patterns of adversarial perturbations:
        - Small L_inf norm (bounded changes)
        - High uniformity (FGSM sign pattern)
        - Controlled sparsity

        Target latency: <200ms
        """
        if len(features) != len(reference):
            return self._no_detection(DetectionLayer.SIGNATURE)

        # Calculate perturbation
        perturbation = features - reference

        # L_inf norm (maximum change)
        linf = float(np.max(np.abs(perturbation)))

        # Sparsity (fraction of non-zero changes)
        non_zero = np.sum(np.abs(perturbation) > 1e-8)
        sparsity = non_zero / len(perturbation)

        # Uniformity (are changes uniform in magnitude?)
        non_zero_pert = perturbation[np.abs(perturbation) > 1e-8]
        if len(non_zero_pert) > 1:
            pert_std = np.std(np.abs(non_zero_pert))
            pert_mean = np.mean(np.abs(non_zero_pert))
            uniformity = 1.0 - (pert_std / (pert_mean + 1e-8))
        else:
            uniformity = 0.0

        # Detect L_inf bounded perturbations (FGSM, PGD)
        if (
            linf > 1e-8  # Non-trivial perturbation
            and linf <= self.config.linf_epsilon
            and sparsity > self.config.sparsity_threshold
            and uniformity > self.config.uniformity_threshold
        ):
            confidence = uniformity * (1.0 - linf / self.config.linf_epsilon)
            return AdversarialResult(
                is_adversarial=True,
                adversarial_type=AdversarialType.LINF_PERTURBATION,
                confidence=confidence,
                detection_layer=DetectionLayer.SIGNATURE,
                details={
                    "linf_norm": linf,
                    "sparsity": float(sparsity),
                    "uniformity": float(uniformity),
                    "perturbed_features": int(non_zero),
                },
                timestamp=datetime.now().isoformat(),
            )

        # Detect sparse perturbations
        if sparsity > 0 and sparsity < self.config.sparsity_threshold and linf > self.config.linf_epsilon:
            confidence = (1.0 - sparsity) * (linf - self.config.linf_epsilon) / self.config.linf_epsilon
            confidence = min(1.0, max(0.0, confidence))

            if confidence > 0.5:
                return AdversarialResult(
                    is_adversarial=True,
                    adversarial_type=AdversarialType.SPARSE_PERTURBATION,
                    confidence=confidence,
                    detection_layer=DetectionLayer.SIGNATURE,
                    details={
                        "linf_norm": linf,
                        "sparsity": float(sparsity),
                        "perturbed_features": int(non_zero),
                    },
                    timestamp=datetime.now().isoformat(),
                )

        return self._no_detection(DetectionLayer.SIGNATURE)

    def _no_detection(self, layer: DetectionLayer) -> AdversarialResult:
        """Create no-detection result."""
        return AdversarialResult(
            is_adversarial=False,
            adversarial_type=AdversarialType.NONE,
            confidence=0.0,
            detection_layer=layer,
            details={},
            timestamp=datetime.now().isoformat(),
        )
