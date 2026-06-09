"""
Drift Root Cause Analyzer for Tamandua ML Service.

Provides deep analysis of why drift occurred, not just that it occurred.
Includes:
- Per-feature attribution using KS tests and SHAP-style methods
- ADWIN algorithm for gradual drift detection
- Cumulative drift tracking over time
- Actionable remediation recommendations

Based on research from:
- ADWIN: Learning from Time-Changing Data (Bifet & Gavalda, 2007)
- Alibi-detect: A Python Library for Outlier, Adversarial and Drift Detection
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import structlog

from src.monitoring.drift_metrics import DriftMetrics, DriftResult

logger = structlog.get_logger()


class DriftType(str, Enum):
    """Types of drift detected."""
    SUDDEN = "sudden"       # Abrupt distribution change
    GRADUAL = "gradual"     # Slow drift over time
    INCREMENTAL = "incremental"  # Small consistent changes
    RECURRING = "recurring"  # Periodic drift pattern
    UNKNOWN = "unknown"


class RemediationPriority(str, Enum):
    """Priority level for remediation recommendations."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFORMATIONAL = "informational"


@dataclass
class FeatureAttribution:
    """Attribution of drift to a specific feature."""
    feature_name: str
    contribution_score: float  # 0-1, proportion of total drift
    ks_statistic: float
    p_value: float
    mean_shift: float  # Standardized mean difference
    variance_ratio: float  # Current/baseline variance ratio
    severity: str  # none, low, medium, high
    drift_direction: str  # "increase", "decrease", "variance_change"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "contribution_score": self.contribution_score,
            "ks_statistic": self.ks_statistic,
            "p_value": self.p_value,
            "mean_shift": self.mean_shift,
            "variance_ratio": self.variance_ratio,
            "severity": self.severity,
            "drift_direction": self.drift_direction,
        }


@dataclass
class GradualDriftResult:
    """Result of gradual drift detection using ADWIN."""
    is_drifting: bool
    drift_type: DriftType
    drift_point_indices: List[int]  # Indices where drift was detected
    confidence: float  # 0-1 confidence in drift detection
    window_sizes: List[int]  # Adaptive window sizes over time
    mean_trend: float  # Slope of mean over time
    variance_trend: float  # Slope of variance over time
    detection_delay: int  # Samples from drift start to detection

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_drifting": self.is_drifting,
            "drift_type": self.drift_type.value,
            "drift_point_indices": self.drift_point_indices,
            "confidence": self.confidence,
            "window_sizes": self.window_sizes,
            "mean_trend": self.mean_trend,
            "variance_trend": self.variance_trend,
            "detection_delay": self.detection_delay,
        }


@dataclass
class Recommendation:
    """Actionable remediation recommendation."""
    priority: RemediationPriority
    category: str  # "retrain", "data_quality", "threshold", "monitoring", "investigation"
    title: str
    description: str
    affected_features: List[str]
    estimated_impact: str  # "high", "medium", "low"
    automation_possible: bool
    action_items: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "priority": self.priority.value,
            "category": self.category,
            "title": self.title,
            "description": self.description,
            "affected_features": self.affected_features,
            "estimated_impact": self.estimated_impact,
            "automation_possible": self.automation_possible,
            "action_items": self.action_items,
        }


@dataclass
class RootCauseReport:
    """Comprehensive root cause analysis report."""
    timestamp: str
    drift_detected: bool
    drift_type: DriftType
    overall_severity: str

    # Feature-level attribution
    feature_attributions: List[FeatureAttribution] = field(default_factory=list)
    top_contributing_features: List[str] = field(default_factory=list)
    total_features_analyzed: int = 0
    features_drifting: int = 0

    # Gradual drift analysis
    gradual_drift_result: Optional[GradualDriftResult] = None

    # Historical context
    historical_drift_count: int = 0
    days_since_last_drift: Optional[int] = None
    drift_trend: str = "stable"  # "increasing", "stable", "decreasing"

    # Recommendations
    recommendations: List[Recommendation] = field(default_factory=list)

    # Summary
    summary: str = ""
    confidence_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "drift_detected": self.drift_detected,
            "drift_type": self.drift_type.value,
            "overall_severity": self.overall_severity,
            "feature_attributions": [a.to_dict() for a in self.feature_attributions],
            "top_contributing_features": self.top_contributing_features,
            "total_features_analyzed": self.total_features_analyzed,
            "features_drifting": self.features_drifting,
            "gradual_drift_result": self.gradual_drift_result.to_dict() if self.gradual_drift_result else None,
            "historical_drift_count": self.historical_drift_count,
            "days_since_last_drift": self.days_since_last_drift,
            "drift_trend": self.drift_trend,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "summary": self.summary,
            "confidence_score": self.confidence_score,
        }


class ADWIN:
    """
    Adaptive Windowing (ADWIN) algorithm for drift detection.

    ADWIN maintains a sliding window of observations and automatically
    shrinks the window when a significant change is detected. This allows
    it to detect gradual drift that point-in-time tests might miss.

    Based on: Bifet & Gavalda, "Learning from Time-Changing Data with
    Adaptive Windowing", SDM 2007.
    """

    def __init__(self, delta: float = 0.002, max_buckets: int = 5, min_window_length: int = 10):
        """
        Initialize ADWIN detector.

        Args:
            delta: Confidence parameter (lower = more sensitive)
            max_buckets: Maximum buckets per level (memory-accuracy tradeoff)
            min_window_length: Minimum samples before checking for drift
        """
        self.delta = delta
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length

        # Window storage using exponential histogram
        self.buckets: List[List[Tuple[float, int]]] = [[]]  # (sum, count) per level
        self.total = 0.0
        self.variance = 0.0
        self.width = 0
        self.bucket_count = 0

        # Tracking
        self.drift_points: List[int] = []
        self.sample_count = 0
        self.window_sizes: List[int] = []

    def add_element(self, value: float) -> bool:
        """
        Add a new observation and check for drift.

        Returns:
            True if drift was detected
        """
        self.sample_count += 1

        # Insert into bucket structure
        self._insert_element(value)

        # Compress buckets if needed
        self._compress_buckets()

        # Check for change
        drift_detected = False
        if self.width >= self.min_window_length:
            drift_detected = self._check_drift()
            if drift_detected:
                self.drift_points.append(self.sample_count)

        self.window_sizes.append(self.width)
        return drift_detected

    def _insert_element(self, value: float):
        """Insert element into first bucket level."""
        if len(self.buckets[0]) == 0:
            self.buckets[0] = []
        self.buckets[0].append((value, 1))
        self.total += value
        self.width += 1

        # Update variance using Welford's online algorithm
        if self.width > 1:
            old_mean = (self.total - value) / (self.width - 1)
            new_mean = self.total / self.width
            self.variance += (value - old_mean) * (value - new_mean)

    def _compress_buckets(self):
        """Compress buckets when they exceed max_buckets."""
        level = 0
        while level < len(self.buckets) and len(self.buckets[level]) > self.max_buckets:
            if level + 1 >= len(self.buckets):
                self.buckets.append([])

            # Merge two oldest buckets from current level
            bucket1 = self.buckets[level].pop(0)
            bucket2 = self.buckets[level].pop(0)
            merged = (bucket1[0] + bucket2[0], bucket1[1] + bucket2[1])
            self.buckets[level + 1].append(merged)

            level += 1

    def _check_drift(self) -> bool:
        """
        Check if there's significant drift using ADWIN cut detection.

        We check all possible cuts of the window and see if the difference
        in means is statistically significant.
        """
        if self.width < self.min_window_length * 2:
            return False

        # Build cumulative sums
        n = self.width
        running_sum = 0.0
        running_count = 0

        for level_idx, level in enumerate(self.buckets):
            for bucket_sum, bucket_count in level:
                running_sum += bucket_sum
                running_count += bucket_count

                n0 = running_count
                n1 = n - n0

                if n0 < self.min_window_length or n1 < self.min_window_length:
                    continue

                mean0 = running_sum / n0
                mean1 = (self.total - running_sum) / n1

                # Hoeffding bound for the difference
                m = 1.0 / (1.0 / n0 + 1.0 / n1)
                epsilon = np.sqrt(2.0 * m * np.log(2.0 / self.delta) / n)

                if abs(mean0 - mean1) > epsilon:
                    # Drift detected - shrink window
                    self._shrink_window(n0)
                    return True

        return False

    def _shrink_window(self, cut_point: int):
        """Remove the oldest part of the window up to cut_point."""
        remaining = cut_point
        level = 0

        while remaining > 0 and level < len(self.buckets):
            while self.buckets[level] and remaining > 0:
                bucket_sum, bucket_count = self.buckets[level][0]
                if bucket_count <= remaining:
                    self.buckets[level].pop(0)
                    self.total -= bucket_sum
                    self.width -= bucket_count
                    remaining -= bucket_count
                else:
                    break
            level += 1

        # Reset variance (approximate)
        if self.width > 1:
            mean = self.total / self.width
            self.variance = 0.0  # Reset, will be recalculated

    def get_estimation(self) -> Tuple[float, float]:
        """Get current mean and variance estimates."""
        if self.width == 0:
            return 0.0, 0.0
        mean = self.total / self.width
        var = self.variance / self.width if self.width > 1 else 0.0
        return mean, var

    def reset(self):
        """Reset the detector state."""
        self.buckets = [[]]
        self.total = 0.0
        self.variance = 0.0
        self.width = 0
        self.drift_points = []
        self.sample_count = 0
        self.window_sizes = []


class DriftRootCauseAnalyzer:
    """
    Analyzes the root cause of detected drift.

    Goes beyond simple drift detection to answer:
    - WHICH features are causing the drift?
    - HOW MUCH does each feature contribute?
    - WHAT TYPE of drift is occurring?
    - WHAT should be done to remediate?
    """

    def __init__(
        self,
        drift_metrics: Optional[DriftMetrics] = None,
        adwin_delta: float = 0.002,
        feature_contribution_threshold: float = 0.05,
        history_window_size: int = 100,
    ):
        """
        Initialize the analyzer.

        Args:
            drift_metrics: DriftMetrics instance for statistical tests
            adwin_delta: ADWIN sensitivity parameter
            feature_contribution_threshold: Min contribution to be "significant"
            history_window_size: Number of historical results to track
        """
        self.drift_metrics = drift_metrics or DriftMetrics()
        self.adwin_delta = adwin_delta
        self.feature_contribution_threshold = feature_contribution_threshold
        self.history_window_size = history_window_size

        # Historical tracking
        self.drift_history: deque = deque(maxlen=history_window_size)
        self.adwin_detectors: Dict[str, ADWIN] = {}  # Per-feature ADWIN

    def analyze_drift_cause(
        self,
        baseline_data: Dict[str, np.ndarray],
        current_data: Dict[str, np.ndarray],
        drift_result: Optional[DriftResult] = None,
        feature_names: Optional[List[str]] = None,
    ) -> RootCauseReport:
        """
        Identify which features contributed most to detected drift.

        Args:
            baseline_data: Dict mapping feature names to baseline arrays
            current_data: Dict mapping feature names to current arrays
            drift_result: Optional existing drift detection result
            feature_names: Optional list of feature names to analyze

        Returns:
            RootCauseReport with detailed attribution
        """
        timestamp = datetime.now().isoformat()

        if feature_names is None:
            feature_names = list(set(baseline_data.keys()) & set(current_data.keys()))

        logger.info(
            "Analyzing drift root cause",
            features=len(feature_names),
            baseline_samples=len(next(iter(baseline_data.values()))) if baseline_data else 0,
            current_samples=len(next(iter(current_data.values()))) if current_data else 0,
        )

        # Calculate per-feature attribution
        attributions = self.calculate_feature_attribution(
            baseline_data, current_data, feature_names
        )

        # Sort by contribution score
        attributions.sort(key=lambda x: x.contribution_score, reverse=True)

        # Count drifting features
        features_drifting = sum(1 for a in attributions if a.severity != "none")

        # Determine overall drift type and severity
        overall_severity = self._determine_overall_severity(attributions)
        drift_type = self._classify_drift_type(attributions, current_data, feature_names)

        # Get top contributing features
        top_features = [
            a.feature_name for a in attributions[:5]
            if a.contribution_score >= self.feature_contribution_threshold
        ]

        # Check for gradual drift
        gradual_result = None
        if feature_names and len(current_data.get(feature_names[0], [])) > 50:
            gradual_result = self.detect_gradual_drift(
                [current_data.get(f, np.array([])) for f in feature_names[:3]]
            )

        # Get historical context
        historical_count = len([h for h in self.drift_history if h.get("drift_detected")])
        days_since_last = self._days_since_last_drift()
        drift_trend = self._calculate_drift_trend()

        # Generate recommendations
        report = RootCauseReport(
            timestamp=timestamp,
            drift_detected=features_drifting > 0,
            drift_type=drift_type,
            overall_severity=overall_severity,
            feature_attributions=attributions,
            top_contributing_features=top_features,
            total_features_analyzed=len(feature_names),
            features_drifting=features_drifting,
            gradual_drift_result=gradual_result,
            historical_drift_count=historical_count,
            days_since_last_drift=days_since_last,
            drift_trend=drift_trend,
        )

        # Generate remediation recommendations
        report.recommendations = self.generate_remediation(report)

        # Generate summary
        report.summary = self._generate_summary(report)
        report.confidence_score = self._calculate_confidence(report)

        # Store in history
        self.drift_history.append({
            "timestamp": timestamp,
            "drift_detected": report.drift_detected,
            "severity": overall_severity,
            "features_drifting": features_drifting,
        })

        logger.info(
            "Root cause analysis complete",
            drift_detected=report.drift_detected,
            features_drifting=features_drifting,
            drift_type=drift_type.value,
            recommendations=len(report.recommendations),
        )

        return report

    def calculate_feature_attribution(
        self,
        baseline_data: Dict[str, np.ndarray],
        current_data: Dict[str, np.ndarray],
        feature_names: Optional[List[str]] = None,
    ) -> List[FeatureAttribution]:
        """
        Calculate SHAP-style attribution of drift to individual features.

        Uses a combination of:
        - KS test statistics for distribution comparison
        - Mean shift analysis
        - Variance ratio analysis

        Args:
            baseline_data: Baseline feature distributions
            current_data: Current feature distributions
            feature_names: Features to analyze

        Returns:
            List of FeatureAttribution sorted by contribution
        """
        if feature_names is None:
            feature_names = list(set(baseline_data.keys()) & set(current_data.keys()))

        attributions = []
        total_ks_sum = 0.0

        # First pass: calculate raw KS statistics
        raw_stats = []
        for feature in feature_names:
            baseline = baseline_data.get(feature, np.array([]))
            current = current_data.get(feature, np.array([]))

            if len(baseline) == 0 or len(current) == 0:
                continue

            # Clean data
            baseline = baseline[~np.isnan(baseline)]
            current = current[~np.isnan(current)]

            if len(baseline) == 0 or len(current) == 0:
                continue

            # KS test
            ks_result = self.drift_metrics.kolmogorov_smirnov_test(
                baseline, current, feature
            )

            # Mean shift (standardized)
            baseline_std = np.std(baseline)
            if baseline_std > 0:
                mean_shift = (np.mean(current) - np.mean(baseline)) / baseline_std
            else:
                mean_shift = 0.0

            # Variance ratio
            current_var = np.var(current)
            baseline_var = np.var(baseline)
            if baseline_var > 0:
                variance_ratio = current_var / baseline_var
            else:
                variance_ratio = 1.0

            # Drift direction
            if abs(mean_shift) > 0.5:
                direction = "increase" if mean_shift > 0 else "decrease"
            elif abs(variance_ratio - 1.0) > 0.5:
                direction = "variance_change"
            else:
                direction = "stable"

            raw_stats.append({
                "feature": feature,
                "ks_statistic": ks_result.value,
                "p_value": ks_result.p_value,
                "severity": ks_result.severity,
                "mean_shift": mean_shift,
                "variance_ratio": variance_ratio,
                "direction": direction,
            })

            total_ks_sum += ks_result.value

        # Second pass: normalize to get contribution scores
        for stat in raw_stats:
            if total_ks_sum > 0:
                contribution = stat["ks_statistic"] / total_ks_sum
            else:
                contribution = 0.0

            attributions.append(FeatureAttribution(
                feature_name=stat["feature"],
                contribution_score=contribution,
                ks_statistic=stat["ks_statistic"],
                p_value=stat["p_value"],
                mean_shift=stat["mean_shift"],
                variance_ratio=stat["variance_ratio"],
                severity=stat["severity"],
                drift_direction=stat["direction"],
            ))

        return attributions

    def detect_gradual_drift(
        self,
        historical_windows: List[np.ndarray],
        window_feature_names: Optional[List[str]] = None,
    ) -> GradualDriftResult:
        """
        Detect slow drift that individual tests miss using ADWIN algorithm.

        Args:
            historical_windows: List of time-ordered data arrays
            window_feature_names: Optional names for each window's feature

        Returns:
            GradualDriftResult with drift type and characteristics
        """
        if not historical_windows or len(historical_windows) == 0:
            return GradualDriftResult(
                is_drifting=False,
                drift_type=DriftType.UNKNOWN,
                drift_point_indices=[],
                confidence=0.0,
                window_sizes=[],
                mean_trend=0.0,
                variance_trend=0.0,
                detection_delay=0,
            )

        # Use first window for ADWIN analysis
        data = historical_windows[0]
        if len(data) == 0:
            return GradualDriftResult(
                is_drifting=False,
                drift_type=DriftType.UNKNOWN,
                drift_point_indices=[],
                confidence=0.0,
                window_sizes=[],
                mean_trend=0.0,
                variance_trend=0.0,
                detection_delay=0,
            )

        # Initialize or get ADWIN detector
        feature_key = window_feature_names[0] if window_feature_names else "default"
        if feature_key not in self.adwin_detectors:
            self.adwin_detectors[feature_key] = ADWIN(delta=self.adwin_delta)

        detector = self.adwin_detectors[feature_key]
        detector.reset()

        # Process data through ADWIN
        for value in data:
            if np.isfinite(value):
                detector.add_element(float(value))

        # Calculate trends
        mean_trend = self._calculate_trend(data, metric="mean")
        variance_trend = self._calculate_trend(data, metric="variance")

        # Determine drift type based on patterns
        drift_type = DriftType.UNKNOWN
        if len(detector.drift_points) > 0:
            drift_count = len(detector.drift_points)
            if drift_count == 1:
                drift_type = DriftType.SUDDEN
            elif drift_count >= 3 and self._is_periodic(detector.drift_points):
                drift_type = DriftType.RECURRING
            elif abs(mean_trend) > 0.01 or abs(variance_trend) > 0.01:
                drift_type = DriftType.GRADUAL
            else:
                drift_type = DriftType.INCREMENTAL

        # Calculate confidence based on detection consistency
        confidence = 0.0
        if len(detector.drift_points) > 0:
            confidence = min(1.0, len(detector.drift_points) / 3.0)
            if drift_type == DriftType.SUDDEN:
                confidence = max(0.8, confidence)

        # Calculate detection delay (samples from first drift to detection)
        detection_delay = 0
        if detector.drift_points:
            detection_delay = detector.drift_points[0]

        return GradualDriftResult(
            is_drifting=len(detector.drift_points) > 0,
            drift_type=drift_type,
            drift_point_indices=detector.drift_points,
            confidence=confidence,
            window_sizes=detector.window_sizes[-100:],  # Last 100 window sizes
            mean_trend=mean_trend,
            variance_trend=variance_trend,
            detection_delay=detection_delay,
        )

    def generate_remediation(
        self,
        root_cause: RootCauseReport,
    ) -> List[Recommendation]:
        """
        Generate actionable recommendations based on drift cause.

        Args:
            root_cause: RootCauseReport from analysis

        Returns:
            List of prioritized recommendations
        """
        recommendations = []

        if not root_cause.drift_detected:
            recommendations.append(Recommendation(
                priority=RemediationPriority.INFORMATIONAL,
                category="monitoring",
                title="Continue Normal Monitoring",
                description="No significant drift detected. Continue standard monitoring.",
                affected_features=[],
                estimated_impact="low",
                automation_possible=True,
                action_items=["Review monitoring thresholds periodically"],
            ))
            return recommendations

        # High severity features
        high_severity_features = [
            a.feature_name for a in root_cause.feature_attributions
            if a.severity == "high"
        ]

        # Medium severity features
        medium_severity_features = [
            a.feature_name for a in root_cause.feature_attributions
            if a.severity == "medium"
        ]

        # Critical: Multiple high-severity drifting features
        if len(high_severity_features) >= 3:
            recommendations.append(Recommendation(
                priority=RemediationPriority.CRITICAL,
                category="retrain",
                title="Immediate Model Retraining Required",
                description=f"{len(high_severity_features)} features show high-severity drift. "
                           "Model predictions may be significantly degraded.",
                affected_features=high_severity_features,
                estimated_impact="high",
                automation_possible=True,
                action_items=[
                    "Trigger automated retraining pipeline",
                    "Collect recent production data for training",
                    "Validate model performance on holdout set",
                    "Deploy new model with canary release",
                ],
            ))

        # High: Significant drift in key features
        elif len(high_severity_features) >= 1:
            recommendations.append(Recommendation(
                priority=RemediationPriority.HIGH,
                category="investigation",
                title="Investigate High-Drift Features",
                description=f"Features {', '.join(high_severity_features[:3])} show significant drift. "
                           "Investigate root cause before retraining.",
                affected_features=high_severity_features,
                estimated_impact="high",
                automation_possible=False,
                action_items=[
                    f"Review data pipeline for feature: {high_severity_features[0]}",
                    "Check for upstream data source changes",
                    "Validate feature extraction logic",
                    "Consider feature-specific retraining",
                ],
            ))

        # Gradual drift requires different handling
        if root_cause.gradual_drift_result and root_cause.gradual_drift_result.is_drifting:
            if root_cause.gradual_drift_result.drift_type == DriftType.GRADUAL:
                recommendations.append(Recommendation(
                    priority=RemediationPriority.MEDIUM,
                    category="monitoring",
                    title="Address Gradual Distribution Shift",
                    description="Data distribution is slowly shifting over time. "
                               "Consider implementing continuous learning.",
                    affected_features=root_cause.top_contributing_features,
                    estimated_impact="medium",
                    automation_possible=True,
                    action_items=[
                        "Implement incremental/online learning",
                        "Schedule regular baseline updates",
                        "Set up automated drift monitoring alerts",
                        "Consider sliding window retraining",
                    ],
                ))
            elif root_cause.gradual_drift_result.drift_type == DriftType.RECURRING:
                recommendations.append(Recommendation(
                    priority=RemediationPriority.MEDIUM,
                    category="monitoring",
                    title="Handle Recurring Drift Pattern",
                    description="Drift shows periodic pattern (seasonality, cycles). "
                               "Adjust monitoring to account for expected variation.",
                    affected_features=root_cause.top_contributing_features,
                    estimated_impact="medium",
                    automation_possible=True,
                    action_items=[
                        "Analyze drift periodicity",
                        "Create time-aware baseline comparisons",
                        "Implement seasonal adjustment",
                        "Consider separate models for different periods",
                    ],
                ))

        # Medium severity drift
        if len(medium_severity_features) >= 2:
            recommendations.append(Recommendation(
                priority=RemediationPriority.MEDIUM,
                category="threshold",
                title="Review Detection Thresholds",
                description=f"{len(medium_severity_features)} features show moderate drift. "
                           "Consider adjusting model decision thresholds.",
                affected_features=medium_severity_features,
                estimated_impact="medium",
                automation_possible=True,
                action_items=[
                    "Analyze confidence score distributions",
                    "Review and adjust decision thresholds",
                    "Update baseline statistics",
                    "Schedule retraining if drift persists",
                ],
            ))

        # Variance-related drift
        variance_drift_features = [
            a.feature_name for a in root_cause.feature_attributions
            if a.drift_direction == "variance_change" and a.severity != "none"
        ]

        if variance_drift_features:
            recommendations.append(Recommendation(
                priority=RemediationPriority.MEDIUM,
                category="data_quality",
                title="Investigate Variance Changes",
                description="Feature variance has changed significantly, which may indicate "
                           "data quality issues or population shift.",
                affected_features=variance_drift_features,
                estimated_impact="medium",
                automation_possible=False,
                action_items=[
                    "Check for outliers in recent data",
                    "Validate data collection consistency",
                    "Review feature normalization",
                    "Consider robust scaling methods",
                ],
            ))

        # Historical drift pattern
        if root_cause.drift_trend == "increasing":
            recommendations.append(Recommendation(
                priority=RemediationPriority.HIGH,
                category="monitoring",
                title="Address Increasing Drift Trend",
                description="Drift frequency is increasing over time. "
                           "Model stability is degrading.",
                affected_features=root_cause.top_contributing_features,
                estimated_impact="high",
                automation_possible=False,
                action_items=[
                    "Review recent changes to data sources",
                    "Analyze drift acceleration rate",
                    "Consider shorter retraining intervals",
                    "Implement proactive drift prediction",
                ],
            ))

        # Sort by priority
        priority_order = {
            RemediationPriority.CRITICAL: 0,
            RemediationPriority.HIGH: 1,
            RemediationPriority.MEDIUM: 2,
            RemediationPriority.LOW: 3,
            RemediationPriority.INFORMATIONAL: 4,
        }
        recommendations.sort(key=lambda r: priority_order[r.priority])

        return recommendations

    def _determine_overall_severity(
        self,
        attributions: List[FeatureAttribution],
    ) -> str:
        """Determine overall severity from feature attributions."""
        if not attributions:
            return "none"

        high_count = sum(1 for a in attributions if a.severity == "high")
        medium_count = sum(1 for a in attributions if a.severity == "medium")
        low_count = sum(1 for a in attributions if a.severity == "low")

        if high_count >= 3 or (high_count >= 1 and medium_count >= 2):
            return "high"
        elif high_count >= 1 or medium_count >= 2:
            return "medium"
        elif medium_count >= 1 or low_count >= 2:
            return "low"
        else:
            return "none"

    def _classify_drift_type(
        self,
        attributions: List[FeatureAttribution],
        current_data: Dict[str, np.ndarray],
        feature_names: List[str],
    ) -> DriftType:
        """Classify the type of drift based on patterns."""
        if not attributions or all(a.severity == "none" for a in attributions):
            return DriftType.UNKNOWN

        # Check if drift is concentrated in few features (sudden) or spread (gradual)
        significant = [a for a in attributions if a.contribution_score >= 0.2]

        if len(significant) <= 2:
            return DriftType.SUDDEN
        elif len(significant) >= len(attributions) * 0.5:
            return DriftType.GRADUAL
        else:
            return DriftType.INCREMENTAL

    def _calculate_trend(self, data: np.ndarray, metric: str = "mean") -> float:
        """Calculate trend (slope) of a metric over time."""
        if len(data) < 10:
            return 0.0

        # Use rolling windows
        window_size = max(10, len(data) // 10)
        values = []

        for i in range(0, len(data) - window_size, window_size):
            window = data[i:i + window_size]
            if metric == "mean":
                values.append(np.mean(window))
            elif metric == "variance":
                values.append(np.var(window))

        if len(values) < 2:
            return 0.0

        # Linear regression slope
        x = np.arange(len(values))
        slope, _, _, _, _ = stats.linregress(x, values)

        return float(slope)

    def _is_periodic(self, drift_points: List[int], tolerance: float = 0.3) -> bool:
        """Check if drift points show periodic pattern."""
        if len(drift_points) < 3:
            return False

        intervals = np.diff(drift_points)
        if len(intervals) < 2:
            return False

        mean_interval = np.mean(intervals)
        if mean_interval == 0:
            return False

        cv = np.std(intervals) / mean_interval  # Coefficient of variation
        return cv < tolerance

    def _days_since_last_drift(self) -> Optional[int]:
        """Calculate days since last drift was detected."""
        for entry in reversed(self.drift_history):
            if entry.get("drift_detected"):
                try:
                    last_drift = datetime.fromisoformat(entry["timestamp"])
                    return (datetime.now() - last_drift).days
                except (ValueError, KeyError):
                    pass
        return None

    def _calculate_drift_trend(self) -> str:
        """Calculate whether drift frequency is increasing/decreasing."""
        if len(self.drift_history) < 10:
            return "stable"

        # Count drifts in first half vs second half
        history_list = list(self.drift_history)
        mid = len(history_list) // 2

        first_half_drifts = sum(1 for h in history_list[:mid] if h.get("drift_detected"))
        second_half_drifts = sum(1 for h in history_list[mid:] if h.get("drift_detected"))

        if second_half_drifts > first_half_drifts * 1.5:
            return "increasing"
        elif first_half_drifts > second_half_drifts * 1.5:
            return "decreasing"
        else:
            return "stable"

    def _generate_summary(self, report: RootCauseReport) -> str:
        """Generate human-readable summary of the analysis."""
        if not report.drift_detected:
            return "No significant drift detected. Model performance should be stable."

        parts = []

        # Feature summary
        if report.features_drifting > 0:
            parts.append(
                f"{report.features_drifting} of {report.total_features_analyzed} features "
                f"show {report.overall_severity} severity drift."
            )

        # Top contributors
        if report.top_contributing_features:
            parts.append(
                f"Primary contributors: {', '.join(report.top_contributing_features[:3])}."
            )

        # Drift type
        if report.drift_type != DriftType.UNKNOWN:
            type_descriptions = {
                DriftType.SUDDEN: "Drift appears sudden/abrupt",
                DriftType.GRADUAL: "Drift is gradual over time",
                DriftType.INCREMENTAL: "Small incremental changes accumulating",
                DriftType.RECURRING: "Periodic drift pattern detected",
            }
            parts.append(type_descriptions.get(report.drift_type, ""))

        # Historical context
        if report.historical_drift_count > 0:
            parts.append(
                f"This is drift #{report.historical_drift_count + 1} in the monitoring window."
            )

        # Top recommendation
        if report.recommendations:
            top_rec = report.recommendations[0]
            parts.append(f"Recommended action: {top_rec.title}.")

        return " ".join(parts)

    def _calculate_confidence(self, report: RootCauseReport) -> float:
        """Calculate confidence score for the analysis."""
        confidence = 0.5  # Base confidence

        # More features analyzed = higher confidence
        if report.total_features_analyzed >= 10:
            confidence += 0.1
        elif report.total_features_analyzed >= 5:
            confidence += 0.05

        # Consistent severity = higher confidence
        severities = [a.severity for a in report.feature_attributions]
        if len(set(severities)) <= 2:
            confidence += 0.1

        # ADWIN confirmation = higher confidence
        if report.gradual_drift_result and report.gradual_drift_result.is_drifting:
            confidence += 0.15

        # Historical pattern = higher confidence
        if report.historical_drift_count >= 3:
            confidence += 0.1

        return min(1.0, confidence)


# Singleton instance
_drift_root_cause_analyzer: Optional[DriftRootCauseAnalyzer] = None


def get_drift_root_cause_analyzer() -> DriftRootCauseAnalyzer:
    """Get or create the singleton analyzer instance."""
    global _drift_root_cause_analyzer
    if _drift_root_cause_analyzer is None:
        _drift_root_cause_analyzer = DriftRootCauseAnalyzer()
    return _drift_root_cause_analyzer
