"""
Main drift detection system for production ML monitoring.

Integrates statistical tests, baseline management, and alerting to detect
data drift and model drift in production.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from prometheus_client import Counter, Gauge, Histogram
import structlog

from .drift_metrics import DriftMetrics, DriftResult
from .baseline_manager import BaselineManager, FeatureBaseline, ModelBaseline
from .alerts import AlertManager, AlertLevel, AlertType, DriftAlert

logger = structlog.get_logger()


# Prometheus metrics
drift_check_counter = Counter(
    "drift_check_total",
    "Total number of drift checks performed",
    ["check_type", "feature"],
)

drift_detected_counter = Counter(
    "drift_detected_total",
    "Total number of drift detections",
    ["check_type", "feature", "severity"],
)

drift_score_gauge = Gauge(
    "drift_score",
    "Current drift score",
    ["metric_type", "feature"],
)

drift_check_duration = Histogram(
    "drift_check_duration_seconds",
    "Duration of drift check operations",
    ["check_type"],
)

prediction_distribution_gauge = Gauge(
    "prediction_distribution",
    "Distribution of model predictions",
    ["label"],
)

confidence_distribution_gauge = Gauge(
    "confidence_distribution_percentile",
    "Confidence score percentiles",
    ["percentile"],
)


@dataclass
class ProductionSample:
    """A single production inference sample."""

    timestamp: str
    prediction: int
    confidence: float
    features: Optional[np.ndarray] = None
    sample_hash: Optional[str] = None
    true_label: Optional[int] = None  # If feedback available


@dataclass
class DriftReport:
    """Comprehensive drift detection report."""

    timestamp: str
    model_version: str
    period_start: str
    period_end: str
    samples_analyzed: int

    # Feature drift results
    feature_drift_results: List[DriftResult] = field(default_factory=list)
    features_drifting: int = 0

    # Model drift results
    prediction_drift: Optional[DriftResult] = None
    confidence_drift: Optional[DriftResult] = None

    # Performance metrics
    current_fpr: Optional[float] = None
    current_fnr: Optional[float] = None
    current_accuracy: Optional[float] = None

    baseline_fpr: Optional[float] = None
    baseline_fnr: Optional[float] = None
    baseline_accuracy: Optional[float] = None

    # Alerts generated
    alerts: List[DriftAlert] = field(default_factory=list)

    # Overall assessment
    overall_drift_detected: bool = False
    recommendation: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp,
            "model_version": self.model_version,
            "period_start": self.period_start,
            "period_end": self.period_end,
            "samples_analyzed": self.samples_analyzed,
            "feature_drift_results": [r.to_dict() for r in self.feature_drift_results],
            "features_drifting": self.features_drifting,
            "prediction_drift": self.prediction_drift.to_dict() if self.prediction_drift else None,
            "confidence_drift": self.confidence_drift.to_dict() if self.confidence_drift else None,
            "current_fpr": self.current_fpr,
            "current_fnr": self.current_fnr,
            "current_accuracy": self.current_accuracy,
            "baseline_fpr": self.baseline_fpr,
            "baseline_fnr": self.baseline_fnr,
            "baseline_accuracy": self.baseline_accuracy,
            "alerts": [a.to_dict() for a in self.alerts],
            "overall_drift_detected": self.overall_drift_detected,
            "recommendation": self.recommendation,
        }


class DriftDetector:
    """
    Production drift detection system.

    Monitors production data for:
    - Data drift (feature distribution changes)
    - Model drift (prediction distribution changes)
    - Performance drift (FP/FN rate changes)
    - Confidence score drift

    Integrates with Prometheus for metrics and alerting.
    """

    def __init__(
        self,
        baseline_manager: Optional[BaselineManager] = None,
        alert_manager: Optional[AlertManager] = None,
        drift_metrics: Optional[DriftMetrics] = None,
        model_version: str = "unknown",
        window_size: int = 1000,
        check_interval_seconds: int = 3600,
    ):
        """
        Initialize drift detector.

        Args:
            baseline_manager: Manager for baseline statistics
            alert_manager: Manager for alerts
            drift_metrics: Statistical drift metrics calculator
            model_version: Current model version
            window_size: Number of recent samples to keep for analysis
            check_interval_seconds: How often to run drift checks
        """
        self.baseline_manager = baseline_manager or BaselineManager()
        self.alert_manager = alert_manager or AlertManager()
        self.drift_metrics = drift_metrics or DriftMetrics()
        self.model_version = model_version
        self.window_size = window_size
        self.check_interval_seconds = check_interval_seconds

        # Production data buffer (sliding window)
        self.production_samples: deque = deque(maxlen=window_size)

        # Last check timestamp
        self.last_check_time: Optional[datetime] = None

        # Statistics
        self.stats = {
            "total_samples": 0,
            "total_checks": 0,
            "total_drift_detected": 0,
            "total_alerts": 0,
        }

    def add_production_sample(
        self,
        prediction: int,
        confidence: float,
        features: Optional[np.ndarray] = None,
        sample_hash: Optional[str] = None,
        true_label: Optional[int] = None,
    ) -> None:
        """
        Add a production inference sample to the monitoring buffer.

        Args:
            prediction: Model prediction (0 or 1)
            confidence: Prediction confidence (0-1)
            features: Optional feature vector
            sample_hash: Optional hash of the input
            true_label: Optional ground truth label (if available)
        """
        sample = ProductionSample(
            timestamp=datetime.now().isoformat(),
            prediction=prediction,
            confidence=confidence,
            features=features,
            sample_hash=sample_hash,
            true_label=true_label,
        )

        self.production_samples.append(sample)
        self.stats["total_samples"] += 1

        # Update Prometheus metrics
        prediction_distribution_gauge.labels(label=str(prediction)).inc()

        # Check if we should run drift detection
        if self._should_check_drift():
            self.check_drift()

    def _should_check_drift(self) -> bool:
        """Determine if drift check should be performed."""
        if len(self.production_samples) < 100:
            # Need minimum samples
            return False

        if self.last_check_time is None:
            return True

        elapsed = (datetime.now() - self.last_check_time).total_seconds()
        return elapsed >= self.check_interval_seconds

    def check_drift(
        self,
        feature_names: Optional[List[str]] = None,
        run_all_tests: bool = False,
    ) -> DriftReport:
        """
        Perform comprehensive drift detection.

        Args:
            feature_names: List of feature names to check (if features available)
            run_all_tests: Run all statistical tests (slower but comprehensive)

        Returns:
            DriftReport with all results
        """
        start_time = time.time()
        self.last_check_time = datetime.now()
        self.stats["total_checks"] += 1

        logger.info(
            "Starting drift check",
            model_version=self.model_version,
            samples=len(self.production_samples),
        )

        # Initialize report
        report = DriftReport(
            timestamp=datetime.now().isoformat(),
            model_version=self.model_version,
            period_start=self.production_samples[0].timestamp if self.production_samples else "",
            period_end=self.production_samples[-1].timestamp if self.production_samples else "",
            samples_analyzed=len(self.production_samples),
        )

        # Get model baseline
        model_baseline = self.baseline_manager.get_model_baseline(self.model_version)

        # Extract production data
        predictions = np.array([s.prediction for s in self.production_samples])
        confidences = np.array([s.confidence for s in self.production_samples])
        true_labels = np.array([
            s.true_label for s in self.production_samples if s.true_label is not None
        ]) if any(s.true_label is not None for s in self.production_samples) else None

        # 1. Check prediction drift
        with drift_check_duration.labels(check_type="prediction").time():
            if model_baseline and model_baseline.prediction_distribution is not None:
                report.prediction_drift = self._check_prediction_drift(
                    predictions, model_baseline
                )

                if report.prediction_drift.is_drifting:
                    alert = self.alert_manager.create_alert(
                        alert_type=AlertType.PREDICTION_DRIFT,
                        level=AlertLevel(report.prediction_drift.severity),
                        title="Prediction distribution has drifted",
                        message=f"Prediction distribution shows {report.prediction_drift.severity} drift "
                        f"({report.prediction_drift.metric_type}: {report.prediction_drift.value:.4f})",
                        metric_name=report.prediction_drift.metric_type,
                        metric_value=report.prediction_drift.value,
                        metadata=report.prediction_drift.to_dict(),
                    )
                    report.alerts.append(alert)

        # 2. Check confidence drift
        with drift_check_duration.labels(check_type="confidence").time():
            if model_baseline and model_baseline.confidence_distribution is not None:
                report.confidence_drift = self._check_confidence_drift(
                    confidences, model_baseline
                )

                if report.confidence_drift.is_drifting:
                    alert = self.alert_manager.create_alert(
                        alert_type=AlertType.CONFIDENCE_DRIFT,
                        level=AlertLevel(report.confidence_drift.severity),
                        title="Confidence distribution has drifted",
                        message=f"Confidence scores show {report.confidence_drift.severity} drift "
                        f"({report.confidence_drift.metric_type}: {report.confidence_drift.value:.4f})",
                        metric_name=report.confidence_drift.metric_type,
                        metric_value=report.confidence_drift.value,
                        metadata=report.confidence_drift.to_dict(),
                    )
                    report.alerts.append(alert)

        # 3. Check performance drift (if true labels available)
        if true_labels is not None and len(true_labels) > 50:
            with drift_check_duration.labels(check_type="performance").time():
                self._check_performance_drift(
                    predictions[:len(true_labels)],
                    true_labels,
                    model_baseline,
                    report,
                )

        # 4. Check feature drift (if features available)
        if feature_names:
            with drift_check_duration.labels(check_type="features").time():
                self._check_feature_drift(
                    feature_names, run_all_tests, report
                )

        # 5. Generate overall assessment
        report.overall_drift_detected = (
            report.features_drifting > 0
            or (report.prediction_drift and report.prediction_drift.is_drifting)
            or (report.confidence_drift and report.confidence_drift.is_drifting)
        )

        report.recommendation = self._generate_recommendation(report)

        # Update statistics
        if report.overall_drift_detected:
            self.stats["total_drift_detected"] += 1

        self.stats["total_alerts"] += len(report.alerts)

        # Update Prometheus metrics
        drift_check_counter.labels(
            check_type="comprehensive", feature="all"
        ).inc()

        if report.overall_drift_detected:
            drift_detected_counter.labels(
                check_type="comprehensive",
                feature="all",
                severity="any",
            ).inc()

        # Update confidence percentiles
        for p in [5, 25, 50, 75, 95]:
            percentile_value = np.percentile(confidences, p)
            confidence_distribution_gauge.labels(percentile=str(p)).set(percentile_value)

        duration = time.time() - start_time
        logger.info(
            "Drift check completed",
            duration_seconds=duration,
            drift_detected=report.overall_drift_detected,
            alerts=len(report.alerts),
            features_drifting=report.features_drifting,
        )

        return report

    def _check_prediction_drift(
        self,
        predictions: np.ndarray,
        baseline: ModelBaseline,
    ) -> DriftResult:
        """Check for drift in prediction distribution."""
        # Use KS test for prediction distribution
        result = self.drift_metrics.kolmogorov_smirnov_test(
            baseline.prediction_distribution,
            predictions,
            feature_name="predictions",
        )

        # Also check malicious ratio shift
        current_malicious_ratio = np.mean(predictions)
        ratio_shift = abs(current_malicious_ratio - baseline.malicious_ratio)

        if ratio_shift > 0.1:  # 10% shift in malicious ratio
            result.is_drifting = True
            if ratio_shift > 0.2:
                result.severity = "high"
            else:
                result.severity = "medium"

        result.current_stats["malicious_ratio"] = float(current_malicious_ratio)
        result.baseline_stats["malicious_ratio"] = float(baseline.malicious_ratio)

        # Update Prometheus metric
        drift_score_gauge.labels(
            metric_type="prediction_ks", feature="predictions"
        ).set(result.value)

        drift_check_counter.labels(
            check_type="prediction", feature="predictions"
        ).inc()

        if result.is_drifting:
            drift_detected_counter.labels(
                check_type="prediction",
                feature="predictions",
                severity=result.severity,
            ).inc()

        return result

    def _check_confidence_drift(
        self,
        confidences: np.ndarray,
        baseline: ModelBaseline,
    ) -> DriftResult:
        """Check for drift in confidence distribution."""
        # Use KS test for confidence distribution
        result = self.drift_metrics.kolmogorov_smirnov_test(
            baseline.confidence_distribution,
            confidences,
            feature_name="confidence",
        )

        # Update Prometheus metric
        drift_score_gauge.labels(
            metric_type="confidence_ks", feature="confidence"
        ).set(result.value)

        drift_check_counter.labels(
            check_type="confidence", feature="confidence"
        ).inc()

        if result.is_drifting:
            drift_detected_counter.labels(
                check_type="confidence",
                feature="confidence",
                severity=result.severity,
            ).inc()

        return result

    def _check_performance_drift(
        self,
        predictions: np.ndarray,
        true_labels: np.ndarray,
        baseline: Optional[ModelBaseline],
        report: DriftReport,
    ) -> None:
        """Check for performance drift."""
        # Calculate current metrics
        tn = np.sum((predictions == 0) & (true_labels == 0))
        fp = np.sum((predictions == 1) & (true_labels == 0))
        fn = np.sum((predictions == 0) & (true_labels == 1))
        tp = np.sum((predictions == 1) & (true_labels == 1))

        current_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        current_fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        current_accuracy = float((tp + tn) / len(predictions)) if len(predictions) > 0 else 0.0

        report.current_fpr = current_fpr
        report.current_fnr = current_fnr
        report.current_accuracy = current_accuracy

        if baseline:
            report.baseline_fpr = baseline.fpr
            report.baseline_fnr = baseline.fnr
            report.baseline_accuracy = baseline.accuracy

            # Check FPR
            if baseline.fpr is not None:
                alert = self.alert_manager.check_and_alert_performance(
                    "fpr", current_fpr, baseline.fpr
                )
                if alert:
                    report.alerts.append(alert)

            # Check FNR
            if baseline.fnr is not None:
                alert = self.alert_manager.check_and_alert_performance(
                    "fnr", current_fnr, baseline.fnr
                )
                if alert:
                    report.alerts.append(alert)

            # Check accuracy
            if baseline.accuracy is not None:
                alert = self.alert_manager.check_and_alert_performance(
                    "accuracy", current_accuracy, baseline.accuracy
                )
                if alert:
                    report.alerts.append(alert)

        # Update Prometheus metrics
        drift_score_gauge.labels(metric_type="fpr", feature="performance").set(current_fpr)
        drift_score_gauge.labels(metric_type="fnr", feature="performance").set(current_fnr)
        drift_score_gauge.labels(metric_type="accuracy", feature="performance").set(current_accuracy)

        drift_check_counter.labels(check_type="performance", feature="all").inc()

    def _check_feature_drift(
        self,
        feature_names: List[str],
        run_all_tests: bool,
        report: DriftReport,
    ) -> None:
        """Check for drift in individual features."""
        # Extract features from production samples
        features_list = [
            s.features for s in self.production_samples if s.features is not None
        ]

        if not features_list:
            logger.warning("No features available for drift detection")
            return

        production_features = np.array(features_list)

        for i, feature_name in enumerate(feature_names):
            if i >= production_features.shape[1]:
                continue

            baseline = self.baseline_manager.get_feature_baseline(feature_name)
            if baseline is None or baseline.distribution is None:
                continue

            current_data = production_features[:, i]

            # Run KS test
            ks_result = self.drift_metrics.kolmogorov_smirnov_test(
                baseline.distribution, current_data, feature_name
            )

            # Check for alert
            if ks_result.is_drifting:
                alert = self.alert_manager.check_and_alert_ks_test(
                    feature_name, ks_result.p_value, ks_result.value
                )
                if alert:
                    report.alerts.append(alert)

            report.feature_drift_results.append(ks_result)

            if ks_result.is_drifting:
                report.features_drifting += 1

            # Update Prometheus metrics
            drift_score_gauge.labels(
                metric_type="ks", feature=feature_name
            ).set(ks_result.value)

            drift_check_counter.labels(
                check_type="feature", feature=feature_name
            ).inc()

            if ks_result.is_drifting:
                drift_detected_counter.labels(
                    check_type="feature",
                    feature=feature_name,
                    severity=ks_result.severity,
                ).inc()

            # Run additional tests if requested
            if run_all_tests:
                # PSI
                psi_result = self.drift_metrics.population_stability_index(
                    baseline.distribution, current_data, feature_name
                )

                if psi_result.is_drifting:
                    alert = self.alert_manager.check_and_alert_psi(
                        feature_name, psi_result.value
                    )
                    if alert:
                        report.alerts.append(alert)

                report.feature_drift_results.append(psi_result)

                drift_score_gauge.labels(
                    metric_type="psi", feature=feature_name
                ).set(psi_result.value)

    def _generate_recommendation(self, report: DriftReport) -> str:
        """Generate recommendation based on drift report."""
        if not report.overall_drift_detected:
            return "No significant drift detected. Continue monitoring."

        recommendations = []

        if report.features_drifting > 0:
            recommendations.append(
                f"{report.features_drifting} feature(s) showing drift - investigate data sources"
            )

        if report.prediction_drift and report.prediction_drift.is_drifting:
            recommendations.append("Prediction distribution has shifted - consider retraining")

        if report.confidence_drift and report.confidence_drift.is_drifting:
            recommendations.append("Model confidence has changed - review decision thresholds")

        if report.current_fpr and report.baseline_fpr:
            if report.current_fpr > report.baseline_fpr * 1.5:
                recommendations.append("False positive rate elevated - review positive class threshold")

        if report.current_fnr and report.baseline_fnr:
            if report.current_fnr > report.baseline_fnr * 1.5:
                recommendations.append("False negative rate elevated - review negative class threshold")

        if len(recommendations) >= 3:
            return "CRITICAL: Multiple drift indicators detected. Recommend immediate retraining and model review."

        return " | ".join(recommendations) if recommendations else "Monitor situation closely."

    def get_statistics(self) -> Dict[str, Any]:
        """Get drift detector statistics."""
        return {
            **self.stats,
            "window_size": self.window_size,
            "current_buffer_size": len(self.production_samples),
            "last_check": self.last_check_time.isoformat() if self.last_check_time else None,
            "model_version": self.model_version,
        }
