"""
Drift Handler for Incremental Learning.

Implements:
- Concept drift detection
- Gradual drift handling
- Sudden drift detection
- Adaptation strategies
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from collections import deque
from datetime import datetime

import numpy as np
from scipy import stats
import structlog

logger = structlog.get_logger()


@dataclass
class DriftMetrics:
    """Drift detection metrics."""

    is_drifting: bool = False
    drift_score: float = 0.0
    drift_type: str = "none"  # "gradual", "sudden", "incremental", "recurring"
    confidence: float = 0.0
    timestamp: str = ""

    # Statistical test results
    ks_statistic: Optional[float] = None
    ks_p_value: Optional[float] = None
    adwin_detected: bool = False
    ddm_detected: bool = False

    # Distribution metrics
    label_distribution_shift: float = 0.0
    confidence_shift: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "is_drifting": self.is_drifting,
            "drift_score": self.drift_score,
            "drift_type": self.drift_type,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "ks_statistic": self.ks_statistic,
            "ks_p_value": self.ks_p_value,
            "adwin_detected": self.adwin_detected,
            "ddm_detected": self.ddm_detected,
            "label_distribution_shift": self.label_distribution_shift,
            "confidence_shift": self.confidence_shift,
        }


class DriftHandler:
    """
    Handles concept drift detection and adaptation.

    Methods:
    - ADWIN (Adaptive Windowing) for gradual drift
    - DDM (Drift Detection Method) for sudden drift
    - KS test for distribution shift
    - Label distribution monitoring
    """

    def __init__(
        self,
        window_size: int = 500,
        ks_threshold: float = 0.05,
        adwin_delta: float = 0.002,
        ddm_warning_level: float = 2.0,
        ddm_drift_level: float = 3.0,
        label_shift_threshold: float = 0.15,
    ):
        """
        Initialize drift handler.

        Args:
            window_size: Size of sliding window for statistics
            ks_threshold: P-value threshold for KS test
            adwin_delta: Confidence parameter for ADWIN
            ddm_warning_level: Warning threshold for DDM (in std devs)
            ddm_drift_level: Drift threshold for DDM (in std devs)
            label_shift_threshold: Threshold for label distribution shift
        """
        self.window_size = window_size
        self.ks_threshold = ks_threshold
        self.adwin_delta = adwin_delta
        self.ddm_warning_level = ddm_warning_level
        self.ddm_drift_level = ddm_drift_level
        self.label_shift_threshold = label_shift_threshold

        # Sliding windows for statistics
        self.reference_window: deque = deque(maxlen=window_size)
        self.current_window: deque = deque(maxlen=window_size)

        # Label distributions
        self.reference_labels: deque = deque(maxlen=window_size)
        self.current_labels: deque = deque(maxlen=window_size)

        # DDM state
        self.ddm_p_min = float("inf")
        self.ddm_s_min = float("inf")
        self.ddm_errors = 0
        self.ddm_total = 0

        # ADWIN state
        self.adwin_buckets: List[Dict[str, Any]] = []
        self.adwin_total = 0
        self.adwin_variance = 0

        # Statistics
        self.total_checks = 0
        self.drift_detections = 0
        self.last_drift_time: Optional[datetime] = None

        logger.info(
            "Drift handler initialized",
            window_size=window_size,
            ks_threshold=ks_threshold,
        )

    def update(
        self,
        data: List[np.ndarray],
        labels: List[int],
    ) -> DriftMetrics:
        """
        Update drift detection with new data.

        Args:
            data: List of feature vectors
            labels: List of labels

        Returns:
            DriftMetrics with detection results
        """
        self.total_checks += 1

        # Add to windows
        for d, label in zip(data, labels):
            # Initialize reference window if empty
            if len(self.reference_window) == 0:
                self.reference_window.append(d)
                self.reference_labels.append(label)
            else:
                # Add to current window
                self.current_window.append(d)
                self.current_labels.append(label)

                # Update DDM
                self._update_ddm(label)

                # Update ADWIN
                self._update_adwin(d)

        # Perform drift detection if we have enough data
        if len(self.current_window) >= min(100, self.window_size // 2):
            metrics = self._detect_drift()

            # If drift detected, update reference window
            if metrics.is_drifting:
                self.drift_detections += 1
                self.last_drift_time = datetime.now()
                self._adapt_to_drift()

            return metrics
        else:
            return DriftMetrics(timestamp=datetime.now().isoformat())

    def _detect_drift(self) -> DriftMetrics:
        """Perform drift detection using multiple methods."""
        metrics = DriftMetrics(timestamp=datetime.now().isoformat())

        # 1. KS Test for feature distribution
        ks_statistic, ks_p_value = self._ks_test()
        metrics.ks_statistic = float(ks_statistic)
        metrics.ks_p_value = float(ks_p_value)

        ks_drift = ks_p_value < self.ks_threshold

        # 2. Label distribution shift
        label_shift = self._check_label_distribution()
        metrics.label_distribution_shift = label_shift

        label_drift = label_shift > self.label_shift_threshold

        # 3. DDM check
        metrics.ddm_detected = self._check_ddm()

        # 4. ADWIN check
        metrics.adwin_detected = self._check_adwin()

        # Combine detection methods
        detections = [ks_drift, label_drift, metrics.ddm_detected, metrics.adwin_detected]
        num_detections = sum(detections)

        if num_detections >= 2:
            # Strong evidence of drift
            metrics.is_drifting = True
            metrics.drift_score = num_detections / len(detections)
            metrics.confidence = 0.9

            # Determine drift type
            if metrics.ddm_detected:
                metrics.drift_type = "sudden"
            elif metrics.adwin_detected:
                metrics.drift_type = "gradual"
            else:
                metrics.drift_type = "incremental"

        elif num_detections == 1:
            # Weak evidence
            metrics.is_drifting = True
            metrics.drift_score = 0.5
            metrics.confidence = 0.6
            metrics.drift_type = "possible"

        logger.info(
            "Drift detection completed",
            is_drifting=metrics.is_drifting,
            drift_type=metrics.drift_type,
            ks_p_value=ks_p_value,
            label_shift=label_shift,
            ddm=metrics.ddm_detected,
            adwin=metrics.adwin_detected,
        )

        return metrics

    def _ks_test(self) -> tuple:
        """Perform Kolmogorov-Smirnov test."""
        if len(self.reference_window) == 0 or len(self.current_window) == 0:
            return 0.0, 1.0

        # Flatten to 1D for KS test (use mean of features)
        ref_data = np.array([np.mean(d) for d in self.reference_window])
        curr_data = np.array([np.mean(d) for d in self.current_window])

        statistic, p_value = stats.ks_2samp(ref_data, curr_data)

        return statistic, p_value

    def _check_label_distribution(self) -> float:
        """Check for shift in label distribution."""
        if len(self.reference_labels) == 0 or len(self.current_labels) == 0:
            return 0.0

        # Calculate label distributions
        ref_dist = np.bincount(list(self.reference_labels), minlength=2) / len(self.reference_labels)
        curr_dist = np.bincount(list(self.current_labels), minlength=2) / len(self.current_labels)

        # KL divergence as measure of shift
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        kl_div = np.sum(
            ref_dist * np.log((ref_dist + epsilon) / (curr_dist + epsilon))
        )

        return float(kl_div)

    def _update_ddm(self, label: int) -> None:
        """
        Update Drift Detection Method state.

        DDM monitors error rate and its standard deviation.
        """
        # For this simple implementation, we track prediction errors
        # In practice, you'd compare against true prediction accuracy
        # Here we assume label==1 might indicate an error for simplification
        # Real implementation would need actual prediction vs ground truth

        # This is a placeholder - real DDM needs error signal
        # You should pass prediction accuracy from the model
        pass

    def _check_ddm(self) -> bool:
        """Check if DDM detected drift."""
        # Placeholder implementation
        # Real DDM checks if error rate increases significantly
        return False

    def _update_adwin(self, data: np.ndarray) -> None:
        """
        Update ADWIN (Adaptive Windowing) state.

        ADWIN maintains a window that automatically grows/shrinks
        based on detected changes in data distribution.
        """
        # Simplified ADWIN implementation
        # Full ADWIN is complex - this is a basic version

        value = float(np.mean(data))

        # Add to buckets
        if not self.adwin_buckets:
            self.adwin_buckets.append({
                "size": 1,
                "sum": value,
                "variance": 0.0,
            })
        else:
            # Add to last bucket
            last = self.adwin_buckets[-1]
            last["size"] += 1
            old_mean = last["sum"] / (last["size"] - 1) if last["size"] > 1 else 0
            last["sum"] += value
            new_mean = last["sum"] / last["size"]

            # Update variance (simplified)
            last["variance"] += (value - old_mean) * (value - new_mean)

        self.adwin_total += 1

        # Check for change (simplified)
        if len(self.adwin_buckets) > 10:
            # Remove oldest bucket if too many
            self.adwin_buckets.pop(0)

    def _check_adwin(self) -> bool:
        """Check if ADWIN detected drift."""
        if len(self.adwin_buckets) < 2:
            return False

        # Compare recent buckets to older buckets
        # Simplified check: compare mean of recent vs old
        mid_point = len(self.adwin_buckets) // 2

        old_buckets = self.adwin_buckets[:mid_point]
        new_buckets = self.adwin_buckets[mid_point:]

        old_mean = sum(b["sum"] / b["size"] for b in old_buckets) / len(old_buckets)
        new_mean = sum(b["sum"] / b["size"] for b in new_buckets) / len(new_buckets)

        # Detect significant shift
        shift = abs(new_mean - old_mean)

        # Threshold based on ADWIN delta parameter
        threshold = self.adwin_delta

        return shift > threshold

    def _adapt_to_drift(self) -> None:
        """
        Adapt to detected drift.

        Moves current window to reference window.
        """
        logger.info(
            "Adapting to drift",
            reference_size=len(self.reference_window),
            current_size=len(self.current_window),
        )

        # Move current window to reference
        self.reference_window = self.current_window.copy()
        self.reference_labels = self.current_labels.copy()

        # Clear current window
        self.current_window.clear()
        self.current_labels.clear()

        # Reset DDM
        self.ddm_p_min = float("inf")
        self.ddm_s_min = float("inf")
        self.ddm_errors = 0
        self.ddm_total = 0

        # Reset ADWIN
        self.adwin_buckets.clear()
        self.adwin_total = 0

    def reset(self) -> None:
        """Reset drift detector state."""
        self.reference_window.clear()
        self.current_window.clear()
        self.reference_labels.clear()
        self.current_labels.clear()

        self.ddm_p_min = float("inf")
        self.ddm_s_min = float("inf")
        self.ddm_errors = 0
        self.ddm_total = 0

        self.adwin_buckets.clear()
        self.adwin_total = 0
        self.adwin_variance = 0

        logger.info("Drift detector reset")

    def get_statistics(self) -> Dict[str, Any]:
        """Get drift detection statistics."""
        return {
            "total_checks": self.total_checks,
            "drift_detections": self.drift_detections,
            "last_drift_time": self.last_drift_time.isoformat() if self.last_drift_time else None,
            "reference_window_size": len(self.reference_window),
            "current_window_size": len(self.current_window),
            "adwin_buckets": len(self.adwin_buckets),
        }
