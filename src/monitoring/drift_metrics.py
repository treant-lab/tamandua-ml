"""
Statistical metrics for drift detection.

Implements:
- Kolmogorov-Smirnov test for distribution comparison
- Population Stability Index (PSI)
- Maximum Mean Discrepancy (MMD) for multivariate drift
- Jensen-Shannon divergence
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import stats
from scipy.spatial.distance import jensenshannon
import structlog

logger = structlog.get_logger()


@dataclass
class DriftResult:
    """Result of drift detection for a single feature or model metric."""

    feature_name: str
    metric_type: str  # "ks_test", "psi", "mmd", "js_divergence"
    value: float
    p_value: Optional[float] = None
    is_drifting: bool = False
    severity: str = "none"  # none, low, medium, high
    baseline_stats: Dict[str, float] = field(default_factory=dict)
    current_stats: Dict[str, float] = field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "feature_name": self.feature_name,
            "metric_type": self.metric_type,
            "value": self.value,
            "p_value": self.p_value,
            "is_drifting": self.is_drifting,
            "severity": self.severity,
            "baseline_stats": self.baseline_stats,
            "current_stats": self.current_stats,
            "timestamp": self.timestamp,
        }


class DriftMetrics:
    """
    Statistical metrics for detecting data and model drift.

    Provides various statistical tests and measures to detect distribution changes
    between baseline (training) data and production data.
    """

    def __init__(
        self,
        ks_threshold: float = 0.05,
        psi_threshold: float = 0.25,
        mmd_threshold: float = 0.1,
        js_threshold: float = 0.1,
    ):
        """
        Initialize drift metrics calculator.

        Args:
            ks_threshold: P-value threshold for KS test (default: 0.05)
            psi_threshold: PSI threshold for drift (0.1=low, 0.25=medium, >0.25=high)
            mmd_threshold: MMD threshold for multivariate drift
            js_threshold: Jensen-Shannon divergence threshold
        """
        self.ks_threshold = ks_threshold
        self.psi_threshold = psi_threshold
        self.mmd_threshold = mmd_threshold
        self.js_threshold = js_threshold

    def kolmogorov_smirnov_test(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        feature_name: str = "unknown",
    ) -> DriftResult:
        """
        Perform two-sample Kolmogorov-Smirnov test.

        The KS test measures the maximum distance between two cumulative
        distribution functions. Low p-values indicate significant drift.

        Args:
            baseline: Baseline distribution (training data)
            current: Current distribution (production data)
            feature_name: Name of the feature being tested

        Returns:
            DriftResult with KS statistic and p-value
        """
        # Remove NaN values
        baseline = baseline[~np.isnan(baseline)]
        current = current[~np.isnan(current)]

        if len(baseline) == 0 or len(current) == 0:
            logger.warning(
                "Empty arrays for KS test",
                feature=feature_name,
                baseline_size=len(baseline),
                current_size=len(current),
            )
            return DriftResult(
                feature_name=feature_name,
                metric_type="ks_test",
                value=0.0,
                p_value=1.0,
                is_drifting=False,
                severity="none",
            )

        # Perform KS test
        statistic, p_value = stats.ks_2samp(baseline, current)

        # Determine drift severity
        is_drifting = p_value < self.ks_threshold

        if p_value < 0.001:
            severity = "high"
        elif p_value < 0.01:
            severity = "medium"
        elif p_value < self.ks_threshold:
            severity = "low"
        else:
            severity = "none"

        # Calculate distribution statistics
        baseline_stats = {
            "mean": float(np.mean(baseline)),
            "std": float(np.std(baseline)),
            "median": float(np.median(baseline)),
            "min": float(np.min(baseline)),
            "max": float(np.max(baseline)),
        }

        current_stats = {
            "mean": float(np.mean(current)),
            "std": float(np.std(current)),
            "median": float(np.median(current)),
            "min": float(np.min(current)),
            "max": float(np.max(current)),
        }

        logger.debug(
            "KS test completed",
            feature=feature_name,
            statistic=statistic,
            p_value=p_value,
            is_drifting=is_drifting,
            severity=severity,
        )

        return DriftResult(
            feature_name=feature_name,
            metric_type="ks_test",
            value=float(statistic),
            p_value=float(p_value),
            is_drifting=is_drifting,
            severity=severity,
            baseline_stats=baseline_stats,
            current_stats=current_stats,
        )

    def population_stability_index(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        feature_name: str = "unknown",
        num_bins: int = 10,
    ) -> DriftResult:
        """
        Calculate Population Stability Index (PSI).

        PSI measures the shift in a population distribution by comparing
        the percentage of observations in each bin.

        PSI ranges:
        - < 0.1: No significant change
        - 0.1 - 0.25: Moderate change
        - > 0.25: Significant change (requires investigation)

        Args:
            baseline: Baseline distribution (training data)
            current: Current distribution (production data)
            feature_name: Name of the feature
            num_bins: Number of bins for discretization

        Returns:
            DriftResult with PSI value
        """
        # Remove NaN values
        baseline = baseline[~np.isnan(baseline)]
        current = current[~np.isnan(current)]

        if len(baseline) == 0 or len(current) == 0:
            logger.warning(
                "Empty arrays for PSI calculation",
                feature=feature_name,
                baseline_size=len(baseline),
                current_size=len(current),
            )
            return DriftResult(
                feature_name=feature_name,
                metric_type="psi",
                value=0.0,
                is_drifting=False,
                severity="none",
            )

        # Create bins based on baseline distribution
        min_val = min(baseline.min(), current.min())
        max_val = max(baseline.max(), current.max())

        # Handle edge case where all values are the same
        if min_val == max_val:
            return DriftResult(
                feature_name=feature_name,
                metric_type="psi",
                value=0.0,
                is_drifting=False,
                severity="none",
            )

        bins = np.linspace(min_val, max_val, num_bins + 1)

        # Calculate bin frequencies
        baseline_freq, _ = np.histogram(baseline, bins=bins)
        current_freq, _ = np.histogram(current, bins=bins)

        # Convert to percentages (add small constant to avoid division by zero)
        baseline_pct = (baseline_freq + 1e-6) / (baseline.shape[0] + num_bins * 1e-6)
        current_pct = (current_freq + 1e-6) / (current.shape[0] + num_bins * 1e-6)

        # Calculate PSI
        psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))

        # Determine drift severity
        if psi > 0.25:
            severity = "high"
            is_drifting = True
        elif psi > 0.1:
            severity = "medium"
            is_drifting = True
        elif psi > 0.05:
            severity = "low"
            is_drifting = False
        else:
            severity = "none"
            is_drifting = False

        # Apply threshold
        is_drifting = psi > self.psi_threshold

        logger.debug(
            "PSI calculated",
            feature=feature_name,
            psi=psi,
            is_drifting=is_drifting,
            severity=severity,
        )

        return DriftResult(
            feature_name=feature_name,
            metric_type="psi",
            value=float(psi),
            is_drifting=is_drifting,
            severity=severity,
            baseline_stats={
                "mean": float(np.mean(baseline)),
                "std": float(np.std(baseline)),
            },
            current_stats={
                "mean": float(np.mean(current)),
                "std": float(np.std(current)),
            },
        )

    def maximum_mean_discrepancy(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        feature_name: str = "unknown",
        kernel: str = "rbf",
        gamma: Optional[float] = None,
    ) -> DriftResult:
        """
        Calculate Maximum Mean Discrepancy (MMD).

        MMD measures the distance between two distributions in a
        reproducing kernel Hilbert space (RKHS). It's particularly
        useful for multivariate drift detection.

        Args:
            baseline: Baseline samples (shape: [n_samples, n_features])
            current: Current samples (shape: [m_samples, n_features])
            feature_name: Name of the feature/metric
            kernel: Kernel type ("rbf" or "linear")
            gamma: RBF kernel bandwidth (default: 1/n_features)

        Returns:
            DriftResult with MMD value
        """
        # Ensure 2D arrays
        if baseline.ndim == 1:
            baseline = baseline.reshape(-1, 1)
        if current.ndim == 1:
            current = current.reshape(-1, 1)

        # Remove rows with NaN
        baseline = baseline[~np.isnan(baseline).any(axis=1)]
        current = current[~np.isnan(current).any(axis=1)]

        if len(baseline) == 0 or len(current) == 0:
            logger.warning(
                "Empty arrays for MMD calculation",
                feature=feature_name,
                baseline_size=len(baseline),
                current_size=len(current),
            )
            return DriftResult(
                feature_name=feature_name,
                metric_type="mmd",
                value=0.0,
                is_drifting=False,
                severity="none",
            )

        n = baseline.shape[0]
        m = current.shape[0]

        if gamma is None:
            gamma = 1.0 / baseline.shape[1]

        def kernel_matrix(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
            """Calculate kernel matrix between X and Y."""
            if kernel == "rbf":
                # RBF (Gaussian) kernel
                XX = np.sum(X**2, axis=1).reshape(-1, 1)
                YY = np.sum(Y**2, axis=1).reshape(1, -1)
                XY = X @ Y.T
                dists = XX + YY - 2 * XY
                return np.exp(-gamma * dists)
            elif kernel == "linear":
                # Linear kernel
                return X @ Y.T
            else:
                raise ValueError(f"Unknown kernel: {kernel}")

        # Calculate kernel matrices
        K_XX = kernel_matrix(baseline, baseline)
        K_YY = kernel_matrix(current, current)
        K_XY = kernel_matrix(baseline, current)

        # Calculate MMD^2
        mmd_squared = (
            np.sum(K_XX) / (n * n)
            + np.sum(K_YY) / (m * m)
            - 2 * np.sum(K_XY) / (n * m)
        )

        # MMD is the square root (ensure non-negative)
        mmd = np.sqrt(max(0, mmd_squared))

        # Determine drift severity
        if mmd > self.mmd_threshold * 2:
            severity = "high"
            is_drifting = True
        elif mmd > self.mmd_threshold:
            severity = "medium"
            is_drifting = True
        elif mmd > self.mmd_threshold * 0.5:
            severity = "low"
            is_drifting = False
        else:
            severity = "none"
            is_drifting = False

        logger.debug(
            "MMD calculated",
            feature=feature_name,
            mmd=mmd,
            kernel=kernel,
            is_drifting=is_drifting,
            severity=severity,
        )

        return DriftResult(
            feature_name=feature_name,
            metric_type="mmd",
            value=float(mmd),
            is_drifting=is_drifting,
            severity=severity,
        )

    def jensen_shannon_divergence(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        feature_name: str = "unknown",
        num_bins: int = 20,
    ) -> DriftResult:
        """
        Calculate Jensen-Shannon divergence between distributions.

        JS divergence is a symmetric measure based on KL divergence.
        It's bounded between 0 (identical) and 1 (completely different).

        Args:
            baseline: Baseline distribution
            current: Current distribution
            feature_name: Name of the feature
            num_bins: Number of bins for discretization

        Returns:
            DriftResult with JS divergence
        """
        # Remove NaN values
        baseline = baseline[~np.isnan(baseline)]
        current = current[~np.isnan(current)]

        if len(baseline) == 0 or len(current) == 0:
            logger.warning(
                "Empty arrays for JS divergence",
                feature=feature_name,
                baseline_size=len(baseline),
                current_size=len(current),
            )
            return DriftResult(
                feature_name=feature_name,
                metric_type="js_divergence",
                value=0.0,
                is_drifting=False,
                severity="none",
            )

        # Create bins
        min_val = min(baseline.min(), current.min())
        max_val = max(baseline.max(), current.max())

        if min_val == max_val:
            return DriftResult(
                feature_name=feature_name,
                metric_type="js_divergence",
                value=0.0,
                is_drifting=False,
                severity="none",
            )

        bins = np.linspace(min_val, max_val, num_bins + 1)

        # Calculate histograms
        baseline_hist, _ = np.histogram(baseline, bins=bins, density=True)
        current_hist, _ = np.histogram(current, bins=bins, density=True)

        # Normalize to probability distributions
        baseline_hist = baseline_hist / (baseline_hist.sum() + 1e-10)
        current_hist = current_hist / (current_hist.sum() + 1e-10)

        # Calculate JS divergence
        js_div = jensenshannon(baseline_hist, current_hist)

        # Determine drift severity
        if js_div > self.js_threshold * 2:
            severity = "high"
            is_drifting = True
        elif js_div > self.js_threshold:
            severity = "medium"
            is_drifting = True
        elif js_div > self.js_threshold * 0.5:
            severity = "low"
            is_drifting = False
        else:
            severity = "none"
            is_drifting = False

        logger.debug(
            "JS divergence calculated",
            feature=feature_name,
            js_divergence=js_div,
            is_drifting=is_drifting,
            severity=severity,
        )

        return DriftResult(
            feature_name=feature_name,
            metric_type="js_divergence",
            value=float(js_div),
            is_drifting=is_drifting,
            severity=severity,
        )

    def wasserstein_distance(
        self,
        baseline: np.ndarray,
        current: np.ndarray,
        feature_name: str = "unknown",
    ) -> DriftResult:
        """
        Calculate 1-Wasserstein distance (Earth Mover's Distance).

        The Wasserstein distance measures the minimum "cost" of transforming
        one distribution into another.

        Args:
            baseline: Baseline distribution
            current: Current distribution
            feature_name: Name of the feature

        Returns:
            DriftResult with Wasserstein distance
        """
        # Remove NaN values
        baseline = baseline[~np.isnan(baseline)]
        current = current[~np.isnan(current)]

        if len(baseline) == 0 or len(current) == 0:
            return DriftResult(
                feature_name=feature_name,
                metric_type="wasserstein",
                value=0.0,
                is_drifting=False,
                severity="none",
            )

        # Calculate Wasserstein distance
        distance = stats.wasserstein_distance(baseline, current)

        # Normalize by baseline standard deviation for interpretability
        baseline_std = np.std(baseline)
        normalized_distance = distance / (baseline_std + 1e-10)

        # Determine drift severity based on normalized distance
        if normalized_distance > 1.0:
            severity = "high"
            is_drifting = True
        elif normalized_distance > 0.5:
            severity = "medium"
            is_drifting = True
        elif normalized_distance > 0.25:
            severity = "low"
            is_drifting = False
        else:
            severity = "none"
            is_drifting = False

        logger.debug(
            "Wasserstein distance calculated",
            feature=feature_name,
            distance=distance,
            normalized_distance=normalized_distance,
            is_drifting=is_drifting,
            severity=severity,
        )

        return DriftResult(
            feature_name=feature_name,
            metric_type="wasserstein",
            value=float(distance),
            is_drifting=is_drifting,
            severity=severity,
            baseline_stats={"std": float(baseline_std)},
            current_stats={"normalized_distance": float(normalized_distance)},
        )
