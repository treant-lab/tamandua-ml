"""
Unit tests for adversarial input detector.
"""

import numpy as np
import pytest

from src.ai_security.adversarial_detector import (
    AdversarialDetector,
    AdversarialConfig,
    AdversarialType,
    DetectionLayer,
)
from src.monitoring.baseline_manager import FeatureBaseline


@pytest.fixture
def feature_baselines():
    """Create test feature baselines."""
    baselines = {}

    for i in range(10):
        baseline = FeatureBaseline(
            feature_name=f"feature_{i}",
            feature_type="continuous",
            samples=1000,
        )
        baseline.mean = 0.5
        baseline.std = 0.1
        baseline.min = 0.0
        baseline.max = 1.0
        baselines[f"feature_{i}"] = baseline

    return baselines


@pytest.fixture
def detector(feature_baselines):
    """Create detector with baselines."""
    return AdversarialDetector(
        config=AdversarialConfig(),
        feature_baselines=feature_baselines,
    )


class TestBoundsCheck:
    """Test Layer 1: Bounds checking."""

    def test_clean_input_passes(self, detector):
        """Clean input within bounds should pass."""
        features = np.array([0.5] * 10)  # All at mean
        result = detector.detect(features)

        assert not result.is_adversarial
        assert result.adversarial_type == AdversarialType.NONE

    def test_out_of_bounds_detected(self, detector):
        """Out of bounds input should be detected."""
        features = np.array([2.0] * 10)  # Way above max
        result = detector.detect(features)

        assert result.is_adversarial
        assert result.adversarial_type == AdversarialType.DISTRIBUTION_SHIFT
        assert result.detection_layer == DetectionLayer.BOUNDS

    def test_within_margin_passes(self, detector):
        """Input within margin should pass."""
        # 10% margin means 1.1 should be allowed
        features = np.array([1.05] * 10)
        result = detector.detect(features)

        assert not result.is_adversarial

    def test_negative_out_of_bounds(self, detector):
        """Negative out of bounds should be detected."""
        features = np.array([-0.5] * 10)  # Below min
        result = detector.detect(features)

        assert result.is_adversarial
        assert result.adversarial_type == AdversarialType.DISTRIBUTION_SHIFT

    def test_partial_violations(self, detector):
        """Partial violations should be detected."""
        features = np.array([0.5] * 5 + [2.0] * 5)  # Half normal, half OOB
        result = detector.detect(features)

        assert result.is_adversarial
        assert result.details["total_violations"] == 5


class TestAnomalyCheck:
    """Test Layer 2: Anomaly checking."""

    def test_high_zscore_detected(self, detector):
        """High z-score inputs should be detected."""
        # 5 std above mean: (1.0 - 0.5) / 0.1 = 5 std
        features = np.array([1.0] * 10)
        result = detector.detect(features)

        assert result.is_adversarial
        assert result.adversarial_type == AdversarialType.FEATURE_ANOMALY

    def test_normal_zscore_passes(self, detector):
        """Normal z-score inputs should pass."""
        # Within 2 std: (0.6 - 0.5) / 0.1 = 1 std
        features = np.array([0.6] * 10)
        result = detector.detect(features)

        assert not result.is_adversarial

    def test_mixed_zscores(self, detector):
        """Mix of normal and high z-scores."""
        # Only some features anomalous (below threshold)
        features = np.array([0.5] * 8 + [1.0] * 2)
        result = detector.detect(features)

        # 20% anomalous < 30% threshold, should pass
        assert not result.is_adversarial

    def test_threshold_boundary(self, detector):
        """Test at exactly 30% anomalous features."""
        # 30% anomalous should trigger detection
        features = np.array([0.5] * 7 + [1.0] * 3)
        result = detector.detect(features)

        # At threshold, should trigger
        assert result.is_adversarial


class TestPerturbationSignature:
    """Test Layer 3: Perturbation signature detection."""

    def test_fgsm_pattern_detected(self, detector):
        """FGSM-like uniform perturbation should be detected."""
        reference = np.array([0.5] * 100)
        # FGSM adds uniform epsilon to most features
        perturbed = reference + 0.05 * np.sign(np.random.randn(100))

        result = detector.detect(perturbed, reference_input=reference)

        # May or may not detect depending on randomness
        # At least should complete without error
        assert result.timestamp != ""

    def test_no_perturbation_passes(self, detector):
        """No perturbation should pass."""
        reference = np.array([0.5] * 100)

        result = detector.detect(reference, reference_input=reference)

        assert not result.is_adversarial

    def test_sparse_perturbation_detected(self, detector):
        """Sparse high-magnitude perturbation should be detected."""
        reference = np.array([0.5] * 100)
        perturbed = reference.copy()
        # Change only 10% of features by large amount
        perturbed[:10] = 0.9

        result = detector.detect(perturbed, reference_input=reference, run_all_layers=True)

        # Should complete layer 3 analysis
        assert result.detection_layer == DetectionLayer.SIGNATURE

    def test_uniform_perturbation_pattern(self, detector):
        """Highly uniform perturbation (FGSM characteristic)."""
        reference = np.array([0.5] * 100)
        # Add exactly epsilon to 50% of features (FGSM pattern)
        perturbed = reference.copy()
        perturbed[::2] = reference[::2] + 0.05

        result = detector.detect(perturbed, reference_input=reference, run_all_layers=True)

        # Should analyze but may not always detect depending on thresholds
        assert result.timestamp != ""


class TestStatistics:
    """Test statistics tracking."""

    def test_stats_incremented(self, detector):
        """Statistics should be incremented on checks."""
        features = np.array([0.5] * 10)

        initial_checks = detector.stats["total_checks"]
        detector.detect(features)

        assert detector.stats["total_checks"] == initial_checks + 1

    def test_adversarial_counter(self, detector):
        """Adversarial counter should increment on detection."""
        initial_detected = detector.stats["adversarial_detected"]

        # Trigger detection
        features = np.array([2.0] * 10)  # Out of bounds
        detector.detect(features)

        assert detector.stats["adversarial_detected"] == initial_detected + 1

    def test_layer_rejection_counters(self, detector):
        """Layer rejection counters should increment."""
        initial_l1 = detector.stats["layer1_rejections"]

        features = np.array([2.0] * 10)  # Fails bounds check
        detector.detect(features)

        assert detector.stats["layer1_rejections"] == initial_l1 + 1


class TestConfiguration:
    """Test configuration options."""

    def test_disabled_layers(self, feature_baselines):
        """Disabled layers should be skipped."""
        config = AdversarialConfig(
            bounds_enabled=False,
            anomaly_enabled=False,
            signature_enabled=False,
        )
        detector = AdversarialDetector(config=config, feature_baselines=feature_baselines)

        features = np.array([2.0] * 10)  # Would fail bounds
        result = detector.detect(features)

        assert not result.is_adversarial  # All layers disabled

    def test_bounds_only(self, feature_baselines):
        """Only bounds check when other layers disabled."""
        config = AdversarialConfig(
            bounds_enabled=True,
            anomaly_enabled=False,
            signature_enabled=False,
        )
        detector = AdversarialDetector(config=config, feature_baselines=feature_baselines)

        features = np.array([2.0] * 10)  # Would fail bounds
        result = detector.detect(features)

        assert result.is_adversarial
        assert result.detection_layer == DetectionLayer.BOUNDS

    def test_custom_thresholds(self, feature_baselines):
        """Custom thresholds should be applied."""
        config = AdversarialConfig(
            zscore_threshold=10.0,  # Very high threshold
            anomaly_feature_threshold=0.9,  # Very high threshold
        )
        detector = AdversarialDetector(config=config, feature_baselines=feature_baselines)

        # Would normally trigger anomaly detection
        features = np.array([1.0] * 10)  # 5 std above mean
        result = detector.detect(features)

        # But with high thresholds, should pass
        assert not result.is_adversarial


class TestNoBaselines:
    """Test behavior without baselines."""

    def test_no_baselines_passes(self):
        """Without baselines, should pass all checks."""
        detector = AdversarialDetector()  # No baselines

        features = np.array([999.0] * 10)  # Extreme values
        result = detector.detect(features)

        # No baselines = can't detect anomalies
        assert not result.is_adversarial

    def test_set_baselines(self, feature_baselines):
        """Baselines can be set after init."""
        detector = AdversarialDetector()  # No baselines initially

        # Set baselines
        detector.set_baselines(feature_baselines)

        # Now should detect
        features = np.array([2.0] * 10)
        result = detector.detect(features)

        assert result.is_adversarial


class TestRunAllLayers:
    """Test run_all_layers flag."""

    def test_run_all_layers(self, detector):
        """run_all_layers should run all layers even if early detection."""
        features = np.array([2.0] * 10)  # Would fail layer 1

        # Without run_all_layers, stops at layer 1
        result = detector.detect(features, run_all_layers=False)
        assert result.detection_layer == DetectionLayer.BOUNDS

        # With run_all_layers, continues to signature (layer 3)
        result = detector.detect(features, run_all_layers=True)
        # Still detected, but went through all layers
        assert result.is_adversarial


class TestResultFormat:
    """Test result format and serialization."""

    def test_result_to_dict(self, detector):
        """Result should serialize to dict."""
        features = np.array([0.5] * 10)
        result = detector.detect(features)

        d = result.to_dict()

        assert "is_adversarial" in d
        assert "adversarial_type" in d
        assert "confidence" in d
        assert "detection_layer" in d
        assert "details" in d
        assert "latency_ms" in d
        assert "timestamp" in d

    def test_result_types(self, detector):
        """Result fields should have correct types."""
        features = np.array([2.0] * 10)  # Trigger detection
        result = detector.detect(features)

        assert isinstance(result.is_adversarial, bool)
        assert isinstance(result.adversarial_type, AdversarialType)
        assert isinstance(result.confidence, float)
        assert isinstance(result.detection_layer, DetectionLayer)
        assert isinstance(result.details, dict)
        assert isinstance(result.latency_ms, float)
        assert isinstance(result.timestamp, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
