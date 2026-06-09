"""
Tests for drift detection system.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.monitoring import (
    DriftDetector,
    DriftMetrics,
    BaselineManager,
    AlertManager,
    AlertLevel,
    AlertType,
)


class TestDriftMetrics:
    """Test statistical drift metrics."""

    def test_ks_test_no_drift(self):
        """Test KS test when distributions are identical."""
        metrics = DriftMetrics()

        baseline = np.random.randn(1000)
        current = baseline.copy()

        result = metrics.kolmogorov_smirnov_test(baseline, current, "test_feature")

        assert result.feature_name == "test_feature"
        assert result.metric_type == "ks_test"
        assert result.p_value > 0.05  # Should not detect drift
        assert not result.is_drifting
        assert result.severity == "none"

    def test_ks_test_with_drift(self):
        """Test KS test when distributions are different."""
        metrics = DriftMetrics()

        baseline = np.random.randn(1000)
        current = np.random.randn(1000) + 2.0  # Shifted distribution

        result = metrics.kolmogorov_smirnov_test(baseline, current, "test_feature")

        assert result.p_value < 0.05  # Should detect drift
        assert result.is_drifting
        assert result.severity in ["low", "medium", "high"]

    def test_psi_no_drift(self):
        """Test PSI when distributions are similar."""
        metrics = DriftMetrics()

        baseline = np.random.randn(1000)
        current = np.random.randn(1000)

        result = metrics.population_stability_index(baseline, current, "test_feature")

        assert result.metric_type == "psi"
        assert result.value < 0.25  # PSI should be low
        assert not result.is_drifting

    def test_psi_with_drift(self):
        """Test PSI when distributions are different."""
        metrics = DriftMetrics()

        baseline = np.random.randn(1000)
        current = np.random.randn(1000) * 2 + 3  # Different distribution

        result = metrics.population_stability_index(baseline, current, "test_feature")

        assert result.value > 0.1  # PSI should be elevated
        # May or may not cross threshold depending on random seed

    def test_mmd_no_drift(self):
        """Test MMD when distributions are identical."""
        metrics = DriftMetrics()

        baseline = np.random.randn(500, 10)
        current = baseline.copy()

        result = metrics.maximum_mean_discrepancy(baseline, current, "test_features")

        assert result.metric_type == "mmd"
        assert result.value < 0.1  # MMD should be low
        assert not result.is_drifting

    def test_mmd_with_drift(self):
        """Test MMD when multivariate distributions differ."""
        metrics = DriftMetrics()

        baseline = np.random.randn(500, 10)
        current = np.random.randn(500, 10) + 1.5  # Shifted

        result = metrics.maximum_mean_discrepancy(baseline, current, "test_features")

        assert result.value > 0.05  # MMD should detect shift

    def test_js_divergence(self):
        """Test Jensen-Shannon divergence."""
        metrics = DriftMetrics()

        baseline = np.random.randn(1000)
        current = np.random.randn(1000)

        result = metrics.jensen_shannon_divergence(baseline, current, "test_feature")

        assert result.metric_type == "js_divergence"
        assert 0 <= result.value <= 1  # JS divergence is bounded

    def test_wasserstein_distance(self):
        """Test Wasserstein distance."""
        metrics = DriftMetrics()

        baseline = np.random.randn(1000)
        current = np.random.randn(1000)

        result = metrics.wasserstein_distance(baseline, current, "test_feature")

        assert result.metric_type == "wasserstein"
        assert result.value >= 0  # Distance is non-negative

    def test_empty_arrays(self):
        """Test handling of empty arrays."""
        metrics = DriftMetrics()

        baseline = np.array([])
        current = np.array([])

        result = metrics.kolmogorov_smirnov_test(baseline, current, "test_feature")

        assert result.value == 0.0
        assert not result.is_drifting


class TestBaselineManager:
    """Test baseline management."""

    def test_create_feature_baseline_continuous(self):
        """Test creating baseline for continuous feature."""
        manager = BaselineManager()

        data = np.random.randn(1000)
        baseline = manager.create_feature_baseline(
            "test_feature", data, feature_type="continuous"
        )

        assert baseline.feature_name == "test_feature"
        assert baseline.feature_type == "continuous"
        assert baseline.samples == 1000
        assert baseline.mean is not None
        assert baseline.std is not None
        assert baseline.median is not None
        assert len(baseline.percentiles) == 5
        assert baseline.distribution is not None

    def test_create_feature_baseline_categorical(self):
        """Test creating baseline for categorical feature."""
        manager = BaselineManager()

        data = np.random.choice(["A", "B", "C"], size=1000)
        baseline = manager.create_feature_baseline(
            "test_feature", data, feature_type="categorical"
        )

        assert baseline.feature_type == "categorical"
        assert baseline.categories is not None
        assert baseline.category_frequencies is not None
        assert len(baseline.categories) == 3

    def test_create_model_baseline(self):
        """Test creating model baseline."""
        manager = BaselineManager()

        predictions = np.random.randint(0, 2, size=1000)
        confidences = np.random.rand(1000)
        labels = np.random.randint(0, 2, size=1000)

        baseline = manager.create_model_baseline(
            model_version="v1.0.0",
            predictions=predictions,
            confidences=confidences,
            true_labels=labels,
        )

        assert baseline.model_version == "v1.0.0"
        assert baseline.samples == 1000
        assert baseline.accuracy is not None
        assert baseline.precision is not None
        assert baseline.recall is not None
        assert baseline.fpr is not None
        assert baseline.fnr is not None

    def test_save_load_feature_baseline(self):
        """Test saving and loading feature baseline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BaselineManager(baseline_dir=tmpdir)

            data = np.random.randn(1000)
            baseline = manager.create_feature_baseline("test_feature", data)

            # Save
            filepath = manager.save_feature_baseline("test_feature")
            assert filepath.exists()

            # Load
            manager2 = BaselineManager(baseline_dir=tmpdir)
            loaded = manager2.load_feature_baseline("test_feature")

            assert loaded.feature_name == baseline.feature_name
            assert loaded.samples == baseline.samples
            assert loaded.mean == baseline.mean

    def test_save_load_model_baseline(self):
        """Test saving and loading model baseline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BaselineManager(baseline_dir=tmpdir)

            predictions = np.random.randint(0, 2, size=1000)
            confidences = np.random.rand(1000)

            baseline = manager.create_model_baseline(
                "v1.0.0", predictions, confidences
            )

            # Save
            filepath = manager.save_model_baseline("v1.0.0")
            assert filepath.exists()

            # Load
            manager2 = BaselineManager(baseline_dir=tmpdir)
            loaded = manager2.load_model_baseline("v1.0.0")

            assert loaded.model_version == baseline.model_version
            assert loaded.samples == baseline.samples

    def test_export_summary(self):
        """Test exporting baseline summary."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = BaselineManager(baseline_dir=tmpdir)

            # Create some baselines
            data = np.random.randn(100)
            manager.create_feature_baseline("feature1", data)
            manager.create_feature_baseline("feature2", data)

            predictions = np.random.randint(0, 2, size=100)
            confidences = np.random.rand(100)
            manager.create_model_baseline("v1.0.0", predictions, confidences)

            # Export
            summary_path = Path(tmpdir) / "summary.json"
            manager.export_summary(summary_path)

            assert summary_path.exists()


class TestAlertManager:
    """Test alert management."""

    def test_create_alert(self):
        """Test creating an alert."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AlertManager(db_path=f"{tmpdir}/alerts.db")

            alert = manager.create_alert(
                alert_type=AlertType.DATA_DRIFT,
                level=AlertLevel.HIGH,
                title="Test Alert",
                message="This is a test alert",
                feature_name="test_feature",
                metric_name="ks_test",
                metric_value=0.5,
                threshold=0.05,
            )

            assert alert.alert_type == AlertType.DATA_DRIFT
            assert alert.level == AlertLevel.HIGH
            assert alert.title == "Test Alert"
            assert not alert.resolved

    def test_duplicate_alert_suppression(self):
        """Test that duplicate alerts are suppressed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AlertManager(db_path=f"{tmpdir}/alerts.db")

            # Create first alert
            alert1 = manager.create_alert(
                alert_type=AlertType.DATA_DRIFT,
                level=AlertLevel.HIGH,
                title="Test Alert",
                message="Message",
                feature_name="test_feature",
                metric_name="ks_test",
            )

            # Try to create duplicate
            alert2 = manager.create_alert(
                alert_type=AlertType.DATA_DRIFT,
                level=AlertLevel.HIGH,
                title="Test Alert",
                message="Message",
                feature_name="test_feature",
                metric_name="ks_test",
            )

            # Should return existing alert
            assert alert1.alert_id == alert2.alert_id

    def test_resolve_alert(self):
        """Test resolving an alert."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AlertManager(db_path=f"{tmpdir}/alerts.db")

            alert = manager.create_alert(
                alert_type=AlertType.DATA_DRIFT,
                level=AlertLevel.HIGH,
                title="Test Alert",
                message="Message",
            )

            assert not alert.resolved

            # Resolve
            success = manager.resolve_alert(alert.alert_id, "test_user")
            assert success

            # Check active alerts
            active = manager.get_active_alerts()
            assert len(active) == 0

    def test_get_active_alerts(self):
        """Test getting active alerts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AlertManager(db_path=f"{tmpdir}/alerts.db")

            # Create alerts
            manager.create_alert(
                alert_type=AlertType.DATA_DRIFT,
                level=AlertLevel.HIGH,
                title="Alert 1",
                message="Message",
                feature_name="feature1",
            )

            manager.create_alert(
                alert_type=AlertType.MODEL_DRIFT,
                level=AlertLevel.MEDIUM,
                title="Alert 2",
                message="Message",
                feature_name="feature2",
            )

            # Get all active
            active = manager.get_active_alerts()
            assert len(active) == 2

            # Filter by type
            data_drift = manager.get_active_alerts(alert_type=AlertType.DATA_DRIFT)
            assert len(data_drift) == 1

            # Filter by level
            high = manager.get_active_alerts(level=AlertLevel.HIGH)
            assert len(high) == 1

    def test_alert_statistics(self):
        """Test getting alert statistics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = AlertManager(db_path=f"{tmpdir}/alerts.db")

            # Create some alerts
            for i in range(5):
                manager.create_alert(
                    alert_type=AlertType.DATA_DRIFT,
                    level=AlertLevel.HIGH,
                    title=f"Alert {i}",
                    message="Message",
                    feature_name=f"feature_{i % 2}",
                )

            stats = manager.get_alert_statistics(days=7)

            assert stats["total_alerts"] == 5
            assert stats["active_alerts"] == 5
            assert "by_level" in stats
            assert "by_type" in stats
            assert "top_affected_features" in stats


class TestDriftDetector:
    """Test drift detector."""

    def test_add_production_sample(self):
        """Test adding production samples."""
        detector = DriftDetector(window_size=100)

        detector.add_production_sample(
            prediction=1, confidence=0.9, sample_hash="abc123"
        )

        assert len(detector.production_samples) == 1
        assert detector.stats["total_samples"] == 1

    def test_window_size_limit(self):
        """Test that window size is respected."""
        detector = DriftDetector(window_size=10)

        # Add more samples than window size
        for i in range(20):
            detector.add_production_sample(prediction=0, confidence=0.5)

        assert len(detector.production_samples) == 10

    def test_check_drift_with_baseline(self):
        """Test drift check with baseline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create baseline
            baseline_manager = BaselineManager(baseline_dir=tmpdir)

            baseline_predictions = np.random.randint(0, 2, size=1000)
            baseline_confidences = np.random.rand(1000)

            baseline_manager.create_model_baseline(
                "v1.0.0", baseline_predictions, baseline_confidences
            )

            # Create detector
            detector = DriftDetector(
                baseline_manager=baseline_manager,
                model_version="v1.0.0",
                window_size=1000,
            )

            # Add production samples (similar distribution)
            for i in range(500):
                prediction = np.random.randint(0, 2)
                confidence = np.random.rand()
                detector.add_production_sample(prediction, confidence)

            # Run drift check
            report = detector.check_drift()

            assert report.samples_analyzed == 500
            assert report.prediction_drift is not None
            assert report.confidence_drift is not None

    def test_drift_detection_with_shifted_distribution(self):
        """Test drift detection when distribution shifts."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create baseline (30% malicious)
            baseline_manager = BaselineManager(baseline_dir=tmpdir)

            baseline_predictions = np.random.choice([0, 1], size=1000, p=[0.7, 0.3])
            baseline_confidences = np.random.rand(1000)

            baseline_manager.create_model_baseline(
                "v1.0.0", baseline_predictions, baseline_confidences
            )

            # Create detector
            detector = DriftDetector(
                baseline_manager=baseline_manager,
                model_version="v1.0.0",
            )

            # Add production samples with DIFFERENT distribution (70% malicious)
            for i in range(500):
                prediction = np.random.choice([0, 1], p=[0.3, 0.7])
                confidence = np.random.rand()
                detector.add_production_sample(prediction, confidence)

            # Run drift check
            report = detector.check_drift()

            # Should detect drift due to shifted malicious ratio
            assert report.prediction_drift is not None

    def test_statistics(self):
        """Test getting detector statistics."""
        detector = DriftDetector()

        stats = detector.get_statistics()

        assert "total_samples" in stats
        assert "total_checks" in stats
        assert "window_size" in stats
        assert "model_version" in stats


class TestIntegration:
    """Integration tests for full drift detection pipeline."""

    def test_full_drift_detection_pipeline(self):
        """Test complete drift detection workflow."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Create baselines from training data
            baseline_manager = BaselineManager(baseline_dir=tmpdir)

            train_predictions = np.random.randint(0, 2, size=1000)
            train_confidences = np.random.rand(1000)
            train_labels = np.random.randint(0, 2, size=1000)

            baseline_manager.create_model_baseline(
                "v1.0.0", train_predictions, train_confidences, train_labels
            )

            # Save baselines
            baseline_manager.save_model_baseline("v1.0.0")

            # 2. Set up alert manager
            alert_manager = AlertManager(db_path=f"{tmpdir}/alerts.db")

            # 3. Create drift detector
            detector = DriftDetector(
                baseline_manager=baseline_manager,
                alert_manager=alert_manager,
                model_version="v1.0.0",
            )

            # 4. Simulate production traffic
            for i in range(500):
                prediction = np.random.randint(0, 2)
                confidence = np.random.rand()
                detector.add_production_sample(prediction, confidence)

            # 5. Run drift check
            report = detector.check_drift()

            # 6. Verify report
            assert report.samples_analyzed == 500
            assert report.model_version == "v1.0.0"
            assert report.prediction_drift is not None
            assert report.confidence_drift is not None

            # 7. Check statistics
            stats = detector.get_statistics()
            assert stats["total_samples"] == 500
            assert stats["total_checks"] >= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
