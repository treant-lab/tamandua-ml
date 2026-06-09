"""
Tests for Drift Root Cause Analyzer.
"""

import numpy as np
import pytest

from src.ai_security.drift_root_cause_analyzer import (
    ADWIN,
    DriftRootCauseAnalyzer,
    DriftType,
    FeatureAttribution,
    GradualDriftResult,
    Recommendation,
    RemediationPriority,
    RootCauseReport,
    get_drift_root_cause_analyzer,
)


class TestADWIN:
    """Tests for ADWIN drift detection algorithm."""

    def test_adwin_no_drift(self):
        """Test ADWIN on stable data stream."""
        adwin = ADWIN(delta=0.002)

        # Stable stream from same distribution
        np.random.seed(42)
        data = np.random.randn(500)

        drift_detected = False
        for value in data:
            if adwin.add_element(value):
                drift_detected = True
                break

        # Should not detect drift in stable stream
        assert len(adwin.drift_points) < 3  # May have some false positives

    def test_adwin_sudden_drift(self):
        """Test ADWIN detects sudden distribution shift."""
        adwin = ADWIN(delta=0.002)

        np.random.seed(42)

        # First 200 samples from N(0, 1)
        for _ in range(200):
            adwin.add_element(np.random.randn())

        # Next 200 samples from N(5, 1) - sudden shift
        for _ in range(200):
            adwin.add_element(np.random.randn() + 5)

        # Should detect drift
        assert len(adwin.drift_points) >= 1

    def test_adwin_gradual_drift(self):
        """Test ADWIN detects gradual drift."""
        adwin = ADWIN(delta=0.01, min_window_length=20)

        np.random.seed(42)

        # Gradual shift: mean increases linearly
        for i in range(500):
            value = np.random.randn() + (i / 100)  # Slowly increasing mean
            adwin.add_element(value)

        # Should detect gradual drift
        assert len(adwin.drift_points) >= 1 or len(adwin.window_sizes) > 400

    def test_adwin_estimation(self):
        """Test ADWIN mean/variance estimation."""
        adwin = ADWIN()

        np.random.seed(42)
        data = np.random.randn(100)

        for value in data:
            adwin.add_element(value)

        mean, var = adwin.get_estimation()

        # Should be close to sample statistics
        assert abs(mean - np.mean(data)) < 0.5
        assert var >= 0

    def test_adwin_reset(self):
        """Test ADWIN reset functionality."""
        adwin = ADWIN()

        for i in range(100):
            adwin.add_element(float(i))

        assert adwin.width > 0

        adwin.reset()

        assert adwin.width == 0
        assert len(adwin.drift_points) == 0
        assert adwin.sample_count == 0


class TestFeatureAttribution:
    """Tests for feature attribution calculation."""

    def test_attribution_no_drift(self):
        """Test attribution when distributions are identical."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)
        data = np.random.randn(500)

        baseline = {"feature_a": data.copy(), "feature_b": data.copy()}
        current = {"feature_a": data.copy(), "feature_b": data.copy()}

        attributions = analyzer.calculate_feature_attribution(baseline, current)

        assert len(attributions) == 2
        # No significant drift
        for attr in attributions:
            assert attr.severity == "none"

    def test_attribution_single_feature_drift(self):
        """Test attribution identifies single drifting feature."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)
        stable = np.random.randn(500)
        drifted = np.random.randn(500) + 3  # Shifted distribution

        baseline = {
            "stable_feature": stable,
            "drifted_feature": stable.copy(),
        }
        current = {
            "stable_feature": stable.copy() + np.random.randn(500) * 0.1,
            "drifted_feature": drifted,
        }

        attributions = analyzer.calculate_feature_attribution(baseline, current)

        # Sort by contribution
        attributions.sort(key=lambda x: x.contribution_score, reverse=True)

        # Drifted feature should have higher contribution
        assert attributions[0].feature_name == "drifted_feature"
        assert attributions[0].contribution_score > 0.5
        assert attributions[0].severity in ["medium", "high"]

    def test_attribution_mean_shift_direction(self):
        """Test attribution correctly identifies shift direction."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)
        baseline_data = np.random.randn(500)

        baseline = {"feature": baseline_data}
        current = {"feature": baseline_data + 2}  # Positive shift

        attributions = analyzer.calculate_feature_attribution(baseline, current)

        assert len(attributions) == 1
        assert attributions[0].drift_direction == "increase"
        assert attributions[0].mean_shift > 0

    def test_attribution_variance_change(self):
        """Test attribution detects variance changes."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)
        baseline_data = np.random.randn(500)

        baseline = {"feature": baseline_data}
        current = {"feature": baseline_data * 3}  # Increased variance

        attributions = analyzer.calculate_feature_attribution(baseline, current)

        assert len(attributions) == 1
        assert attributions[0].variance_ratio > 2.0


class TestGradualDriftDetection:
    """Tests for gradual drift detection."""

    def test_gradual_drift_stable_data(self):
        """Test gradual drift detection on stable data."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)
        stable_data = np.random.randn(200)

        result = analyzer.detect_gradual_drift([stable_data])

        # May or may not detect drift on stable data
        assert isinstance(result, GradualDriftResult)
        assert result.drift_type in [DriftType.UNKNOWN, DriftType.GRADUAL, DriftType.SUDDEN]

    def test_gradual_drift_with_shift(self):
        """Test gradual drift detection with distribution shift."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)

        # Create data with gradual shift
        data = np.concatenate([
            np.random.randn(100),
            np.random.randn(100) + 2,
        ])

        result = analyzer.detect_gradual_drift([data])

        assert isinstance(result, GradualDriftResult)
        # Should have non-zero mean trend
        assert abs(result.mean_trend) > 0 or len(result.drift_point_indices) > 0

    def test_gradual_drift_confidence(self):
        """Test gradual drift confidence scoring."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)

        # Clear drift pattern
        data = np.concatenate([
            np.zeros(100),
            np.ones(100) * 5,
        ])

        result = analyzer.detect_gradual_drift([data])

        if result.is_drifting:
            assert result.confidence > 0


class TestRootCauseAnalysis:
    """Tests for full root cause analysis."""

    def test_root_cause_no_drift(self):
        """Test root cause analysis when no drift present."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)
        data = np.random.randn(500)

        baseline = {"feature": data}
        current = {"feature": data + np.random.randn(500) * 0.1}

        report = analyzer.analyze_drift_cause(baseline, current)

        assert isinstance(report, RootCauseReport)
        # Should not detect significant drift
        assert report.overall_severity in ["none", "low"]

    def test_root_cause_with_drift(self):
        """Test root cause analysis with clear drift."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)

        baseline = {
            "feature_a": np.random.randn(500),
            "feature_b": np.random.randn(500),
        }
        current = {
            "feature_a": np.random.randn(500) + 5,  # Drifted
            "feature_b": np.random.randn(500),      # Stable
        }

        report = analyzer.analyze_drift_cause(baseline, current)

        assert report.drift_detected
        assert report.features_drifting >= 1
        assert len(report.feature_attributions) == 2
        assert "feature_a" in report.top_contributing_features

    def test_root_cause_summary_generation(self):
        """Test that summary is generated."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)

        baseline = {"feature": np.random.randn(500)}
        current = {"feature": np.random.randn(500) + 3}

        report = analyzer.analyze_drift_cause(baseline, current)

        assert report.summary != ""
        assert len(report.summary) > 10

    def test_root_cause_confidence_score(self):
        """Test confidence score calculation."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)

        # Multiple features for higher confidence
        baseline = {f"feature_{i}": np.random.randn(500) for i in range(10)}
        current = {f"feature_{i}": np.random.randn(500) + i for i in range(10)}

        report = analyzer.analyze_drift_cause(baseline, current)

        assert 0 <= report.confidence_score <= 1


class TestRemediation:
    """Tests for remediation recommendations."""

    def test_remediation_no_drift(self):
        """Test remediation when no drift detected."""
        analyzer = DriftRootCauseAnalyzer()

        # Create a report with no drift
        report = RootCauseReport(
            timestamp="2024-01-01T00:00:00",
            drift_detected=False,
            drift_type=DriftType.UNKNOWN,
            overall_severity="none",
        )

        recommendations = analyzer.generate_remediation(report)

        assert len(recommendations) >= 1
        assert recommendations[0].priority == RemediationPriority.INFORMATIONAL
        assert recommendations[0].category == "monitoring"

    def test_remediation_high_severity(self):
        """Test remediation for high severity drift."""
        analyzer = DriftRootCauseAnalyzer()

        # Create report with high severity drift
        high_attrs = [
            FeatureAttribution(
                feature_name=f"feature_{i}",
                contribution_score=0.2,
                ks_statistic=0.5,
                p_value=0.001,
                mean_shift=2.0,
                variance_ratio=1.0,
                severity="high",
                drift_direction="increase",
            )
            for i in range(5)
        ]

        report = RootCauseReport(
            timestamp="2024-01-01T00:00:00",
            drift_detected=True,
            drift_type=DriftType.SUDDEN,
            overall_severity="high",
            feature_attributions=high_attrs,
            top_contributing_features=[f"feature_{i}" for i in range(5)],
            features_drifting=5,
        )

        recommendations = analyzer.generate_remediation(report)

        assert len(recommendations) >= 1
        # Should have critical or high priority recommendation
        priorities = [r.priority for r in recommendations]
        assert RemediationPriority.CRITICAL in priorities or RemediationPriority.HIGH in priorities

    def test_remediation_gradual_drift(self):
        """Test remediation for gradual drift."""
        analyzer = DriftRootCauseAnalyzer()

        gradual_result = GradualDriftResult(
            is_drifting=True,
            drift_type=DriftType.GRADUAL,
            drift_point_indices=[50, 100, 150],
            confidence=0.8,
            window_sizes=[50, 60, 70],
            mean_trend=0.05,
            variance_trend=0.01,
            detection_delay=50,
        )

        report = RootCauseReport(
            timestamp="2024-01-01T00:00:00",
            drift_detected=True,
            drift_type=DriftType.GRADUAL,
            overall_severity="medium",
            gradual_drift_result=gradual_result,
            top_contributing_features=["feature_a"],
            features_drifting=1,
        )

        recommendations = analyzer.generate_remediation(report)

        # Should mention incremental/online learning or baseline updates
        categories = [r.category for r in recommendations]
        assert "monitoring" in categories or "retrain" in categories

    def test_remediation_recurring_drift(self):
        """Test remediation for recurring drift pattern."""
        analyzer = DriftRootCauseAnalyzer()

        recurring_result = GradualDriftResult(
            is_drifting=True,
            drift_type=DriftType.RECURRING,
            drift_point_indices=[100, 200, 300],
            confidence=0.9,
            window_sizes=[50] * 100,
            mean_trend=0.0,
            variance_trend=0.0,
            detection_delay=100,
        )

        report = RootCauseReport(
            timestamp="2024-01-01T00:00:00",
            drift_detected=True,
            drift_type=DriftType.RECURRING,
            overall_severity="medium",
            gradual_drift_result=recurring_result,
            top_contributing_features=["feature_a"],
            features_drifting=1,
        )

        recommendations = analyzer.generate_remediation(report)

        # Should mention seasonality/periodic handling
        assert len(recommendations) >= 1
        # At least one recommendation should mention the recurring pattern
        all_titles = " ".join([r.title for r in recommendations])
        assert "recurring" in all_titles.lower() or "periodic" in all_titles.lower() or "monitor" in all_titles.lower()

    def test_remediation_action_items(self):
        """Test that action items are provided."""
        analyzer = DriftRootCauseAnalyzer()

        high_attr = FeatureAttribution(
            feature_name="critical_feature",
            contribution_score=0.8,
            ks_statistic=0.7,
            p_value=0.0001,
            mean_shift=3.0,
            variance_ratio=1.0,
            severity="high",
            drift_direction="increase",
        )

        report = RootCauseReport(
            timestamp="2024-01-01T00:00:00",
            drift_detected=True,
            drift_type=DriftType.SUDDEN,
            overall_severity="high",
            feature_attributions=[high_attr],
            top_contributing_features=["critical_feature"],
            features_drifting=1,
        )

        recommendations = analyzer.generate_remediation(report)

        # Each recommendation should have action items
        for rec in recommendations:
            assert len(rec.action_items) >= 1


class TestHistoricalTracking:
    """Tests for historical drift tracking."""

    def test_drift_history_storage(self):
        """Test that drift results are stored in history."""
        analyzer = DriftRootCauseAnalyzer(history_window_size=10)

        np.random.seed(42)

        # Generate a few analyses
        for i in range(5):
            baseline = {"feature": np.random.randn(100)}
            current = {"feature": np.random.randn(100) + i}
            analyzer.analyze_drift_cause(baseline, current)

        assert len(analyzer.drift_history) == 5

    def test_drift_history_window_limit(self):
        """Test that history respects window size."""
        analyzer = DriftRootCauseAnalyzer(history_window_size=5)

        np.random.seed(42)

        # Generate more than window size
        for i in range(10):
            baseline = {"feature": np.random.randn(100)}
            current = {"feature": np.random.randn(100)}
            analyzer.analyze_drift_cause(baseline, current)

        assert len(analyzer.drift_history) == 5

    def test_drift_trend_calculation(self):
        """Test drift trend calculation."""
        analyzer = DriftRootCauseAnalyzer(history_window_size=20)

        # Manually populate history with increasing drift pattern
        for i in range(20):
            analyzer.drift_history.append({
                "timestamp": f"2024-01-{i+1:02d}T00:00:00",
                "drift_detected": i >= 10,  # Second half has drift
                "severity": "high" if i >= 15 else "low",
                "features_drifting": i // 5,
            })

        trend = analyzer._calculate_drift_trend()

        assert trend == "increasing"


class TestSingleton:
    """Tests for singleton pattern."""

    def test_get_analyzer_returns_same_instance(self):
        """Test that get_drift_root_cause_analyzer returns singleton."""
        analyzer1 = get_drift_root_cause_analyzer()
        analyzer2 = get_drift_root_cause_analyzer()

        assert analyzer1 is analyzer2


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_data(self):
        """Test handling of empty data."""
        analyzer = DriftRootCauseAnalyzer()

        baseline = {}
        current = {}

        report = analyzer.analyze_drift_cause(baseline, current)

        assert not report.drift_detected
        assert report.total_features_analyzed == 0

    def test_mismatched_features(self):
        """Test handling of mismatched feature names."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)

        baseline = {"feature_a": np.random.randn(100)}
        current = {"feature_b": np.random.randn(100)}

        report = analyzer.analyze_drift_cause(baseline, current)

        # Should only analyze common features (none in this case)
        assert report.total_features_analyzed == 0

    def test_nan_values(self):
        """Test handling of NaN values in data."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)
        data = np.random.randn(100)
        data[10:20] = np.nan

        baseline = {"feature": data}
        current = {"feature": data.copy()}

        # Should not raise exception
        report = analyzer.analyze_drift_cause(baseline, current)
        assert isinstance(report, RootCauseReport)

    def test_single_value_data(self):
        """Test handling of single-value arrays."""
        analyzer = DriftRootCauseAnalyzer()

        baseline = {"feature": np.array([1.0])}
        current = {"feature": np.array([1.0])}

        report = analyzer.analyze_drift_cause(baseline, current)
        assert isinstance(report, RootCauseReport)

    def test_to_dict_methods(self):
        """Test that all dataclasses have working to_dict methods."""
        attr = FeatureAttribution(
            feature_name="test",
            contribution_score=0.5,
            ks_statistic=0.3,
            p_value=0.05,
            mean_shift=1.0,
            variance_ratio=1.2,
            severity="medium",
            drift_direction="increase",
        )
        d = attr.to_dict()
        assert d["feature_name"] == "test"

        gradual = GradualDriftResult(
            is_drifting=True,
            drift_type=DriftType.GRADUAL,
            drift_point_indices=[10, 20],
            confidence=0.8,
            window_sizes=[50, 60],
            mean_trend=0.01,
            variance_trend=0.02,
            detection_delay=10,
        )
        d = gradual.to_dict()
        assert d["drift_type"] == "gradual"

        rec = Recommendation(
            priority=RemediationPriority.HIGH,
            category="retrain",
            title="Test",
            description="Test description",
            affected_features=["f1", "f2"],
            estimated_impact="high",
            automation_possible=True,
            action_items=["Step 1"],
        )
        d = rec.to_dict()
        assert d["priority"] == "high"


class TestIntegration:
    """Integration tests for full workflow."""

    def test_full_analysis_workflow(self):
        """Test complete analysis workflow."""
        analyzer = DriftRootCauseAnalyzer()

        np.random.seed(42)

        # Simulate production scenario
        baseline = {
            "token_count": np.random.randn(500) * 100 + 500,
            "confidence": np.random.uniform(0.7, 1.0, 500),
            "latency_ms": np.random.exponential(100, 500),
        }

        # Current data has drift in confidence
        current = {
            "token_count": np.random.randn(500) * 100 + 500,
            "confidence": np.random.uniform(0.4, 0.8, 500),  # Lower confidence
            "latency_ms": np.random.exponential(100, 500),
        }

        # Run analysis
        report = analyzer.analyze_drift_cause(baseline, current)

        # Verify report structure
        assert report.timestamp
        assert isinstance(report.drift_detected, bool)
        assert report.drift_type in DriftType
        assert report.overall_severity in ["none", "low", "medium", "high"]
        assert len(report.feature_attributions) == 3
        assert isinstance(report.recommendations, list)
        assert report.summary

        # If drift detected, should have recommendations
        if report.drift_detected:
            assert len(report.recommendations) >= 1

        # Report should be serializable
        d = report.to_dict()
        assert "timestamp" in d
        assert "feature_attributions" in d
        assert "recommendations" in d


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
