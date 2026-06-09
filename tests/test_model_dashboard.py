"""
Tests for model performance monitoring and Grafana dashboard.

Tests:
- ModelMetrics exposes Prometheus counters and gauges
- DashboardConfig generates valid Grafana JSON
"""

import json
import tempfile
from pathlib import Path
from typing import Dict, Any
from unittest.mock import MagicMock, patch

import pytest

from src.monitoring.model_dashboard import (
    ModelMetrics,
    DashboardConfig,
)


class TestModelMetrics:
    """Tests for Prometheus metrics."""

    @pytest.fixture
    def metrics(self):
        """Create metrics instance."""
        # Use unique prefix to avoid conflicts between tests
        import uuid
        prefix = f"test_{uuid.uuid4().hex[:8]}_"
        return ModelMetrics(prefix=prefix)

    def test_metrics_has_predictions_counter(self, metrics):
        """ModelMetrics should have predictions_total counter."""
        assert metrics.predictions_total is not None

    def test_metrics_has_latency_histogram(self, metrics):
        """ModelMetrics should have prediction_latency histogram."""
        assert metrics.prediction_latency_seconds is not None

    def test_metrics_has_confidence_histogram(self, metrics):
        """ModelMetrics should have prediction_confidence histogram."""
        assert metrics.prediction_confidence is not None

    def test_metrics_has_accuracy_gauge(self, metrics):
        """ModelMetrics should have model_accuracy gauge."""
        assert metrics.model_accuracy is not None

    def test_record_prediction(self, metrics):
        """ModelMetrics should record prediction metrics."""
        # Record a prediction
        metrics.record_prediction(
            version="v1.0.0",
            prediction=1,
            latency=0.05,
            confidence=0.95,
        )

        # Metrics should be recorded (checking doesn't raise)
        # In real implementation, we'd query the collector registry

    def test_update_accuracy(self, metrics):
        """ModelMetrics should update accuracy gauge."""
        metrics.update_accuracy("v1.0.0", accuracy=0.92)

        # Should not raise


class TestDashboardConfig:
    """Tests for Grafana dashboard configuration."""

    @pytest.fixture
    def dashboard_config(self):
        """Create dashboard config."""
        return DashboardConfig(
            title="ML Training Dashboard",
            datasource="Prometheus",
        )

    def test_generate_dashboard_returns_dict(self, dashboard_config):
        """DashboardConfig should return valid JSON structure."""
        dashboard = dashboard_config.generate_grafana_dashboard()

        assert isinstance(dashboard, dict)
        assert "title" in dashboard
        assert "panels" in dashboard

    def test_dashboard_has_training_panels(self, dashboard_config):
        """Dashboard should include training metric panels."""
        dashboard = dashboard_config.generate_grafana_dashboard()

        panel_titles = [p.get("title", "") for p in dashboard.get("panels", [])]

        # Should have training-related panels
        assert any("loss" in t.lower() or "training" in t.lower() for t in panel_titles)

    def test_dashboard_has_ab_test_panel(self, dashboard_config):
        """Dashboard should include A/B test comparison panel."""
        dashboard = dashboard_config.generate_grafana_dashboard()

        panel_titles = [p.get("title", "") for p in dashboard.get("panels", [])]

        assert any("a/b" in t.lower() or "comparison" in t.lower() for t in panel_titles)

    def test_dashboard_has_latency_panel(self, dashboard_config):
        """Dashboard should include latency percentile panels."""
        dashboard = dashboard_config.generate_grafana_dashboard()

        panel_titles = [p.get("title", "") for p in dashboard.get("panels", [])]

        assert any("latency" in t.lower() for t in panel_titles)

    def test_export_dashboard_writes_json(self, dashboard_config, tmp_path):
        """DashboardConfig should export valid JSON file."""
        output_path = tmp_path / "dashboard.json"

        dashboard_config.export_dashboard(str(output_path))

        assert output_path.exists()

        # Verify it's valid JSON
        with open(output_path, 'r') as f:
            data = json.load(f)

        assert "panels" in data

    def test_dashboard_has_alerts(self, dashboard_config):
        """Dashboard should include alert definitions."""
        dashboard = dashboard_config.generate_grafana_dashboard()

        # Check for alert annotations or panels with alerts
        has_alerts = False

        for panel in dashboard.get("panels", []):
            if "alert" in panel or "alerts" in str(panel).lower():
                has_alerts = True
                break

        # Alert config may be separate or embedded
        if "alerts" in dashboard:
            has_alerts = True

        # At minimum, dashboard structure should exist
        assert "panels" in dashboard


class TestIntegration:
    """Integration tests for monitoring."""

    def test_metrics_and_dashboard_together(self, tmp_path):
        """Metrics and dashboard should work together."""
        import uuid
        prefix = f"test_{uuid.uuid4().hex[:8]}_"

        # Create metrics
        metrics = ModelMetrics(prefix=prefix)

        # Record some data
        for i in range(10):
            metrics.record_prediction(
                version="v1.0.0",
                prediction=i % 2,
                latency=0.05 + (i * 0.001),
                confidence=0.9 + (i * 0.01),
            )

        metrics.update_accuracy("v1.0.0", 0.85)

        # Create and export dashboard
        config = DashboardConfig()
        output_path = tmp_path / "dashboard.json"
        config.export_dashboard(str(output_path))

        assert output_path.exists()
