"""
Model performance monitoring with Prometheus metrics and Grafana dashboard.

Provides:
- Prometheus metrics for predictions, latency, confidence
- Model accuracy tracking by version
- Grafana dashboard configuration generation
- Alert definitions for model performance

Usage:
    from src.monitoring.model_dashboard import ModelMetrics, DashboardConfig

    metrics = ModelMetrics()

    # Record prediction
    metrics.record_prediction(
        version="v1.0.0",
        prediction=1,
        latency=0.05,
        confidence=0.95,
    )

    # Generate Grafana dashboard
    config = DashboardConfig(title="ML Training Dashboard")
    config.export_dashboard("dashboard.json")
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry, REGISTRY
except ImportError:
    Counter = None
    Gauge = None
    Histogram = None
    CollectorRegistry = None
    REGISTRY = None

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelMetrics:
    """
    Prometheus metrics for ML model monitoring.

    Tracks predictions, latency, confidence, and accuracy per model version.
    """

    def __init__(self, prefix: str = "tamandua_ml_", registry: Optional[Any] = None):
        """
        Initialize metrics.

        Args:
            prefix: Metric name prefix
            registry: Prometheus CollectorRegistry (uses default if None)
        """
        self.prefix = prefix
        self.registry = registry

        if Counter is None:
            logger.warning("prometheus_client not installed, metrics disabled")
            self._enabled = False
            self.predictions_total = None
            self.prediction_latency_seconds = None
            self.prediction_confidence = None
            self.model_accuracy = None
            return

        self._enabled = True

        # Create metrics with unique names using prefix
        self.predictions_total = Counter(
            f"{prefix}predictions_total",
            "Total number of predictions",
            labelnames=["version", "prediction"],
            registry=registry,
        )

        self.prediction_latency_seconds = Histogram(
            f"{prefix}prediction_latency_seconds",
            "Prediction latency in seconds",
            labelnames=["version"],
            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
            registry=registry,
        )

        self.prediction_confidence = Histogram(
            f"{prefix}prediction_confidence",
            "Prediction confidence scores",
            labelnames=["version"],
            buckets=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0],
            registry=registry,
        )

        self.model_accuracy = Gauge(
            f"{prefix}model_accuracy",
            "Current model accuracy",
            labelnames=["version"],
            registry=registry,
        )

        # Additional metrics
        self.false_positives_total = Counter(
            f"{prefix}false_positives_total",
            "Total false positives",
            labelnames=["version"],
            registry=registry,
        )

        self.false_negatives_total = Counter(
            f"{prefix}false_negatives_total",
            "Total false negatives",
            labelnames=["version"],
            registry=registry,
        )

        self.training_loss = Gauge(
            f"{prefix}training_loss",
            "Current training loss",
            labelnames=["version", "epoch"],
            registry=registry,
        )

    def record_prediction(
        self,
        version: str,
        prediction: int,
        latency: float,
        confidence: float,
        actual: Optional[int] = None,
    ) -> None:
        """
        Record a prediction.

        Args:
            version: Model version
            prediction: Predicted label
            latency: Prediction latency in seconds
            confidence: Prediction confidence score
            actual: Actual label (for FP/FN tracking)
        """
        if not self._enabled:
            return

        # Count prediction
        self.predictions_total.labels(
            version=version,
            prediction=str(prediction),
        ).inc()

        # Record latency
        self.prediction_latency_seconds.labels(version=version).observe(latency)

        # Record confidence
        self.prediction_confidence.labels(version=version).observe(confidence)

        # Track FP/FN if actual provided
        if actual is not None:
            if prediction == 1 and actual == 0:
                self.false_positives_total.labels(version=version).inc()
            elif prediction == 0 and actual == 1:
                self.false_negatives_total.labels(version=version).inc()

    def update_accuracy(self, version: str, accuracy: float) -> None:
        """
        Update model accuracy gauge.

        Args:
            version: Model version
            accuracy: Current accuracy (0-1)
        """
        if not self._enabled:
            return

        self.model_accuracy.labels(version=version).set(accuracy)

    def record_training_loss(self, version: str, epoch: int, loss: float) -> None:
        """
        Record training loss.

        Args:
            version: Model version
            epoch: Training epoch
            loss: Loss value
        """
        if not self._enabled:
            return

        self.training_loss.labels(version=version, epoch=str(epoch)).set(loss)


@dataclass
class DashboardConfig:
    """
    Grafana dashboard configuration generator.

    Generates JSON dashboard definitions for ML monitoring.
    """

    title: str = "ML Training Dashboard"
    datasource: str = "Prometheus"
    uid: str = "tamandua-ml"
    refresh: str = "30s"
    time_from: str = "now-1h"
    time_to: str = "now"
    tags: List[str] = field(default_factory=lambda: ["ml", "tamandua", "training"])

    def generate_grafana_dashboard(self) -> Dict[str, Any]:
        """
        Generate Grafana dashboard JSON.

        Returns:
            Dict with dashboard definition
        """
        return {
            "uid": self.uid,
            "title": self.title,
            "tags": self.tags,
            "timezone": "browser",
            "refresh": self.refresh,
            "time": {
                "from": self.time_from,
                "to": self.time_to,
            },
            "panels": self._generate_panels(),
            "templating": {
                "list": [
                    {
                        "name": "version",
                        "type": "query",
                        "datasource": self.datasource,
                        "query": 'label_values(tamandua_ml_predictions_total, version)',
                        "refresh": 2,
                        "multi": True,
                        "includeAll": True,
                    }
                ]
            },
            "annotations": {
                "list": [
                    {
                        "name": "Deployments",
                        "datasource": self.datasource,
                        "expr": "changes(tamandua_ml_model_accuracy[$__interval]) > 0",
                        "enable": True,
                    }
                ]
            },
            "alerts": self._generate_alerts(),
        }

    def _generate_panels(self) -> List[Dict[str, Any]]:
        """Generate dashboard panels."""
        panels = []
        grid_pos = {"x": 0, "y": 0, "w": 12, "h": 8}

        # Training Loss Panel
        panels.append(self._create_panel(
            id=1,
            title="Training Loss",
            panel_type="timeseries",
            targets=[{
                "datasource": self.datasource,
                "expr": 'tamandua_ml_training_loss{version=~"$version"}',
                "legendFormat": "{{version}} - epoch {{epoch}}",
            }],
            grid_pos={"x": 0, "y": 0, "w": 12, "h": 8},
        ))

        # Model Accuracy Panel
        panels.append(self._create_panel(
            id=2,
            title="Model Accuracy",
            panel_type="gauge",
            targets=[{
                "datasource": self.datasource,
                "expr": 'tamandua_ml_model_accuracy{version=~"$version"}',
                "legendFormat": "{{version}}",
            }],
            grid_pos={"x": 12, "y": 0, "w": 12, "h": 8},
            options={
                "min": 0,
                "max": 1,
                "thresholds": {
                    "steps": [
                        {"value": 0, "color": "red"},
                        {"value": 0.7, "color": "yellow"},
                        {"value": 0.9, "color": "green"},
                    ]
                }
            }
        ))

        # A/B Comparison Panel
        panels.append(self._create_panel(
            id=3,
            title="A/B Test Comparison",
            panel_type="timeseries",
            targets=[
                {
                    "datasource": self.datasource,
                    "expr": 'rate(tamandua_ml_predictions_total{version=~"$version"}[5m])',
                    "legendFormat": "{{version}} - pred={{prediction}}",
                },
            ],
            grid_pos={"x": 0, "y": 8, "w": 12, "h": 8},
        ))

        # Prediction Latency Panel
        panels.append(self._create_panel(
            id=4,
            title="Prediction Latency",
            panel_type="timeseries",
            targets=[
                {
                    "datasource": self.datasource,
                    "expr": 'histogram_quantile(0.50, rate(tamandua_ml_prediction_latency_seconds_bucket{version=~"$version"}[5m]))',
                    "legendFormat": "p50 - {{version}}",
                },
                {
                    "datasource": self.datasource,
                    "expr": 'histogram_quantile(0.95, rate(tamandua_ml_prediction_latency_seconds_bucket{version=~"$version"}[5m]))',
                    "legendFormat": "p95 - {{version}}",
                },
                {
                    "datasource": self.datasource,
                    "expr": 'histogram_quantile(0.99, rate(tamandua_ml_prediction_latency_seconds_bucket{version=~"$version"}[5m]))',
                    "legendFormat": "p99 - {{version}}",
                },
            ],
            grid_pos={"x": 12, "y": 8, "w": 12, "h": 8},
            unit="s",
        ))

        # Confidence Distribution Panel
        panels.append(self._create_panel(
            id=5,
            title="Prediction Confidence Distribution",
            panel_type="heatmap",
            targets=[{
                "datasource": self.datasource,
                "expr": 'rate(tamandua_ml_prediction_confidence_bucket{version=~"$version"}[5m])',
                "legendFormat": "{{le}}",
            }],
            grid_pos={"x": 0, "y": 16, "w": 12, "h": 8},
        ))

        # False Positives/Negatives Panel
        panels.append(self._create_panel(
            id=6,
            title="False Positives / Negatives",
            panel_type="timeseries",
            targets=[
                {
                    "datasource": self.datasource,
                    "expr": 'rate(tamandua_ml_false_positives_total{version=~"$version"}[5m])',
                    "legendFormat": "FP - {{version}}",
                },
                {
                    "datasource": self.datasource,
                    "expr": 'rate(tamandua_ml_false_negatives_total{version=~"$version"}[5m])',
                    "legendFormat": "FN - {{version}}",
                },
            ],
            grid_pos={"x": 12, "y": 16, "w": 12, "h": 8},
        ))

        # Predictions Per Second Panel
        panels.append(self._create_panel(
            id=7,
            title="Predictions Per Second",
            panel_type="stat",
            targets=[{
                "datasource": self.datasource,
                "expr": 'sum(rate(tamandua_ml_predictions_total{version=~"$version"}[5m]))',
                "legendFormat": "Total",
            }],
            grid_pos={"x": 0, "y": 24, "w": 6, "h": 4},
        ))

        # Total Predictions Panel
        panels.append(self._create_panel(
            id=8,
            title="Total Predictions",
            panel_type="stat",
            targets=[{
                "datasource": self.datasource,
                "expr": 'sum(tamandua_ml_predictions_total{version=~"$version"})',
                "legendFormat": "Total",
            }],
            grid_pos={"x": 6, "y": 24, "w": 6, "h": 4},
        ))

        return panels

    def _create_panel(
        self,
        id: int,
        title: str,
        panel_type: str,
        targets: List[Dict[str, Any]],
        grid_pos: Dict[str, int],
        unit: str = "",
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create a panel definition."""
        panel = {
            "id": id,
            "title": title,
            "type": panel_type,
            "datasource": self.datasource,
            "targets": targets,
            "gridPos": grid_pos,
        }

        if unit:
            panel["fieldConfig"] = {
                "defaults": {
                    "unit": unit,
                }
            }

        if options:
            panel["options"] = options

        return panel

    def _generate_alerts(self) -> List[Dict[str, Any]]:
        """Generate alert definitions."""
        return [
            {
                "name": "Low Model Accuracy",
                "condition": "tamandua_ml_model_accuracy < 0.7",
                "for": "5m",
                "severity": "warning",
                "message": "Model accuracy dropped below 70%",
            },
            {
                "name": "High False Positive Rate",
                "condition": "rate(tamandua_ml_false_positives_total[5m]) / rate(tamandua_ml_predictions_total[5m]) > 0.1",
                "for": "5m",
                "severity": "warning",
                "message": "False positive rate exceeded 10%",
            },
            {
                "name": "High Prediction Latency",
                "condition": "histogram_quantile(0.95, rate(tamandua_ml_prediction_latency_seconds_bucket[5m])) > 1",
                "for": "5m",
                "severity": "warning",
                "message": "P95 prediction latency exceeded 1 second",
            },
        ]

    def export_dashboard(self, output_path: str) -> None:
        """
        Export dashboard to JSON file.

        Args:
            output_path: Path to output file
        """
        dashboard = self.generate_grafana_dashboard()

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            json.dump(dashboard, f, indent=2)

        logger.info(f"Dashboard exported to {output_path}")


def create_default_dashboard(output_path: str = "grafana/ml-training-dashboard.json") -> str:
    """
    Create default ML training dashboard.

    Args:
        output_path: Path to output file

    Returns:
        Path to created file
    """
    config = DashboardConfig()
    config.export_dashboard(output_path)
    return output_path
