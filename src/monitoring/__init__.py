"""
Monitoring module for ML model drift detection and performance tracking.

Provides:
- Data drift detection (KS test, PSI, MMD)
- Model drift detection (prediction distribution, FP/FN rates)
- Prometheus metrics integration
- Alert management
- Baseline management
- Model performance metrics
- Grafana dashboard configuration
"""

from .drift_metrics import DriftMetrics, DriftResult
from .alerts import AlertManager, AlertLevel, DriftAlert, AlertType
from .baseline_manager import BaselineManager
from .model_dashboard import ModelMetrics, DashboardConfig, create_default_dashboard

# DriftDetector requires prometheus_client, import conditionally
try:
    from .drift_detector import DriftDetector
    _DRIFT_DETECTOR_AVAILABLE = True
except ImportError:
    DriftDetector = None
    _DRIFT_DETECTOR_AVAILABLE = False

__all__ = [
    "DriftDetector",
    "DriftMetrics",
    "DriftResult",
    "AlertManager",
    "AlertLevel",
    "AlertType",
    "DriftAlert",
    "BaselineManager",
    "ModelMetrics",
    "DashboardConfig",
    "create_default_dashboard",
]
