# Drift Detection Monitoring Module

Statistical drift detection for production ML models.

## Quick Start

```python
from src.monitoring import (
    DriftDetector,
    BaselineManager,
    AlertManager,
    DriftMetrics,
)

# 1. Create baselines from training data
baseline_mgr = BaselineManager("baselines")
baseline_mgr.create_model_baseline(
    "v1.0.0",
    predictions=val_predictions,
    confidences=val_confidences,
    true_labels=val_labels,
)
baseline_mgr.save_all()

# 2. Set up drift detector
alert_mgr = AlertManager("drift_alerts.db")
detector = DriftDetector(baseline_mgr, alert_mgr, model_version="v1.0.0")

# 3. Add production samples
detector.add_production_sample(prediction=1, confidence=0.95)

# 4. Check for drift
report = detector.check_drift()
print(f"Drift detected: {report.overall_drift_detected}")
```

## Modules

- **drift_metrics.py**: Statistical tests (KS, PSI, MMD, JS divergence)
- **baseline_manager.py**: Baseline storage and management
- **alerts.py**: Alert creation, persistence, and notification
- **drift_detector.py**: Main drift detection orchestrator
- **visualization.py**: Plotting and HTML report generation

## Documentation

See:
- [Full Documentation](../../docs/DRIFT_DETECTION.md)
- [Quick Start Guide](../../docs/DRIFT_QUICKSTART.md)
- [Implementation Summary](../../docs/DRIFT_IMPLEMENTATION_SUMMARY.md)

## Statistical Tests

| Test | Use Case | Threshold |
|------|----------|-----------|
| KS Test | Univariate continuous | p < 0.05 |
| PSI | Population shift | > 0.25 |
| MMD | Multivariate drift | > 0.1 |
| JS Divergence | Distribution similarity | > 0.1 |
| Wasserstein | Distribution distance | Custom |

## Alert Levels

- **INFO**: Informational, no action needed
- **LOW**: Minor drift, monitor
- **MEDIUM**: Moderate drift, investigate
- **HIGH**: Significant drift, consider retraining
- **CRITICAL**: Severe drift, immediate action required

## Prometheus Metrics

- `drift_check_total{check_type, feature}`
- `drift_detected_total{check_type, feature, severity}`
- `drift_score{metric_type, feature}`
- `drift_check_duration_seconds{check_type}`

## Dependencies

```bash
pip install numpy scipy scikit-learn prometheus-client matplotlib seaborn structlog
```

## Example: Weekly Drift Report

```python
import json
from datetime import datetime

# Run drift check
report = detector.check_drift(run_all_tests=True)

# Save report
report_path = f"drift_report_{datetime.now().strftime('%Y%m%d')}.json"
with open(report_path, 'w') as f:
    json.dump(report.to_dict(), f, indent=2)

# Generate HTML
from .visualization import DriftVisualizer
viz = DriftVisualizer()
viz.generate_drift_summary_html(report, "drift_report.html")
```

## Testing

```bash
# Run tests
pytest tests/test_drift_detection.py -v

# Standalone test (minimal dependencies)
python scripts/test_drift_standalone.py
```
