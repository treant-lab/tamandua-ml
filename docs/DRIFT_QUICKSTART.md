# Drift Detection Quick Start Guide

This guide will help you get started with drift detection in 5 minutes.

## Step 1: Install Dependencies

```bash
cd apps/tamandua_ml
pip install -r requirements.txt
```

## Step 2: Create Baselines (Synthetic for Testing)

```bash
python scripts/create_baselines.py \
    --mode synthetic \
    --baseline-dir baselines \
    --model-version v1.0.0 \
    --num-samples 10000
```

This creates:
- Model baseline with predictions and confidence scores
- Feature baselines for common features (entropy, file_size, etc.)

## Step 3: Run a Test Drift Check

```bash
python scripts/drift_check_job.py \
    --baseline-dir baselines \
    --report-dir drift_reports \
    --model-version v1.0.0
```

Output:
```
================================================================================
DRIFT DETECTION REPORT
================================================================================
Timestamp:       2026-02-20T10:00:00Z
Model Version:   v1.0.0
Samples:         500
Period:          2026-02-20T09:00:00Z to 2026-02-20T10:00:00Z

Drift Detected:  False
Features Drifting: 0
Alerts Generated: 0

Recommendation: No significant drift detected. Continue monitoring.
================================================================================
```

## Step 4: Programmatic Usage

```python
from src.monitoring import (
    DriftDetector,
    BaselineManager,
    AlertManager,
)

# Initialize
baseline_mgr = BaselineManager("baselines")
baseline_mgr.load_all()

alert_mgr = AlertManager("drift_alerts.db")
detector = DriftDetector(
    baseline_manager=baseline_mgr,
    alert_manager=alert_mgr,
    model_version="v1.0.0",
)

# Simulate production predictions
import numpy as np
for i in range(1000):
    prediction = np.random.randint(0, 2)
    confidence = np.random.rand()
    detector.add_production_sample(prediction, confidence)

# Check for drift
report = detector.check_drift()

print(f"Drift detected: {report.overall_drift_detected}")
print(f"Recommendation: {report.recommendation}")
```

## Step 5: Set Up Continuous Monitoring

### Option A: Daemon Mode

```bash
python scripts/drift_check_job.py \
    --daemon \
    --interval 3600 \
    --baseline-dir baselines \
    --report-dir drift_reports \
    --model-version v1.0.0
```

### Option B: Cron Job

Add to crontab:
```cron
# Run drift check every hour
0 * * * * cd /path/to/tamandua/apps/tamandua_ml && python scripts/drift_check_job.py --baseline-dir baselines --report-dir drift_reports --model-version v1.0.0

# Generate weekly report every Monday at 9am
0 9 * * 1 cd /path/to/tamandua/apps/tamandua_ml && python scripts/drift_check_job.py --weekly-report --report-dir drift_reports
```

## Step 6: Integrate with ML Service

Edit `src/api/server.py`:

```python
from src.monitoring import DriftDetector, BaselineManager, AlertManager
from src.api.routes import monitoring

# In lifespan function
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _drift_detector, _baseline_manager, _alert_manager

    # ... existing model loading ...

    # Initialize drift detection
    _baseline_manager = BaselineManager("baselines")
    _baseline_manager.load_all()

    _alert_manager = AlertManager("drift_alerts.db")

    _drift_detector = DriftDetector(
        baseline_manager=_baseline_manager,
        alert_manager=_alert_manager,
        model_version="v1.0.0",
    )

    # Initialize monitoring routes
    monitoring.init_monitoring(_drift_detector, _baseline_manager, _alert_manager)

    yield

    # Cleanup
    ...

# Include monitoring router
app.include_router(monitoring.router, tags=["Monitoring"])
```

In your prediction endpoint:

```python
@app.post("/predict")
async def predict(request: PredictRequest):
    # ... existing prediction code ...

    # Add to drift detector
    _drift_detector.add_production_sample(
        prediction=result["prediction"],
        confidence=result["confidence"],
        sample_hash=sample_hash,
    )

    return result
```

## Step 7: View Metrics in Prometheus

Add to `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'tamandua-ml'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
```

Access Prometheus at `http://localhost:9090` and query:

```promql
# Drift check count
drift_check_total

# Drift detections by severity
drift_detected_total{severity="high"}

# Current drift scores
drift_score{metric_type="ks", feature="entropy"}
```

## Step 8: Set Up Alerts in Prometheus

Add to `prometheus.yml`:

```yaml
rule_files:
  - "drift_alerts.yml"
```

Create `drift_alerts.yml`:

```yaml
groups:
  - name: drift_alerts
    interval: 5m
    rules:
      - alert: HighDriftDetected
        expr: drift_detected_total{severity="high"} > 0
        for: 5m
        annotations:
          summary: "High severity drift detected"
          description: "Drift detector found high severity drift in {{ $labels.feature }}"

      - alert: MultipleDriftDetections
        expr: rate(drift_detected_total[1h]) > 5
        for: 10m
        annotations:
          summary: "Multiple drift detections"
          description: "Detected {{ $value }} drift events in the last hour"
```

## Step 9: Create Baselines from Real Data

After training a model on real data:

```bash
# Extract predictions from validation set
python scripts/evaluate_model.py \
    --model-path models/v1.0.0 \
    --data-dir data/validation \
    --output predictions.json

# Create baselines
python scripts/create_baselines.py \
    --mode json \
    --predictions predictions.json \
    --baseline-dir baselines \
    --model-version v1.0.0
```

## Common Tasks

### View Active Alerts

```bash
curl http://localhost:8000/monitoring/alerts/active
```

### Trigger Manual Drift Check

```bash
curl -X POST http://localhost:8000/monitoring/drift/check \
    -H "Content-Type: application/json" \
    -d '{"run_all_tests": true}'
```

### Get Drift Statistics

```bash
curl http://localhost:8000/monitoring/drift/statistics
```

### Resolve an Alert

```bash
curl -X POST "http://localhost:8000/monitoring/alerts/{alert_id}/resolve?resolved_by=analyst"
```

## Troubleshooting

### "Baseline not found"

Make sure you created baselines:
```bash
python scripts/create_baselines.py --mode synthetic --baseline-dir baselines --model-version v1.0.0
```

### "Not enough production samples"

The detector needs at least 100 samples:
```python
# Check buffer size
stats = detector.get_statistics()
print(f"Buffer size: {stats['current_buffer_size']}")
```

### Drift check taking too long

Disable comprehensive tests:
```python
report = detector.check_drift(run_all_tests=False)  # KS test only
```

## Next Steps

- Read the [full documentation](DRIFT_DETECTION.md)
- Configure notification callbacks for Slack/email
- Integrate with continuous learning pipeline
- Set up Grafana dashboards for visualization
- Tune alert thresholds for your use case
