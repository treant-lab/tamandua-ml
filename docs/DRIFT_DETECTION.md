# Drift Detection System Documentation

## Overview

The Tamandua ML drift detection system provides comprehensive monitoring of data and model drift in production. It helps identify when the model's performance degrades due to changes in the data distribution or prediction patterns.

## Key Features

1. **Data Drift Detection**
   - Kolmogorov-Smirnov test for distribution comparison
   - Population Stability Index (PSI) calculation
   - Maximum Mean Discrepancy (MMD) for multivariate drift
   - Jensen-Shannon divergence
   - Wasserstein distance

2. **Model Drift Detection**
   - Prediction distribution tracking
   - Confidence score distribution monitoring
   - False positive/negative rate tracking
   - Model agreement tracking (for ensembles)

3. **Alerting & Reporting**
   - Prometheus metrics integration
   - Configurable alert thresholds
   - Alert deduplication
   - Weekly drift reports
   - Integration with retraining triggers

4. **Baseline Management**
   - Store training data distributions
   - Feature-level baselines
   - Model-level baselines
   - Versioned baseline snapshots

## Architecture

```
┌─────────────────┐
│  Production     │
│  Predictions    │
└────────┬────────┘
         │
         v
┌─────────────────────────────────────┐
│      DriftDetector                  │
│  ┌───────────────────────────────┐ │
│  │  Production Sample Buffer     │ │
│  │  (Sliding Window)             │ │
│  └───────────────────────────────┘ │
│              │                      │
│              v                      │
│  ┌───────────────────────────────┐ │
│  │  Statistical Tests            │ │
│  │  - KS Test                    │ │
│  │  - PSI                        │ │
│  │  - MMD                        │ │
│  └───────────────────────────────┘ │
└──────────┬──────────────────────────┘
           │
           v
┌──────────────────┐      ┌──────────────────┐
│  BaselineManager │<─────│  AlertManager    │
│  - Feature       │      │  - Create alerts │
│  - Model         │      │  - Notifications │
│  - Distributions │      │  - Deduplication │
└──────────────────┘      └──────────────────┘
           │                       │
           v                       v
┌──────────────────┐      ┌──────────────────┐
│  Prometheus      │      │  Weekly Reports  │
│  Metrics         │      │  Alert History   │
└──────────────────┘      └──────────────────┘
```

## Installation & Setup

### 1. Dependencies

The drift detection system is included in the standard ML service requirements:

```bash
pip install -r requirements.txt
```

Additional dependencies:
- `numpy>=1.24.0`
- `scipy>=1.11.0`
- `scikit-learn>=1.3.0`
- `prometheus-client>=0.19.0`

### 2. Create Baselines

After training a model, create baseline distributions:

```bash
# From validation data
python scripts/create_baselines.py \
    --mode validation \
    --predictions data/val_predictions.npy \
    --labels data/val_labels.npy \
    --features data/val_features.npy \
    --baseline-dir baselines \
    --model-version v1.0.0

# From JSON file
python scripts/create_baselines.py \
    --mode json \
    --predictions data/predictions.json \
    --baseline-dir baselines \
    --model-version v1.0.0

# Synthetic (for testing)
python scripts/create_baselines.py \
    --mode synthetic \
    --baseline-dir baselines \
    --model-version v1.0.0 \
    --num-samples 10000
```

### 3. Configure Drift Detector

Initialize the drift detector in your ML service:

```python
from src.monitoring import DriftDetector, BaselineManager, AlertManager

# Load baselines
baseline_manager = BaselineManager(baseline_dir="baselines")
baseline_manager.load_all()

# Set up alerts
alert_manager = AlertManager(db_path="drift_alerts.db")

# Create detector
drift_detector = DriftDetector(
    baseline_manager=baseline_manager,
    alert_manager=alert_manager,
    model_version="v1.0.0",
    window_size=1000,
    check_interval_seconds=3600,
)
```

### 4. Add Production Samples

Feed production predictions to the drift detector:

```python
# After each prediction
drift_detector.add_production_sample(
    prediction=prediction_label,
    confidence=prediction_confidence,
    features=feature_vector,  # optional
    sample_hash=sample_sha256,  # optional
    true_label=true_label,  # optional (if feedback available)
)
```

### 5. Run Drift Checks

Drift checks can be triggered manually or run automatically:

```python
# Manual check
report = drift_detector.check_drift(
    feature_names=["entropy", "file_size", "section_count"],
    run_all_tests=False,
)

print(f"Drift detected: {report.overall_drift_detected}")
print(f"Features drifting: {report.features_drifting}")
print(f"Alerts: {len(report.alerts)}")
```

Or use the scheduled job:

```bash
# One-time check
python scripts/drift_check_job.py \
    --baseline-dir baselines \
    --report-dir drift_reports \
    --model-version v1.0.0

# Continuous monitoring (daemon mode)
python scripts/drift_check_job.py \
    --daemon \
    --interval 3600 \
    --baseline-dir baselines \
    --report-dir drift_reports \
    --model-version v1.0.0

# Weekly report
python scripts/drift_check_job.py \
    --weekly-report \
    --report-dir drift_reports
```

## Statistical Tests

### Kolmogorov-Smirnov Test

Measures the maximum distance between cumulative distribution functions.

- **Use case**: Univariate continuous features
- **Range**: 0 to 1 (statistic), 0 to 1 (p-value)
- **Threshold**: p-value < 0.05 indicates significant drift
- **Interpretation**:
  - p < 0.001: High severity
  - p < 0.01: Medium severity
  - p < 0.05: Low severity

### Population Stability Index (PSI)

Measures shift in population distribution across bins.

- **Use case**: Feature distribution changes
- **Range**: 0 to infinity (typically 0-1)
- **Thresholds**:
  - PSI < 0.1: No significant change
  - 0.1 ≤ PSI < 0.25: Moderate change
  - PSI ≥ 0.25: Significant change (alert)
- **Formula**:
  ```
  PSI = Σ (current% - baseline%) * ln(current% / baseline%)
  ```

### Maximum Mean Discrepancy (MMD)

Measures distance between distributions in kernel space.

- **Use case**: Multivariate drift detection
- **Range**: 0 to infinity
- **Threshold**: MMD > 0.1 indicates drift
- **Kernel**: RBF (Gaussian) by default
- **Advantages**: Works well with high-dimensional data

### Jensen-Shannon Divergence

Symmetric measure based on KL divergence.

- **Use case**: Distribution similarity
- **Range**: 0 to 1
- **Threshold**: JS > 0.1 indicates drift
- **Advantages**: Bounded and symmetric

## Alert Thresholds

Default thresholds (configurable in `AlertManager`):

```python
thresholds = {
    "psi_high": 0.25,           # PSI threshold for high severity
    "psi_medium": 0.1,          # PSI threshold for medium severity
    "ks_pvalue": 0.05,          # KS test p-value threshold
    "mmd_high": 0.1,            # MMD threshold
    "fpr_high": 0.05,           # False positive rate threshold
    "fnr_high": 0.10,           # False negative rate threshold
    "accuracy_drop": 0.05,      # Accuracy drop threshold
}
```

## Prometheus Metrics

The drift detector exports the following metrics:

```python
# Counters
drift_check_total{check_type, feature}          # Total drift checks
drift_detected_total{check_type, feature, severity}  # Drift detections

# Gauges
drift_score{metric_type, feature}               # Current drift scores
prediction_distribution{label}                   # Prediction counts
confidence_distribution_percentile{percentile}   # Confidence percentiles

# Histograms
drift_check_duration_seconds{check_type}        # Check duration
```

Access metrics at `http://localhost:8000/metrics`.

## API Endpoints

### Trigger Drift Check

```http
POST /monitoring/drift/check
Content-Type: application/json

{
  "feature_names": ["entropy", "file_size"],
  "run_all_tests": false
}
```

Response:
```json
{
  "timestamp": "2026-02-20T10:00:00Z",
  "model_version": "v1.0.0",
  "samples_analyzed": 1000,
  "overall_drift_detected": true,
  "features_drifting": 2,
  "alerts_generated": 3,
  "recommendation": "2 feature(s) showing drift - investigate data sources"
}
```

### Get Active Alerts

```http
GET /monitoring/alerts/active?level=high&alert_type=data_drift
```

### Resolve Alert

```http
POST /monitoring/alerts/{alert_id}/resolve?resolved_by=analyst
```

### Get Statistics

```http
GET /monitoring/drift/statistics
```

### Get Baseline Info

```http
GET /monitoring/baselines
GET /monitoring/baselines/feature/{feature_name}
GET /monitoring/baselines/model/{model_version}
```

## Notification Callbacks

Configure custom notification handlers:

```python
def slack_notification(alert: DriftAlert) -> None:
    """Send alert to Slack."""
    import requests

    webhook_url = "https://hooks.slack.com/services/YOUR/WEBHOOK/URL"

    message = {
        "text": f"🚨 Drift Alert: {alert.title}",
        "attachments": [{
            "color": "danger" if alert.level == "high" else "warning",
            "fields": [
                {"title": "Level", "value": alert.level.upper(), "short": True},
                {"title": "Feature", "value": alert.feature_name or "N/A", "short": True},
                {"title": "Message", "value": alert.message, "short": False},
            ]
        }]
    }

    requests.post(webhook_url, json=message)

# Add callback
alert_manager.add_notification_callback(slack_notification)
```

## Integration with Continuous Learning

Drift detection can trigger automatic retraining:

```python
from src.continuous_learning import ContinuousLearningPipeline

def trigger_retraining(alert: DriftAlert) -> None:
    """Trigger retraining on critical drift."""
    if alert.level in ["high", "critical"]:
        pipeline = ContinuousLearningPipeline()
        should_retrain, reason = pipeline.should_retrain()

        if should_retrain:
            logger.warning(f"Triggering retraining due to drift: {alert.title}")
            pipeline.retrain()

alert_manager.add_notification_callback(trigger_retraining)
```

## Best Practices

### 1. Baseline Creation

- Create baselines from **validation set**, not training set
- Include at least **1000 samples** for statistical significance
- Update baselines when model is retrained
- Version baselines alongside models

### 2. Sample Window Size

- Use window size of **1000-10000** samples
- Larger windows: More stable, slower to detect drift
- Smaller windows: Faster detection, more false positives

### 3. Check Interval

- Run checks every **1-6 hours** in production
- More frequent for critical systems
- Less frequent for stable models

### 4. Alert Thresholds

- Start conservative (higher thresholds)
- Tune based on false positive rate
- Different thresholds for different features

### 5. Feature Selection

- Monitor **critical features** (e.g., entropy, file size)
- Avoid monitoring too many features (noise)
- Focus on features with high feature importance

### 6. Performance Monitoring

- Requires **ground truth labels** (feedback loop)
- Collect labels from:
  - Analyst reviews
  - VirusTotal verdicts
  - Sandbox results
  - User reports

## Troubleshooting

### No Drift Detected (but expected)

- Check baseline exists for model version
- Verify sufficient production samples (≥100)
- Review alert thresholds (may be too high)
- Ensure baselines are from correct distribution

### Too Many False Positive Alerts

- Increase alert thresholds
- Reduce check frequency
- Enable alert deduplication (default: 1 hour)
- Review baseline quality

### High Memory Usage

- Reduce `window_size` in DriftDetector
- Reduce `max_distribution_samples` in baseline creation
- Clean old production samples periodically

### Drift Checks Too Slow

- Set `run_all_tests=False` (use KS test only)
- Reduce number of features monitored
- Increase check interval
- Run checks in background thread

## Examples

### Example 1: Basic Setup

```python
from src.monitoring import DriftDetector, BaselineManager, AlertManager

# Initialize
baseline_mgr = BaselineManager("baselines")
baseline_mgr.load_all()

alert_mgr = AlertManager("drift_alerts.db")
detector = DriftDetector(baseline_mgr, alert_mgr, model_version="v1.0.0")

# Add samples (in prediction loop)
for sample in production_samples:
    detector.add_production_sample(
        prediction=sample.prediction,
        confidence=sample.confidence,
    )

# Check drift (scheduled job)
report = detector.check_drift()
if report.overall_drift_detected:
    print(f"⚠️  Drift detected! {report.recommendation}")
```

### Example 2: Feature-Level Monitoring

```python
# Define features to monitor
feature_names = [
    "entropy",
    "file_size",
    "section_count",
    "import_count",
    "export_count",
]

# Create baselines for each feature
for i, name in enumerate(feature_names):
    baseline_mgr.create_feature_baseline(
        feature_name=name,
        data=training_features[:, i],
        feature_type="continuous",
    )

# Check drift
report = detector.check_drift(feature_names=feature_names, run_all_tests=True)

# Review feature-specific drift
for result in report.feature_drift_results:
    if result.is_drifting:
        print(f"Feature '{result.feature_name}' is drifting:")
        print(f"  Metric: {result.metric_type} = {result.value:.4f}")
        print(f"  Severity: {result.severity}")
```

### Example 3: Performance Monitoring with Feedback

```python
# Collect ground truth labels (from analyst feedback, VirusTotal, etc.)
feedback_samples = get_analyst_feedback()

for sample in feedback_samples:
    detector.add_production_sample(
        prediction=sample.predicted_label,
        confidence=sample.confidence,
        true_label=sample.true_label,  # Ground truth
        sample_hash=sample.sha256,
    )

# Drift check will include performance metrics
report = detector.check_drift()

if report.current_fpr and report.baseline_fpr:
    fpr_increase = report.current_fpr - report.baseline_fpr
    if fpr_increase > 0.02:
        print(f"⚠️  FPR increased by {fpr_increase:.2%}")
```

## Performance Considerations

- **Baseline storage**: ~1-10 MB per model version
- **Memory usage**: ~10-100 MB for 10k sample window
- **Check duration**: 0.1-2 seconds (depends on tests run)
- **Prometheus overhead**: Minimal (<1% CPU)

## Security Considerations

- Baselines contain statistical data (not raw samples)
- Alert database stores metadata only
- No sensitive data in Prometheus metrics
- Drift reports can be archived/encrypted

## References

- [Population Stability Index](https://www.listendata.com/2015/05/population-stability-index.html)
- [Maximum Mean Discrepancy](https://jmlr.csail.mit.edu/papers/v13/gretton12a.html)
- [Kolmogorov-Smirnov Test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html)
- [Model Monitoring Best Practices](https://christophergs.com/machine-learning/2020/03/14/how-to-monitor-machine-learning-models/)
