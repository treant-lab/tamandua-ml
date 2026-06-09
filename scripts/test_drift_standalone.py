"""
Standalone test script for drift detection system.

This tests the core functionality without requiring full environment setup.
"""

import sys
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

print("=" * 80)
print("Drift Detection System - Standalone Test")
print("=" * 80)
print()

# Test 1: Import modules
print("Test 1: Importing modules...")
try:
    from src.monitoring.drift_metrics import DriftMetrics, DriftResult
    from src.monitoring.baseline_manager import BaselineManager, FeatureBaseline, ModelBaseline
    from src.monitoring.alerts import AlertManager, AlertLevel, AlertType
    print("✓ All core modules imported successfully")
except Exception as e:
    print(f"X Import failed: {e}")
    sys.exit(1)

print()

# Test 2: DriftMetrics - KS Test
print("Test 2: Kolmogorov-Smirnov Test...")
metrics = DriftMetrics()

baseline = np.random.randn(1000)
current_no_drift = np.random.randn(1000)
current_with_drift = np.random.randn(1000) + 2.0  # Shifted

result_no_drift = metrics.kolmogorov_smirnov_test(baseline, current_no_drift, "test_feature")
result_with_drift = metrics.kolmogorov_smirnov_test(baseline, current_with_drift, "test_feature")

print(f"  No drift: p-value={result_no_drift.p_value:.4f}, drifting={result_no_drift.is_drifting}")
print(f"  With drift: p-value={result_with_drift.p_value:.6f}, drifting={result_with_drift.is_drifting}")

assert not result_no_drift.is_drifting, "Should not detect drift in identical distributions"
assert result_with_drift.is_drifting, "Should detect drift in shifted distributions"
print("✓ KS test working correctly")
print()

# Test 3: DriftMetrics - PSI
print("Test 3: Population Stability Index...")
result_psi = metrics.population_stability_index(baseline, current_with_drift, "test_feature")
print(f"  PSI value: {result_psi.value:.4f}")
print(f"  Drifting: {result_psi.is_drifting}")
print(f"  Severity: {result_psi.severity}")
assert result_psi.value > 0, "PSI should be positive"
print("✓ PSI calculation working")
print()

# Test 4: DriftMetrics - MMD
print("Test 4: Maximum Mean Discrepancy...")
baseline_2d = np.random.randn(500, 10)
current_2d = np.random.randn(500, 10) + 1.5

result_mmd = metrics.maximum_mean_discrepancy(baseline_2d, current_2d, "test_features")
print(f"  MMD value: {result_mmd.value:.4f}")
print(f"  Drifting: {result_mmd.is_drifting}")
assert result_mmd.value > 0, "MMD should be positive for different distributions"
print("✓ MMD calculation working")
print()

# Test 5: BaselineManager
print("Test 5: Baseline Manager...")
import tempfile
import shutil

tmpdir = tempfile.mkdtemp()

try:
    manager = BaselineManager(baseline_dir=tmpdir)

    # Create feature baseline
    feature_data = np.random.randn(1000)
    feature_baseline = manager.create_feature_baseline(
        "entropy", feature_data, feature_type="continuous"
    )

    print(f"  Created feature baseline: {feature_baseline.feature_name}")
    print(f"    Samples: {feature_baseline.samples}")
    print(f"    Mean: {feature_baseline.mean:.4f}")
    print(f"    Std: {feature_baseline.std:.4f}")

    # Create model baseline
    predictions = np.random.randint(0, 2, size=1000)
    confidences = np.random.rand(1000)
    labels = np.random.randint(0, 2, size=1000)

    model_baseline = manager.create_model_baseline(
        "v1.0.0", predictions, confidences, labels
    )

    print(f"  Created model baseline: {model_baseline.model_version}")
    print(f"    Accuracy: {model_baseline.accuracy:.4f}")
    print(f"    FPR: {model_baseline.fpr:.4f}")
    print(f"    FNR: {model_baseline.fnr:.4f}")

    # Save and load
    manager.save_feature_baseline("entropy")
    manager.save_model_baseline("v1.0.0")

    manager2 = BaselineManager(baseline_dir=tmpdir)
    loaded_feature = manager2.load_feature_baseline("entropy")
    loaded_model = manager2.load_model_baseline("v1.0.0")

    assert loaded_feature.samples == feature_baseline.samples
    assert loaded_model.accuracy == model_baseline.accuracy

    print("✓ Baseline save/load working")

finally:
    shutil.rmtree(tmpdir)

print()

# Test 6: AlertManager
print("Test 6: Alert Manager...")

tmpdir = tempfile.mkdtemp()

try:
    alert_mgr = AlertManager(db_path=f"{tmpdir}/alerts.db")

    # Create alert
    alert = alert_mgr.create_alert(
        alert_type=AlertType.DATA_DRIFT,
        level=AlertLevel.HIGH,
        title="Test Drift Alert",
        message="This is a test alert",
        feature_name="entropy",
        metric_name="ks_test",
        metric_value=0.5,
        threshold=0.05,
    )

    print(f"  Created alert: {alert.alert_id}")
    print(f"    Type: {alert.alert_type.value}")
    print(f"    Level: {alert.level.value}")
    print(f"    Title: {alert.title}")

    # Get active alerts
    active = alert_mgr.get_active_alerts()
    assert len(active) == 1, "Should have 1 active alert"

    # Resolve alert
    success = alert_mgr.resolve_alert(alert.alert_id, "test")
    assert success, "Should resolve alert"

    active = alert_mgr.get_active_alerts()
    assert len(active) == 0, "Should have 0 active alerts after resolution"

    print("✓ Alert management working")

finally:
    shutil.rmtree(tmpdir)

print()

# Test 7: Full integration (without DriftDetector to avoid prometheus dependency)
print("Test 7: Integration Test...")

tmpdir = tempfile.mkdtemp()

try:
    # Create baselines
    baseline_mgr = BaselineManager(baseline_dir=tmpdir)

    train_predictions = np.random.randint(0, 2, size=1000)
    train_confidences = np.random.rand(1000)
    train_labels = np.random.randint(0, 2, size=1000)

    model_baseline = baseline_mgr.create_model_baseline(
        "v1.0.0", train_predictions, train_confidences, train_labels
    )

    baseline_mgr.save_model_baseline("v1.0.0")

    # Simulate production data
    prod_predictions = np.random.randint(0, 2, size=500)
    prod_confidences = np.random.rand(500)

    # Check for drift
    drift_metrics = DriftMetrics()

    ks_result = drift_metrics.kolmogorov_smirnov_test(
        model_baseline.prediction_distribution,
        prod_predictions.astype(float),
        "predictions",
    )

    conf_result = drift_metrics.kolmogorov_smirnov_test(
        model_baseline.confidence_distribution,
        prod_confidences,
        "confidence",
    )

    print(f"  Prediction drift: {ks_result.is_drifting} (p={ks_result.p_value:.4f})")
    print(f"  Confidence drift: {conf_result.is_drifting} (p={conf_result.p_value:.4f})")

    print("✓ Integration test passed")

finally:
    shutil.rmtree(tmpdir)

print()
print("=" * 80)
print("All tests passed! ✓")
print("=" * 80)
print()
print("Note: Full DriftDetector tests require prometheus_client dependency.")
print("Install with: pip install prometheus-client")
