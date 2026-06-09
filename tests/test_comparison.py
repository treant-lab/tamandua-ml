"""
Tests for model comparison metrics.
"""

import pytest
import json
import os
import tempfile

from src.shadow.comparison import (
    ModelComparison,
    ComparisonRecord,
    ComparisonMetrics,
)


@pytest.fixture
def comparison():
    """Create ModelComparison instance."""
    return ModelComparison(max_records=100)


def test_comparison_initialization(comparison):
    """Test comparison initialization."""
    assert comparison.max_records == 100
    assert len(comparison.records) == 0


def test_add_comparison(comparison):
    """Test adding comparison record."""
    comparison.add_comparison(
        sample_id="test_sample",
        production_pred="malicious",
        production_conf=0.95,
        shadow_pred="malicious",
        shadow_conf=0.92,
        production_latency=10.5,
        shadow_latency=12.3,
    )

    assert len(comparison.records) == 1
    record = comparison.records[0]
    assert record.sample_id == "test_sample"
    assert record.agreement is True
    assert abs(record.conf_diff - 0.03) < 0.01


def test_comparison_agreement(comparison):
    """Test agreement tracking."""
    # Add agreeing predictions
    for i in range(5):
        comparison.add_comparison(
            sample_id=f"sample_{i}",
            production_pred="malicious",
            production_conf=0.95,
            shadow_pred="malicious",
            shadow_conf=0.92,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    metrics = comparison.get_metrics()
    assert metrics.total_comparisons == 5
    assert metrics.agreements == 5
    assert metrics.disagreements == 0
    assert metrics.agreement_rate == 1.0


def test_comparison_disagreement(comparison):
    """Test disagreement tracking."""
    # Add disagreeing predictions
    comparison.add_comparison(
        sample_id="sample_1",
        production_pred="malicious",
        production_conf=0.95,
        shadow_pred="benign",
        shadow_conf=0.85,
        production_latency=10.0,
        shadow_latency=11.0,
    )

    comparison.add_comparison(
        sample_id="sample_2",
        production_pred="benign",
        production_conf=0.88,
        shadow_pred="malicious",
        shadow_conf=0.90,
        production_latency=9.0,
        shadow_latency=10.0,
    )

    metrics = comparison.get_metrics()
    assert metrics.total_comparisons == 2
    assert metrics.disagreements == 2
    assert metrics.agreement_rate == 0.0


def test_mixed_comparisons(comparison):
    """Test mixed agreement/disagreement."""
    # 3 agreements, 2 disagreements
    agreements = [
        ("malicious", "malicious"),
        ("benign", "benign"),
        ("suspicious", "suspicious"),
    ]
    disagreements = [
        ("malicious", "benign"),
        ("benign", "malicious"),
    ]

    for prod, shadow in agreements:
        comparison.add_comparison(
            sample_id=f"agree_{prod}",
            production_pred=prod,
            production_conf=0.9,
            shadow_pred=shadow,
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    for prod, shadow in disagreements:
        comparison.add_comparison(
            sample_id=f"disagree_{prod}_{shadow}",
            production_pred=prod,
            production_conf=0.9,
            shadow_pred=shadow,
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    metrics = comparison.get_metrics()
    assert metrics.total_comparisons == 5
    assert metrics.agreements == 3
    assert metrics.disagreements == 2
    assert metrics.agreement_rate == 0.6


def test_confidence_diff_metrics(comparison):
    """Test confidence difference metrics."""
    # Add comparisons with varying confidence differences
    comparisons_data = [
        (0.95, 0.90),  # diff: 0.05
        (0.85, 0.70),  # diff: 0.15
        (0.90, 0.85),  # diff: 0.05
    ]

    for prod_conf, shadow_conf in comparisons_data:
        comparison.add_comparison(
            sample_id="test",
            production_pred="malicious",
            production_conf=prod_conf,
            shadow_pred="malicious",
            shadow_conf=shadow_conf,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    metrics = comparison.get_metrics()
    # Average: (0.05 + 0.15 + 0.05) / 3 = 0.0833
    assert abs(metrics.avg_confidence_diff - 0.0833) < 0.01
    assert metrics.max_confidence_diff == 0.15


def test_latency_metrics(comparison):
    """Test latency metrics."""
    latencies = [
        (10.0, 12.0),
        (15.0, 14.0),
        (20.0, 22.0),
    ]

    for prod_latency, shadow_latency in latencies:
        comparison.add_comparison(
            sample_id="test",
            production_pred="malicious",
            production_conf=0.9,
            shadow_pred="malicious",
            shadow_conf=0.85,
            production_latency=prod_latency,
            shadow_latency=shadow_latency,
        )

    metrics = comparison.get_metrics()
    # Average production: (10 + 15 + 20) / 3 = 15.0
    # Average shadow: (12 + 14 + 22) / 3 = 16.0
    assert abs(metrics.avg_production_latency - 15.0) < 0.01
    assert abs(metrics.avg_shadow_latency - 16.0) < 0.01


def test_prediction_counts(comparison):
    """Test prediction counts."""
    predictions = [
        ("malicious", "malicious"),
        ("malicious", "benign"),
        ("benign", "benign"),
        ("benign", "malicious"),
        ("suspicious", "malicious"),
    ]

    for prod, shadow in predictions:
        comparison.add_comparison(
            sample_id="test",
            production_pred=prod,
            production_conf=0.9,
            shadow_pred=shadow,
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    metrics = comparison.get_metrics()
    assert metrics.production_predictions["malicious"] == 2
    assert metrics.production_predictions["benign"] == 2
    assert metrics.production_predictions["suspicious"] == 1
    assert metrics.shadow_predictions["malicious"] == 3
    assert metrics.shadow_predictions["benign"] == 2


def test_confusion_matrix(comparison):
    """Test confusion matrix generation."""
    predictions = [
        ("malicious", "malicious"),  # TP
        ("malicious", "benign"),  # FN
        ("benign", "benign"),  # TN
        ("benign", "malicious"),  # FP
    ]

    for prod, shadow in predictions:
        comparison.add_comparison(
            sample_id="test",
            production_pred=prod,
            production_conf=0.9,
            shadow_pred=shadow,
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    metrics = comparison.get_metrics()
    confusion = metrics.confusion_matrix

    assert confusion["malicious"]["malicious"] == 1
    assert confusion["malicious"]["benign"] == 1
    assert confusion["benign"]["benign"] == 1
    assert confusion["benign"]["malicious"] == 1


def test_get_disagreements(comparison):
    """Test getting disagreement records."""
    # Add 3 agreements and 2 disagreements
    for i in range(3):
        comparison.add_comparison(
            sample_id=f"agree_{i}",
            production_pred="malicious",
            production_conf=0.9,
            shadow_pred="malicious",
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    for i in range(2):
        comparison.add_comparison(
            sample_id=f"disagree_{i}",
            production_pred="malicious",
            production_conf=0.9,
            shadow_pred="benign",
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    disagreements = comparison.get_disagreements()
    assert len(disagreements) == 2
    assert all(not r.agreement for r in disagreements)


def test_get_high_confidence_disagreements(comparison):
    """Test getting high-confidence disagreements."""
    # Add low-confidence disagreement
    comparison.add_comparison(
        sample_id="low_conf",
        production_pred="malicious",
        production_conf=0.6,
        shadow_pred="benign",
        shadow_conf=0.55,
        production_latency=10.0,
        shadow_latency=11.0,
    )

    # Add high-confidence disagreement
    comparison.add_comparison(
        sample_id="high_conf",
        production_pred="malicious",
        production_conf=0.95,
        shadow_pred="benign",
        shadow_conf=0.92,
        production_latency=10.0,
        shadow_latency=11.0,
    )

    high_conf = comparison.get_high_confidence_disagreements(min_confidence=0.8)
    assert len(high_conf) == 1
    assert high_conf[0].sample_id == "high_conf"


def test_max_records_limit(comparison):
    """Test max records limit."""
    comparison_limited = ModelComparison(max_records=10)

    # Add 15 comparisons
    for i in range(15):
        comparison_limited.add_comparison(
            sample_id=f"sample_{i}",
            production_pred="malicious",
            production_conf=0.9,
            shadow_pred="malicious",
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    # Should only keep last 10
    assert len(comparison_limited.records) == 10
    # Should have first record removed
    assert comparison_limited.records[0].sample_id == "sample_5"


def test_calculate_accuracy(comparison):
    """Test accuracy calculation with ground truth."""
    # Add predictions
    comparisons_data = [
        ("sample_1", "malicious", "malicious"),
        ("sample_2", "malicious", "benign"),
        ("sample_3", "benign", "benign"),
        ("sample_4", "benign", "malicious"),
    ]

    for sample_id, prod_pred, shadow_pred in comparisons_data:
        comparison.add_comparison(
            sample_id=sample_id,
            production_pred=prod_pred,
            production_conf=0.9,
            shadow_pred=shadow_pred,
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    # Ground truth
    ground_truth = {
        "sample_1": "malicious",
        "sample_2": "malicious",
        "sample_3": "benign",
        "sample_4": "benign",
    }

    accuracy = comparison.calculate_accuracy(ground_truth)

    # Production: 4/4 correct = 1.0
    # Shadow: 2/4 correct = 0.5
    assert accuracy["production_accuracy"] == 1.0
    assert accuracy["shadow_accuracy"] == 0.5
    assert accuracy["accuracy_diff"] == -0.5
    assert accuracy["total_evaluated"] == 4


def test_reset(comparison):
    """Test reset functionality."""
    # Add some comparisons
    for i in range(5):
        comparison.add_comparison(
            sample_id=f"sample_{i}",
            production_pred="malicious",
            production_conf=0.9,
            shadow_pred="malicious",
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    assert len(comparison.records) == 5

    comparison.reset()

    assert len(comparison.records) == 0
    metrics = comparison.get_metrics()
    assert metrics.total_comparisons == 0


def test_export_json(comparison):
    """Test JSON export."""
    # Add some comparisons
    for i in range(3):
        comparison.add_comparison(
            sample_id=f"sample_{i}",
            production_pred="malicious",
            production_conf=0.9,
            shadow_pred="malicious",
            shadow_conf=0.85,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    # Export to temporary file
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".json") as f:
        filepath = f.name

    try:
        comparison.export_json(filepath)

        # Read and verify
        with open(filepath, "r") as f:
            data = json.load(f)

        assert "metrics" in data
        assert "records" in data
        assert len(data["records"]) == 3
        assert data["metrics"]["total_comparisons"] == 3

    finally:
        os.unlink(filepath)


def test_empty_metrics(comparison):
    """Test metrics with no comparisons."""
    metrics = comparison.get_metrics()

    assert metrics.total_comparisons == 0
    assert metrics.agreements == 0
    assert metrics.disagreements == 0
    assert metrics.agreement_rate == 0.0
    assert metrics.avg_confidence_diff == 0.0
    assert metrics.max_confidence_diff == 0.0


def test_comparison_record_derived_fields():
    """Test ComparisonRecord derived fields."""
    record = ComparisonRecord(
        sample_id="test",
        production_pred="malicious",
        production_conf=0.95,
        shadow_pred="benign",
        shadow_conf=0.85,
        production_latency=10.5,
        shadow_latency=12.3,
    )

    # Agreement should be False (different predictions)
    assert record.agreement is False

    # Confidence difference
    assert abs(record.conf_diff - 0.10) < 0.01

    # Latency difference
    assert abs(record.latency_diff - 1.8) < 0.01
