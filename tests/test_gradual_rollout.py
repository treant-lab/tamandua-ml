"""
Tests for gradual rollout implementation.
"""

import pytest
import time
from unittest.mock import Mock

from src.deployment.gradual_rollout import (
    GradualRollout,
    RolloutConfig,
    RolloutStatus,
    RolloutMetrics,
)


@pytest.fixture
def old_model():
    """Mock old model."""
    return Mock()


@pytest.fixture
def new_model():
    """Mock new model."""
    return Mock()


@pytest.fixture
def config():
    """Create rollout config."""
    return RolloutConfig(
        initial_percentage=10,
        increase_step=20,
        increase_interval_seconds=10,  # Short for testing
        rollback_threshold=0.05,
        min_samples_per_step=10,
        max_error_rate=0.1,
        automatic_increase=True,
        target_percentage=100,
    )


@pytest.fixture
def rollout(old_model, new_model, config):
    """Create GradualRollout instance."""
    return GradualRollout(
        old_model=old_model,
        new_model=new_model,
        config=config,
        model_name="test_model",
    )


def test_rollout_initialization(rollout, config):
    """Test rollout initialization."""
    assert rollout.current_percentage == 0
    assert rollout.status == RolloutStatus.NOT_STARTED
    assert rollout.config == config


def test_start_rollout(rollout, config):
    """Test starting rollout."""
    rollout.start_rollout()

    assert rollout.status == RolloutStatus.IN_PROGRESS
    assert rollout.current_percentage == config.initial_percentage
    assert len(rollout.history) == 1
    assert rollout.history[0].action == "started"


def test_start_rollout_already_started(rollout):
    """Test starting rollout when already in progress."""
    rollout.start_rollout()
    assert rollout.status == RolloutStatus.IN_PROGRESS

    # Try starting again
    rollout.start_rollout()
    # Should still be in progress, no change
    assert rollout.status == RolloutStatus.IN_PROGRESS


def test_select_model_not_started(rollout, old_model):
    """Test model selection before rollout starts."""
    model, version = rollout.select_model("test_request_123")

    assert model == old_model
    assert version == "old"


def test_select_model_hash_based(rollout, old_model, new_model):
    """Test hash-based model selection."""
    rollout.start_rollout()

    # Test with multiple request IDs
    selections = {}
    for i in range(100):
        request_id = f"request_{i}"
        model, version = rollout.select_model(request_id)
        selections[version] = selections.get(version, 0) + 1

    # With 10% rollout, approximately 10 should go to new model
    # Allow some variance (5-15%)
    assert 5 <= selections.get("new", 0) <= 15
    assert 85 <= selections.get("old", 0) <= 95


def test_select_model_consistent_hashing(rollout):
    """Test that same request ID gets same model."""
    rollout.start_rollout()

    request_id = "consistent_test"

    # Call multiple times with same ID
    results = [rollout.select_model(request_id)[1] for _ in range(10)]

    # All should be the same
    assert len(set(results)) == 1


def test_select_model_completed(rollout, new_model):
    """Test model selection after rollout completes."""
    rollout.status = RolloutStatus.COMPLETED

    model, version = rollout.select_model("test_request")

    assert model == new_model
    assert version == "new"


def test_select_model_rolled_back(rollout, old_model):
    """Test model selection after rollback."""
    rollout.status = RolloutStatus.ROLLED_BACK

    model, version = rollout.select_model("test_request")

    assert model == old_model
    assert version == "old"


def test_record_prediction(rollout):
    """Test recording prediction results."""
    # Record new model predictions
    rollout.record_prediction("new", correct=True, latency_ms=10.5)
    rollout.record_prediction("new", correct=False, latency_ms=12.0)
    rollout.record_prediction("new", correct=True, latency_ms=11.0, error=True)

    # Record old model predictions
    rollout.record_prediction("old", correct=True, latency_ms=9.0)
    rollout.record_prediction("old", correct=True, latency_ms=10.0)

    assert rollout._new_model_requests == 3
    assert rollout._new_model_correct == 2
    assert rollout._new_model_errors == 1
    assert rollout._old_model_requests == 2
    assert rollout._old_model_correct == 2


def test_calculate_metrics(rollout):
    """Test metrics calculation."""
    # Add some predictions
    rollout.record_prediction("new", correct=True, latency_ms=10.0)
    rollout.record_prediction("new", correct=True, latency_ms=12.0)
    rollout.record_prediction("new", correct=False, latency_ms=11.0)

    rollout.record_prediction("old", correct=True, latency_ms=9.0)
    rollout.record_prediction("old", correct=True, latency_ms=10.0)

    metrics = rollout._calculate_metrics()

    # New model: 2/3 correct = 0.667
    assert abs(metrics.new_model_accuracy - 0.667) < 0.01

    # Old model: 2/2 correct = 1.0
    assert metrics.old_model_accuracy == 1.0

    # Average latencies
    assert abs(metrics.new_model_avg_latency - 11.0) < 0.01
    assert abs(metrics.old_model_avg_latency - 9.5) < 0.01


def test_should_increase_good_metrics(rollout):
    """Test increase decision with good metrics."""
    rollout.start_rollout()

    # Add good predictions for new model
    for _ in range(20):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)

    for _ in range(20):
        rollout.record_prediction("old", correct=True, latency_ms=10.0)

    # Wait for interval
    rollout.last_increase_time = time.time() - 20

    metrics = rollout._calculate_metrics()
    should_increase = rollout._should_increase(metrics)

    assert should_increase is True


def test_should_increase_bad_metrics(rollout):
    """Test increase decision with bad metrics."""
    rollout.start_rollout()

    # New model has lower accuracy
    for _ in range(10):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)
    for _ in range(10):
        rollout.record_prediction("new", correct=False, latency_ms=10.0)

    # Old model has high accuracy
    for _ in range(20):
        rollout.record_prediction("old", correct=True, latency_ms=10.0)

    rollout.last_increase_time = time.time() - 20

    metrics = rollout._calculate_metrics()
    should_increase = rollout._should_increase(metrics)

    assert should_increase is False


def test_should_rollback_high_error_rate(rollout):
    """Test rollback decision with high error rate."""
    # Add errors
    for _ in range(15):
        rollout.record_prediction("new", correct=True, latency_ms=10.0, error=True)

    metrics = rollout._calculate_metrics()
    should_rollback = rollout._should_rollback(metrics)

    # Error rate: 15/15 = 1.0 > 0.1 threshold
    assert should_rollback is True


def test_should_rollback_accuracy_degradation(rollout):
    """Test rollback decision with accuracy degradation."""
    # New model: 50% accuracy
    for _ in range(10):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)
    for _ in range(10):
        rollout.record_prediction("new", correct=False, latency_ms=10.0)

    # Old model: 95% accuracy
    for _ in range(19):
        rollout.record_prediction("old", correct=True, latency_ms=10.0)
    rollout.record_prediction("old", correct=False, latency_ms=10.0)

    metrics = rollout._calculate_metrics()
    should_rollback = rollout._should_rollback(metrics)

    # Accuracy diff: 0.95 - 0.5 = 0.45 > 0.05 threshold
    assert should_rollback is True


def test_automatic_increase(rollout):
    """Test automatic percentage increase."""
    rollout.start_rollout()
    initial_percentage = rollout.current_percentage

    # Add good metrics
    for _ in range(20):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)
        rollout.record_prediction("old", correct=True, latency_ms=10.0)

    # Fast-forward time
    rollout.last_increase_time = time.time() - 20

    rollout.check_and_update_rollout()

    # Should have increased
    assert rollout.current_percentage > initial_percentage


def test_automatic_rollback(rollout):
    """Test automatic rollback."""
    rollout.start_rollout()

    # Add bad metrics (high error rate)
    for _ in range(20):
        rollout.record_prediction("new", correct=True, latency_ms=10.0, error=True)

    rollout.check_and_update_rollout()

    # Should have rolled back
    assert rollout.status == RolloutStatus.ROLLED_BACK
    assert rollout.current_percentage == 0


def test_pause_resume(rollout):
    """Test pause and resume."""
    rollout.start_rollout()
    assert rollout.status == RolloutStatus.IN_PROGRESS

    rollout.pause()
    assert rollout.status == RolloutStatus.PAUSED

    rollout.resume()
    assert rollout.status == RolloutStatus.IN_PROGRESS


def test_manual_rollback(rollout):
    """Test manual rollback."""
    rollout.start_rollout()

    # Add some predictions
    for _ in range(5):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)

    rollout.manual_rollback(reason="Testing manual rollback")

    assert rollout.status == RolloutStatus.ROLLED_BACK
    assert rollout.current_percentage == 0
    assert len(rollout.history) >= 2


def test_rollout_to_completion(rollout):
    """Test full rollout to 100%."""
    rollout.start_rollout()

    # Simulate multiple successful increases
    while rollout.current_percentage < 100:
        # Add good metrics
        for _ in range(20):
            rollout.record_prediction("new", correct=True, latency_ms=10.0)
            rollout.record_prediction("old", correct=True, latency_ms=10.0)

        # Fast-forward time
        rollout.last_increase_time = time.time() - 20

        rollout.check_and_update_rollout()

        # Prevent infinite loop
        if rollout.status == RolloutStatus.COMPLETED:
            break

    assert rollout.status == RolloutStatus.COMPLETED
    assert rollout.current_percentage == 100


def test_insufficient_samples(rollout):
    """Test that increase doesn't happen with insufficient samples."""
    rollout.start_rollout()

    # Add only a few predictions
    for _ in range(5):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)

    rollout.last_increase_time = time.time() - 20

    # Should not update (min_samples_per_step is 10)
    updated = rollout.check_and_update_rollout()
    assert updated is False


def test_get_status(rollout):
    """Test getting rollout status."""
    rollout.start_rollout()

    # Add some predictions
    for _ in range(10):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)
        rollout.record_prediction("old", correct=True, latency_ms=9.0)

    status = rollout.get_status()

    assert status["status"] == RolloutStatus.IN_PROGRESS.value
    assert status["current_percentage"] == rollout.current_percentage
    assert status["model_name"] == "test_model"
    assert "metrics" in status
    assert "config" in status


def test_history_tracking(rollout):
    """Test rollout history tracking."""
    rollout.start_rollout()

    # Manually add increase
    rollout.current_percentage = 30
    rollout._add_history(
        action="increased",
        reason="Test increase",
    )

    assert len(rollout.history) == 2  # start + increase
    assert rollout.history[0].action == "started"
    assert rollout.history[1].action == "increased"


def test_reset_metrics(rollout):
    """Test metrics reset."""
    # Add predictions
    for _ in range(10):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)
        rollout.record_prediction("old", correct=True, latency_ms=9.0)

    assert rollout._new_model_requests == 10
    assert rollout._old_model_requests == 10

    rollout._reset_metrics()

    assert rollout._new_model_requests == 0
    assert rollout._old_model_requests == 0
    assert len(rollout._new_model_latencies) == 0
    assert len(rollout._old_model_latencies) == 0
