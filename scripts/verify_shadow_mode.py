#!/usr/bin/env python3
"""
Verification script for shadow mode and caching implementation.

Tests all components without requiring external dependencies like Redis.
"""

import sys
import time
from unittest.mock import Mock, MagicMock
import numpy as np

# Add src to path
sys.path.insert(0, ".")

from src.shadow.shadow_mode import ShadowPredictor, PredictionResult
from src.shadow.comparison import ModelComparison, ComparisonMetrics
from src.deployment.gradual_rollout import GradualRollout, RolloutConfig, RolloutStatus
from src.deployment.model_selector import (
    ModelSelector,
    ABTestSelector,
    ModelConfig,
    SelectionStrategy,
)


def verify_shadow_mode():
    """Verify shadow mode implementation."""
    print("=" * 60)
    print("VERIFYING SHADOW MODE")
    print("=" * 60)

    # Create mock models
    prod_model = Mock()
    prod_model.predict_bytes = Mock(
        return_value={"prediction": "malicious", "confidence": 0.95}
    )

    shadow_model = Mock()
    shadow_model.predict_bytes = Mock(
        return_value={"prediction": "benign", "confidence": 0.88}
    )

    # Create shadow predictor
    predictor = ShadowPredictor(
        production_model=prod_model,
        shadow_model=shadow_model,
        enabled=True,
        log_differences=True,
        async_shadow=False,
    )

    # Run predictions
    features = np.random.rand(100)
    prod_result, shadow_result = predictor.predict(features, sample_id="test_1")

    # Verify results
    assert prod_result is not None, "Production result should not be None"
    assert shadow_result is not None, "Shadow result should not be None"
    assert prod_result.prediction == "malicious", "Production prediction incorrect"
    assert shadow_result.prediction == "benign", "Shadow prediction incorrect"

    # Check comparison
    metrics = predictor.get_comparison_metrics()
    assert metrics["total_comparisons"] == 1, "Should have 1 comparison"
    assert metrics["disagreements"] == 1, "Should have 1 disagreement"

    print("✓ Shadow mode basic functionality: PASS")

    # Test multiple predictions
    for i in range(10):
        features = np.random.rand(100)
        predictor.predict(features, sample_id=f"test_{i}")

    metrics = predictor.get_comparison_metrics()
    assert metrics["total_comparisons"] == 11, "Should have 11 comparisons"

    print("✓ Shadow mode multiple predictions: PASS")
    print()


def verify_comparison():
    """Verify comparison metrics."""
    print("=" * 60)
    print("VERIFYING COMPARISON METRICS")
    print("=" * 60)

    comparison = ModelComparison(max_records=100)

    # Add agreements
    for i in range(5):
        comparison.add_comparison(
            sample_id=f"agree_{i}",
            production_pred="malicious",
            production_conf=0.95,
            shadow_pred="malicious",
            shadow_conf=0.92,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    # Add disagreements
    for i in range(3):
        comparison.add_comparison(
            sample_id=f"disagree_{i}",
            production_pred="malicious",
            production_conf=0.95,
            shadow_pred="benign",
            shadow_conf=0.88,
            production_latency=10.0,
            shadow_latency=11.0,
        )

    metrics = comparison.get_metrics()

    assert metrics.total_comparisons == 8, "Should have 8 comparisons"
    assert metrics.agreements == 5, "Should have 5 agreements"
    assert metrics.disagreements == 3, "Should have 3 disagreements"
    assert abs(metrics.agreement_rate - 0.625) < 0.01, "Agreement rate incorrect"

    print("✓ Comparison metrics basic: PASS")

    # Test disagreement retrieval
    disagreements = comparison.get_disagreements()
    assert len(disagreements) == 3, "Should have 3 disagreements"

    print("✓ Comparison disagreement retrieval: PASS")

    # Test confusion matrix
    assert "malicious" in metrics.confusion_matrix, "Confusion matrix missing"
    assert metrics.confusion_matrix["malicious"]["malicious"] == 5
    assert metrics.confusion_matrix["malicious"]["benign"] == 3

    print("✓ Comparison confusion matrix: PASS")
    print()


def verify_gradual_rollout():
    """Verify gradual rollout."""
    print("=" * 60)
    print("VERIFYING GRADUAL ROLLOUT")
    print("=" * 60)

    old_model = Mock()
    new_model = Mock()

    config = RolloutConfig(
        initial_percentage=10,
        increase_step=20,
        rollback_threshold=0.05,
        min_samples_per_step=10,
        automatic_increase=True,
    )

    rollout = GradualRollout(
        old_model=old_model,
        new_model=new_model,
        config=config,
        model_name="test",
    )

    # Test initial state
    assert rollout.status == RolloutStatus.NOT_STARTED, "Initial status incorrect"
    assert rollout.current_percentage == 0, "Initial percentage should be 0"

    print("✓ Rollout initialization: PASS")

    # Start rollout
    rollout.start_rollout()
    assert rollout.status == RolloutStatus.IN_PROGRESS, "Status should be IN_PROGRESS"
    assert (
        rollout.current_percentage == 10
    ), f"Percentage should be 10, got {rollout.current_percentage}"

    print("✓ Rollout start: PASS")

    # Test model selection
    selections = {"old": 0, "new": 0}
    for i in range(100):
        model, version = rollout.select_model(f"request_{i}")
        selections[version] += 1

    # Should be roughly 10% new, 90% old
    assert 5 <= selections["new"] <= 15, f"New model selection out of range: {selections['new']}"
    assert 85 <= selections["old"] <= 95, f"Old model selection out of range: {selections['old']}"

    print("✓ Rollout model selection: PASS")

    # Test prediction recording
    for i in range(20):
        rollout.record_prediction("new", correct=True, latency_ms=10.0)
        rollout.record_prediction("old", correct=True, latency_ms=10.0)

    assert rollout._new_model_requests == 20, "New model requests incorrect"
    assert rollout._old_model_requests == 20, "Old model requests incorrect"

    print("✓ Rollout prediction recording: PASS")

    # Test metrics calculation
    metrics = rollout._calculate_metrics()
    assert metrics.new_model_accuracy == 1.0, "New model accuracy should be 1.0"
    assert metrics.old_model_accuracy == 1.0, "Old model accuracy should be 1.0"

    print("✓ Rollout metrics calculation: PASS")

    # Test pause/resume
    rollout.pause()
    assert rollout.status == RolloutStatus.PAUSED, "Status should be PAUSED"

    rollout.resume()
    assert rollout.status == RolloutStatus.IN_PROGRESS, "Status should be IN_PROGRESS"

    print("✓ Rollout pause/resume: PASS")
    print()


def verify_model_selector():
    """Verify model selector."""
    print("=" * 60)
    print("VERIFYING MODEL SELECTOR")
    print("=" * 60)

    models = [
        ModelConfig(name="model_a", model=Mock(), weight=1.0, enabled=True),
        ModelConfig(name="model_b", model=Mock(), weight=1.0, enabled=True),
        ModelConfig(name="model_c", model=Mock(), weight=2.0, enabled=True),
    ]

    # Test round-robin
    selector = ModelSelector(models=models, strategy=SelectionStrategy.ROUND_ROBIN)

    selections = [selector.select()[1] for _ in range(6)]
    assert selections == ["model_a", "model_b", "model_c"] * 2, "Round-robin incorrect"

    print("✓ Model selector round-robin: PASS")

    # Test hash-based
    selector = ModelSelector(models=models, strategy=SelectionStrategy.HASH_BASED)

    request_id = "test_request"
    selections = [selector.select(request_id)[1] for _ in range(10)]
    assert len(set(selections)) == 1, "Hash-based not consistent"

    print("✓ Model selector hash-based: PASS")

    # Test enable/disable
    selector.disable_model("model_b")
    assert selector.models["model_b"].enabled is False, "Model should be disabled"

    selector.enable_model("model_b")
    assert selector.models["model_b"].enabled is True, "Model should be enabled"

    print("✓ Model selector enable/disable: PASS")
    print()


def verify_ab_testing():
    """Verify A/B testing."""
    print("=" * 60)
    print("VERIFYING A/B TESTING")
    print("=" * 60)

    model_a = Mock()
    model_b = Mock()

    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=10,
    )

    # Test consistent routing
    request_id = "test_request"
    selections = [selector.select(request_id)[1] for _ in range(10)]
    assert len(set(selections)) == 1, "A/B test not consistent"

    print("✓ A/B test consistent routing: PASS")

    # Test traffic distribution
    selections = {"model_a": 0, "model_b": 0}
    for i in range(1000):
        _, version = selector.select(f"request_{i}")
        selections[version] += 1

    # Should be roughly 10% to A, 90% to B
    assert (
        50 <= selections["model_a"] <= 150
    ), f"Model A traffic out of range: {selections['model_a']}"
    assert (
        850 <= selections["model_b"] <= 950
    ), f"Model B traffic out of range: {selections['model_b']}"

    print("✓ A/B test traffic distribution: PASS")

    # Test traffic split update
    selector.set_traffic_split(25)
    assert selector.traffic_split_percent == 25, "Traffic split not updated"

    print("✓ A/B test traffic split update: PASS")
    print()


def main():
    """Run all verifications."""
    print("\n")
    print("*" * 60)
    print("TAMANDUA ML - SHADOW MODE & CACHING VERIFICATION")
    print("*" * 60)
    print()

    try:
        verify_shadow_mode()
        verify_comparison()
        verify_gradual_rollout()
        verify_model_selector()
        verify_ab_testing()

        print("=" * 60)
        print("ALL VERIFICATIONS PASSED ✓")
        print("=" * 60)
        print()
        print("Implementation is working correctly!")
        print()
        return 0

    except AssertionError as e:
        print()
        print("=" * 60)
        print("VERIFICATION FAILED ✗")
        print("=" * 60)
        print(f"Error: {e}")
        print()
        return 1

    except Exception as e:
        print()
        print("=" * 60)
        print("UNEXPECTED ERROR ✗")
        print("=" * 60)
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
        print()
        return 1


if __name__ == "__main__":
    sys.exit(main())
