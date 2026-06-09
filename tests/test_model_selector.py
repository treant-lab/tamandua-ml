"""
Tests for model selector and A/B testing.
"""

import pytest
from unittest.mock import Mock

from src.deployment.model_selector import (
    ModelSelector,
    ABTestSelector,
    ModelConfig,
    SelectionStrategy,
)


@pytest.fixture
def models():
    """Create test models."""
    return [
        ModelConfig(name="model_a", model=Mock(), weight=1.0, enabled=True),
        ModelConfig(name="model_b", model=Mock(), weight=1.0, enabled=True),
        ModelConfig(name="model_c", model=Mock(), weight=2.0, enabled=True),
    ]


def test_model_selector_initialization(models):
    """Test model selector initialization."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.HASH_BASED,
        default_model_name="model_a",
    )

    assert selector.strategy == SelectionStrategy.HASH_BASED
    assert selector.default_model_name == "model_a"
    assert len(selector.models) == 3


def test_round_robin_selection(models):
    """Test round-robin selection strategy."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.ROUND_ROBIN,
    )

    # Select 6 times (2 full rounds)
    selections = [selector.select()[1] for _ in range(6)]

    # Should cycle through models in order
    assert selections == ["model_a", "model_b", "model_c"] * 2


def test_hash_based_selection(models):
    """Test hash-based consistent selection."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.HASH_BASED,
    )

    # Same request ID should get same model
    request_id = "test_request_123"
    results = [selector.select(request_id)[1] for _ in range(10)]

    # All should be the same
    assert len(set(results)) == 1


def test_hash_based_distribution(models):
    """Test hash-based selection distribution."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.HASH_BASED,
    )

    # Generate many different request IDs
    selections = {}
    for i in range(300):
        _, model_name = selector.select(f"request_{i}")
        selections[model_name] = selections.get(model_name, 0) + 1

    # Should be roughly distributed (within 20% of expected)
    expected = 300 / 3  # 100 each
    for model_name in ["model_a", "model_b", "model_c"]:
        assert 80 <= selections.get(model_name, 0) <= 120


def test_random_selection(models):
    """Test random selection strategy."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.RANDOM,
    )

    # Select many times
    selections = {}
    for _ in range(300):
        _, model_name = selector.select()
        selections[model_name] = selections.get(model_name, 0) + 1

    # Should have selections from all models
    assert len(selections) == 3
    # Each model should have at least some selections
    for count in selections.values():
        assert count > 0


def test_weighted_random_selection(models):
    """Test weighted random selection."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.WEIGHTED_RANDOM,
    )

    # Select many times
    selections = {}
    for _ in range(1000):
        _, model_name = selector.select()
        selections[model_name] = selections.get(model_name, 0) + 1

    # model_c has weight 2.0, others have 1.0
    # So model_c should get ~50%, others ~25% each
    # Allow some variance
    assert 200 <= selections.get("model_a", 0) <= 300
    assert 200 <= selections.get("model_b", 0) <= 300
    assert 400 <= selections.get("model_c", 0) <= 600


def test_performance_based_selection(models):
    """Test performance-based selection."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.PERFORMANCE_BASED,
    )

    # Set performance scores
    selector.update_performance("model_a", 0.85)
    selector.update_performance("model_b", 0.95)
    selector.update_performance("model_c", 0.90)

    # Should select model_b (highest score)
    _, model_name = selector.select()
    assert model_name == "model_b"


def test_enable_disable_model(models):
    """Test enabling and disabling models."""
    selector = ModelSelector(models=models)

    # Disable model_a
    selector.disable_model("model_a")
    assert selector.models["model_a"].enabled is False

    # Enable it again
    selector.enable_model("model_a")
    assert selector.models["model_a"].enabled is True


def test_selection_with_disabled_models(models):
    """Test selection when some models are disabled."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.ROUND_ROBIN,
    )

    # Disable model_b
    selector.disable_model("model_b")

    # Select 4 times
    selections = [selector.select()[1] for _ in range(4)]

    # Should only cycle through model_a and model_c
    assert "model_b" not in selections
    assert selections == ["model_a", "model_c"] * 2


def test_set_weight(models):
    """Test setting model weights."""
    selector = ModelSelector(models=models)

    selector.set_weight("model_a", 5.0)
    assert selector.models["model_a"].weight == 5.0


def test_get_status(models):
    """Test getting selector status."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.HASH_BASED,
        default_model_name="model_a",
    )

    # Update some performance scores
    selector.update_performance("model_a", 0.85)
    selector.update_performance("model_b", 0.90)

    status = selector.get_status()

    assert status["strategy"] == SelectionStrategy.HASH_BASED.value
    assert status["default_model"] == "model_a"
    assert len(status["models"]) == 3

    # Check model status
    model_a_status = next(m for m in status["models"] if m["name"] == "model_a")
    assert model_a_status["enabled"] is True
    assert model_a_status["weight"] == 1.0
    assert model_a_status["performance_score"] == 0.85


def test_no_enabled_models(models):
    """Test selection when no models are enabled."""
    selector = ModelSelector(
        models=models,
        default_model_name="model_a",
    )

    # Disable all models
    for model_name in ["model_a", "model_b", "model_c"]:
        selector.disable_model(model_name)

    # Should fall back to default
    model, model_name = selector.select()
    assert model_name == "model_a"
    assert model == models[0].model


def test_hash_based_without_request_id(models):
    """Test hash-based selection without request ID."""
    selector = ModelSelector(
        models=models,
        strategy=SelectionStrategy.HASH_BASED,
    )

    # Should fall back to random
    model, model_name = selector.select(request_id=None)
    assert model_name in ["model_a", "model_b", "model_c"]


# A/B Test Selector Tests


def test_ab_test_selector_initialization():
    """Test A/B test selector initialization."""
    model_a = Mock()
    model_b = Mock()

    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=20,
        model_a_name="v1",
        model_b_name="v2",
    )

    assert selector.model_a == model_a
    assert selector.model_b == model_b
    assert selector.traffic_split_percent == 20
    assert selector.model_a_name == "v1"
    assert selector.model_b_name == "v2"


def test_ab_test_consistent_routing():
    """Test A/B test consistent routing."""
    model_a = Mock()
    model_b = Mock()

    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=10,
    )

    # Same request ID should get same model
    request_id = "test_request"
    results = [selector.select(request_id)[1] for _ in range(10)]

    # All should be the same
    assert len(set(results)) == 1


def test_ab_test_traffic_distribution():
    """Test A/B test traffic distribution."""
    model_a = Mock()
    model_b = Mock()

    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=10,  # 10% to A, 90% to B
    )

    # Generate many requests
    selections = {}
    for i in range(1000):
        _, model_name = selector.select(f"request_{i}")
        selections[model_name] = selections.get(model_name, 0) + 1

    # Should be roughly 10% to A, 90% to B (with some variance)
    assert 50 <= selections.get("model_a", 0) <= 150  # ~10% ± 5%
    assert 850 <= selections.get("model_b", 0) <= 950  # ~90% ± 5%


def test_ab_test_set_traffic_split():
    """Test updating traffic split."""
    model_a = Mock()
    model_b = Mock()

    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=10,
    )

    assert selector.traffic_split_percent == 10

    selector.set_traffic_split(25)
    assert selector.traffic_split_percent == 25


def test_ab_test_invalid_traffic_split():
    """Test invalid traffic split values."""
    model_a = Mock()
    model_b = Mock()

    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=10,
    )

    # Try invalid values
    selector.set_traffic_split(-10)
    assert selector.traffic_split_percent == 10  # Should not change

    selector.set_traffic_split(150)
    assert selector.traffic_split_percent == 10  # Should not change


def test_ab_test_get_status():
    """Test A/B test status."""
    model_a = Mock()
    model_b = Mock()

    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=30,
        model_a_name="production",
        model_b_name="canary",
    )

    status = selector.get_status()

    assert status["model_a_name"] == "production"
    assert status["model_b_name"] == "canary"
    assert status["traffic_split"]["model_a_percent"] == 30
    assert status["traffic_split"]["model_b_percent"] == 70


def test_ab_test_extreme_splits():
    """Test A/B test with extreme traffic splits."""
    model_a = Mock()
    model_b = Mock()

    # 0% to A (all to B)
    selector_0 = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=0,
    )

    selections = {}
    for i in range(100):
        _, model_name = selector_0.select(f"request_{i}")
        selections[model_name] = selections.get(model_name, 0) + 1

    assert selections.get("model_a", 0) == 0
    assert selections.get("model_b", 0) == 100

    # 100% to A (none to B)
    selector_100 = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=100,
    )

    selections = {}
    for i in range(100):
        _, model_name = selector_100.select(f"request_{i}")
        selections[model_name] = selections.get(model_name, 0) + 1

    assert selections.get("model_a", 0) == 100
    assert selections.get("model_b", 0) == 0
