"""
Tests for shadow mode implementation.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
import time

from src.shadow.shadow_mode import ShadowPredictor, PredictionResult
from src.shadow.comparison import ModelComparison, ComparisonMetrics


@pytest.fixture
def mock_production_model():
    """Mock production model."""
    model = Mock()
    model.predict_bytes = Mock(
        return_value={
            "prediction": "malicious",
            "confidence": 0.95,
        }
    )
    return model


@pytest.fixture
def mock_shadow_model():
    """Mock shadow model."""
    model = Mock()
    model.predict_bytes = Mock(
        return_value={
            "prediction": "malicious",
            "confidence": 0.92,
        }
    )
    return model


@pytest.fixture
def shadow_predictor(mock_production_model, mock_shadow_model):
    """Create ShadowPredictor instance."""
    return ShadowPredictor(
        production_model=mock_production_model,
        shadow_model=mock_shadow_model,
        enabled=True,
        log_differences=True,
        async_shadow=False,  # Synchronous for testing
    )


def test_shadow_predictor_initialization(shadow_predictor):
    """Test shadow predictor initialization."""
    assert shadow_predictor.enabled is True
    assert shadow_predictor.log_differences is True
    assert shadow_predictor.async_shadow is False
    assert isinstance(shadow_predictor.comparison, ModelComparison)


def test_shadow_predictor_disabled():
    """Test shadow predictor with disabled state."""
    model = Mock()
    predictor = ShadowPredictor(
        production_model=model,
        shadow_model=None,
        enabled=False,
    )

    features = np.random.rand(100)
    prod_result, shadow_result = predictor.predict(features)

    assert shadow_result is None


def test_predict_both_models(
    shadow_predictor, mock_production_model, mock_shadow_model
):
    """Test prediction with both models."""
    features = np.random.rand(100)

    prod_result, shadow_result = shadow_predictor.predict(
        features, sample_id="test_sample"
    )

    # Both models should be called
    mock_production_model.predict_bytes.assert_called_once()
    mock_shadow_model.predict_bytes.assert_called_once()

    # Check results
    assert prod_result is not None
    assert isinstance(prod_result, PredictionResult)
    assert prod_result.prediction == "malicious"
    assert prod_result.confidence == 0.95

    assert shadow_result is not None
    assert isinstance(shadow_result, PredictionResult)
    assert shadow_result.prediction == "malicious"
    assert shadow_result.confidence == 0.92


def test_predict_shadow_error(shadow_predictor, mock_production_model, mock_shadow_model):
    """Test prediction when shadow model fails."""
    # Make shadow model raise error
    mock_shadow_model.predict_bytes.side_effect = Exception("Model error")

    features = np.random.rand(100)
    prod_result, shadow_result = shadow_predictor.predict(features)

    # Production should succeed
    assert prod_result is not None
    assert prod_result.error is None

    # Shadow should have error
    assert shadow_result is not None
    assert shadow_result.error is not None
    assert "Model error" in shadow_result.error


def test_predict_production_error(shadow_predictor, mock_production_model):
    """Test prediction when production model fails."""
    mock_production_model.predict_bytes.side_effect = Exception("Production error")

    features = np.random.rand(100)
    prod_result, shadow_result = shadow_predictor.predict(features)

    # Production result should have error
    assert prod_result is not None
    assert prod_result.error is not None
    assert "Production error" in prod_result.error


def test_prediction_comparison(shadow_predictor, mock_production_model, mock_shadow_model):
    """Test prediction comparison tracking."""
    features = np.random.rand(100)

    # Make shadow model return different prediction
    mock_shadow_model.predict_bytes.return_value = {
        "prediction": "benign",
        "confidence": 0.88,
    }

    shadow_predictor.predict(features, sample_id="test_sample")

    # Check comparison was recorded
    metrics = shadow_predictor.get_comparison_metrics()
    assert metrics["total_comparisons"] == 1
    assert metrics["disagreements"] == 1


def test_prediction_agreement(shadow_predictor, mock_production_model, mock_shadow_model):
    """Test prediction agreement tracking."""
    features = np.random.rand(100)

    # Both models return same prediction
    mock_production_model.predict_bytes.return_value = {
        "prediction": "malicious",
        "confidence": 0.95,
    }
    mock_shadow_model.predict_bytes.return_value = {
        "prediction": "malicious",
        "confidence": 0.92,
    }

    shadow_predictor.predict(features, sample_id="test_sample")

    metrics = shadow_predictor.get_comparison_metrics()
    assert metrics["total_comparisons"] == 1
    assert metrics["agreements"] == 1
    assert metrics["agreement_rate"] == 1.0


def test_set_shadow_model(shadow_predictor):
    """Test updating shadow model."""
    new_model = Mock()
    shadow_predictor.set_shadow_model(new_model)

    assert shadow_predictor.shadow_model == new_model
    assert shadow_predictor.enabled is True


def test_disable_enable_shadow(shadow_predictor):
    """Test disabling and enabling shadow mode."""
    shadow_predictor.disable_shadow()
    assert shadow_predictor.enabled is False

    shadow_predictor.enable_shadow()
    assert shadow_predictor.enabled is True


def test_generic_predict_interface():
    """Test shadow predictor with generic predict() interface."""
    prod_model = Mock()
    prod_model.predict = Mock(return_value=("malicious", 0.95))

    shadow_model = Mock()
    shadow_model.predict = Mock(return_value=("benign", 0.88))

    predictor = ShadowPredictor(
        production_model=prod_model,
        shadow_model=shadow_model,
        enabled=True,
        async_shadow=False,
    )

    features = np.random.rand(100)
    prod_result, shadow_result = predictor.predict(features)

    assert prod_result.prediction == "malicious"
    assert shadow_result.prediction == "benign"


def test_prediction_result_dataclass():
    """Test PredictionResult dataclass."""
    result = PredictionResult(
        prediction="malicious",
        confidence=0.95,
        latency_ms=25.5,
        details={"test": "data"},
        error=None,
    )

    assert result.prediction == "malicious"
    assert result.confidence == 0.95
    assert result.latency_ms == 25.5
    assert result.details["test"] == "data"
    assert result.error is None


def test_multiple_predictions(shadow_predictor, mock_production_model, mock_shadow_model):
    """Test multiple predictions for metrics."""
    # Configure different responses
    responses = [
        ("malicious", 0.95, "malicious", 0.92),
        ("benign", 0.85, "benign", 0.88),
        ("malicious", 0.90, "benign", 0.75),  # Disagreement
    ]

    for prod_pred, prod_conf, shadow_pred, shadow_conf in responses:
        mock_production_model.predict_bytes.return_value = {
            "prediction": prod_pred,
            "confidence": prod_conf,
        }
        mock_shadow_model.predict_bytes.return_value = {
            "prediction": shadow_pred,
            "confidence": shadow_conf,
        }

        features = np.random.rand(100)
        shadow_predictor.predict(features, sample_id=f"sample_{prod_pred}")

    # Check metrics
    metrics = shadow_predictor.get_comparison_metrics()
    assert metrics["total_comparisons"] == 3
    assert metrics["agreements"] == 2
    assert metrics["disagreements"] == 1
    assert abs(metrics["agreement_rate"] - 0.667) < 0.01
