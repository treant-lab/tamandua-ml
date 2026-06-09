"""
Tests for prediction cache.
"""

import pytest
import time
from unittest.mock import Mock, MagicMock
import json

from src.caching.prediction_cache import (
    PredictionCache,
    CachedPrediction,
    CacheMetrics,
)


@pytest.fixture
def mock_redis():
    """Mock Redis client."""
    redis = MagicMock()
    redis.get = Mock(return_value=None)
    redis.setex = Mock(return_value=True)
    redis.delete = Mock(return_value=1)
    redis.scan_iter = Mock(return_value=iter([]))
    return redis


@pytest.fixture
def cache(mock_redis):
    """Create PredictionCache instance."""
    return PredictionCache(
        redis_client=mock_redis,
        ttl_seconds=3600,
        key_prefix="test:prediction",
        enabled=True,
    )


def test_cache_initialization(cache, mock_redis):
    """Test cache initialization."""
    assert cache.redis == mock_redis
    assert cache.ttl_seconds == 3600
    assert cache.key_prefix == "test:prediction"
    assert cache.enabled is True


def test_cache_disabled():
    """Test cache with disabled state."""
    cache = PredictionCache(
        redis_client=None,
        enabled=False,
    )

    # Cache operations should return None/False
    assert cache.get("test_hash") is None
    assert cache.set("test_hash", "malicious", 0.9, "1.0.0") is False


def test_cache_key_generation(cache):
    """Test cache key generation."""
    key = cache._make_key("abc123", "smell")
    assert key == "test:prediction:smell:abc123"

    key = cache._make_key("def456")
    assert key == "test:prediction:default:def456"


def test_cache_miss(cache, mock_redis):
    """Test cache miss."""
    mock_redis.get.return_value = None

    result = cache.get("test_hash")

    assert result is None
    mock_redis.get.assert_called_once_with("test:prediction:default:test_hash")


def test_cache_hit(cache, mock_redis):
    """Test cache hit."""
    cached_data = {
        "sha256": "test_hash",
        "prediction": "malicious",
        "confidence": 0.95,
        "model_version": "1.0.0",
        "model_name": "smell",
        "cached_at": "2024-01-01T00:00:00",
        "metadata": {"test": "data"},
    }
    mock_redis.get.return_value = json.dumps(cached_data)

    result = cache.get("test_hash", "smell")

    assert result is not None
    assert isinstance(result, CachedPrediction)
    assert result.sha256 == "test_hash"
    assert result.prediction == "malicious"
    assert result.confidence == 0.95
    assert result.model_version == "1.0.0"


def test_cache_set(cache, mock_redis):
    """Test caching a prediction."""
    success = cache.set(
        file_hash="test_hash",
        prediction="benign",
        confidence=0.85,
        model_version="1.0.0",
        model_name="smell",
        metadata={"source": "test"},
    )

    assert success is True
    mock_redis.setex.assert_called_once()

    # Verify the call
    call_args = mock_redis.setex.call_args
    assert call_args[0][0] == "test:prediction:smell:test_hash"
    assert call_args[0][1] == 3600

    # Verify cached data structure
    cached_data = json.loads(call_args[0][2])
    assert cached_data["sha256"] == "test_hash"
    assert cached_data["prediction"] == "benign"
    assert cached_data["confidence"] == 0.85


def test_cache_warm(cache, mock_redis):
    """Test cache warming."""
    predictions = [
        {
            "sha256": "hash1",
            "prediction": "malicious",
            "confidence": 0.9,
            "model_version": "1.0.0",
        },
        {
            "sha256": "hash2",
            "prediction": "benign",
            "confidence": 0.85,
            "model_version": "1.0.0",
        },
        {
            "sha256": "hash3",
            "prediction": "suspicious",
            "confidence": 0.6,
            "model_version": "1.0.0",
        },
    ]

    count = cache.warm(predictions, model_name="smell")

    assert count == 3
    assert mock_redis.setex.call_count == 3


def test_cache_warm_invalid_data(cache, mock_redis):
    """Test cache warming with invalid data."""
    predictions = [
        {
            "sha256": "hash1",
            "prediction": "malicious",
            # Missing confidence and model_version
        },
        {
            "sha256": "hash2",
            "prediction": "benign",
            "confidence": 0.85,
            "model_version": "1.0.0",
        },
    ]

    count = cache.warm(predictions)

    # Only one valid prediction should be cached
    assert count == 1


def test_cache_invalidate(cache, mock_redis):
    """Test cache invalidation."""
    mock_redis.delete.return_value = 1

    result = cache.invalidate("test_hash", "smell")

    assert result is True
    mock_redis.delete.assert_called_once_with("test:prediction:smell:test_hash")


def test_cache_invalidate_model(cache, mock_redis):
    """Test invalidating all entries for a model."""
    keys = [
        "test:prediction:smell:hash1",
        "test:prediction:smell:hash2",
        "test:prediction:smell:hash3",
    ]
    mock_redis.scan_iter.return_value = iter(keys)
    mock_redis.delete.return_value = 3

    count = cache.invalidate_model("smell")

    assert count == 3
    mock_redis.scan_iter.assert_called_once_with(
        match="test:prediction:smell:*", count=100
    )
    mock_redis.delete.assert_called_once_with(*keys)


def test_cache_flush_all(cache, mock_redis):
    """Test flushing all cache entries."""
    keys = ["test:prediction:smell:hash1", "test:prediction:transformer:hash2"]
    mock_redis.scan_iter.return_value = iter(keys)
    mock_redis.delete.return_value = 2

    count = cache.flush_all()

    assert count == 2
    mock_redis.scan_iter.assert_called_once_with(
        match="test:prediction:*", count=100
    )


def test_cached_prediction_serialization():
    """Test CachedPrediction serialization."""
    pred = CachedPrediction(
        sha256="test_hash",
        prediction="malicious",
        confidence=0.9,
        model_version="1.0.0",
        model_name="smell",
        cached_at="2024-01-01T00:00:00",
        metadata={"test": "data"},
    )

    # To dict
    data = pred.to_dict()
    assert isinstance(data, dict)
    assert data["sha256"] == "test_hash"
    assert data["metadata"]["test"] == "data"

    # From dict
    pred2 = CachedPrediction.from_dict(data)
    assert pred2.sha256 == pred.sha256
    assert pred2.confidence == pred.confidence


def test_cache_error_handling(cache, mock_redis):
    """Test cache error handling."""
    # Simulate Redis error on get
    mock_redis.get.side_effect = Exception("Redis connection error")

    result = cache.get("test_hash")

    # Should return None on error
    assert result is None

    # Simulate Redis error on set
    mock_redis.setex.side_effect = Exception("Redis connection error")

    success = cache.set("test_hash", "malicious", 0.9, "1.0.0")

    # Should return False on error
    assert success is False


def test_cache_metrics(cache, mock_redis):
    """Test cache metrics calculation."""
    # Mock scan_iter to return keys
    keys = ["test:prediction:smell:hash1", "test:prediction:smell:hash2"]
    mock_redis.scan_iter.return_value = iter(keys)

    # Mock get to return cached values
    mock_redis.get.return_value = json.dumps(
        {
            "sha256": "hash1",
            "prediction": "malicious",
            "confidence": 0.9,
            "model_version": "1.0.0",
            "model_name": "smell",
            "cached_at": "2024-01-01T00:00:00",
        }
    )

    metrics = cache.get_metrics()

    assert isinstance(metrics, CacheMetrics)
    assert metrics.ttl_seconds == 3600
    assert metrics.total_keys >= 0


@pytest.mark.parametrize(
    "prediction,confidence,expected_prediction",
    [
        ("malicious", 0.95, "malicious"),
        ("benign", 0.85, "benign"),
        ("suspicious", 0.6, "suspicious"),
    ],
)
def test_cache_different_predictions(
    cache, mock_redis, prediction, confidence, expected_prediction
):
    """Test caching different prediction types."""
    cache.set("test_hash", prediction, confidence, "1.0.0")

    # Verify the cached data
    call_args = mock_redis.setex.call_args
    cached_data = json.loads(call_args[0][2])
    assert cached_data["prediction"] == expected_prediction
    assert cached_data["confidence"] == confidence
