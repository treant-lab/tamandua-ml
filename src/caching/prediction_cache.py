"""
Prediction result caching using Redis.

Caches model predictions by file hash to avoid redundant inference.
Includes cache hit tracking, TTL management, and warming capabilities.
"""

import json
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta

import structlog
from prometheus_client import Counter, Histogram, Gauge

logger = structlog.get_logger()


# Prometheus metrics
CACHE_HITS = Counter(
    "prediction_cache_hits_total",
    "Total number of prediction cache hits",
    ["model_version"],
)
CACHE_MISSES = Counter(
    "prediction_cache_misses_total",
    "Total number of prediction cache misses",
    ["model_version"],
)
CACHE_SETS = Counter(
    "prediction_cache_sets_total",
    "Total number of predictions cached",
    ["model_version"],
)
CACHE_LATENCY = Histogram(
    "prediction_cache_latency_seconds",
    "Time spent on cache operations",
    ["operation"],  # get, set, warm
)
CACHE_SIZE = Gauge(
    "prediction_cache_size_bytes",
    "Approximate cache size in bytes",
)


@dataclass
class CachedPrediction:
    """Cached prediction result."""

    sha256: str
    prediction: str  # malicious, benign, suspicious
    confidence: float
    model_version: str
    model_name: str  # smell, transformer, ensemble
    cached_at: str  # ISO8601 timestamp
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CachedPrediction":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class CacheMetrics:
    """Cache performance metrics."""

    hits: int
    misses: int
    hit_rate: float
    total_keys: int
    memory_usage_bytes: int
    ttl_seconds: int


class PredictionCache:
    """
    Prediction result cache using Redis.

    Features:
    - TTL-based expiration
    - Per-model version caching
    - Cache hit/miss tracking
    - Cache warming
    - Automatic eviction
    """

    def __init__(
        self,
        redis_client,
        ttl_seconds: int = 86400,  # 24 hours
        key_prefix: str = "tamandua:prediction",
        enabled: bool = True,
    ):
        """
        Initialize prediction cache.

        Args:
            redis_client: Redis client instance (redis.Redis or redis.asyncio.Redis)
            ttl_seconds: Cache TTL in seconds (default: 24 hours)
            key_prefix: Key prefix for cache entries
            enabled: Enable/disable caching
        """
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix
        self.enabled = enabled

        logger.info(
            "PredictionCache initialized",
            ttl_seconds=ttl_seconds,
            enabled=enabled,
        )

    def _make_key(self, file_hash: str, model_name: str = "default") -> str:
        """
        Generate cache key.

        Args:
            file_hash: SHA256 hash of the file
            model_name: Model name (for multi-model support)

        Returns:
            Redis key string
        """
        return f"{self.key_prefix}:{model_name}:{file_hash}"

    def get(
        self, file_hash: str, model_name: str = "default"
    ) -> Optional[CachedPrediction]:
        """
        Get cached prediction.

        Args:
            file_hash: SHA256 hash of the file
            model_name: Model name

        Returns:
            CachedPrediction if found, None otherwise
        """
        if not self.enabled or not self.redis:
            return None

        start_time = time.time()
        key = self._make_key(file_hash, model_name)

        try:
            value = self.redis.get(key)
            latency = time.time() - start_time
            CACHE_LATENCY.labels(operation="get").observe(latency)

            if value:
                data = json.loads(value)
                prediction = CachedPrediction.from_dict(data)
                CACHE_HITS.labels(model_version=prediction.model_version).inc()

                logger.debug(
                    "Cache hit",
                    file_hash=file_hash,
                    model_name=model_name,
                    model_version=prediction.model_version,
                    latency_ms=round(latency * 1000, 2),
                )

                return prediction
            else:
                CACHE_MISSES.labels(model_version="unknown").inc()
                logger.debug("Cache miss", file_hash=file_hash, model_name=model_name)
                return None

        except Exception as e:
            logger.warning(
                "Cache get failed",
                file_hash=file_hash,
                error=str(e),
                exc_info=True,
            )
            return None

    def set(
        self,
        file_hash: str,
        prediction: str,
        confidence: float,
        model_version: str,
        model_name: str = "default",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Cache prediction result.

        Args:
            file_hash: SHA256 hash of the file
            prediction: Prediction label (malicious, benign, suspicious)
            confidence: Confidence score (0.0-1.0)
            model_version: Model version string
            model_name: Model name
            metadata: Additional metadata to cache

        Returns:
            True if cached successfully, False otherwise
        """
        if not self.enabled or not self.redis:
            return False

        start_time = time.time()
        key = self._make_key(file_hash, model_name)

        try:
            cached_pred = CachedPrediction(
                sha256=file_hash,
                prediction=prediction,
                confidence=confidence,
                model_version=model_version,
                model_name=model_name,
                cached_at=datetime.utcnow().isoformat(),
                metadata=metadata,
            )

            value = json.dumps(cached_pred.to_dict())
            self.redis.setex(key, self.ttl_seconds, value)

            latency = time.time() - start_time
            CACHE_LATENCY.labels(operation="set").observe(latency)
            CACHE_SETS.labels(model_version=model_version).inc()

            logger.debug(
                "Cached prediction",
                file_hash=file_hash,
                model_name=model_name,
                model_version=model_version,
                ttl_seconds=self.ttl_seconds,
                latency_ms=round(latency * 1000, 2),
            )

            return True

        except Exception as e:
            logger.warning(
                "Cache set failed",
                file_hash=file_hash,
                error=str(e),
                exc_info=True,
            )
            return False

    def warm(
        self,
        predictions: List[Dict[str, Any]],
        model_name: str = "default",
    ) -> int:
        """
        Warm cache with pre-computed predictions.

        Args:
            predictions: List of prediction dictionaries with keys:
                - sha256: File hash
                - prediction: Prediction label
                - confidence: Confidence score
                - model_version: Model version
                - metadata: Optional metadata
            model_name: Model name

        Returns:
            Number of predictions successfully cached
        """
        if not self.enabled or not self.redis:
            return 0

        start_time = time.time()
        cached_count = 0

        logger.info(
            "Starting cache warming",
            num_predictions=len(predictions),
            model_name=model_name,
        )

        for pred in predictions:
            try:
                success = self.set(
                    file_hash=pred["sha256"],
                    prediction=pred["prediction"],
                    confidence=pred["confidence"],
                    model_version=pred["model_version"],
                    model_name=model_name,
                    metadata=pred.get("metadata"),
                )
                if success:
                    cached_count += 1

            except KeyError as e:
                logger.warning(
                    "Invalid prediction format for warming",
                    missing_key=str(e),
                    prediction=pred,
                )
                continue

        latency = time.time() - start_time
        CACHE_LATENCY.labels(operation="warm").observe(latency)

        logger.info(
            "Cache warming complete",
            cached_count=cached_count,
            total=len(predictions),
            latency_seconds=round(latency, 2),
        )

        return cached_count

    def invalidate(self, file_hash: str, model_name: str = "default") -> bool:
        """
        Invalidate cached prediction.

        Args:
            file_hash: SHA256 hash of the file
            model_name: Model name

        Returns:
            True if key was deleted, False otherwise
        """
        if not self.enabled or not self.redis:
            return False

        key = self._make_key(file_hash, model_name)

        try:
            result = self.redis.delete(key)
            logger.debug(
                "Invalidated cache entry",
                file_hash=file_hash,
                model_name=model_name,
                deleted=bool(result),
            )
            return bool(result)

        except Exception as e:
            logger.warning(
                "Cache invalidation failed",
                file_hash=file_hash,
                error=str(e),
            )
            return False

    def invalidate_model(self, model_name: str) -> int:
        """
        Invalidate all cached predictions for a specific model.

        Args:
            model_name: Model name

        Returns:
            Number of keys deleted
        """
        if not self.enabled or not self.redis:
            return 0

        pattern = f"{self.key_prefix}:{model_name}:*"

        try:
            keys = list(self.redis.scan_iter(match=pattern, count=100))
            if keys:
                deleted = self.redis.delete(*keys)
                logger.info(
                    "Invalidated model cache",
                    model_name=model_name,
                    deleted_keys=deleted,
                )
                return deleted
            return 0

        except Exception as e:
            logger.warning(
                "Model cache invalidation failed",
                model_name=model_name,
                error=str(e),
            )
            return 0

    def get_metrics(self) -> CacheMetrics:
        """
        Get cache performance metrics.

        Returns:
            CacheMetrics instance
        """
        if not self.enabled or not self.redis:
            return CacheMetrics(
                hits=0,
                misses=0,
                hit_rate=0.0,
                total_keys=0,
                memory_usage_bytes=0,
                ttl_seconds=self.ttl_seconds,
            )

        try:
            # Count total keys matching our prefix
            pattern = f"{self.key_prefix}:*"
            total_keys = sum(1 for _ in self.redis.scan_iter(match=pattern, count=100))

            # Get memory usage (approximate)
            memory_usage = 0
            for key in self.redis.scan_iter(match=pattern, count=100):
                try:
                    memory_usage += len(self.redis.get(key) or b"")
                except Exception:
                    pass

            # Calculate hit rate from Prometheus counters
            # Note: This is a simplified approach; in production you'd want to
            # use Redis or a dedicated metrics store
            hits = sum(
                metric.get() for metric in CACHE_HITS._metrics.values()
            )
            misses = sum(
                metric.get() for metric in CACHE_MISSES._metrics.values()
            )
            total_requests = hits + misses
            hit_rate = hits / total_requests if total_requests > 0 else 0.0

            # Update Prometheus gauge
            CACHE_SIZE.set(memory_usage)

            return CacheMetrics(
                hits=int(hits),
                misses=int(misses),
                hit_rate=hit_rate,
                total_keys=total_keys,
                memory_usage_bytes=memory_usage,
                ttl_seconds=self.ttl_seconds,
            )

        except Exception as e:
            logger.warning("Failed to get cache metrics", error=str(e))
            return CacheMetrics(
                hits=0,
                misses=0,
                hit_rate=0.0,
                total_keys=0,
                memory_usage_bytes=0,
                ttl_seconds=self.ttl_seconds,
            )

    def flush_all(self) -> int:
        """
        Flush all cached predictions.

        WARNING: This deletes all cache entries.

        Returns:
            Number of keys deleted
        """
        if not self.enabled or not self.redis:
            return 0

        pattern = f"{self.key_prefix}:*"

        try:
            keys = list(self.redis.scan_iter(match=pattern, count=100))
            if keys:
                deleted = self.redis.delete(*keys)
                logger.warning(
                    "Flushed all cache entries",
                    deleted_keys=deleted,
                )
                return deleted
            return 0

        except Exception as e:
            logger.warning("Cache flush failed", error=str(e))
            return 0
