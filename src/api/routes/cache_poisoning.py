"""
Cache/Training Poisoning Detection API endpoints.

Provides:
- POST /ai-security/cache-poisoning/scan-training    - Scan training data for poisoning
- POST /ai-security/cache-poisoning/scan-embeddings  - Scan RAG embeddings for anomalies
- POST /ai-security/cache-poisoning/validate-cache   - Validate model cache integrity
- POST /ai-security/cache-poisoning/register-cache   - Register known-good cache hash
- GET  /ai-security/cache-poisoning/check-all        - Check all registered caches
- GET  /ai-security/cache-poisoning/stats            - Get detection statistics
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram

from src.api.auth import verify_api_key
from src.ai_security.cache_poisoning_detector import (
    CachePoisoningDetector,
    get_cache_poisoning_detector,
    PoisoningRiskLevel,
    PoisoningType,
)

logger = structlog.get_logger()
router = APIRouter(prefix="/ai-security/cache-poisoning", tags=["ai-security", "cache-poisoning"])

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

TRAINING_SCAN_COUNTER = Counter(
    "tamandua_cache_poisoning_training_scans_total",
    "Total number of training data poisoning scans",
    ["is_poisoned", "risk_level"],
)
TRAINING_SCAN_LATENCY = Histogram(
    "tamandua_cache_poisoning_training_scan_latency_seconds",
    "Training data scan latency in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)
EMBEDDING_SCAN_COUNTER = Counter(
    "tamandua_cache_poisoning_embedding_scans_total",
    "Total number of RAG embedding scans",
    ["is_poisoned", "risk_level"],
)
EMBEDDING_SCAN_LATENCY = Histogram(
    "tamandua_cache_poisoning_embedding_scan_latency_seconds",
    "RAG embedding scan latency in seconds",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
)
CACHE_VALIDATION_COUNTER = Counter(
    "tamandua_cache_poisoning_validations_total",
    "Total number of cache integrity validations",
    ["is_valid"],
)


# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------


class TrainingSample(BaseModel):
    """A single training sample."""

    id: Optional[str] = None
    text: str = Field(..., description="Text content of the sample")
    label: Optional[Any] = Field(None, description="Label for the sample")
    source: Optional[str] = Field(None, description="Source URL/path")
    timestamp: Optional[str] = Field(None, description="ISO timestamp when added")


class TrainingScanRequest(BaseModel):
    """Request to scan training data for poisoning."""

    samples: List[TrainingSample] = Field(..., description="Training samples to scan")
    text_field: str = Field("text", description="Field name for text content")
    label_field: str = Field("label", description="Field name for labels")
    source_field: str = Field("source", description="Field name for source")
    timestamp_field: str = Field("timestamp", description="Field name for timestamp")


class TrainingSampleRiskResponse(BaseModel):
    """Risk assessment for a single training sample."""

    sample_id: str
    category: str
    confidence: float
    risk_score: float
    poisoning_indicators: List[str]
    technique_ids: List[str]
    matched_patterns: List[str]
    source: str
    timestamp: Optional[str]


class TrainingScanResponse(BaseModel):
    """Response from training data scan."""

    is_poisoned: bool
    risk_level: str
    risk_score: float
    total_samples: int
    clean_samples: int
    suspicious_samples: int
    malicious_samples: int
    sample_risks: List[TrainingSampleRiskResponse]
    poisoning_types: List[str]
    technique_ids: List[str]
    recommendations: List[str]
    scan_time_ms: float


class EmbeddingScanRequest(BaseModel):
    """Request to scan RAG embeddings for anomalies."""

    embeddings: List[List[float]] = Field(..., description="Embedding vectors (n_samples x dim)")
    metadata: Optional[List[Dict[str, Any]]] = Field(None, description="Metadata per embedding")


class EmbeddingAnomalyResponse(BaseModel):
    """Response for a detected embedding anomaly."""

    index: int
    anomaly_score: float
    cluster_distance: float
    is_outlier: bool
    nearest_cluster: int
    metadata: Dict[str, Any]


class EmbeddingScanResponse(BaseModel):
    """Response from RAG embedding scan."""

    is_poisoned: bool
    risk_level: str
    risk_score: float
    total_embeddings: int
    outlier_count: int
    cluster_count: int
    anomalies: List[EmbeddingAnomalyResponse]
    suspicious_indices: List[int]
    technique_ids: List[str]
    recommendations: List[str]
    scan_time_ms: float


class CacheValidationRequest(BaseModel):
    """Request to validate model cache integrity."""

    cache_path: str = Field(..., description="Path to the model cache file")
    expected_hash: str = Field(..., description="Expected hash (hex string)")
    algorithm: str = Field("sha256", description="Hash algorithm (sha256, sha512, blake2b)")


class CacheValidationResponse(BaseModel):
    """Response from cache validation."""

    is_valid: bool
    expected_hash: str
    actual_hash: str
    hash_match: bool
    file_size: int
    last_modified: Optional[str]
    tampering_indicators: List[str]
    technique_ids: List[str]


class CacheRegistrationRequest(BaseModel):
    """Request to register a known-good cache hash."""

    cache_path: str = Field(..., description="Path to the cache file")
    expected_hash: str = Field(..., description="Expected hash value")
    source: str = Field("", description="Source URL/path")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")


class CacheRegistrationResponse(BaseModel):
    """Response from cache registration."""

    success: bool
    cache_path: str
    registered_hash: str


class StatsResponse(BaseModel):
    """Detection statistics."""

    total_scans: int
    training_data_scans: int
    rag_scans: int
    cache_validations: int
    samples_scanned: int
    embeddings_scanned: int
    poisoning_detected: int
    false_positives_reported: int


# ---------------------------------------------------------------------------
# Dependency
# ---------------------------------------------------------------------------


def get_detector() -> CachePoisoningDetector:
    """Get the cache poisoning detector singleton."""
    return get_cache_poisoning_detector()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/scan-training",
    response_model=TrainingScanResponse,
    summary="Scan training data for poisoning",
    description="""
    Scans training samples for poisoning indicators before fine-tuning.

    Detects:
    - Prompt injection patterns (instruction override, role manipulation)
    - Backdoor trigger sequences (special tokens, Unicode tricks)
    - Untrusted data sources
    - Temporal anomalies (recently added samples)

    MITRE ATLAS: AML.T0020 (Poison Training Data), AML.T0018 (Backdoor ML Model)
    """,
)
async def scan_training_data(
    request: TrainingScanRequest,
    detector: CachePoisoningDetector = Depends(get_detector),
    _api_key: str = Depends(verify_api_key),
) -> TrainingScanResponse:
    """Scan training data for poisoning attacks."""
    start = time.monotonic()

    try:
        # Convert samples to dict format
        samples = [
            {
                "id": s.id or str(i),
                "text": s.text,
                "label": s.label,
                "source": s.source or "",
                "timestamp": s.timestamp,
            }
            for i, s in enumerate(request.samples)
        ]

        result = detector.scan_training_data(
            samples=samples,
            text_field=request.text_field,
            label_field=request.label_field,
            source_field=request.source_field,
            timestamp_field=request.timestamp_field,
        )

        # Update metrics
        TRAINING_SCAN_COUNTER.labels(
            is_poisoned=str(result.is_poisoned),
            risk_level=result.risk_level,
        ).inc()
        TRAINING_SCAN_LATENCY.observe(time.monotonic() - start)

        return TrainingScanResponse(
            is_poisoned=result.is_poisoned,
            risk_level=result.risk_level,
            risk_score=result.risk_score,
            total_samples=result.total_samples,
            clean_samples=result.clean_samples,
            suspicious_samples=result.suspicious_samples,
            malicious_samples=result.malicious_samples,
            sample_risks=[
                TrainingSampleRiskResponse(
                    sample_id=r.sample_id,
                    category=r.category,
                    confidence=r.confidence,
                    risk_score=r.risk_score,
                    poisoning_indicators=r.poisoning_indicators,
                    technique_ids=r.technique_ids,
                    matched_patterns=r.matched_patterns,
                    source=r.source,
                    timestamp=r.timestamp,
                )
                for r in result.sample_risks
            ],
            poisoning_types=result.poisoning_types,
            technique_ids=result.technique_ids,
            recommendations=result.recommendations,
            scan_time_ms=result.scan_time_ms,
        )

    except Exception as e:
        logger.error("Training data scan failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Scan failed: {str(e)}")


@router.post(
    "/scan-embeddings",
    response_model=EmbeddingScanResponse,
    summary="Scan RAG embeddings for anomalies",
    description="""
    Scans vector database embeddings for poisoning indicators.

    Uses multiple anomaly detection techniques:
    - Isolation Forest for global outlier detection
    - Local Outlier Factor for local density anomalies
    - DBSCAN clustering to identify noise points
    - Magnitude analysis for unusual vector norms

    MITRE ATLAS: AML.T0020 (Poison Training Data)
    """,
)
async def scan_embeddings(
    request: EmbeddingScanRequest,
    detector: CachePoisoningDetector = Depends(get_detector),
    _api_key: str = Depends(verify_api_key),
) -> EmbeddingScanResponse:
    """Scan RAG embeddings for poisoning anomalies."""
    start = time.monotonic()

    try:
        import numpy as np

        embeddings = np.array(request.embeddings)

        result = detector.scan_rag_embeddings(
            embeddings=embeddings,
            metadata=request.metadata,
        )

        # Update metrics
        EMBEDDING_SCAN_COUNTER.labels(
            is_poisoned=str(result.is_poisoned),
            risk_level=result.risk_level,
        ).inc()
        EMBEDDING_SCAN_LATENCY.observe(time.monotonic() - start)

        return EmbeddingScanResponse(
            is_poisoned=result.is_poisoned,
            risk_level=result.risk_level,
            risk_score=result.risk_score,
            total_embeddings=result.total_embeddings,
            outlier_count=result.outlier_count,
            cluster_count=result.cluster_count,
            anomalies=[
                EmbeddingAnomalyResponse(
                    index=a.index,
                    anomaly_score=a.anomaly_score,
                    cluster_distance=a.cluster_distance,
                    is_outlier=a.is_outlier,
                    nearest_cluster=a.nearest_cluster,
                    metadata=a.metadata,
                )
                for a in result.anomalies
            ],
            suspicious_indices=result.suspicious_indices,
            technique_ids=result.technique_ids,
            recommendations=result.recommendations,
            scan_time_ms=result.scan_time_ms,
        )

    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="NumPy/scikit-learn required for embedding analysis",
        )
    except Exception as e:
        logger.error("Embedding scan failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Scan failed: {str(e)}")


@router.post(
    "/validate-cache",
    response_model=CacheValidationResponse,
    summary="Validate model cache integrity",
    description="""
    Verifies that a model cache file has not been tampered with.

    Computes cryptographic hash of the file and compares against expected value.
    Supports SHA-256, SHA-512, and BLAKE2b algorithms.

    MITRE ATLAS: AML.T0019 (Publish Poisoned Model)
    """,
)
async def validate_cache(
    request: CacheValidationRequest,
    detector: CachePoisoningDetector = Depends(get_detector),
    _api_key: str = Depends(verify_api_key),
) -> CacheValidationResponse:
    """Validate model cache integrity."""
    try:
        result = detector.validate_cache_integrity(
            cache_path=request.cache_path,
            expected_hash=request.expected_hash,
            algorithm=request.algorithm,
        )

        # Update metrics
        CACHE_VALIDATION_COUNTER.labels(is_valid=str(result.is_valid)).inc()

        return CacheValidationResponse(
            is_valid=result.is_valid,
            expected_hash=result.expected_hash,
            actual_hash=result.actual_hash,
            hash_match=result.hash_match,
            file_size=result.file_size,
            last_modified=result.last_modified,
            tampering_indicators=result.tampering_indicators,
            technique_ids=result.technique_ids,
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Cache validation failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Validation failed: {str(e)}")


@router.post(
    "/register-cache",
    response_model=CacheRegistrationResponse,
    summary="Register known-good cache hash",
    description="""
    Registers a model cache file's hash as known-good for future integrity checks.

    Use this to establish a baseline before deploying a model.
    """,
)
async def register_cache(
    request: CacheRegistrationRequest,
    detector: CachePoisoningDetector = Depends(get_detector),
    _api_key: str = Depends(verify_api_key),
) -> CacheRegistrationResponse:
    """Register a known-good cache hash."""
    try:
        success = detector.register_cache(
            cache_path=request.cache_path,
            expected_hash=request.expected_hash,
            source=request.source,
            metadata=request.metadata,
        )

        return CacheRegistrationResponse(
            success=success,
            cache_path=request.cache_path,
            registered_hash=request.expected_hash,
        )

    except Exception as e:
        logger.error("Cache registration failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(e)}")


@router.get(
    "/check-all",
    summary="Check all registered caches",
    description="Runs integrity check on all registered model cache files.",
)
async def check_all_caches(
    detector: CachePoisoningDetector = Depends(get_detector),
    _api_key: str = Depends(verify_api_key),
) -> Dict[str, CacheValidationResponse]:
    """Check integrity of all registered caches."""
    try:
        results = detector.check_all_registered_caches()

        return {
            path: CacheValidationResponse(
                is_valid=r.is_valid,
                expected_hash=r.expected_hash,
                actual_hash=r.actual_hash,
                hash_match=r.hash_match,
                file_size=r.file_size,
                last_modified=r.last_modified,
                tampering_indicators=r.tampering_indicators,
                technique_ids=r.technique_ids,
            )
            for path, r in results.items()
        }

    except Exception as e:
        logger.error("Batch cache check failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Check failed: {str(e)}")


@router.get(
    "/stats",
    response_model=StatsResponse,
    summary="Get detection statistics",
    description="Returns aggregate statistics for cache poisoning detection.",
)
async def get_stats(
    detector: CachePoisoningDetector = Depends(get_detector),
    _api_key: str = Depends(verify_api_key),
) -> StatsResponse:
    """Get cache poisoning detection statistics."""
    stats = detector.stats
    return StatsResponse(**stats)
