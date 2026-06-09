"""
Out-of-Distribution (OOD) Detection API endpoints.

Provides:
- POST /ood/detect           - Detect if a sample is out-of-distribution
- POST /ood/build-baseline   - Build baseline from training embeddings
- GET  /ood/statistics       - Get OOD detection statistics
- GET  /ood/health           - Health check for OOD detector
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram

from src.api.auth import verify_api_key
from src.ai_security.ood_detector import (
    OODDetector,
    OODConfig,
    OODBaseline,
    OODMethod,
    OODResult,
    OODSeverity,
    get_ood_detector,
)

logger = structlog.get_logger()
router = APIRouter(prefix="/ood", tags=["OOD Detection"])

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

OOD_CHECK_COUNTER = Counter(
    "tamandua_ood_checks_total",
    "Total number of OOD checks",
    ["model_id", "is_ood", "severity"],
)

OOD_CHECK_LATENCY = Histogram(
    "tamandua_ood_check_latency_seconds",
    "OOD check latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)

OOD_BASELINE_BUILD_LATENCY = Histogram(
    "tamandua_ood_baseline_build_seconds",
    "OOD baseline build latency in seconds",
    buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
)

# ---------------------------------------------------------------------------
# Module-level singletons (per model_id)
# ---------------------------------------------------------------------------

_ood_detectors: Dict[str, OODDetector] = {}


def get_detector(model_id: str = "default") -> OODDetector:
    """Get or create an OOD detector for a specific model."""
    global _ood_detectors
    if model_id not in _ood_detectors:
        _ood_detectors[model_id] = OODDetector(model_id=model_id)
    return _ood_detectors[model_id]


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class OODDetectRequest(BaseModel):
    """Request schema for OOD detection."""

    embedding: List[float] = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Input embedding vector",
    )
    logits: Optional[List[float]] = Field(
        default=None,
        max_length=10000,
        description="Model output logits (optional, enables energy/entropy methods)",
    )
    raw_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Original model confidence for calibration",
    )
    model_id: str = Field(
        default="default",
        max_length=256,
        description="Model identifier for tracking and per-model baselines",
    )
    method: str = Field(
        default="ensemble",
        description="Detection method: mahalanobis, energy, entropy, kde, knn, ensemble",
    )


class OODDetectResponse(BaseModel):
    """Response from OOD detection."""

    is_ood: bool = Field(..., description="Whether the input is out-of-distribution")
    ood_score: float = Field(
        ..., ge=0.0, le=1.0, description="OOD score (0.0=in-distribution, 1.0=far OOD)"
    )
    severity: str = Field(..., description="OOD severity: none, low, medium, high, critical")
    method: str = Field(..., description="Detection method used")
    calibrated_confidence: Optional[float] = Field(
        default=None, description="Adjusted model confidence based on OOD score"
    )
    raw_confidence: Optional[float] = Field(
        default=None, description="Original model confidence"
    )
    details: Dict[str, Any] = Field(
        default_factory=dict, description="Method-specific detection details"
    )
    check_time_ms: float = Field(..., description="Check processing time in milliseconds")


class OODBuildBaselineRequest(BaseModel):
    """Request schema for building OOD baseline."""

    embeddings: List[List[float]] = Field(
        ...,
        min_length=10,
        max_length=100000,
        description="Training embeddings [N, D]",
    )
    logits: Optional[List[List[float]]] = Field(
        default=None,
        description="Training logits [N, C] (optional, enables energy/entropy methods)",
    )
    model_id: str = Field(
        default="default",
        max_length=256,
        description="Model identifier",
    )
    max_samples: int = Field(
        default=10000,
        ge=100,
        le=100000,
        description="Maximum samples to use for baseline",
    )


class OODBuildBaselineResponse(BaseModel):
    """Response from building OOD baseline."""

    success: bool = Field(..., description="Whether baseline was built successfully")
    model_id: str = Field(..., description="Model identifier")
    samples_used: int = Field(..., description="Number of samples used for baseline")
    embedding_dim: int = Field(..., description="Embedding dimension")
    has_energy_baseline: bool = Field(..., description="Whether energy baseline is available")
    has_entropy_baseline: bool = Field(..., description="Whether entropy baseline is available")
    build_time_ms: float = Field(..., description="Build processing time in milliseconds")
    message: str = Field(..., description="Status message")


class OODStatisticsResponse(BaseModel):
    """OOD detection statistics."""

    model_id: str = Field(..., description="Model identifier")
    total_checks: int = Field(..., description="Total OOD checks performed")
    ood_detected: int = Field(..., description="Total OOD samples detected")
    ood_rate: float = Field(..., description="Rolling OOD detection rate")
    by_severity: Dict[str, int] = Field(
        default_factory=dict, description="Counts by severity level"
    )
    by_method: Dict[str, int] = Field(
        default_factory=dict, description="Counts by detection method"
    )
    has_baseline: bool = Field(..., description="Whether baseline is available")
    baseline_samples: int = Field(..., description="Number of samples in baseline")


class OODConfigRequest(BaseModel):
    """Request schema for updating OOD configuration."""

    mahalanobis_threshold: Optional[float] = Field(
        default=None, ge=1.0, le=100.0, description="Mahalanobis distance threshold"
    )
    energy_threshold: Optional[float] = Field(
        default=None, ge=1.0, le=10.0, description="Energy z-score threshold"
    )
    entropy_threshold: Optional[float] = Field(
        default=None, ge=0.1, le=1.0, description="Max normalized entropy threshold"
    )
    low_score_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Low severity score threshold"
    )
    medium_score_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Medium severity score threshold"
    )
    high_score_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="High severity score threshold"
    )
    critical_score_threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Critical severity score threshold"
    )
    calibration_alpha: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="OOD weight in confidence calibration"
    )


class OODBatchDetectRequest(BaseModel):
    """Request schema for batch OOD detection."""

    embeddings: List[List[float]] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Batch of embedding vectors [N, D]",
    )
    logits: Optional[List[List[float]]] = Field(
        default=None,
        description="Batch of logits [N, C] (optional)",
    )
    raw_confidences: Optional[List[float]] = Field(
        default=None,
        description="Batch of raw confidences (optional)",
    )
    model_id: str = Field(
        default="default",
        max_length=256,
        description="Model identifier",
    )
    method: str = Field(
        default="ensemble",
        description="Detection method",
    )


class OODBatchDetectResponse(BaseModel):
    """Response from batch OOD detection."""

    results: List[OODDetectResponse] = Field(..., description="Per-sample results")
    total_samples: int = Field(..., description="Total samples processed")
    ood_count: int = Field(..., description="Number of OOD samples detected")
    ood_rate: float = Field(..., description="OOD rate in this batch")
    avg_ood_score: float = Field(..., description="Average OOD score")
    severity_distribution: Dict[str, int] = Field(
        default_factory=dict, description="Distribution of severities"
    )
    total_time_ms: float = Field(..., description="Total processing time in milliseconds")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/detect",
    response_model=OODDetectResponse,
    dependencies=[Depends(verify_api_key)],
)
async def detect_ood(request: OODDetectRequest) -> OODDetectResponse:
    """
    Detect if a single input sample is out-of-distribution.

    Uses multiple detection techniques:
    - **Mahalanobis**: Statistical distance from training distribution centroid
    - **Energy**: LogSumExp of output logits (requires logits)
    - **Entropy**: Softmax entropy as uncertainty measure (requires logits)
    - **KDE**: Kernel density estimation on embeddings
    - **KNN**: K-nearest neighbor distance in embedding space
    - **Ensemble**: Weighted combination of all available methods

    Returns an OOD score (0.0 = in-distribution, 1.0 = far out-of-distribution),
    severity classification, and optionally a calibrated confidence score.

    **Note**: Requires baseline to be built first via POST /ood/build-baseline.
    Without baseline, returns ood_score=0.0 with no detection.
    """
    start_time = time.time()

    # Validate method
    try:
        method = OODMethod(request.method.lower())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid method: {request.method}. Must be one of: {[m.value for m in OODMethod]}",
        )

    detector = get_detector(request.model_id)

    try:
        # Convert inputs
        embedding = np.array(request.embedding)
        logits = np.array(request.logits) if request.logits else None

        # Perform detection
        result = detector.detect_ood(
            embedding=embedding,
            logits=logits,
            raw_confidence=request.raw_confidence,
            method=method,
        )

        processing_time = (time.time() - start_time) * 1000

        # Record metrics
        OOD_CHECK_COUNTER.labels(
            model_id=request.model_id,
            is_ood=str(result.is_ood),
            severity=result.severity.value,
        ).inc()
        OOD_CHECK_LATENCY.observe(processing_time / 1000)

        logger.info(
            "OOD detection completed",
            model_id=request.model_id,
            is_ood=result.is_ood,
            ood_score=round(result.ood_score, 4),
            severity=result.severity.value,
            method=result.method.value,
            check_time_ms=round(processing_time, 2),
        )

        return OODDetectResponse(
            is_ood=result.is_ood,
            ood_score=round(result.ood_score, 4),
            severity=result.severity.value,
            method=result.method.value,
            calibrated_confidence=round(result.calibrated_confidence, 4) if result.calibrated_confidence else None,
            raw_confidence=result.raw_confidence,
            details=result.details,
            check_time_ms=round(processing_time, 2),
        )

    except Exception as e:
        logger.error("OOD detection failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"OOD detection failed: {str(e)}",
        )


@router.post(
    "/detect/batch",
    response_model=OODBatchDetectResponse,
    dependencies=[Depends(verify_api_key)],
)
async def detect_ood_batch(request: OODBatchDetectRequest) -> OODBatchDetectResponse:
    """
    Detect OOD for a batch of samples.

    More efficient than calling /detect multiple times due to reduced
    per-request overhead.

    Returns individual results for each sample plus aggregate statistics.
    """
    start_time = time.time()

    # Validate method
    try:
        method = OODMethod(request.method.lower())
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid method: {request.method}. Must be one of: {[m.value for m in OODMethod]}",
        )

    detector = get_detector(request.model_id)

    try:
        results = []
        severity_dist = {s.value: 0 for s in OODSeverity}
        total_ood_score = 0.0
        ood_count = 0

        for i, embedding in enumerate(request.embeddings):
            emb = np.array(embedding)
            logits = np.array(request.logits[i]) if request.logits and i < len(request.logits) else None
            raw_conf = request.raw_confidences[i] if request.raw_confidences and i < len(request.raw_confidences) else None

            result = detector.detect_ood(
                embedding=emb,
                logits=logits,
                raw_confidence=raw_conf,
                method=method,
            )

            results.append(OODDetectResponse(
                is_ood=result.is_ood,
                ood_score=round(result.ood_score, 4),
                severity=result.severity.value,
                method=result.method.value,
                calibrated_confidence=round(result.calibrated_confidence, 4) if result.calibrated_confidence else None,
                raw_confidence=result.raw_confidence,
                details=result.details,
                check_time_ms=0.0,  # Individual timing not tracked in batch
            ))

            severity_dist[result.severity.value] += 1
            total_ood_score += result.ood_score
            if result.is_ood:
                ood_count += 1

        processing_time = (time.time() - start_time) * 1000
        n = len(request.embeddings)

        return OODBatchDetectResponse(
            results=results,
            total_samples=n,
            ood_count=ood_count,
            ood_rate=ood_count / n if n > 0 else 0.0,
            avg_ood_score=total_ood_score / n if n > 0 else 0.0,
            severity_distribution=severity_dist,
            total_time_ms=round(processing_time, 2),
        )

    except Exception as e:
        logger.error("Batch OOD detection failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Batch OOD detection failed: {str(e)}",
        )


@router.post(
    "/build-baseline",
    response_model=OODBuildBaselineResponse,
    dependencies=[Depends(verify_api_key)],
)
async def build_baseline(request: OODBuildBaselineRequest) -> OODBuildBaselineResponse:
    """
    Build OOD detection baseline from training data embeddings.

    The baseline captures the distribution of in-distribution samples
    and is required for accurate OOD detection.

    Computes:
    - Mean and covariance for Mahalanobis distance
    - Energy distribution statistics (if logits provided)
    - Entropy distribution statistics (if logits provided)
    - KDE bandwidth and reference samples
    - KNN reference embeddings and distance threshold

    **Note**: This operation can be slow for large datasets.
    Consider calling asynchronously for production use.
    """
    start_time = time.time()

    try:
        # Convert inputs
        embeddings = np.array(request.embeddings)
        logits = np.array(request.logits) if request.logits else None

        # Get or create detector
        detector = get_detector(request.model_id)

        # Build baseline
        baseline = detector.build_baseline(
            training_embeddings=embeddings,
            training_logits=logits,
            max_samples=request.max_samples,
        )

        processing_time = (time.time() - start_time) * 1000

        # Record metrics
        OOD_BASELINE_BUILD_LATENCY.observe(processing_time / 1000)

        logger.info(
            "OOD baseline built",
            model_id=request.model_id,
            samples_used=baseline.samples_used,
            embedding_dim=baseline.embedding_dim,
            has_energy=baseline.energy_mean is not None,
            has_entropy=baseline.entropy_mean is not None,
            build_time_ms=round(processing_time, 2),
        )

        return OODBuildBaselineResponse(
            success=True,
            model_id=request.model_id,
            samples_used=baseline.samples_used,
            embedding_dim=baseline.embedding_dim,
            has_energy_baseline=baseline.energy_mean is not None,
            has_entropy_baseline=baseline.entropy_mean is not None,
            build_time_ms=round(processing_time, 2),
            message=f"Baseline built successfully with {baseline.samples_used} samples",
        )

    except Exception as e:
        logger.error("OOD baseline build failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"OOD baseline build failed: {str(e)}",
        )


@router.get(
    "/statistics",
    response_model=OODStatisticsResponse,
    dependencies=[Depends(verify_api_key)],
)
async def get_statistics(
    model_id: str = Query("default", description="Model identifier"),
) -> OODStatisticsResponse:
    """
    Get OOD detection statistics for a model.

    Returns counts of checks, detections, and distribution of severity levels.
    """
    detector = get_detector(model_id)
    stats = detector.stats

    return OODStatisticsResponse(
        model_id=model_id,
        total_checks=stats["total_checks"],
        ood_detected=stats["ood_detected"],
        ood_rate=stats.get("ood_rate", 0.0),
        by_severity=stats["by_severity"],
        by_method=stats["by_method"],
        has_baseline=detector.baseline.mean is not None,
        baseline_samples=detector.baseline.samples_used,
    )


@router.post(
    "/configure",
    dependencies=[Depends(verify_api_key)],
)
async def configure_ood(
    request: OODConfigRequest,
    model_id: str = Query("default", description="Model identifier"),
) -> Dict[str, Any]:
    """
    Update OOD detection configuration for a model.

    Allows tuning detection thresholds and severity mappings.
    """
    detector = get_detector(model_id)

    updates = {}
    if request.mahalanobis_threshold is not None:
        detector.config.mahalanobis_threshold = request.mahalanobis_threshold
        updates["mahalanobis_threshold"] = request.mahalanobis_threshold

    if request.energy_threshold is not None:
        detector.config.energy_threshold = request.energy_threshold
        updates["energy_threshold"] = request.energy_threshold

    if request.entropy_threshold is not None:
        detector.config.entropy_threshold = request.entropy_threshold
        updates["entropy_threshold"] = request.entropy_threshold

    if request.low_score_threshold is not None:
        detector.config.low_score_threshold = request.low_score_threshold
        updates["low_score_threshold"] = request.low_score_threshold

    if request.medium_score_threshold is not None:
        detector.config.medium_score_threshold = request.medium_score_threshold
        updates["medium_score_threshold"] = request.medium_score_threshold

    if request.high_score_threshold is not None:
        detector.config.high_score_threshold = request.high_score_threshold
        updates["high_score_threshold"] = request.high_score_threshold

    if request.critical_score_threshold is not None:
        detector.config.critical_score_threshold = request.critical_score_threshold
        updates["critical_score_threshold"] = request.critical_score_threshold

    if request.calibration_alpha is not None:
        detector.config.calibration_alpha = request.calibration_alpha
        updates["calibration_alpha"] = request.calibration_alpha

    logger.info("OOD configuration updated", model_id=model_id, updates=updates)

    return {
        "status": "success",
        "model_id": model_id,
        "updates": updates,
    }


@router.get(
    "/health",
    dependencies=[Depends(verify_api_key)],
)
async def health() -> Dict[str, Any]:
    """
    Health check for OOD detection service.

    Returns status of all registered model detectors.
    """
    models_status = {}
    for model_id, detector in _ood_detectors.items():
        models_status[model_id] = {
            "has_baseline": detector.baseline.mean is not None,
            "baseline_samples": detector.baseline.samples_used,
            "total_checks": detector.stats["total_checks"],
        }

    return {
        "status": "healthy",
        "models_registered": len(_ood_detectors),
        "models": models_status,
    }
