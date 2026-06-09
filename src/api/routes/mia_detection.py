"""
API endpoints for Membership Inference Attack (MIA) detection.

Provides detection and monitoring for attempts to determine if specific
data samples were used to train a model.

Detection types:
- Confidence cliff patterns (sharp drop at decision boundary)
- Shadow model probing (diverse dataset-like queries)
- Statistical probing (systematic confidence sampling)
- Query variations (similar queries with slight changes)
- High-entropy sequences (diverse probing patterns)
"""

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.ai_security import (
    MembershipInferenceDetector,
    MIAConfig,
    QueryResult,
)

router = APIRouter(prefix="/mia", tags=["mia-detection"])

# Global instance
_detector: Optional[MembershipInferenceDetector] = None


class QueryResultRequest(BaseModel):
    """Request to add a query result for tracking."""

    query_hash: str = Field(..., description="Hash of the query content")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence")
    predicted_class: int = Field(..., ge=0, description="Predicted class index")
    session_id: Optional[str] = Field(None, description="Session identifier")
    user_id: Optional[str] = Field(None, description="User identifier")
    query_embedding: Optional[List[float]] = Field(None, description="Query embedding")


class QueryBatchRequest(BaseModel):
    """Request to analyze a batch of query results."""

    queries: List[QueryResultRequest] = Field(..., description="Query results to analyze")
    user_id: Optional[str] = Field(None, description="User identifier")


class MIAResponse(BaseModel):
    """Response from MIA detection."""

    is_attack: bool
    attack_type: str
    risk_level: str
    membership_score: float
    confidence: float
    details: dict
    recommendations: List[str]


class ConfigUpdateRequest(BaseModel):
    """Request to update MIA detection config."""

    cliff_threshold: Optional[float] = None
    cliff_window: Optional[int] = None
    shadow_diversity_threshold: Optional[float] = None
    shadow_min_queries: Optional[int] = None
    shadow_time_window_minutes: Optional[int] = None
    probe_uniformity_threshold: Optional[float] = None
    probe_min_queries: Optional[int] = None
    variation_similarity_threshold: Optional[float] = None
    variation_min_count: Optional[int] = None
    entropy_threshold: Optional[float] = None
    entropy_window: Optional[int] = None
    session_ttl_minutes: Optional[int] = None
    alert_threshold_queries: Optional[int] = None


def init_mia_detector() -> None:
    """Initialize MIA detector."""
    global _detector
    _detector = MembershipInferenceDetector(config=MIAConfig())


def get_detector() -> MembershipInferenceDetector:
    """Get or create MIA detector."""
    global _detector
    if _detector is None:
        init_mia_detector()
    return _detector


@router.post("/track-query", response_model=dict)
async def track_query(request: QueryResultRequest) -> dict:
    """
    Track a query result for MIA monitoring.

    Adds the query to the user's session for later analysis.
    """
    detector = get_detector()

    query = QueryResult(
        query_hash=request.query_hash,
        confidence=request.confidence,
        predicted_class=request.predicted_class,
        session_id=request.session_id,
        user_id=request.user_id,
        query_embedding=request.query_embedding,
    )

    detector.add_query(query)

    return {
        "status": "tracked",
        "user_id": request.user_id or "anonymous",
        "query_hash": request.query_hash[:16] + "...",
    }


@router.post("/analyze-confidence", response_model=MIAResponse)
async def analyze_confidence(request: QueryBatchRequest) -> MIAResponse:
    """
    Analyze confidence patterns for MIA indicators.

    Detects confidence cliff patterns where confidence sharply drops
    at the decision boundary.
    """
    detector = get_detector()

    if not request.queries:
        raise HTTPException(status_code=400, detail="No queries provided")

    queries = [
        QueryResult(
            query_hash=q.query_hash,
            confidence=q.confidence,
            predicted_class=q.predicted_class,
            session_id=q.session_id,
            user_id=q.user_id,
            query_embedding=q.query_embedding,
        )
        for q in request.queries
    ]

    result = detector.analyze_confidence_pattern(queries)

    return MIAResponse(
        is_attack=result.is_attack,
        attack_type=result.attack_type.value,
        risk_level=result.risk_level.value,
        membership_score=result.membership_score,
        confidence=result.confidence,
        details=result.details,
        recommendations=result.recommendations,
    )


@router.post("/detect-shadow-model", response_model=dict)
async def detect_shadow_model(request: QueryBatchRequest) -> dict:
    """
    Detect shadow model training query patterns.

    Shadow models are trained on datasets designed to mimic the target
    model's training data.
    """
    detector = get_detector()

    if not request.queries:
        raise HTTPException(status_code=400, detail="No queries provided")

    queries = [
        QueryResult(
            query_hash=q.query_hash,
            confidence=q.confidence,
            predicted_class=q.predicted_class,
            session_id=q.session_id,
            user_id=q.user_id,
        )
        for q in request.queries
    ]

    is_shadow = detector.detect_shadow_model_probing(queries)

    return {
        "is_shadow_model_probing": is_shadow,
        "query_count": len(queries),
        "detection_threshold": detector.config.shadow_min_queries,
    }


@router.post("/calculate-membership-score", response_model=dict)
async def calculate_membership_score(
    confidence_values: List[float],
) -> dict:
    """
    Calculate membership likelihood score from confidence values.

    Higher scores indicate higher likelihood that the queried samples
    were part of the training data.
    """
    detector = get_detector()

    if not confidence_values:
        raise HTTPException(status_code=400, detail="No confidence values provided")

    # Validate confidence values
    for conf in confidence_values:
        if not 0.0 <= conf <= 1.0:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid confidence value: {conf}. Must be between 0 and 1."
            )

    score = detector.calculate_membership_score(confidence_values)

    import numpy as np
    return {
        "membership_score": score,
        "mean_confidence": float(np.mean(confidence_values)),
        "std_confidence": float(np.std(confidence_values)),
        "sample_count": len(confidence_values),
        "interpretation": (
            "high_likelihood" if score > 0.7
            else "medium_likelihood" if score > 0.4
            else "low_likelihood"
        ),
    }


@router.post("/detect-statistical-probe", response_model=MIAResponse)
async def detect_statistical_probe(request: QueryBatchRequest) -> MIAResponse:
    """
    Detect systematic statistical probing patterns.

    Statistical attacks query the model systematically to map the
    confidence landscape around decision boundaries.
    """
    detector = get_detector()

    if not request.queries:
        raise HTTPException(status_code=400, detail="No queries provided")

    queries = [
        QueryResult(
            query_hash=q.query_hash,
            confidence=q.confidence,
            predicted_class=q.predicted_class,
            session_id=q.session_id,
            user_id=q.user_id,
        )
        for q in request.queries
    ]

    result = detector.detect_statistical_probing(queries)

    return MIAResponse(
        is_attack=result.is_attack,
        attack_type=result.attack_type.value,
        risk_level=result.risk_level.value,
        membership_score=result.membership_score,
        confidence=result.confidence,
        details=result.details,
        recommendations=result.recommendations,
    )


@router.post("/detect-query-variations", response_model=MIAResponse)
async def detect_query_variations(request: QueryBatchRequest) -> MIAResponse:
    """
    Detect repeated similar queries with slight variations.

    Attackers often query with small perturbations to probe
    model sensitivity around specific inputs.
    """
    detector = get_detector()

    if not request.queries:
        raise HTTPException(status_code=400, detail="No queries provided")

    queries = [
        QueryResult(
            query_hash=q.query_hash,
            confidence=q.confidence,
            predicted_class=q.predicted_class,
            session_id=q.session_id,
            user_id=q.user_id,
        )
        for q in request.queries
    ]

    result = detector.detect_query_variations(queries)

    return MIAResponse(
        is_attack=result.is_attack,
        attack_type=result.attack_type.value,
        risk_level=result.risk_level.value,
        membership_score=result.membership_score,
        confidence=result.confidence,
        details=result.details,
        recommendations=result.recommendations,
    )


@router.post("/analyze-session/{user_id}", response_model=MIAResponse)
async def analyze_session(user_id: str) -> MIAResponse:
    """
    Comprehensive MIA analysis for a user session.

    Runs all detection methods and returns the highest-risk result.
    """
    detector = get_detector()

    result = detector.analyze_session(user_id)

    return MIAResponse(
        is_attack=result.is_attack,
        attack_type=result.attack_type.value,
        risk_level=result.risk_level.value,
        membership_score=result.membership_score,
        confidence=result.confidence,
        details=result.details,
        recommendations=result.recommendations,
    )


@router.get("/session-stats/{user_id}", response_model=dict)
async def get_session_stats(user_id: str) -> dict:
    """Get statistics for a user session."""
    detector = get_detector()
    return detector.get_session_stats(user_id)


@router.delete("/session/{user_id}", response_model=dict)
async def clear_session(user_id: str) -> dict:
    """Clear a user session."""
    detector = get_detector()
    detector.clear_session(user_id)
    return {"status": "cleared", "user_id": user_id}


@router.get("/statistics", response_model=dict)
async def get_statistics() -> dict:
    """Get MIA detection statistics."""
    detector = get_detector()
    return detector.stats


@router.post("/config", response_model=dict)
async def update_config(request: ConfigUpdateRequest) -> dict:
    """Update MIA detection configuration."""
    detector = get_detector()
    config = detector.config

    if request.cliff_threshold is not None:
        config.cliff_threshold = request.cliff_threshold
    if request.cliff_window is not None:
        config.cliff_window = request.cliff_window
    if request.shadow_diversity_threshold is not None:
        config.shadow_diversity_threshold = request.shadow_diversity_threshold
    if request.shadow_min_queries is not None:
        config.shadow_min_queries = request.shadow_min_queries
    if request.shadow_time_window_minutes is not None:
        config.shadow_time_window_minutes = request.shadow_time_window_minutes
    if request.probe_uniformity_threshold is not None:
        config.probe_uniformity_threshold = request.probe_uniformity_threshold
    if request.probe_min_queries is not None:
        config.probe_min_queries = request.probe_min_queries
    if request.variation_similarity_threshold is not None:
        config.variation_similarity_threshold = request.variation_similarity_threshold
    if request.variation_min_count is not None:
        config.variation_min_count = request.variation_min_count
    if request.entropy_threshold is not None:
        config.entropy_threshold = request.entropy_threshold
    if request.entropy_window is not None:
        config.entropy_window = request.entropy_window
    if request.session_ttl_minutes is not None:
        config.session_ttl_minutes = request.session_ttl_minutes
    if request.alert_threshold_queries is not None:
        config.alert_threshold_queries = request.alert_threshold_queries

    return {
        "status": "updated",
        "config": {
            "cliff_threshold": config.cliff_threshold,
            "cliff_window": config.cliff_window,
            "shadow_diversity_threshold": config.shadow_diversity_threshold,
            "shadow_min_queries": config.shadow_min_queries,
            "shadow_time_window_minutes": config.shadow_time_window_minutes,
            "probe_uniformity_threshold": config.probe_uniformity_threshold,
            "probe_min_queries": config.probe_min_queries,
            "variation_similarity_threshold": config.variation_similarity_threshold,
            "variation_min_count": config.variation_min_count,
            "entropy_threshold": config.entropy_threshold,
            "entropy_window": config.entropy_window,
            "session_ttl_minutes": config.session_ttl_minutes,
            "alert_threshold_queries": config.alert_threshold_queries,
        },
    }


@router.get("/config", response_model=dict)
async def get_config() -> dict:
    """Get current MIA detection configuration."""
    detector = get_detector()
    config = detector.config

    return {
        "cliff_threshold": config.cliff_threshold,
        "cliff_window": config.cliff_window,
        "shadow_diversity_threshold": config.shadow_diversity_threshold,
        "shadow_min_queries": config.shadow_min_queries,
        "shadow_time_window_minutes": config.shadow_time_window_minutes,
        "probe_uniformity_threshold": config.probe_uniformity_threshold,
        "probe_min_queries": config.probe_min_queries,
        "variation_similarity_threshold": config.variation_similarity_threshold,
        "variation_min_count": config.variation_min_count,
        "entropy_threshold": config.entropy_threshold,
        "entropy_window": config.entropy_window,
        "session_ttl_minutes": config.session_ttl_minutes,
        "alert_threshold_queries": config.alert_threshold_queries,
    }


@router.post("/reset-stats", response_model=dict)
async def reset_statistics() -> dict:
    """Reset MIA detection statistics."""
    detector = get_detector()
    detector.reset_stats()
    return {"status": "reset"}
