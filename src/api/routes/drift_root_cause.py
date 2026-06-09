"""
API endpoints for drift root cause analysis.

Provides deep analysis of why drift occurred, including:
- Feature attribution
- Gradual drift detection (ADWIN)
- Remediation recommendations
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import structlog

from src.ai_security.drift_root_cause_analyzer import (
    DriftRootCauseAnalyzer,
    get_drift_root_cause_analyzer,
    DriftType,
    RemediationPriority,
)

logger = structlog.get_logger()
router = APIRouter(prefix="/drift-root-cause", tags=["drift-root-cause"])


# ============================================================================
# Request/Response Models
# ============================================================================


class FeatureSamples(BaseModel):
    """Samples for a single feature."""
    feature_name: str
    baseline_values: List[float]
    current_values: List[float]


class RootCauseRequest(BaseModel):
    """Request for root cause analysis."""
    features: List[FeatureSamples]
    model_id: Optional[str] = None
    include_gradual_analysis: bool = True
    include_recommendations: bool = True


class FeatureAttributionResponse(BaseModel):
    """Response for feature attribution."""
    feature_name: str
    contribution_score: float
    ks_statistic: float
    p_value: float
    mean_shift: float
    variance_ratio: float
    severity: str
    drift_direction: str


class GradualDriftResponse(BaseModel):
    """Response for gradual drift analysis."""
    is_drifting: bool
    drift_type: str
    drift_point_indices: List[int]
    confidence: float
    mean_trend: float
    variance_trend: float
    detection_delay: int


class RecommendationResponse(BaseModel):
    """Response for a single recommendation."""
    priority: str
    category: str
    title: str
    description: str
    affected_features: List[str]
    estimated_impact: str
    automation_possible: bool
    action_items: List[str]


class RootCauseResponse(BaseModel):
    """Full root cause analysis response."""
    timestamp: str
    drift_detected: bool
    drift_type: str
    overall_severity: str
    feature_attributions: List[FeatureAttributionResponse]
    top_contributing_features: List[str]
    total_features_analyzed: int
    features_drifting: int
    gradual_drift_result: Optional[GradualDriftResponse] = None
    historical_drift_count: int
    days_since_last_drift: Optional[int] = None
    drift_trend: str
    recommendations: List[RecommendationResponse]
    summary: str
    confidence_score: float


class GradualDriftRequest(BaseModel):
    """Request for gradual drift detection."""
    time_series_data: List[List[float]]  # Multiple feature time series
    feature_names: Optional[List[str]] = None
    adwin_delta: float = Field(default=0.002, ge=0.0001, le=0.1)


class HistoricalDriftEntry(BaseModel):
    """Single historical drift entry."""
    timestamp: str
    drift_detected: bool
    severity: str
    features_drifting: int


class HistoryResponse(BaseModel):
    """Response for drift history."""
    entries: List[HistoricalDriftEntry]
    total_entries: int
    total_drifts_detected: int
    drift_trend: str


# ============================================================================
# Endpoints
# ============================================================================


@router.post("/analyze", response_model=RootCauseResponse)
async def analyze_drift_root_cause(request: RootCauseRequest) -> RootCauseResponse:
    """
    Perform comprehensive root cause analysis on detected drift.

    Analyzes which features are contributing to drift, quantifies their
    contribution, and provides actionable remediation recommendations.

    Args:
        request: Feature data with baseline and current samples

    Returns:
        Detailed root cause analysis report
    """
    logger.info(
        "Received root cause analysis request",
        features=len(request.features),
        model_id=request.model_id,
    )

    analyzer = get_drift_root_cause_analyzer()

    # Convert request to numpy arrays
    baseline_data: Dict[str, np.ndarray] = {}
    current_data: Dict[str, np.ndarray] = {}
    feature_names: List[str] = []

    for feature in request.features:
        baseline_data[feature.feature_name] = np.array(feature.baseline_values)
        current_data[feature.feature_name] = np.array(feature.current_values)
        feature_names.append(feature.feature_name)

    if not feature_names:
        raise HTTPException(status_code=400, detail="At least one feature required")

    # Run analysis
    report = analyzer.analyze_drift_cause(
        baseline_data=baseline_data,
        current_data=current_data,
        feature_names=feature_names,
    )

    # Convert to response
    attributions = [
        FeatureAttributionResponse(
            feature_name=a.feature_name,
            contribution_score=a.contribution_score,
            ks_statistic=a.ks_statistic,
            p_value=a.p_value,
            mean_shift=a.mean_shift,
            variance_ratio=a.variance_ratio,
            severity=a.severity,
            drift_direction=a.drift_direction,
        )
        for a in report.feature_attributions
    ]

    gradual_result = None
    if report.gradual_drift_result:
        gradual_result = GradualDriftResponse(
            is_drifting=report.gradual_drift_result.is_drifting,
            drift_type=report.gradual_drift_result.drift_type.value,
            drift_point_indices=report.gradual_drift_result.drift_point_indices,
            confidence=report.gradual_drift_result.confidence,
            mean_trend=report.gradual_drift_result.mean_trend,
            variance_trend=report.gradual_drift_result.variance_trend,
            detection_delay=report.gradual_drift_result.detection_delay,
        )

    recommendations = [
        RecommendationResponse(
            priority=r.priority.value,
            category=r.category,
            title=r.title,
            description=r.description,
            affected_features=r.affected_features,
            estimated_impact=r.estimated_impact,
            automation_possible=r.automation_possible,
            action_items=r.action_items,
        )
        for r in report.recommendations
    ]

    return RootCauseResponse(
        timestamp=report.timestamp,
        drift_detected=report.drift_detected,
        drift_type=report.drift_type.value,
        overall_severity=report.overall_severity,
        feature_attributions=attributions,
        top_contributing_features=report.top_contributing_features,
        total_features_analyzed=report.total_features_analyzed,
        features_drifting=report.features_drifting,
        gradual_drift_result=gradual_result,
        historical_drift_count=report.historical_drift_count,
        days_since_last_drift=report.days_since_last_drift,
        drift_trend=report.drift_trend,
        recommendations=recommendations,
        summary=report.summary,
        confidence_score=report.confidence_score,
    )


@router.post("/gradual-drift", response_model=GradualDriftResponse)
async def detect_gradual_drift(request: GradualDriftRequest) -> GradualDriftResponse:
    """
    Detect gradual drift using ADWIN algorithm.

    ADWIN (Adaptive Windowing) can detect slow drift that point-in-time
    statistical tests might miss.

    Args:
        request: Time series data for analysis

    Returns:
        Gradual drift detection result
    """
    logger.info(
        "Received gradual drift detection request",
        series_count=len(request.time_series_data),
    )

    if not request.time_series_data:
        raise HTTPException(status_code=400, detail="At least one time series required")

    analyzer = get_drift_root_cause_analyzer()

    # Override ADWIN delta if specified
    if request.adwin_delta != 0.002:
        analyzer.adwin_delta = request.adwin_delta

    # Convert to numpy arrays
    historical_windows = [np.array(ts) for ts in request.time_series_data]

    result = analyzer.detect_gradual_drift(
        historical_windows=historical_windows,
        window_feature_names=request.feature_names,
    )

    return GradualDriftResponse(
        is_drifting=result.is_drifting,
        drift_type=result.drift_type.value,
        drift_point_indices=result.drift_point_indices,
        confidence=result.confidence,
        mean_trend=result.mean_trend,
        variance_trend=result.variance_trend,
        detection_delay=result.detection_delay,
    )


@router.post("/attribution", response_model=List[FeatureAttributionResponse])
async def calculate_feature_attribution(
    request: RootCauseRequest,
) -> List[FeatureAttributionResponse]:
    """
    Calculate feature-level drift attribution.

    Returns the contribution of each feature to the overall drift,
    using SHAP-style attribution based on KS test statistics.

    Args:
        request: Feature data with baseline and current samples

    Returns:
        List of feature attributions sorted by contribution
    """
    logger.info(
        "Received feature attribution request",
        features=len(request.features),
    )

    analyzer = get_drift_root_cause_analyzer()

    # Convert request to numpy arrays
    baseline_data: Dict[str, np.ndarray] = {}
    current_data: Dict[str, np.ndarray] = {}
    feature_names: List[str] = []

    for feature in request.features:
        baseline_data[feature.feature_name] = np.array(feature.baseline_values)
        current_data[feature.feature_name] = np.array(feature.current_values)
        feature_names.append(feature.feature_name)

    if not feature_names:
        raise HTTPException(status_code=400, detail="At least one feature required")

    # Calculate attribution
    attributions = analyzer.calculate_feature_attribution(
        baseline_data=baseline_data,
        current_data=current_data,
        feature_names=feature_names,
    )

    return [
        FeatureAttributionResponse(
            feature_name=a.feature_name,
            contribution_score=a.contribution_score,
            ks_statistic=a.ks_statistic,
            p_value=a.p_value,
            mean_shift=a.mean_shift,
            variance_ratio=a.variance_ratio,
            severity=a.severity,
            drift_direction=a.drift_direction,
        )
        for a in attributions
    ]


@router.get("/history", response_model=HistoryResponse)
async def get_drift_history(
    limit: int = 50,
) -> HistoryResponse:
    """
    Get historical drift detection results.

    Returns the history of drift detections tracked by the analyzer,
    useful for trend analysis and monitoring.

    Args:
        limit: Maximum entries to return

    Returns:
        Historical drift data
    """
    analyzer = get_drift_root_cause_analyzer()

    entries = list(analyzer.drift_history)[-limit:]
    total_drifts = sum(1 for e in entries if e.get("drift_detected", False))

    history_entries = [
        HistoricalDriftEntry(
            timestamp=e.get("timestamp", ""),
            drift_detected=e.get("drift_detected", False),
            severity=e.get("severity", "unknown"),
            features_drifting=e.get("features_drifting", 0),
        )
        for e in entries
    ]

    return HistoryResponse(
        entries=history_entries,
        total_entries=len(entries),
        total_drifts_detected=total_drifts,
        drift_trend=analyzer._calculate_drift_trend(),
    )


@router.delete("/history")
async def clear_drift_history() -> Dict[str, str]:
    """
    Clear drift history.

    Resets the historical tracking. Useful when starting fresh monitoring.

    Returns:
        Confirmation message
    """
    analyzer = get_drift_root_cause_analyzer()
    analyzer.drift_history.clear()
    analyzer.adwin_detectors.clear()

    logger.info("Drift history cleared")

    return {"status": "cleared", "message": "Drift history and ADWIN detectors reset"}


@router.get("/statistics")
async def get_analyzer_statistics() -> Dict[str, Any]:
    """
    Get analyzer statistics.

    Returns:
        Statistics about the analyzer state
    """
    analyzer = get_drift_root_cause_analyzer()

    return {
        "history_size": len(analyzer.drift_history),
        "history_window_size": analyzer.history_window_size,
        "adwin_detectors": len(analyzer.adwin_detectors),
        "adwin_delta": analyzer.adwin_delta,
        "feature_contribution_threshold": analyzer.feature_contribution_threshold,
        "drift_trend": analyzer._calculate_drift_trend(),
    }
