"""
API endpoints for drift monitoring and reporting.
"""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.monitoring import (
    DriftDetector,
    BaselineManager,
    AlertManager,
    AlertLevel,
    AlertType,
)

router = APIRouter(prefix="/monitoring")


# Global instances (initialized in server.py)
_drift_detector: Optional[DriftDetector] = None
_baseline_manager: Optional[BaselineManager] = None
_alert_manager: Optional[AlertManager] = None


def init_monitoring(
    drift_detector: DriftDetector,
    baseline_manager: BaselineManager,
    alert_manager: AlertManager,
) -> None:
    """Initialize monitoring instances."""
    global _drift_detector, _baseline_manager, _alert_manager
    _drift_detector = drift_detector
    _baseline_manager = baseline_manager
    _alert_manager = alert_manager


# Request/Response Models
class DriftCheckRequest(BaseModel):
    """Request to trigger drift check."""

    feature_names: Optional[List[str]] = Field(
        None, description="Feature names to check"
    )
    run_all_tests: bool = Field(
        False, description="Run all statistical tests"
    )


class DriftCheckResponse(BaseModel):
    """Response from drift check."""

    timestamp: str
    model_version: str
    samples_analyzed: int
    overall_drift_detected: bool
    features_drifting: int
    alerts_generated: int
    recommendation: str
    report_url: Optional[str] = None


class AlertResponse(BaseModel):
    """Alert response model."""

    alert_id: str
    alert_type: str
    level: str
    title: str
    message: str
    timestamp: str
    feature_name: Optional[str] = None
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    resolved: bool


class BaselineStatsResponse(BaseModel):
    """Baseline statistics response."""

    feature_baselines: List[str]
    model_baselines: List[str]
    total_features: int
    total_models: int


class DriftStatisticsResponse(BaseModel):
    """Drift detector statistics response."""

    total_samples: int
    total_checks: int
    total_drift_detected: int
    total_alerts: int
    window_size: int
    current_buffer_size: int
    last_check: Optional[str]
    model_version: str


@router.post("/drift/check", response_model=DriftCheckResponse)
async def trigger_drift_check(request: DriftCheckRequest):
    """
    Trigger a drift detection check.

    This will analyze recent production data and compare it to baseline
    distributions to detect drift.
    """
    if _drift_detector is None:
        raise HTTPException(status_code=503, detail="Drift detector not initialized")

    try:
        report = _drift_detector.check_drift(
            feature_names=request.feature_names,
            run_all_tests=request.run_all_tests,
        )

        return DriftCheckResponse(
            timestamp=report.timestamp,
            model_version=report.model_version,
            samples_analyzed=report.samples_analyzed,
            overall_drift_detected=report.overall_drift_detected,
            features_drifting=report.features_drifting,
            alerts_generated=len(report.alerts),
            recommendation=report.recommendation,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Drift check failed: {str(e)}")


@router.get("/drift/statistics", response_model=DriftStatisticsResponse)
async def get_drift_statistics():
    """Get drift detector statistics."""
    if _drift_detector is None:
        raise HTTPException(status_code=503, detail="Drift detector not initialized")

    stats = _drift_detector.get_statistics()

    return DriftStatisticsResponse(
        total_samples=stats["total_samples"],
        total_checks=stats["total_checks"],
        total_drift_detected=stats["total_drift_detected"],
        total_alerts=stats["total_alerts"],
        window_size=stats["window_size"],
        current_buffer_size=stats["current_buffer_size"],
        last_check=stats["last_check"],
        model_version=stats["model_version"],
    )


@router.get("/alerts/active", response_model=List[AlertResponse])
async def get_active_alerts(
    alert_type: Optional[str] = Query(None, description="Filter by alert type"),
    level: Optional[str] = Query(None, description="Filter by severity level"),
    feature: Optional[str] = Query(None, description="Filter by feature name"),
):
    """Get all active (unresolved) drift alerts."""
    if _alert_manager is None:
        raise HTTPException(status_code=503, detail="Alert manager not initialized")

    try:
        # Convert string filters to enums
        alert_type_enum = AlertType(alert_type) if alert_type else None
        level_enum = AlertLevel(level) if level else None

        alerts = _alert_manager.get_active_alerts(
            alert_type=alert_type_enum,
            level=level_enum,
            feature_name=feature,
        )

        return [
            AlertResponse(
                alert_id=alert.alert_id,
                alert_type=alert.alert_type.value,
                level=alert.level.value,
                title=alert.title,
                message=alert.message,
                timestamp=alert.timestamp,
                feature_name=alert.feature_name,
                metric_name=alert.metric_name,
                metric_value=alert.metric_value,
                resolved=alert.resolved,
            )
            for alert in alerts
        ]

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid filter value: {str(e)}")


@router.get("/alerts/history", response_model=List[AlertResponse])
async def get_alert_history(
    days: int = Query(7, ge=1, le=90, description="Number of days to look back"),
    alert_type: Optional[str] = Query(None, description="Filter by alert type"),
):
    """Get historical drift alerts."""
    if _alert_manager is None:
        raise HTTPException(status_code=503, detail="Alert manager not initialized")

    try:
        alert_type_enum = AlertType(alert_type) if alert_type else None

        alerts = _alert_manager.get_alert_history(
            days=days,
            alert_type=alert_type_enum,
        )

        return [
            AlertResponse(
                alert_id=alert.alert_id,
                alert_type=alert.alert_type.value,
                level=alert.level.value,
                title=alert.title,
                message=alert.message,
                timestamp=alert.timestamp,
                feature_name=alert.feature_name,
                metric_name=alert.metric_name,
                metric_value=alert.metric_value,
                resolved=alert.resolved,
            )
            for alert in alerts
        ]

    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid alert type: {str(e)}")


@router.post("/alerts/{alert_id}/resolve")
async def resolve_alert(
    alert_id: str,
    resolved_by: str = Query("api", description="Who resolved the alert"),
):
    """Resolve a drift alert."""
    if _alert_manager is None:
        raise HTTPException(status_code=503, detail="Alert manager not initialized")

    success = _alert_manager.resolve_alert(alert_id, resolved_by)

    if not success:
        raise HTTPException(status_code=404, detail=f"Alert not found: {alert_id}")

    return {"status": "success", "alert_id": alert_id, "resolved_by": resolved_by}


@router.get("/alerts/statistics")
async def get_alert_statistics(
    days: int = Query(7, ge=1, le=90, description="Number of days to analyze"),
):
    """Get alert statistics."""
    if _alert_manager is None:
        raise HTTPException(status_code=503, detail="Alert manager not initialized")

    stats = _alert_manager.get_alert_statistics(days=days)
    return stats


@router.get("/baselines", response_model=BaselineStatsResponse)
async def get_baseline_stats():
    """Get baseline statistics."""
    if _baseline_manager is None:
        raise HTTPException(status_code=503, detail="Baseline manager not initialized")

    feature_baselines = _baseline_manager.list_feature_baselines()
    model_baselines = _baseline_manager.list_model_baselines()

    return BaselineStatsResponse(
        feature_baselines=feature_baselines,
        model_baselines=model_baselines,
        total_features=len(feature_baselines),
        total_models=len(model_baselines),
    )


@router.get("/baselines/feature/{feature_name}")
async def get_feature_baseline(feature_name: str):
    """Get detailed baseline for a specific feature."""
    if _baseline_manager is None:
        raise HTTPException(status_code=503, detail="Baseline manager not initialized")

    baseline = _baseline_manager.get_feature_baseline(feature_name)

    if baseline is None:
        raise HTTPException(
            status_code=404, detail=f"Baseline not found for feature: {feature_name}"
        )

    return baseline.to_dict(include_distribution=False)


@router.get("/baselines/model/{model_version}")
async def get_model_baseline(model_version: str):
    """Get detailed baseline for a specific model version."""
    if _baseline_manager is None:
        raise HTTPException(status_code=503, detail="Baseline manager not initialized")

    baseline = _baseline_manager.get_model_baseline(model_version)

    if baseline is None:
        raise HTTPException(
            status_code=404,
            detail=f"Baseline not found for model version: {model_version}",
        )

    return baseline.to_dict(include_distribution=False)


@router.get("/health")
async def monitoring_health():
    """Health check for monitoring system."""
    return {
        "status": "healthy",
        "drift_detector": _drift_detector is not None,
        "baseline_manager": _baseline_manager is not None,
        "alert_manager": _alert_manager is not None,
        "timestamp": datetime.now().isoformat(),
    }
