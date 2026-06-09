"""
API endpoints for LLM output drift detection.
Specializes general drift infrastructure for LLM inference patterns.
"""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.monitoring import DriftDetector, BaselineManager, AlertManager, DriftMetrics

router = APIRouter(prefix="/llm-drift", tags=["llm-drift"])

# Global instances (initialized in server.py)
_llm_drift_detector: Optional[DriftDetector] = None
_llm_baseline_manager: Optional[BaselineManager] = None


class LLMOutputSample(BaseModel):
    """Single LLM inference output sample."""
    agent_id: str
    model_id: str
    output_tokens: int
    confidence: float
    latency_ms: float
    response_category: str = "general"  # general, code, analysis, etc.
    timestamp: Optional[str] = None


class LLMDriftCheckRequest(BaseModel):
    """Request to check LLM output drift."""
    agent_id: str
    model_id: str
    check_all_metrics: bool = False


class LLMDriftCheckResponse(BaseModel):
    """Response from LLM drift check."""
    timestamp: str
    agent_id: str
    model_id: str
    samples_analyzed: int
    overall_drift_detected: bool
    token_drift: Optional[dict] = None
    confidence_drift: Optional[dict] = None
    latency_drift: Optional[dict] = None
    alerts_generated: int
    recommendation: str


class LLMBaselineRequest(BaseModel):
    """Request to establish LLM baseline."""
    model_id: str
    samples: List[LLMOutputSample]


def init_llm_drift(baseline_dir: str = "baselines/llm") -> None:
    """Initialize LLM drift detection components."""
    global _llm_drift_detector, _llm_baseline_manager
    _llm_baseline_manager = BaselineManager(baseline_dir=baseline_dir)
    _llm_baseline_manager.load_all()
    _llm_drift_detector = DriftDetector(
        baseline_manager=_llm_baseline_manager,
        alert_manager=AlertManager(db_path="llm_drift_alerts.db"),
        model_version="llm-monitor-v1",
        window_size=500,
        check_interval_seconds=1800,  # 30 minutes
    )


@router.post("/sample")
async def add_sample(sample: LLMOutputSample) -> dict:
    """Add LLM output sample for drift monitoring."""
    if _llm_drift_detector is None:
        init_llm_drift()

    _llm_drift_detector.add_production_sample(
        prediction=1 if sample.response_category != "general" else 0,
        confidence=sample.confidence,
        features=None,  # Could add token distribution features
        sample_hash=f"{sample.agent_id}:{sample.model_id}:{sample.timestamp}",
    )

    return {"status": "accepted", "buffer_size": len(_llm_drift_detector.production_samples)}


@router.post("/samples/batch")
async def add_samples_batch(samples: List[LLMOutputSample]) -> dict:
    """Add batch of LLM output samples for drift monitoring."""
    if _llm_drift_detector is None:
        init_llm_drift()

    for sample in samples:
        _llm_drift_detector.add_production_sample(
            prediction=1 if sample.response_category != "general" else 0,
            confidence=sample.confidence,
            features=None,
            sample_hash=f"{sample.agent_id}:{sample.model_id}:{sample.timestamp}",
        )

    return {
        "status": "accepted",
        "samples_added": len(samples),
        "buffer_size": len(_llm_drift_detector.production_samples),
    }


@router.post("/check", response_model=LLMDriftCheckResponse)
async def check_drift(request: LLMDriftCheckRequest) -> LLMDriftCheckResponse:
    """Trigger drift check for LLM outputs."""
    if _llm_drift_detector is None:
        raise HTTPException(status_code=503, detail="Drift detector not initialized")

    report = _llm_drift_detector.check_drift(run_all_tests=request.check_all_metrics)

    return LLMDriftCheckResponse(
        timestamp=report.timestamp,
        agent_id=request.agent_id,
        model_id=request.model_id,
        samples_analyzed=report.samples_analyzed,
        overall_drift_detected=report.overall_drift_detected,
        token_drift=report.prediction_drift.to_dict() if report.prediction_drift else None,
        confidence_drift=report.confidence_drift.to_dict() if report.confidence_drift else None,
        latency_drift=None,  # Future: add latency tracking
        alerts_generated=len(report.alerts),
        recommendation=report.recommendation,
    )


@router.get("/statistics")
async def get_statistics() -> dict:
    """Get LLM drift detector statistics."""
    if _llm_drift_detector is None:
        return {"status": "not_initialized", "samples": 0}

    return _llm_drift_detector.get_statistics()


@router.get("/alerts/active")
async def get_active_alerts() -> List[dict]:
    """Get active LLM drift alerts."""
    if _llm_drift_detector is None:
        return []

    alerts = _llm_drift_detector.alert_manager.get_active_alerts()
    return [a.to_dict() for a in alerts]


@router.get("/alerts/history")
async def get_alert_history(
    limit: int = 100,
    offset: int = 0,
    severity: Optional[str] = None,
) -> dict:
    """Get drift alert history with pagination."""
    if _llm_drift_detector is None:
        return {"alerts": [], "total": 0}

    alerts = _llm_drift_detector.alert_manager.get_alerts(
        limit=limit,
        offset=offset,
        severity=severity,
    )

    return {
        "alerts": [a.to_dict() for a in alerts],
        "total": len(alerts),
        "limit": limit,
        "offset": offset,
    }


@router.post("/baseline/establish")
async def establish_baseline(request: LLMBaselineRequest) -> dict:
    """Establish baseline from provided samples."""
    if _llm_baseline_manager is None:
        init_llm_drift()

    # Create baseline from samples
    import numpy as np

    confidences = np.array([s.confidence for s in request.samples])
    tokens = np.array([s.output_tokens for s in request.samples])

    # Store as model baseline
    from src.monitoring.baseline_manager import ModelBaseline

    baseline = ModelBaseline(
        model_version=request.model_id,
        malicious_ratio=0.0,  # Not applicable for LLM outputs
        confidence_distribution=confidences,
        prediction_distribution=np.array([0] * len(request.samples)),  # Placeholder
    )

    _llm_baseline_manager.save_model_baseline(baseline)

    return {
        "status": "established",
        "model_id": request.model_id,
        "samples": len(request.samples),
        "confidence_mean": float(np.mean(confidences)),
        "confidence_std": float(np.std(confidences)),
        "token_mean": float(np.mean(tokens)),
        "token_std": float(np.std(tokens)),
    }


@router.get("/baseline/{model_id}")
async def get_baseline(model_id: str) -> dict:
    """Get baseline info for a model."""
    if _llm_baseline_manager is None:
        raise HTTPException(status_code=503, detail="Baseline manager not initialized")

    baseline = _llm_baseline_manager.get_model_baseline(model_id)
    if baseline is None:
        raise HTTPException(status_code=404, detail=f"No baseline found for model {model_id}")

    return {
        "model_id": model_id,
        "confidence_mean": float(baseline.confidence_distribution.mean()),
        "confidence_std": float(baseline.confidence_distribution.std()),
        "samples": len(baseline.confidence_distribution),
    }
