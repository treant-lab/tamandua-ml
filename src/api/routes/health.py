"""
Health check endpoints.
"""

import time
from datetime import datetime

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

# Track startup time
_startup_time = datetime.now()


class HealthResponse(BaseModel):
    status: str
    model_status: str
    model_loaded: bool
    model_trained: bool
    training_samples: int
    transformer_loaded: bool = False
    version: str
    uptime_seconds: float


def _model_training_state(model) -> tuple[str, bool, int]:
    if model is None:
        return "unhealthy", False, 0

    training_samples = int(getattr(model, "training_samples", 0) or 0)
    if training_samples > 0:
        return "healthy_trained", True, training_samples

    return "healthy_untrained", False, training_samples


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns service status and uptime, including ByteTransformer availability.
    """
    from src.api.server import _model, _transformer_model

    uptime = (datetime.now() - _startup_time).total_seconds()
    model_status, model_trained, training_samples = _model_training_state(_model)

    return HealthResponse(
        status=model_status,
        model_status=model_status,
        model_loaded=_model is not None,
        model_trained=model_trained,
        training_samples=training_samples,
        transformer_loaded=_transformer_model is not None,
        version="0.2.0",
        uptime_seconds=round(uptime, 2),
    )


@router.get("/ready")
async def readiness_check():
    """
    Kubernetes readiness probe.

    Returns 200 if the service is ready to accept traffic.
    """
    from src.api.server import _model

    model_status, model_trained, training_samples = _model_training_state(_model)

    if _model is None:
        return {
            "status": "not_ready",
            "reason": "model_not_loaded",
            "model_status": model_status,
            "model_trained": model_trained,
            "training_samples": training_samples,
        }

    return {
        "status": "ready",
        "model_status": model_status,
        "model_trained": model_trained,
        "training_samples": training_samples,
    }


@router.get("/live")
async def liveness_check():
    """
    Kubernetes liveness probe.

    Returns 200 if the service is alive.
    """
    return {"status": "alive"}
