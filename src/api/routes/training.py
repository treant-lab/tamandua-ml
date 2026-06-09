"""
Training management API endpoints for Tamandua ML Service.

Provides endpoints for:
- Starting background training jobs (POST /api/v1/training/train)
- Starting compatibility training jobs (POST /training/start, POST /train)
- Checking training job status (GET /api/v1/training/status/{job_id})
- Checking compatibility training status (GET /training/status/{job_id})
- Listing recent training jobs (GET /api/v1/training/jobs)
- Cancelling a running job (POST /api/v1/training/cancel/{job_id})
- Retrieving per-epoch metrics (GET /api/v1/training/metrics/{job_id})
"""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from src.api.auth import verify_api_key

from src.training.job_manager import (
    EpochMetrics,
    JobStatus,
    TrainingJob,
    TrainingJobConfig,
    get_job_manager,
)

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1/training")
compat_router = APIRouter()


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class TrainRequest(BaseModel):
    """Body for POST /train."""

    model_type: str = Field(
        default="malware_smell",
        description="Model architecture to train (malware_smell or byte_transformer).",
    )
    data_path: str = Field(
        default="data/training",
        description="Path to the training data directory, or 'synthetic'.",
    )
    dataset: str | None = Field(
        default=None,
        description="Compatibility alias used by older callers; mapped to data_path.",
    )
    epochs: int = Field(default=50, ge=1, le=500, description="Maximum training epochs.")
    batch_size: int = Field(default=32, ge=1, le=256, description="Training batch size.")
    learning_rate: float = Field(default=0.0001, gt=0, description="Initial learning rate.")
    early_stopping_patience: int = Field(default=10, ge=1, description="Epochs without improvement before stopping.")
    min_accuracy: float = Field(default=0.85, ge=0.0, le=1.0, description="Minimum accuracy for model promotion.")
    mode: str = Field(
        default="synthetic",
        description="Training mode: 'synthetic' (random data) or 'production' (real dataset).",
    )


class TrainResponse(BaseModel):
    """Response for POST /train."""

    job_id: str
    status: str
    message: str
    config: dict[str, Any]


class TrainingStatusResponse(BaseModel):
    """Response for GET /status/{job_id}."""

    job_id: str
    status: str
    progress: float
    current_epoch: int
    total_epochs: int
    best_val_loss: float | None = None
    result_version: str | None = None
    promoted: bool = False
    error: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None


class EpochMetricsItem(BaseModel):
    """A single epoch's metrics."""

    epoch: int
    train_loss: float
    val_loss: float
    accuracy: float = 0.0
    f1: float = 0.0
    learning_rate: float = 0.0
    timestamp: str = ""


class MetricsResponse(BaseModel):
    """Response for GET /metrics/{job_id}."""

    job_id: str
    epoch_count: int
    metrics: list[EpochMetricsItem]
    best_val_loss: float | None = None
    loss_curve_train: list[float]
    loss_curve_val: list[float]


class JobListResponse(BaseModel):
    """Response for GET /jobs."""

    jobs: list[TrainingStatusResponse]
    total: int


class CancelResponse(BaseModel):
    """Response for POST /cancel/{job_id}."""

    job_id: str
    cancelled: bool
    message: str


# ---------------------------------------------------------------------------
# Helper converters
# ---------------------------------------------------------------------------


def _job_to_status(job: TrainingJob) -> TrainingStatusResponse:
    return TrainingStatusResponse(
        job_id=job.job_id,
        status=job.status.value,
        progress=round(job.progress, 4),
        current_epoch=job.current_epoch,
        total_epochs=job.total_epochs,
        best_val_loss=round(job.best_val_loss, 6) if job.best_val_loss is not None else None,
        result_version=job.result_version,
        promoted=job.promoted,
        error=job.error,
        created_at=job.created_at,
        started_at=job.started_at,
        completed_at=job.completed_at,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

async def _submit_training_job(request: TrainRequest, *, api_surface: str) -> TrainResponse:
    """
    Start a background training job.

    Only one training job may execute at a time.  If a job is already
    running, returns HTTP 409 Conflict.

    Returns a job_id that can be used to poll status, retrieve metrics,
    or cancel the job.
    """
    manager = get_job_manager()
    data_path = request.dataset or request.data_path

    config = TrainingJobConfig(
        model_type=request.model_type,
        data_path=data_path,
        epochs=request.epochs,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate,
        early_stopping_patience=request.early_stopping_patience,
        min_accuracy=request.min_accuracy,
        mode=request.mode,
    )

    try:
        job_id = await manager.submit_job(config)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    response_config = request.model_dump()
    response_config["data_path"] = data_path

    logger.info(
        "Training job queued via API",
        job_id=job_id,
        mode=request.mode,
        api_surface=api_surface,
    )

    return TrainResponse(
        job_id=job_id,
        status="queued",
        message=f"Training job queued ({request.mode} mode, {request.epochs} epochs)",
        config=response_config,
    )


@router.post("/train", response_model=TrainResponse, dependencies=[Depends(verify_api_key)])
async def start_training(request: TrainRequest) -> TrainResponse:
    return await _submit_training_job(request, api_surface="/api/v1/training/train")


@compat_router.post("/training/start", response_model=TrainResponse)
async def start_training_compat(request: TrainRequest) -> TrainResponse:
    """Compatibility alias for Tamandua Server callers using /training/start."""
    return await _submit_training_job(request, api_surface="/training/start")


@compat_router.post("/train", response_model=TrainResponse)
async def train_compat(request: TrainRequest) -> TrainResponse:
    """Compatibility alias for Tamandua Server callers using /train."""
    return await _submit_training_job(request, api_surface="/train")


def _get_training_status_response(job_id: str) -> TrainingStatusResponse:
    """
    Check the status of a training job.

    Returns progress percentage, current epoch, validation loss, and
    whether the model was promoted after training.
    """
    manager = get_job_manager()
    job = manager.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job {job_id} not found")

    return _job_to_status(job)


@router.get("/status/{job_id}", response_model=TrainingStatusResponse, dependencies=[Depends(verify_api_key)])
async def get_training_status(job_id: str) -> TrainingStatusResponse:
    return _get_training_status_response(job_id)


@compat_router.get("/training/status/{job_id}", response_model=TrainingStatusResponse)
async def get_training_status_compat(job_id: str) -> TrainingStatusResponse:
    """Compatibility alias for Tamandua Server callers using /training/status."""
    return _get_training_status_response(job_id)


@router.get("/jobs", response_model=JobListResponse, dependencies=[Depends(verify_api_key)])
async def list_training_jobs(limit: int = 50) -> JobListResponse:
    """
    List recent training jobs, newest first.

    Query params:
        limit: Maximum number of jobs to return (default 50).
    """
    manager = get_job_manager()
    jobs = manager.list_jobs(limit=limit)

    return JobListResponse(
        jobs=[_job_to_status(j) for j in jobs],
        total=len(jobs),
    )


@router.post("/cancel/{job_id}", response_model=CancelResponse, dependencies=[Depends(verify_api_key)])
async def cancel_training_job(job_id: str) -> CancelResponse:
    """
    Cancel a running or queued training job.

    If the job has already completed or failed, the request is a no-op
    and returns cancelled=False.
    """
    manager = get_job_manager()
    job = manager.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job {job_id} not found")

    cancelled = manager.cancel_job(job_id)

    if cancelled:
        logger.info("Training job cancelled via API", job_id=job_id)
        return CancelResponse(
            job_id=job_id,
            cancelled=True,
            message="Training job cancelled",
        )

    return CancelResponse(
        job_id=job_id,
        cancelled=False,
        message=f"Job already in terminal state: {job.status.value}",
    )


@router.get("/metrics/{job_id}", response_model=MetricsResponse, dependencies=[Depends(verify_api_key)])
async def get_training_metrics(job_id: str) -> MetricsResponse:
    """
    Get per-epoch training metrics (loss curves, accuracy) for a job.

    This endpoint is suitable for plotting live loss curves while a job
    is running.  The response includes convenience arrays for the train
    and validation loss curves.
    """
    manager = get_job_manager()
    job = manager.get_job(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job {job_id} not found")

    epoch_items = [
        EpochMetricsItem(
            epoch=m.epoch,
            train_loss=round(m.train_loss, 6),
            val_loss=round(m.val_loss, 6),
            accuracy=round(m.accuracy, 6),
            f1=round(m.f1, 6),
            learning_rate=m.learning_rate,
            timestamp=m.timestamp,
        )
        for m in job.epoch_metrics
    ]

    return MetricsResponse(
        job_id=job_id,
        epoch_count=len(epoch_items),
        metrics=epoch_items,
        best_val_loss=round(job.best_val_loss, 6) if job.best_val_loss is not None else None,
        loss_curve_train=[round(m.train_loss, 6) for m in job.epoch_metrics],
        loss_curve_val=[round(m.val_loss, 6) for m in job.epoch_metrics],
    )
