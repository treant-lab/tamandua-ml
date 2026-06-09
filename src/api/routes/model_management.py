"""
Model management endpoints for ML model lifecycle.

Provides endpoints for:
- Triggering training with parameters
- Listing model versions
- Loading specific model versions
- Retrieving model performance metrics
- Evaluating model on test datasets
- Exporting model as ONNX
"""

import json
import time
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import structlog
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from pydantic import BaseModel, Field

from src.api.auth import verify_api_key

logger = structlog.get_logger()
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class TrainRequest(BaseModel):
    """Request to trigger model training."""

    model_type: str = Field(default="malware_smell", description="Model type to train")
    data_path: str = Field(default="synthetic", description="Path to training data or 'synthetic'")
    epochs: int = Field(default=50, ge=1, le=500, description="Number of training epochs")
    batch_size: int = Field(default=32, ge=1, le=256, description="Training batch size")
    learning_rate: float = Field(default=0.0001, gt=0, description="Learning rate")
    mode: str = Field(default="synthetic", description="Training mode: synthetic or production")


class TrainResponse(BaseModel):
    """Response after triggering training."""

    job_id: str
    status: str
    message: str
    config: Dict


class ModelVersionInfo(BaseModel):
    """Information about a single model version."""

    model_type: str
    version: str
    status: str
    created_at: str
    metrics: Optional[Dict] = None
    metadata: Optional[Dict] = None
    path: Optional[str] = None


class ModelVersionsResponse(BaseModel):
    """List of model versions."""

    versions: List[ModelVersionInfo]
    total: int


class LoadModelRequest(BaseModel):
    """Request to load a specific model version."""

    model_type: str = "malware_smell"


class ModelMetricsResponse(BaseModel):
    """Current model performance metrics."""

    model_type: str
    version: str
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    fpr: float = 0.0
    total_predictions: int = 0
    avg_latency_ms: float = 0.0
    last_evaluated: Optional[str] = None


class EvaluateRequest(BaseModel):
    """Request to evaluate model on a test dataset."""

    model_type: str = "malware_smell"
    dataset_path: str = Field(..., description="Path to evaluation dataset")
    max_samples: int = Field(default=1000, ge=1, le=10000)


class EvaluateResponse(BaseModel):
    """Evaluation results."""

    model_type: str
    version: str
    dataset_size: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    fpr: float
    confusion_matrix: Dict
    evaluation_time_ms: float


class ExportONNXResponse(BaseModel):
    """Response after exporting model to ONNX."""

    model_type: str
    version: str
    onnx_path: str
    file_size_bytes: int
    exported_at: str


# ---------------------------------------------------------------------------
# In-memory tracking (production should use Redis or DB)
# ---------------------------------------------------------------------------

_training_jobs: Dict[str, Dict] = {}
_prediction_metrics: Dict[str, Dict] = {}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/models/train", response_model=TrainResponse, dependencies=[Depends(verify_api_key)])
async def trigger_training(
    request: TrainRequest,
    background_tasks: BackgroundTasks,
) -> TrainResponse:
    """
    Trigger model training with specified parameters.

    Starts a training job in the background and returns a job ID
    for tracking progress via the /training/status/{job_id} endpoint.
    """
    import uuid

    job_id = str(uuid.uuid4())[:12]

    job = {
        "job_id": job_id,
        "model_type": request.model_type,
        "status": "queued",
        "progress": 0.0,
        "current_epoch": 0,
        "total_epochs": request.epochs,
        "train_loss": None,
        "val_loss": None,
        "started_at": None,
        "completed_at": None,
        "error": None,
        "config": request.model_dump(),
    }
    _training_jobs[job_id] = job

    background_tasks.add_task(run_training, job_id, request)

    logger.info(
        "Training job queued",
        job_id=job_id,
        model_type=request.model_type,
        epochs=request.epochs,
    )

    return TrainResponse(
        job_id=job_id,
        status="queued",
        message=f"Training job queued for {request.model_type}",
        config=request.model_dump(),
    )


@router.get("/models/versions", response_model=ModelVersionsResponse, dependencies=[Depends(verify_api_key)])
async def list_model_versions(
    model_type: str = "malware_smell",
) -> ModelVersionsResponse:
    """
    List all available model versions for a model type.

    Scans the models directory for versioned model artifacts.
    """
    from src.models.model_registry import ModelRegistry

    registry = ModelRegistry()
    versions = registry.list_versions(model_type)

    version_infos = []
    for v in versions:
        meta = registry.load_metadata(model_type, v)
        version_infos.append(
            ModelVersionInfo(
                model_type=model_type,
                version=v,
                status=meta.get("status", "unknown") if meta else "unknown",
                created_at=meta.get("created_at", "") if meta else "",
                metrics=meta.get("metrics") if meta else None,
                metadata=meta,
                path=str(registry.version_path(model_type, v)),
            )
        )

    return ModelVersionsResponse(
        versions=version_infos,
        total=len(version_infos),
    )


@router.post("/models/load/{version}", dependencies=[Depends(verify_api_key)])
async def load_model_version(
    version: str,
    request: LoadModelRequest,
):
    """
    Load a specific model version into memory.

    This will replace the currently loaded model for the specified type.
    The global model instance in server.py will be updated.
    """
    from src.models.model_registry import ModelRegistry

    registry = ModelRegistry()
    model_path = registry.version_path(request.model_type, version)

    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Model version {version} not found for {request.model_type}",
        )

    try:
        from src.api.server import _model

        if _model is not None:
            _model.load(model_path=str(model_path))
            logger.info(
                "Model version loaded",
                model_type=request.model_type,
                version=version,
            )
            return {
                "status": "loaded",
                "model_type": request.model_type,
                "version": version,
                "path": str(model_path),
            }
        else:
            raise HTTPException(
                status_code=503,
                detail="No model instance available to load into",
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Failed to load model version",
            version=version,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Failed to load model: {str(e)}",
        )


@router.get("/models/metrics", response_model=ModelMetricsResponse, dependencies=[Depends(verify_api_key)])
async def get_model_metrics(
    model_type: str = "malware_smell",
) -> ModelMetricsResponse:
    """
    Get current model performance metrics.

    Returns live metrics including accuracy, precision, recall, F1, FPR,
    total predictions served, and average inference latency.
    """
    from src.api.server import _model

    version = "unknown"
    if _model is not None:
        version = getattr(_model, "version", "1.0.0")

    # Get metrics from tracking
    metrics = _prediction_metrics.get(model_type, {})

    # Calculate derived metrics
    tp = metrics.get("true_positives", 0)
    fp = metrics.get("false_positives", 0)
    tn = metrics.get("true_negatives", 0)
    fn = metrics.get("false_negatives", 0)
    total = tp + fp + tn + fn

    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    fpr = fp / max(fp + tn, 1)

    return ModelMetricsResponse(
        model_type=model_type,
        version=version,
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        fpr=round(fpr, 4),
        total_predictions=metrics.get("total_predictions", 0),
        avg_latency_ms=metrics.get("avg_latency_ms", 0.0),
        last_evaluated=metrics.get("last_evaluated"),
    )


@router.post("/models/evaluate", response_model=EvaluateResponse, dependencies=[Depends(verify_api_key)])
async def evaluate_model(request: EvaluateRequest) -> EvaluateResponse:
    """
    Evaluate the currently loaded model on a test dataset.

    Runs inference on all samples in the dataset and calculates
    accuracy, precision, recall, F1, FPR, and confusion matrix.
    """
    from src.api.server import _model

    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = time.time()

    dataset_path = Path(request.dataset_path)
    if not dataset_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset not found: {request.dataset_path}",
        )

    # Load evaluation samples
    tp, fp, tn, fn_count = 0, 0, 0, 0
    evaluated = 0

    for label_dir in ["malware", "goodware"]:
        label_path = dataset_path / label_dir
        if not label_path.exists():
            continue

        is_malware = label_dir == "malware"

        for sample_file in sorted(label_path.iterdir()):
            if evaluated >= request.max_samples:
                break

            try:
                with open(sample_file, "rb") as f:
                    data = f.read()

                result = _model.predict(binary_data=data)
                predicted_malicious = result.get("prediction") == "malicious"

                if predicted_malicious and is_malware:
                    tp += 1
                elif predicted_malicious and not is_malware:
                    fp += 1
                elif not predicted_malicious and is_malware:
                    fn_count += 1
                else:
                    tn += 1

                evaluated += 1
            except Exception as e:
                logger.warning(
                    "Evaluation sample failed",
                    file=str(sample_file),
                    error=str(e),
                )

    total = tp + fp + tn + fn_count
    accuracy = (tp + tn) / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn_count, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    fpr = fp / max(fp + tn, 1)

    eval_time = (time.time() - start_time) * 1000

    logger.info(
        "Model evaluation complete",
        model_type=request.model_type,
        samples=evaluated,
        accuracy=round(accuracy, 4),
        f1=round(f1, 4),
        fpr=round(fpr, 4),
    )

    return EvaluateResponse(
        model_type=request.model_type,
        version=getattr(_model, "version", "unknown"),
        dataset_size=evaluated,
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        fpr=round(fpr, 4),
        confusion_matrix={
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn_count,
        },
        evaluation_time_ms=round(eval_time, 2),
    )


@router.post("/models/export-onnx/{version}", response_model=ExportONNXResponse, dependencies=[Depends(verify_api_key)])
async def export_model_onnx(
    version: str,
    model_type: str = "malware_smell",
) -> ExportONNXResponse:
    """
    Export a model version as ONNX for agent-side inference.

    The ONNX model can be deployed to agents for offline detection
    without requiring the ML service.
    """
    from src.models.model_registry import ModelRegistry

    registry = ModelRegistry()
    model_path = registry.version_path(model_type, version)

    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Model version {version} not found",
        )

    try:
        onnx_path = registry.export_onnx(model_type, version)

        file_size = os.path.getsize(onnx_path)

        logger.info(
            "Model exported as ONNX",
            model_type=model_type,
            version=version,
            path=str(onnx_path),
            size_bytes=file_size,
        )

        return ExportONNXResponse(
            model_type=model_type,
            version=version,
            onnx_path=str(onnx_path),
            file_size_bytes=file_size,
            exported_at=datetime.utcnow().isoformat(),
        )

    except Exception as e:
        logger.error(
            "ONNX export failed",
            model_type=model_type,
            version=version,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"ONNX export failed: {str(e)}",
        )


# ---------------------------------------------------------------------------
# Background training task
# ---------------------------------------------------------------------------


async def run_training(job_id: str, config: TrainRequest):
    """Execute training job in background.

    Delegates to the centralized TrainingJobManager so that all job
    tracking is consistent across the /training and /models endpoints.
    """
    job = _training_jobs.get(job_id)
    if not job:
        return

    try:
        from src.training.job_manager import TrainingJobConfig, get_job_manager

        manager = get_job_manager()

        training_config = TrainingJobConfig(
            model_type=config.model_type,
            data_path=config.data_path,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            mode=config.mode,
        )

        managed_job_id = await manager.submit_job(training_config)

        # Poll the managed job until it completes
        import asyncio

        while True:
            managed_job = manager.get_job(managed_job_id)
            if managed_job is None:
                break

            job["status"] = managed_job.status.value
            job["progress"] = managed_job.progress
            job["current_epoch"] = managed_job.current_epoch
            last_metric = managed_job.epoch_metrics[-1] if managed_job.epoch_metrics else None
            job["train_loss"] = last_metric.train_loss if last_metric else None
            job["val_loss"] = last_metric.val_loss if last_metric else None
            job["started_at"] = managed_job.started_at
            job["completed_at"] = managed_job.completed_at
            job["error"] = managed_job.error

            if managed_job.status.value in ("completed", "failed", "cancelled"):
                if managed_job.result_version:
                    job["result_version"] = managed_job.result_version
                break

            await asyncio.sleep(2.0)

    except Exception as e:
        logger.error("Training job failed", job_id=job_id, error=str(e))
        job["status"] = "failed"
        job["error"] = str(e)
        job["completed_at"] = datetime.utcnow().isoformat()
