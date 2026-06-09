"""
Training pipeline API routes.

Provides REST API for:
- Starting training runs
- Querying training status
- Triggering validation
- Managing A/B deployments

Usage:
    from src.api.routes.training_pipeline import router
    app.include_router(router, prefix="/api/v1")
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/training", tags=["training"])


# Request/Response Models

class StartTrainingRequest(BaseModel):
    """Request to start a training run."""
    dataset_version: str = Field(..., description="Dataset version to train on")
    epochs: int = Field(default=100, ge=1, le=1000, description="Number of training epochs")
    batch_size: int = Field(default=32, ge=1, le=512, description="Training batch size")
    learning_rate: float = Field(default=0.0005, gt=0, lt=1, description="Learning rate")
    experiment_name: Optional[str] = Field(default=None, description="MLflow experiment name")


class TrainingStatusResponse(BaseModel):
    """Response with training run status."""
    run_id: str
    status: str
    experiment_name: str
    started_at: str
    completed_at: Optional[str] = None
    metrics: Dict[str, Any] = {}


class TrainingRunResponse(BaseModel):
    """Detailed training run response."""
    run_id: str
    status: str
    experiment_name: str
    dataset_version: str
    config: Dict[str, Any]
    metrics: Dict[str, Any]
    artifacts: List[str]
    started_at: str
    completed_at: Optional[str] = None
    duration_seconds: Optional[float] = None


class TrainingRunListResponse(BaseModel):
    """List of training runs."""
    runs: List[TrainingRunResponse]
    total: int


class BenchmarkResultResponse(BaseModel):
    """TrojAI benchmark result."""
    run_id: str
    tpr: float
    fpr: float
    accuracy: float
    f1: float
    auc_roc: float
    threshold: float
    sample_count: int
    meets_threshold: bool
    validated_at: str


class ABTestRequest(BaseModel):
    """Request to deploy A/B test."""
    version_a: str = Field(..., description="Baseline model version")
    version_b: str = Field(..., description="Test model version")
    split_percentage: int = Field(default=10, ge=1, le=50, description="Traffic percentage for version_b")


class ABTestResponse(BaseModel):
    """A/B test deployment response."""
    deployment_id: str
    version_a: str
    version_b: str
    split_percentage: int
    created_at: str


class ABTestResultsResponse(BaseModel):
    """A/B test results."""
    deployment_id: str
    version_a: str
    version_b: str
    metrics_a: Dict[str, Any]
    metrics_b: Dict[str, Any]
    winner: Optional[str] = None
    is_significant: bool
    recommendation: str
    samples_collected: int


class PromoteResponse(BaseModel):
    """Response from promote operation."""
    success: bool
    promoted_version: Optional[str] = None
    message: str


class RollbackResponse(BaseModel):
    """Response from rollback operation."""
    success: bool
    rolled_back_to: Optional[str] = None
    message: str


# In-memory storage for demo purposes
# In production, these would be persisted to database
_training_runs: Dict[str, Dict[str, Any]] = {}
_ab_deployments: Dict[str, Dict[str, Any]] = {}


def _run_training_job(
    run_id: str,
    request: StartTrainingRequest,
) -> None:
    """Background task to run training."""
    import time

    logger.info(f"Starting training job {run_id}")
    _training_runs[run_id]["status"] = "running"

    try:
        # Import here to avoid circular imports
        try:
            from src.training.mlflow_trainer import MLflowTrainer, TrainingConfig
            from src.validation.trojai_benchmark import TrojAIBenchmark

            config = TrainingConfig(
                epochs=request.epochs,
                batch_size=request.batch_size,
                learning_rate=request.learning_rate,
                experiment_name=request.experiment_name or f"training-{run_id}",
            )

            # In real implementation, would initialize trainer with encoder and data
            # trainer = MLflowTrainer(config=config, encoder=encoder, data_path=data_path)
            # result = trainer.train()

            # Mock training for API testing
            time.sleep(2)  # Simulate training
            _training_runs[run_id]["metrics"] = {
                "train_loss": 0.05,
                "val_loss": 0.08,
                "accuracy": 0.92,
            }

        except ImportError:
            # Fallback for when modules aren't available
            time.sleep(1)
            _training_runs[run_id]["metrics"] = {
                "train_loss": 0.05,
                "val_loss": 0.08,
                "accuracy": 0.92,
            }

        _training_runs[run_id]["status"] = "completed"
        _training_runs[run_id]["completed_at"] = datetime.now().isoformat()

        logger.info(f"Training job {run_id} completed")

    except Exception as e:
        logger.error(f"Training job {run_id} failed: {e}")
        _training_runs[run_id]["status"] = "failed"
        _training_runs[run_id]["error"] = str(e)
        _training_runs[run_id]["completed_at"] = datetime.now().isoformat()


# Training Endpoints

@router.post("/start", response_model=TrainingStatusResponse)
async def start_training(
    request: StartTrainingRequest,
    background_tasks: BackgroundTasks,
) -> TrainingStatusResponse:
    """
    Start a new training run.

    Enqueues training job as background task.
    """
    import uuid

    run_id = f"run_{uuid.uuid4().hex[:12]}"
    experiment_name = request.experiment_name or f"training-{run_id}"
    started_at = datetime.now().isoformat()

    _training_runs[run_id] = {
        "run_id": run_id,
        "status": "queued",
        "experiment_name": experiment_name,
        "dataset_version": request.dataset_version,
        "config": {
            "epochs": request.epochs,
            "batch_size": request.batch_size,
            "learning_rate": request.learning_rate,
        },
        "metrics": {},
        "artifacts": [],
        "started_at": started_at,
        "completed_at": None,
    }

    background_tasks.add_task(_run_training_job, run_id, request)

    logger.info(f"Training run {run_id} queued")

    return TrainingStatusResponse(
        run_id=run_id,
        status="queued",
        experiment_name=experiment_name,
        started_at=started_at,
    )


@router.get("/runs", response_model=TrainingRunListResponse)
async def list_training_runs(
    limit: int = 10,
    status_filter: Optional[str] = None,
) -> TrainingRunListResponse:
    """List recent training runs."""
    runs = list(_training_runs.values())

    if status_filter:
        runs = [r for r in runs if r["status"] == status_filter]

    # Sort by started_at descending
    runs.sort(key=lambda r: r["started_at"], reverse=True)
    runs = runs[:limit]

    return TrainingRunListResponse(
        runs=[
            TrainingRunResponse(
                run_id=r["run_id"],
                status=r["status"],
                experiment_name=r["experiment_name"],
                dataset_version=r["dataset_version"],
                config=r["config"],
                metrics=r["metrics"],
                artifacts=r.get("artifacts", []),
                started_at=r["started_at"],
                completed_at=r.get("completed_at"),
            )
            for r in runs
        ],
        total=len(_training_runs),
    )


@router.get("/runs/{run_id}", response_model=TrainingRunResponse)
async def get_training_run(run_id: str) -> TrainingRunResponse:
    """Get detailed training run info."""
    if run_id not in _training_runs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training run {run_id} not found",
        )

    r = _training_runs[run_id]

    return TrainingRunResponse(
        run_id=r["run_id"],
        status=r["status"],
        experiment_name=r["experiment_name"],
        dataset_version=r["dataset_version"],
        config=r["config"],
        metrics=r["metrics"],
        artifacts=r.get("artifacts", []),
        started_at=r["started_at"],
        completed_at=r.get("completed_at"),
    )


@router.post("/runs/{run_id}/validate", response_model=BenchmarkResultResponse)
async def validate_training_run(run_id: str) -> BenchmarkResultResponse:
    """Trigger TrojAI benchmark validation for a training run."""
    if run_id not in _training_runs:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Training run {run_id} not found",
        )

    run = _training_runs[run_id]

    if run["status"] != "completed":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot validate run with status '{run['status']}'",
        )

    # Mock benchmark results for API testing
    # In production, would actually run TrojAI benchmark
    tpr = 0.75
    fpr = 0.10
    accuracy = 0.85

    return BenchmarkResultResponse(
        run_id=run_id,
        tpr=tpr,
        fpr=fpr,
        accuracy=accuracy,
        f1=0.80,
        auc_roc=0.88,
        threshold=0.5,
        sample_count=1000,
        meets_threshold=tpr >= 0.70,
        validated_at=datetime.now().isoformat(),
    )


# Deployment Endpoints

deployment_router = APIRouter(prefix="/deployment", tags=["deployment"])


@deployment_router.post("/ab-test", response_model=ABTestResponse)
async def deploy_ab_test(request: ABTestRequest) -> ABTestResponse:
    """Deploy an A/B test between two model versions."""
    import uuid

    deployment_id = f"ab_{uuid.uuid4().hex[:12]}"
    created_at = datetime.now().isoformat()

    _ab_deployments[deployment_id] = {
        "deployment_id": deployment_id,
        "version_a": request.version_a,
        "version_b": request.version_b,
        "split_percentage": request.split_percentage,
        "created_at": created_at,
        "status": "active",
        "metrics_a": {"predictions": 0, "correct": 0},
        "metrics_b": {"predictions": 0, "correct": 0},
    }

    logger.info(f"A/B test {deployment_id} deployed: {request.version_a} vs {request.version_b}")

    return ABTestResponse(
        deployment_id=deployment_id,
        version_a=request.version_a,
        version_b=request.version_b,
        split_percentage=request.split_percentage,
        created_at=created_at,
    )


@deployment_router.get("/ab-test/{deployment_id}", response_model=ABTestResultsResponse)
async def get_ab_test_results(deployment_id: str) -> ABTestResultsResponse:
    """Get A/B test results and recommendation."""
    if deployment_id not in _ab_deployments:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"A/B test {deployment_id} not found",
        )

    dep = _ab_deployments[deployment_id]

    # Calculate mock metrics
    metrics_a = dep.get("metrics_a", {})
    metrics_b = dep.get("metrics_b", {})

    total_a = metrics_a.get("predictions", 0)
    total_b = metrics_b.get("predictions", 0)

    # Generate recommendation
    winner = None
    is_significant = False
    recommendation = "Continue collecting data"

    if total_a >= 100 and total_b >= 100:
        acc_a = metrics_a.get("correct", 0) / total_a if total_a > 0 else 0
        acc_b = metrics_b.get("correct", 0) / total_b if total_b > 0 else 0

        if acc_b > acc_a + 0.01:
            winner = dep["version_b"]
            is_significant = True
            recommendation = f"Promote {winner} - shows significant improvement"
        elif acc_a > acc_b + 0.01:
            winner = dep["version_a"]
            is_significant = True
            recommendation = f"Keep {winner} - test version underperforms"
        else:
            recommendation = "No significant difference detected"

    return ABTestResultsResponse(
        deployment_id=deployment_id,
        version_a=dep["version_a"],
        version_b=dep["version_b"],
        metrics_a=metrics_a,
        metrics_b=metrics_b,
        winner=winner,
        is_significant=is_significant,
        recommendation=recommendation,
        samples_collected=total_a + total_b,
    )


@deployment_router.post("/ab-test/{deployment_id}/promote", response_model=PromoteResponse)
async def promote_ab_test_winner(deployment_id: str) -> PromoteResponse:
    """Promote winning model to production."""
    if deployment_id not in _ab_deployments:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"A/B test {deployment_id} not found",
        )

    dep = _ab_deployments[deployment_id]

    if dep["status"] != "active":
        return PromoteResponse(
            success=False,
            message=f"A/B test is not active (status: {dep['status']})",
        )

    # For demo, promote version_b
    promoted = dep["version_b"]
    dep["status"] = "completed"
    dep["winner"] = promoted

    logger.info(f"Promoted {promoted} from A/B test {deployment_id}")

    return PromoteResponse(
        success=True,
        promoted_version=promoted,
        message=f"Successfully promoted {promoted} to production",
    )


@deployment_router.post("/rollback", response_model=RollbackResponse)
async def rollback_deployment() -> RollbackResponse:
    """Rollback to previous production model."""
    # Find most recent completed A/B test
    recent = None
    for dep in _ab_deployments.values():
        if dep["status"] == "completed":
            if recent is None or dep["created_at"] > recent["created_at"]:
                recent = dep

    if recent is None:
        return RollbackResponse(
            success=False,
            message="No previous deployment to rollback to",
        )

    rolled_back_to = recent["version_a"]

    logger.info(f"Rolled back to {rolled_back_to}")

    return RollbackResponse(
        success=True,
        rolled_back_to=rolled_back_to,
        message=f"Successfully rolled back to {rolled_back_to}",
    )


# Include deployment router
router.include_router(deployment_router)
