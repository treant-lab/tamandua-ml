"""
Incremental/Online Learning API Endpoints.

Provides endpoints for:
- Submitting feedback samples for incremental training
- Triggering incremental model updates
- Monitoring training progress
- Managing experience replay buffer
"""

import base64
import hashlib
import time
from typing import List, Optional
from datetime import datetime

import numpy as np
import structlog
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from prometheus_client import Counter, Gauge, Histogram

from src.api.auth import verify_api_key

logger = structlog.get_logger()
router = APIRouter()

# Prometheus metrics
INCREMENTAL_UPDATE_COUNTER = Counter(
    "incremental_updates_total",
    "Total incremental updates performed",
    ["model_type", "status"],
)
INCREMENTAL_UPDATE_LATENCY = Histogram(
    "incremental_update_latency_seconds",
    "Incremental update latency",
    ["model_type"],
)
FEEDBACK_SAMPLES_COUNTER = Counter(
    "feedback_samples_total",
    "Total feedback samples received",
    ["label"],
)
REPLAY_BUFFER_SIZE_GAUGE = Gauge(
    "replay_buffer_size",
    "Current replay buffer size",
    ["model_type"],
)
CATASTROPHIC_FORGETTING_GAUGE = Gauge(
    "catastrophic_forgetting_measure",
    "Catastrophic forgetting measure",
    ["model_type"],
)

# Global state (in production, use Redis or database)
_incremental_trainers = {}
_training_jobs = {}


# ── Request/Response Models ───────────────────────────────────────────


class FeedbackSample(BaseModel):
    """Single feedback sample for incremental learning."""

    sample_hash: str = Field(..., description="SHA256 hash of sample")
    binary_data: str = Field(..., description="Base64-encoded binary data")
    label: int = Field(..., ge=0, le=1, description="Ground truth label (0=benign, 1=malicious)")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Confidence in label")
    metadata: Optional[dict] = Field(default_factory=dict, description="Additional metadata")


class IncrementalUpdateRequest(BaseModel):
    """Request for incremental model update."""

    samples: List[FeedbackSample] = Field(..., min_items=1, description="Feedback samples")
    model_type: str = Field("malware_smell", description="Model type")
    mode: str = Field("incremental", description="Training mode (incremental, batch)")
    validate: bool = Field(True, description="Run validation after update")


class IncrementalUpdateResponse(BaseModel):
    """Response for incremental update."""

    job_id: str
    model_type: str
    model_version: str
    samples_processed: int
    status: str
    metrics: dict
    processing_time_ms: float


class TrainingJobStatus(BaseModel):
    """Training job status."""

    job_id: str
    model_type: str
    model_version: str
    status: str
    samples_count: int
    created_at: str
    updated_at: str
    metrics: dict


class ReplayBufferStats(BaseModel):
    """Replay buffer statistics."""

    model_type: str
    size: int
    max_size: int
    total_added: int
    total_sampled: int
    class_counts: dict
    class_balance: dict
    priority_distribution: dict


class DriftStatus(BaseModel):
    """Drift detection status."""

    model_type: str
    is_drifting: bool
    drift_score: float
    drift_type: str
    confidence: float
    timestamp: str
    metrics: dict


# ── Endpoints ─────────────────────────────────────────────────────────


@router.post("/training/incremental", response_model=IncrementalUpdateResponse, dependencies=[Depends(verify_api_key)])
async def incremental_update(
    request: IncrementalUpdateRequest,
    background_tasks: BackgroundTasks,
) -> IncrementalUpdateResponse:
    """
    Perform incremental model update with feedback samples.

    This endpoint allows the backend to send analyst-confirmed samples
    for online learning without full model retraining.

    Features:
    - Mini-batch SGD updates
    - Experience replay to prevent catastrophic forgetting
    - Elastic Weight Consolidation (EWC)
    - Drift detection
    - Automatic checkpointing
    """
    start_time = time.time()

    try:
        logger.info(
            "Incremental update request",
            model_type=request.model_type,
            samples=len(request.samples),
            mode=request.mode,
        )

        # Get or create incremental trainer
        trainer = get_incremental_trainer(request.model_type)

        # Prepare samples
        samples_data = []
        for sample in request.samples:
            try:
                # Decode binary data
                binary_data = base64.b64decode(sample.binary_data)

                # Convert to feature vector (simplified - real implementation would use preprocessing)
                # For demonstration, we'll create a simple feature vector
                features = extract_features(binary_data, sample.sample_hash)

                samples_data.append((features, sample.label))

                # Update metrics
                FEEDBACK_SAMPLES_COUNTER.labels(label=str(sample.label)).inc()

            except Exception as e:
                logger.warning(
                    "Failed to process sample",
                    sample_hash=sample.sample_hash[:16],
                    error=str(e),
                )
                continue

        if len(samples_data) == 0:
            raise HTTPException(status_code=400, detail="No valid samples to process")

        # Perform incremental update
        job_id = generate_job_id()

        if request.mode == "incremental":
            # Online update
            update_metrics = trainer.update(samples_data, validate=request.validate)

            # Record training job
            job = {
                "job_id": job_id,
                "model_type": request.model_type,
                "model_version": trainer.model_version,
                "status": "completed",
                "samples_count": len(samples_data),
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "metrics": update_metrics,
            }

            _training_jobs[job_id] = job

            # Update Prometheus metrics
            INCREMENTAL_UPDATE_COUNTER.labels(
                model_type=request.model_type,
                status="success",
            ).inc()

            INCREMENTAL_UPDATE_LATENCY.labels(
                model_type=request.model_type
            ).observe(update_metrics["duration_ms"] / 1000)

            # Update replay buffer size
            REPLAY_BUFFER_SIZE_GAUGE.labels(
                model_type=request.model_type
            ).set(trainer.replay_buffer.size())

            # Update forgetting measure
            CATASTROPHIC_FORGETTING_GAUGE.labels(
                model_type=request.model_type
            ).set(trainer.state.forgetting_measure)

            processing_time = (time.time() - start_time) * 1000

            response = IncrementalUpdateResponse(
                job_id=job_id,
                model_type=request.model_type,
                model_version=trainer.model_version,
                samples_processed=len(samples_data),
                status="completed",
                metrics=update_metrics,
                processing_time_ms=processing_time,
            )

            logger.info(
                "Incremental update completed",
                job_id=job_id,
                samples=len(samples_data),
                accuracy=update_metrics.get("accuracy"),
                drift_detected=update_metrics.get("drift_detected"),
            )

            return response

        else:
            # Batch mode - schedule background training
            job = {
                "job_id": job_id,
                "model_type": request.model_type,
                "model_version": trainer.model_version,
                "status": "queued",
                "samples_count": len(samples_data),
                "created_at": datetime.now().isoformat(),
                "updated_at": datetime.now().isoformat(),
                "metrics": {},
            }

            _training_jobs[job_id] = job

            # Schedule background task
            background_tasks.add_task(
                run_batch_training,
                job_id,
                trainer,
                samples_data,
                request.validate,
            )

            processing_time = (time.time() - start_time) * 1000

            return IncrementalUpdateResponse(
                job_id=job_id,
                model_type=request.model_type,
                model_version=trainer.model_version,
                samples_processed=len(samples_data),
                status="queued",
                metrics={},
                processing_time_ms=processing_time,
            )

    except Exception as e:
        logger.error("Incremental update failed", error=str(e))

        INCREMENTAL_UPDATE_COUNTER.labels(
            model_type=request.model_type,
            status="error",
        ).inc()

        raise HTTPException(status_code=500, detail=f"Incremental update failed: {str(e)}")


@router.get("/training/job/{job_id}", response_model=TrainingJobStatus)
async def get_training_job(job_id: str) -> TrainingJobStatus:
    """Get training job status."""
    if job_id not in _training_jobs:
        raise HTTPException(status_code=404, detail="Training job not found")

    job = _training_jobs[job_id]

    return TrainingJobStatus(**job)


@router.get("/training/jobs", response_model=List[TrainingJobStatus])
async def list_training_jobs(
    model_type: Optional[str] = None,
    limit: int = 10,
) -> List[TrainingJobStatus]:
    """List recent training jobs."""
    jobs = list(_training_jobs.values())

    if model_type:
        jobs = [j for j in jobs if j["model_type"] == model_type]

    # Sort by created_at descending
    jobs.sort(key=lambda j: j["created_at"], reverse=True)

    return [TrainingJobStatus(**j) for j in jobs[:limit]]


@router.get("/replay_buffer/{model_type}", response_model=ReplayBufferStats)
async def get_replay_buffer_stats(model_type: str) -> ReplayBufferStats:
    """Get replay buffer statistics."""
    trainer = get_incremental_trainer(model_type)

    stats = trainer.replay_buffer.get_statistics()

    return ReplayBufferStats(
        model_type=model_type,
        **stats,
    )


@router.get("/drift/{model_type}", response_model=DriftStatus)
async def get_drift_status(model_type: str) -> DriftStatus:
    """Get drift detection status."""
    trainer = get_incremental_trainer(model_type)

    return DriftStatus(
        model_type=model_type,
        is_drifting=trainer.state.drift_detected,
        drift_score=trainer.state.drift_score,
        drift_type="incremental",
        confidence=0.8 if trainer.state.drift_detected else 0.2,
        timestamp=datetime.now().isoformat(),
        metrics=trainer.drift_handler.get_statistics(),
    )


@router.post("/model/{model_type}/compute_fisher")
async def compute_fisher_information(
    model_type: str,
    background_tasks: BackgroundTasks,
) -> dict:
    """
    Compute Fisher Information Matrix for EWC.

    This should be called after initial training or when switching tasks.
    """
    trainer = get_incremental_trainer(model_type)

    # Schedule background computation
    background_tasks.add_task(compute_fisher_task, trainer)

    return {
        "message": "Fisher information computation scheduled",
        "model_type": model_type,
        "model_version": trainer.model_version,
    }


# ── Helper Functions ──────────────────────────────────────────────────


def get_incremental_trainer(model_type: str):
    """Get or create incremental trainer for model type."""
    if model_type not in _incremental_trainers:
        # Create new trainer (simplified - real implementation would load actual model)
        from src.training.incremental_trainer import IncrementalTrainer, IncrementalTrainingConfig
        from src.training.experience_replay import ExperienceReplayBuffer
        from src.training.drift_handler import DriftHandler
        import torch.nn as nn

        # Placeholder model
        class PlaceholderModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(256, 1)

            def forward(self, x):
                return self.fc(x)

        model = PlaceholderModel()
        config = IncrementalTrainingConfig()
        replay_buffer = ExperienceReplayBuffer(max_size=10000)
        drift_handler = DriftHandler()

        trainer = IncrementalTrainer(
            model=model,
            config=config,
            replay_buffer=replay_buffer,
            drift_handler=drift_handler,
            model_version="v1.0.0-incremental",
        )

        _incremental_trainers[model_type] = trainer

    return _incremental_trainers[model_type]


def extract_features(binary_data: bytes, sample_hash: str) -> np.ndarray:
    """
    Extract features from binary data.

    In production, this would use the actual preprocessing pipeline.
    For now, we create a simple feature vector.
    """
    import numpy as np

    # Simple feature extraction (placeholder)
    # Real implementation would convert to image, extract VGG features, etc.

    # Use first 256 bytes + hash as simple features
    features = np.zeros(256, dtype=np.float32)

    for i, byte in enumerate(binary_data[:256]):
        features[i] = byte / 255.0

    # Pad if needed
    if len(binary_data) < 256:
        features[len(binary_data):] = 0.0

    return features


def generate_job_id() -> str:
    """Generate unique job ID."""
    import uuid
    return str(uuid.uuid4())[:16]


async def run_batch_training(
    job_id: str,
    trainer,
    samples_data: List,
    validate: bool,
) -> None:
    """Run batch training in background."""
    try:
        # Update job status
        _training_jobs[job_id]["status"] = "running"
        _training_jobs[job_id]["updated_at"] = datetime.now().isoformat()

        # Perform training
        metrics = trainer.update(samples_data, validate=validate)

        # Update job
        _training_jobs[job_id]["status"] = "completed"
        _training_jobs[job_id]["metrics"] = metrics
        _training_jobs[job_id]["updated_at"] = datetime.now().isoformat()

        logger.info("Batch training completed", job_id=job_id)

    except Exception as e:
        logger.error("Batch training failed", job_id=job_id, error=str(e))

        _training_jobs[job_id]["status"] = "failed"
        _training_jobs[job_id]["metrics"] = {"error": str(e)}
        _training_jobs[job_id]["updated_at"] = datetime.now().isoformat()


async def compute_fisher_task(trainer) -> None:
    """Compute Fisher information in background."""
    try:
        # Create dummy dataloader from replay buffer
        from torch.utils.data import DataLoader, TensorDataset
        import torch
        import numpy as np

        if trainer.replay_buffer.size() < 100:
            logger.warning("Not enough samples in replay buffer for Fisher computation")
            return

        # Sample from replay buffer
        samples = trainer.replay_buffer.sample(min(500, trainer.replay_buffer.size()))

        data = torch.tensor(
            np.array([s.data for s in samples]),
            dtype=torch.float32,
        )
        labels = torch.tensor(
            [s.label for s in samples],
            dtype=torch.float32,
        )

        dataloader = DataLoader(
            TensorDataset(data, labels),
            batch_size=32,
            shuffle=False,
        )

        trainer.compute_fisher_information(dataloader, num_samples=len(samples))

        logger.info("Fisher information computed")

    except Exception as e:
        logger.error("Fisher computation failed", error=str(e))
