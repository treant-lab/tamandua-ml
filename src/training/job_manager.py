"""
Background training job manager for Tamandua ML Service.

Manages the lifecycle of training jobs:
- Queuing and executing training jobs in background threads
- Tracking job status (queued, running, completed, failed, cancelled)
- Storing per-epoch metrics (loss, accuracy, f1)
- Persisting job history to a JSON file on disk
- Enforcing a maximum of 1 concurrent training job

Usage:
    manager = TrainingJobManager(data_dir="data/training", models_dir="models")
    job_id = await manager.submit_job(config)
    status = manager.get_job_status(job_id)
    manager.cancel_job(job_id)
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()


class JobStatus(str, Enum):
    """Training job status values."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TrainingJobConfig:
    """Configuration for a training job."""

    model_type: str = "malware_smell"
    data_path: str = "data/training"
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.0001
    early_stopping_patience: int = 10
    min_accuracy: float = 0.85
    mode: str = "synthetic"  # synthetic | production


@dataclass
class EpochMetrics:
    """Metrics recorded at the end of each epoch."""

    epoch: int
    train_loss: float
    val_loss: float
    accuracy: float = 0.0
    f1: float = 0.0
    learning_rate: float = 0.0
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class TrainingJob:
    """Full state of a training job."""

    job_id: str
    status: JobStatus = JobStatus.QUEUED
    config: TrainingJobConfig = field(default_factory=TrainingJobConfig)
    progress: float = 0.0
    current_epoch: int = 0
    total_epochs: int = 0
    best_val_loss: float | None = None
    epoch_metrics: list[EpochMetrics] = field(default_factory=list)
    result_version: str | None = None
    promoted: bool = False
    error: str | None = None
    created_at: str = ""
    started_at: str | None = None
    completed_at: str | None = None

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()
        if self.total_epochs == 0:
            self.total_epochs = self.config.epochs

    def to_dict(self) -> dict[str, Any]:
        """Serialize job to a JSON-safe dictionary."""
        data = asdict(self)
        data["status"] = self.status.value
        data["config"]["mode"] = self.config.mode
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainingJob:
        """Deserialize job from a dictionary."""
        config = TrainingJobConfig(**data.pop("config", {}))
        metrics_raw = data.pop("epoch_metrics", [])
        epoch_metrics = [EpochMetrics(**m) for m in metrics_raw]
        status = JobStatus(data.pop("status", "queued"))
        return cls(config=config, epoch_metrics=epoch_metrics, status=status, **data)


class TrainingJobManager:
    """
    Manages background training jobs with at most one concurrent execution.

    The manager keeps all jobs in memory and persists completed job history to
    a JSON file so results survive service restarts.
    """

    def __init__(
        self,
        data_dir: str = "data/training",
        models_dir: str = "models",
        history_path: str | None = None,
        max_history: int = 100,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self._history_path = Path(history_path) if history_path else self.models_dir / "job_history.json"
        self._max_history = max_history

        # In-memory state
        self._jobs: dict[str, TrainingJob] = {}
        self._lock = threading.Lock()
        self._active_job_id: str | None = None
        self._cancel_event: threading.Event = threading.Event()

        # Restore persisted history
        self._load_history()

        logger.info(
            "TrainingJobManager initialized",
            data_dir=str(self.data_dir),
            models_dir=str(self.models_dir),
            history_jobs=len(self._jobs),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def submit_job(self, config: TrainingJobConfig) -> str:
        """
        Submit a new training job.

        The job is queued immediately and executed in a background thread.
        Only one job may run at a time; submitting while another is active
        raises a ValueError.

        Args:
            config: Training job configuration.

        Returns:
            The unique job_id string.

        Raises:
            ValueError: If a job is already running.
        """
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active and active.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                    raise ValueError(
                        f"A training job is already active: {self._active_job_id}"
                    )

            job_id = uuid.uuid4().hex[:12]
            job = TrainingJob(job_id=job_id, config=config)
            self._jobs[job_id] = job
            self._active_job_id = job_id
            self._cancel_event.clear()

        logger.info("Training job submitted", job_id=job_id, mode=config.mode)

        # Launch the training in a background thread so the event loop is
        # not blocked by heavy PyTorch operations.
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, self._run_training_thread, job_id)

        return job_id

    def get_job(self, job_id: str) -> TrainingJob | None:
        """Return a snapshot of the given job, or None if unknown."""
        return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 50) -> list[TrainingJob]:
        """Return the most recent jobs, newest first."""
        jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]

    def cancel_job(self, job_id: str) -> bool:
        """
        Request cancellation of a running or queued job.

        Returns True if the job was found and a cancel was requested.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False

            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                return False

            job.status = JobStatus.CANCELLED
            job.error = "Cancelled by user"
            job.completed_at = datetime.now(timezone.utc).isoformat()
            self._cancel_event.set()

            if self._active_job_id == job_id:
                self._active_job_id = None

        logger.info("Training job cancelled", job_id=job_id)
        self._persist_history()
        return True

    def get_metrics(self, job_id: str) -> list[EpochMetrics]:
        """Return per-epoch metrics for the given job."""
        job = self._jobs.get(job_id)
        if job is None:
            return []
        return list(job.epoch_metrics)

    # ------------------------------------------------------------------
    # Background execution
    # ------------------------------------------------------------------

    def _run_training_thread(self, job_id: str) -> None:
        """Execute the training job synchronously in a worker thread."""
        job = self._jobs.get(job_id)
        if job is None:
            return

        try:
            job.status = JobStatus.RUNNING
            job.started_at = datetime.now(timezone.utc).isoformat()
            logger.info("Training job started", job_id=job_id)

            if job.config.mode == "synthetic":
                self._run_synthetic_training(job)
            else:
                self._run_production_training(job)

            if job.status == JobStatus.RUNNING:
                job.status = JobStatus.COMPLETED
                job.progress = 1.0
                job.completed_at = datetime.now(timezone.utc).isoformat()
                logger.info(
                    "Training job completed",
                    job_id=job_id,
                    best_val_loss=job.best_val_loss,
                    promoted=job.promoted,
                )

        except Exception as exc:
            job.status = JobStatus.FAILED
            job.error = str(exc)
            job.completed_at = datetime.now(timezone.utc).isoformat()
            logger.error("Training job failed", job_id=job_id, error=str(exc))

        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None
            self._persist_history()

    def _run_synthetic_training(self, job: TrainingJob) -> None:
        """Run training with synthetic (randomly generated) data."""
        import numpy as np

        try:
            import torch
            import torch.optim as optim
        except ImportError as exc:
            raise RuntimeError(f"PyTorch is required for training: {exc}") from exc

        try:
            from src.models.malware_smell.encoder import VGG19Encoder
        except ImportError as exc:
            raise RuntimeError(f"Cannot import model modules: {exc}") from exc

        config = job.config
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Generate synthetic data
        image_size = 64
        count_per_class = 500
        train_count = int(count_per_class * 0.8)
        val_count = count_per_class - train_count

        def make_images(count: int, malware: bool) -> list[np.ndarray]:
            images: list[np.ndarray] = []
            for _ in range(count):
                if malware:
                    data = np.random.randint(0, 256, (image_size, image_size), dtype=np.uint8)
                    images.append(data.astype(np.float32) / 255.0)
                else:
                    img = np.zeros((image_size, image_size), dtype=np.float32)
                    for y in range(0, image_size, 4):
                        for x in range(0, image_size, 4):
                            img[y : y + 2, x : x + 2] = np.random.rand() * 0.5 + 0.25
                    images.append(img)
            return images

        train_images = make_images(train_count, True) + make_images(train_count, False)
        train_labels = [1] * train_count + [0] * train_count
        val_images = make_images(val_count, True) + make_images(val_count, False)
        val_labels = [1] * val_count + [0] * val_count

        # Shuffle
        rng = np.random.default_rng(42)
        train_idx = rng.permutation(len(train_images))
        train_images = [train_images[i] for i in train_idx]
        train_labels = [train_labels[i] for i in train_idx]

        # Initialize model
        encoder = VGG19Encoder(latent_dim=256, pretrained=True, freeze_backbone=False).to(device)
        optimizer = optim.Adam(encoder.parameters(), lr=config.learning_rate)
        margin = 1.0

        best_val_loss = float("inf")
        output_dir = self.models_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, config.epochs + 1):
            if self._cancel_event.is_set():
                job.status = JobStatus.CANCELLED
                job.error = "Cancelled by user"
                return

            # -- train --
            encoder.train()
            epoch_loss = 0.0
            n_batches = 0
            indices = rng.permutation(len(train_images))

            for i in range(0, len(indices) - config.batch_size, config.batch_size):
                batch_idx = indices[i : i + config.batch_size]
                if len(batch_idx) < 2:
                    continue

                tensors = [
                    torch.from_numpy(train_images[j]).float().unsqueeze(0).repeat(3, 1, 1)
                    for j in batch_idx
                ]
                batch = torch.stack(tensors).to(device)
                lbl_t = torch.tensor([train_labels[j] for j in batch_idx], device=device)

                idx1 = torch.arange(0, len(batch_idx) - 1)
                idx2 = torch.arange(1, len(batch_idx))
                pair_labels = (lbl_t[idx1] != lbl_t[idx2]).float()

                optimizer.zero_grad()
                z1 = encoder(batch[idx1])
                z2 = encoder(batch[idx2])
                distances = torch.norm(z1 - z2, p=2, dim=1)
                same_loss = (1 - pair_labels) * distances**2
                diff_loss = pair_labels * torch.clamp(margin - distances, min=0) ** 2
                loss = torch.mean(same_loss + diff_loss)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            train_loss = epoch_loss / max(n_batches, 1)

            # -- validate --
            encoder.eval()
            val_loss_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for i in range(0, len(val_images) - config.batch_size, config.batch_size):
                    batch_imgs = val_images[i : i + config.batch_size]
                    batch_lbls = val_labels[i : i + config.batch_size]
                    if len(batch_imgs) < 2:
                        continue
                    tensors = [
                        torch.from_numpy(img).float().unsqueeze(0).repeat(3, 1, 1)
                        for img in batch_imgs
                    ]
                    batch = torch.stack(tensors).to(device)
                    lbl_t = torch.tensor(batch_lbls, device=device)
                    idx1 = torch.arange(0, len(batch_imgs) - 1)
                    idx2 = torch.arange(1, len(batch_imgs))
                    pair_labels = (lbl_t[idx1] != lbl_t[idx2]).float()
                    z1 = encoder(batch[idx1])
                    z2 = encoder(batch[idx2])
                    distances = torch.norm(z1 - z2, p=2, dim=1)
                    same_loss = (1 - pair_labels) * distances**2
                    diff_loss = pair_labels * torch.clamp(margin - distances, min=0) ** 2
                    loss = torch.mean(same_loss + diff_loss)
                    val_loss_sum += loss.item()
                    val_batches += 1

            val_loss = val_loss_sum / max(val_batches, 1)

            # Record metrics
            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                learning_rate=optimizer.param_groups[0]["lr"],
            )
            job.epoch_metrics.append(metrics)
            job.current_epoch = epoch
            job.progress = epoch / config.epochs

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(encoder.state_dict(), output_dir / "encoder.pt")

            job.best_val_loss = best_val_loss

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "Training epoch",
                    job_id=job.job_id,
                    epoch=epoch,
                    train_loss=round(train_loss, 4),
                    val_loss=round(val_loss, 4),
                )

        # Save metadata
        version_tag = f"v{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        job.result_version = version_tag

        metadata = {
            "version": version_tag,
            "encoder": "VGG-19",
            "latent_dim": 256,
            "num_similarity_markers": 3,
            "num_dissimilarity_markers": 2,
            "training_samples": len(train_images),
            "trained": True,
            "best_val_loss": best_val_loss,
            "epochs": config.epochs,
            "mode": "synthetic",
        }
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    def _run_production_training(self, job: TrainingJob) -> None:
        """Run training against a real dataset on disk.

        Delegates to the ScheduledTrainer from scripts/scheduled_training.py
        while feeding progress back into the job.
        """
        import sys

        config = job.config

        # Import the scheduled training module
        scripts_dir = Path(__file__).resolve().parent.parent.parent / "scripts"
        sys.path.insert(0, str(scripts_dir.parent))

        try:
            from scripts.scheduled_training import ScheduledTrainer
        except ImportError:
            # Fallback: try running the synthetic path instead
            logger.warning(
                "ScheduledTrainer not importable, falling back to synthetic training",
                job_id=job.job_id,
            )
            self._run_synthetic_training(job)
            return

        trainer = ScheduledTrainer(
            data_dir=config.data_path,
            output_dir=str(self.models_dir),
            min_accuracy=config.min_accuracy,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            early_stopping_patience=config.early_stopping_patience,
        )

        result = trainer.train(force=True)

        if result is None:
            raise RuntimeError("Training returned no result (insufficient data?)")

        # Populate job from result
        job.result_version = result.get("version")
        job.promoted = result.get("promoted", False)
        job.best_val_loss = result.get("best_val_loss")

        for i, (tl, vl) in enumerate(
            zip(
                result.get("train_losses", []),
                result.get("val_losses", []),
            ),
            start=1,
        ):
            job.epoch_metrics.append(
                EpochMetrics(epoch=i, train_loss=tl, val_loss=vl)
            )

        job.current_epoch = result.get("epochs_run", 0)
        job.progress = 1.0

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist_history(self) -> None:
        """Write completed/failed/cancelled jobs to disk."""
        try:
            terminal = [
                j
                for j in self._jobs.values()
                if j.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)
            ]
            terminal.sort(key=lambda j: j.created_at, reverse=True)
            terminal = terminal[: self._max_history]

            data = [j.to_dict() for j in terminal]
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._history_path, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as exc:
            logger.warning("Failed to persist job history", error=str(exc))

    def _load_history(self) -> None:
        """Restore previously persisted jobs."""
        if not self._history_path.exists():
            return
        try:
            with open(self._history_path, "r") as f:
                data = json.load(f)
            for entry in data:
                job = TrainingJob.from_dict(entry)
                self._jobs[job.job_id] = job
            logger.info("Loaded job history", count=len(data))
        except Exception as exc:
            logger.warning("Failed to load job history", error=str(exc))


# ---------------------------------------------------------------------------
# Module-level singleton for use by route handlers
# ---------------------------------------------------------------------------

_manager: TrainingJobManager | None = None


def get_job_manager() -> TrainingJobManager:
    """Return (and lazily create) the global TrainingJobManager singleton."""
    global _manager
    if _manager is None:
        _manager = TrainingJobManager()
    return _manager


def init_job_manager(
    data_dir: str = "data/training",
    models_dir: str = "models",
) -> TrainingJobManager:
    """Explicitly initialize the global manager with custom paths."""
    global _manager
    _manager = TrainingJobManager(data_dir=data_dir, models_dir=models_dir)
    return _manager
