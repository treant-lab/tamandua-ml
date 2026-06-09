"""
Training module for Malware-SMELL.

This module provides:
- Dataset loaders for malware/goodware samples
- Training loop with contrastive and S-Space loss
- Model evaluation and checkpointing
- Background training job management
- Model export to ONNX
"""

from src.training.dataset import (
    MalwareDataset,
    PairDataset,
    get_dataloaders,
    create_quick_dataloaders,
)
from src.training.trainer import (
    Trainer,
    ContrastiveLoss,
    SSpaceLoss,
    create_trainer_from_config,
)
from src.training.job_manager import (
    TrainingJobManager,
    TrainingJobConfig,
    TrainingJob,
    JobStatus,
    EpochMetrics,
    get_job_manager,
    init_job_manager,
)
from src.training.model_exporter import ModelExporter

__all__ = [
    # Dataset classes
    "MalwareDataset",
    "PairDataset",
    "get_dataloaders",
    "create_quick_dataloaders",
    # Training classes
    "Trainer",
    "ContrastiveLoss",
    "SSpaceLoss",
    "create_trainer_from_config",
    # Job management
    "TrainingJobManager",
    "TrainingJobConfig",
    "TrainingJob",
    "JobStatus",
    "EpochMetrics",
    "get_job_manager",
    "init_job_manager",
    # Model export
    "ModelExporter",
]
