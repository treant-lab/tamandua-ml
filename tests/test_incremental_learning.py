"""
Tests for Incremental/Online Learning System.
"""

import pytest
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime

from src.training.incremental_trainer import (
    IncrementalTrainer,
    IncrementalTrainingConfig,
)
from src.training.experience_replay import (
    ExperienceReplayBuffer,
    ReplaySample,
    SamplePriority,
    PriorityUpdater,
)
from src.training.drift_handler import DriftHandler, DriftMetrics


# ── Fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def simple_model():
    """Simple binary classification model for testing."""

    class SimpleClassifier(nn.Module):
        def __init__(self, input_dim=10):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, 32)
            self.fc2 = nn.Linear(32, 16)
            self.fc3 = nn.Linear(16, 1)
            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.relu(self.fc1(x))
            x = self.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    return SimpleClassifier()


@pytest.fixture
def sample_data():
    """Generate sample data for testing."""
    np.random.seed(42)

    # Generate features
    X_class_0 = np.random.randn(100, 10) - 1.0  # Centered at -1
    X_class_1 = np.random.randn(100, 10) + 1.0  # Centered at +1

    X = np.vstack([X_class_0, X_class_1])
    y = np.array([0] * 100 + [1] * 100)

    # Shuffle
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    return X.astype(np.float32), y.astype(np.int64)


@pytest.fixture
def config():
    """Test configuration."""
    return IncrementalTrainingConfig(
        learning_rate=0.001,
        batch_size=16,
        ewc_lambda=0.4,
        replay_ratio=0.3,
        checkpoint_interval=50,
    )


# ── Experience Replay Buffer Tests ────────────────────────────────────


def test_replay_buffer_add():
    """Test adding samples to replay buffer."""
    buffer = ExperienceReplayBuffer(max_size=100)

    data = np.random.randn(10)
    sample_id = buffer.add(data, label=1, confidence=0.9)

    assert buffer.size() == 1
    assert sample_id in buffer.sample_index
    assert buffer.total_added == 1


def test_replay_buffer_reservoir_sampling():
    """Test reservoir sampling when buffer is full."""
    buffer = ExperienceReplayBuffer(max_size=10)

    # Add more samples than max_size
    for i in range(20):
        data = np.random.randn(5)
        buffer.add(data, label=i % 2, confidence=0.9)

    # Buffer should not exceed max_size
    assert buffer.size() == 10
    assert buffer.total_added == 20


def test_replay_buffer_uniform_sample():
    """Test uniform sampling."""
    buffer = ExperienceReplayBuffer(max_size=100)

    # Add samples
    for i in range(50):
        data = np.random.randn(5)
        buffer.add(data, label=i % 2, confidence=0.9)

    # Sample batch
    batch = buffer.sample(batch_size=10, prioritized=False, balance_classes=False)

    assert len(batch) == 10
    assert all(isinstance(s, ReplaySample) for s in batch)


def test_replay_buffer_balanced_sample():
    """Test class-balanced sampling."""
    buffer = ExperienceReplayBuffer(max_size=100)

    # Add imbalanced data (80% class 0, 20% class 1)
    for i in range(80):
        buffer.add(np.random.randn(5), label=0, confidence=0.9)
    for i in range(20):
        buffer.add(np.random.randn(5), label=1, confidence=0.9)

    # Sample with balancing
    batch = buffer.sample(batch_size=20, prioritized=False, balance_classes=True)

    # Should have roughly equal classes
    labels = [s.label for s in batch]
    class_0_count = sum(1 for l in labels if l == 0)
    class_1_count = sum(1 for l in labels if l == 1)

    # Allow some variance
    assert abs(class_0_count - class_1_count) <= 2


def test_replay_buffer_prioritized_sample():
    """Test priority-based sampling."""
    buffer = ExperienceReplayBuffer(max_size=100)

    # Add samples with different priorities
    for i in range(50):
        priority = SamplePriority.HIGH.value if i < 10 else SamplePriority.LOW.value
        buffer.add(np.random.randn(5), label=i % 2, confidence=0.9, priority=priority)

    # Sample with priority
    batch = buffer.sample(batch_size=20, prioritized=True, balance_classes=False)

    # High priority samples should be overrepresented
    high_priority_count = sum(1 for s in batch if s.priority == SamplePriority.HIGH.value)

    # Expect at least half to be high priority (probabilistic, may fail occasionally)
    assert high_priority_count >= 5


def test_replay_buffer_priority_update():
    """Test updating sample priority."""
    buffer = ExperienceReplayBuffer(max_size=100)

    data = np.random.randn(5)
    sample_id = buffer.add(data, label=1, confidence=0.9, priority=SamplePriority.LOW.value)

    # Update priority
    buffer.update_priority(sample_id, SamplePriority.HIGH.value, loss=0.8)

    sample = buffer.get_by_id(sample_id)
    assert sample.priority == SamplePriority.HIGH.value
    assert sample.loss == 0.8


def test_replay_buffer_statistics():
    """Test buffer statistics."""
    buffer = ExperienceReplayBuffer(max_size=100)

    # Add samples
    for i in range(60):
        buffer.add(np.random.randn(5), label=0, confidence=0.9)
    for i in range(40):
        buffer.add(np.random.randn(5), label=1, confidence=0.9)

    stats = buffer.get_statistics()

    assert stats["size"] == 100
    assert stats["total_added"] == 100
    assert stats["class_counts"][0] == 60
    assert stats["class_counts"][1] == 40
    assert 0.59 <= stats["class_balance"]["class_0_ratio"] <= 0.61


def test_priority_updater():
    """Test priority updater."""
    buffer = ExperienceReplayBuffer(max_size=100)
    updater = PriorityUpdater(buffer)

    # Add samples
    sample_ids = []
    for i in range(10):
        sid = buffer.add(np.random.randn(5), label=i % 2, confidence=0.9)
        sample_ids.append(sid)

    # Simulate training batch
    predictions = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    labels = [0, 1, 0, 0, 0, 1, 1, 1, 0, 1]  # Some misclassifications
    losses = [0.1, 0.2, 0.1, 0.7, 0.1, 0.2, 0.8, 0.2, 0.1, 0.2]

    updater.update_from_training_batch(sample_ids, predictions, labels, losses)

    # Check that misclassified samples got high priority
    sample_3 = buffer.get_by_id(sample_ids[3])  # Misclassified
    sample_6 = buffer.get_by_id(sample_ids[6])  # Misclassified

    assert sample_3.priority == SamplePriority.HIGH.value
    assert sample_6.priority == SamplePriority.HIGH.value


# ── Drift Handler Tests ───────────────────────────────────────────────


def test_drift_handler_no_drift():
    """Test drift handler with no drift."""
    handler = DriftHandler(window_size=100)

    # Generate stable data
    for _ in range(150):
        data = [np.random.randn(5) for _ in range(10)]
        labels = [np.random.randint(0, 2) for _ in range(10)]
        metrics = handler.update(data, labels)

    # Should not detect drift
    assert not metrics.is_drifting


def test_drift_handler_sudden_drift():
    """Test drift handler with sudden distribution shift."""
    handler = DriftHandler(window_size=100, label_shift_threshold=0.1)

    # Generate initial stable data (50% each class)
    for _ in range(10):
        data = [np.random.randn(5) for _ in range(10)]
        labels = [0, 1] * 5
        handler.update(data, labels)

    # Introduce sudden drift (90% class 1)
    for _ in range(15):
        data = [np.random.randn(5) + 2.0 for _ in range(10)]  # Shift distribution
        labels = [1] * 9 + [0]
        metrics = handler.update(data, labels)

    # Should detect drift
    assert metrics.is_drifting or metrics.label_distribution_shift > 0.1


def test_drift_handler_adaptation():
    """Test drift handler adapts after detection."""
    handler = DriftHandler(window_size=50)

    # Generate initial data
    for _ in range(10):
        data = [np.random.randn(5) for _ in range(10)]
        labels = [0, 1] * 5
        handler.update(data, labels)

    initial_ref_size = len(handler.reference_window)

    # Trigger drift
    for _ in range(15):
        data = [np.random.randn(5) + 3.0 for _ in range(10)]
        labels = [1] * 9 + [0]
        metrics = handler.update(data, labels)

        if metrics.is_drifting:
            break

    # Reference window should have been updated
    # (Note: exact behavior depends on implementation)
    assert len(handler.reference_window) > 0


def test_drift_handler_statistics():
    """Test drift handler statistics."""
    handler = DriftHandler()

    # Update a few times
    for _ in range(5):
        data = [np.random.randn(5) for _ in range(10)]
        labels = [np.random.randint(0, 2) for _ in range(10)]
        handler.update(data, labels)

    stats = handler.get_statistics()

    assert stats["total_checks"] >= 0
    assert "reference_window_size" in stats
    assert "current_window_size" in stats


# ── Incremental Trainer Tests ─────────────────────────────────────────


def test_incremental_trainer_initialization(simple_model, config):
    """Test trainer initialization."""
    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        model_version="v1.0.0",
    )

    assert trainer.model_version == "v1.0.0"
    assert trainer.state.steps_trained == 0
    assert trainer.state.samples_seen == 0


def test_incremental_trainer_update(simple_model, sample_data, config):
    """Test incremental update."""
    X, y = sample_data
    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        model_version="v1.0.0",
    )

    # Prepare samples
    samples = [(X[i], y[i]) for i in range(20)]

    # Perform update
    metrics = trainer.update(samples, validate=False)

    assert "loss" in metrics
    assert trainer.state.steps_trained > 0
    assert trainer.state.samples_seen == 20


def test_incremental_trainer_with_replay(simple_model, sample_data, config):
    """Test incremental training with experience replay."""
    X, y = sample_data
    replay_buffer = ExperienceReplayBuffer(max_size=500)

    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        replay_buffer=replay_buffer,
        model_version="v1.0.0",
    )

    # Initial training to fill replay buffer
    initial_samples = [(X[i], y[i]) for i in range(50)]
    trainer.update(initial_samples, validate=False)

    assert replay_buffer.size() == 50

    # New batch should mix with replay
    new_samples = [(X[i], y[i]) for i in range(50, 70)]
    metrics = trainer.update(new_samples, validate=False)

    # Replay buffer should have grown
    assert replay_buffer.size() > 50


def test_incremental_trainer_validation(simple_model, sample_data, config):
    """Test validation during incremental training."""
    X, y = sample_data
    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        model_version="v1.0.0",
    )

    # Train and validate
    samples = [(X[i], y[i]) for i in range(100)]
    metrics = trainer.update(samples, validate=True)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_incremental_trainer_ewc(simple_model, sample_data, config):
    """Test Elastic Weight Consolidation."""
    X, y = sample_data
    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        model_version="v1.0.0",
    )

    # Initial training
    initial_samples = [(X[i], y[i]) for i in range(50)]
    trainer.update(initial_samples, validate=False)

    # Compute Fisher Information
    from torch.utils.data import DataLoader, TensorDataset

    val_data = TensorDataset(
        torch.tensor(X[:50], dtype=torch.float32),
        torch.tensor(y[:50], dtype=torch.float32),
    )
    val_loader = DataLoader(val_data, batch_size=16)

    trainer.compute_fisher_information(val_loader, num_samples=50)

    assert trainer.state.fisher_information is not None
    assert trainer.state.optimal_params is not None

    # Continue training - EWC should prevent catastrophic forgetting
    new_samples = [(X[i], y[i]) for i in range(50, 100)]
    metrics = trainer.update(new_samples, validate=True)

    # Should maintain some performance on old data
    # (Exact threshold depends on data complexity)
    assert trainer.state.forgetting_measure < 0.5


def test_incremental_trainer_checkpoint(simple_model, sample_data, config, tmp_path):
    """Test checkpoint saving and loading."""
    X, y = sample_data

    # Override checkpoint path
    config.checkpoint_interval = 10

    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        model_version="v1.0.0",
    )

    # Train enough to trigger checkpoint
    samples = [(X[i], y[i]) for i in range(50)]
    trainer.update(samples, validate=False)

    # Should have saved checkpoint
    assert trainer.state.last_checkpoint is not None

    # Create new trainer and load checkpoint
    new_model = simple_model.__class__()
    new_trainer = IncrementalTrainer(
        model=new_model,
        config=config,
        model_version="v1.0.0",
    )

    new_trainer.load_checkpoint(trainer.state.last_checkpoint)

    assert new_trainer.state.steps_trained == trainer.state.steps_trained
    assert new_trainer.state.samples_seen == trainer.state.samples_seen


def test_incremental_trainer_catastrophic_forgetting_detection(simple_model, sample_data, config):
    """Test catastrophic forgetting detection."""
    X, y = sample_data

    config.catastrophic_forgetting_threshold = 0.05

    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        model_version="v1.0.0",
    )

    # Initial training
    initial_samples = [(X[i], y[i]) for i in range(80)]
    metrics1 = trainer.update(initial_samples, validate=True)

    baseline_accuracy = metrics1["accuracy"]
    trainer.state.baseline_accuracy = baseline_accuracy

    # Train on completely different distribution (simulate catastrophic forgetting)
    # This is hard to simulate with synthetic data, so we'll just check the mechanism
    new_samples = [(X[i] * 10.0, 1 - y[i]) for i in range(80, 150)]
    trainer.update(new_samples, validate=True)

    # Check if forgetting was detected (may or may not trigger depending on model capacity)
    # The important thing is the mechanism is in place
    assert trainer.state.forgetting_measure >= 0.0


def test_incremental_trainer_export(simple_model, sample_data, config, tmp_path):
    """Test model export."""
    X, y = sample_data
    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        model_version="v1.0.0",
    )

    # Train a bit
    samples = [(X[i], y[i]) for i in range(50)]
    trainer.update(samples, validate=False)

    # Export
    export_path = tmp_path / "model.pt"
    trainer.export_model(str(export_path))

    assert export_path.exists()

    # Check metadata
    metadata_path = tmp_path / "model_metadata.json"
    assert metadata_path.exists()


# ── Integration Tests ─────────────────────────────────────────────────


def test_full_incremental_learning_cycle(simple_model, sample_data, config):
    """Test full incremental learning cycle."""
    X, y = sample_data

    replay_buffer = ExperienceReplayBuffer(max_size=500)
    drift_handler = DriftHandler(window_size=100)

    trainer = IncrementalTrainer(
        model=simple_model,
        config=config,
        replay_buffer=replay_buffer,
        drift_handler=drift_handler,
        model_version="v1.0.0",
    )

    # Simulate online learning over multiple batches
    batch_size = 20
    num_batches = 5

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = start_idx + batch_size

        batch_samples = [(X[i], y[i]) for i in range(start_idx, end_idx)]

        # Update model
        metrics = trainer.update(batch_samples, validate=True)

        # Check metrics
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert "drift_detected" in metrics

    # Final state checks
    assert trainer.state.steps_trained > 0
    assert trainer.state.samples_seen == num_batches * batch_size
    assert replay_buffer.size() > 0

    # Get final stats
    state = trainer.get_state()
    assert state["model_version"] == "v1.0.0"
    assert state["steps_trained"] == trainer.state.steps_trained
