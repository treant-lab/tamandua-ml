#!/usr/bin/env python3
"""
Example script demonstrating incremental/online learning for Tamandua.

This script shows how to:
1. Initialize the incremental trainer
2. Process feedback samples
3. Handle concept drift
4. Prevent catastrophic forgetting
5. Monitor performance

Usage:
    python scripts/example_incremental_learning.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.training.incremental_trainer import (
    IncrementalTrainer,
    IncrementalTrainingConfig,
)
from src.training.experience_replay import ExperienceReplayBuffer, SamplePriority
from src.training.drift_handler import DriftHandler


# ── Simple Model for Demonstration ────────────────────────────────────


class SimpleMalwareClassifier(nn.Module):
    """Simple malware classifier for demonstration."""

    def __init__(self, input_dim=256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x


# ── Data Generation (Simulated) ───────────────────────────────────────


def generate_synthetic_samples(n_samples=100, malware_ratio=0.5, drift=False):
    """Generate synthetic malware/benign samples."""
    n_malware = int(n_samples * malware_ratio)
    n_benign = n_samples - n_malware

    if not drift:
        # Normal distribution
        malware = np.random.randn(n_malware, 256) + 2.0
        benign = np.random.randn(n_benign, 256) - 2.0
    else:
        # Drifted distribution
        malware = np.random.randn(n_malware, 256) + 4.0  # Shifted
        benign = np.random.randn(n_benign, 256) - 1.0  # Shifted

    X = np.vstack([malware, benign]).astype(np.float32)
    y = np.array([1] * n_malware + [0] * n_benign).astype(np.int64)

    # Shuffle
    indices = np.random.permutation(len(X))
    return X[indices], y[indices]


# ── Example 1: Basic Incremental Learning ─────────────────────────────


def example_basic_incremental_learning():
    """Example 1: Basic incremental learning with feedback samples."""
    print("\n" + "=" * 60)
    print("Example 1: Basic Incremental Learning")
    print("=" * 60)

    # Initialize model
    model = SimpleMalwareClassifier()

    # Create configuration
    config = IncrementalTrainingConfig(
        learning_rate=0.001,
        batch_size=16,
        checkpoint_interval=50,
    )

    # Create trainer
    trainer = IncrementalTrainer(
        model=model,
        config=config,
        model_version="v1.0.0-example",
    )

    # Initial training batch
    print("\n1. Initial training...")
    X_init, y_init = generate_synthetic_samples(n_samples=200)
    samples_init = [(X_init[i], y_init[i]) for i in range(len(X_init))]

    metrics = trainer.update(samples_init, validate=True)

    print(f"   Initial accuracy: {metrics.get('accuracy', 0):.4f}")
    print(f"   Loss: {metrics['loss']:.4f}")

    # Simulate online learning with new feedback
    print("\n2. Processing feedback batches...")

    for batch_num in range(1, 6):
        # New feedback samples
        X_new, y_new = generate_synthetic_samples(n_samples=30)
        samples_new = [(X_new[i], y_new[i]) for i in range(len(X_new))]

        # Update model
        metrics = trainer.update(samples_new, validate=True)

        print(f"   Batch {batch_num}:")
        print(f"     Accuracy: {metrics.get('accuracy', 0):.4f}")
        print(f"     Loss: {metrics['loss']:.4f}")
        print(f"     Samples seen: {trainer.state.samples_seen}")
        print(f"     Replay buffer: {trainer.replay_buffer.size()}")

    # Final state
    print("\n3. Final state:")
    state = trainer.get_state()
    print(f"   Steps trained: {state['steps_trained']}")
    print(f"   Samples seen: {state['samples_seen']}")
    print(f"   Replay buffer size: {state['replay_buffer_size']}")


# ── Example 2: Catastrophic Forgetting Prevention ─────────────────────


def example_catastrophic_forgetting():
    """Example 2: Prevent catastrophic forgetting with EWC."""
    print("\n" + "=" * 60)
    print("Example 2: Catastrophic Forgetting Prevention")
    print("=" * 60)

    # Initialize
    model = SimpleMalwareClassifier()
    config = IncrementalTrainingConfig(
        learning_rate=0.001,
        batch_size=16,
        ewc_lambda=0.5,
    )

    trainer = IncrementalTrainer(
        model=model,
        config=config,
        model_version="v1.0.0-ewc",
    )

    # Task A: Train on normal malware distribution
    print("\n1. Training on Task A (normal distribution)...")
    X_task_a, y_task_a = generate_synthetic_samples(n_samples=200, drift=False)
    samples_a = [(X_task_a[i], y_task_a[i]) for i in range(len(X_task_a))]

    metrics_a = trainer.update(samples_a, validate=True)
    baseline_accuracy = metrics_a.get('accuracy', 0)
    trainer.state.baseline_accuracy = baseline_accuracy

    print(f"   Task A accuracy: {baseline_accuracy:.4f}")

    # Compute Fisher Information for Task A
    print("\n2. Computing Fisher Information for Task A...")

    # Create validation dataloader
    val_data = TensorDataset(
        torch.tensor(X_task_a, dtype=torch.float32),
        torch.tensor(y_task_a, dtype=torch.float32),
    )
    val_loader = DataLoader(val_data, batch_size=32)

    trainer.compute_fisher_information(val_loader, num_samples=200)
    print("   Fisher Information computed")

    # Task B: Train on different distribution
    print("\n3. Training on Task B (drifted distribution)...")
    X_task_b, y_task_b = generate_synthetic_samples(n_samples=200, drift=True)
    samples_b = [(X_task_b[i], y_task_b[i]) for i in range(len(X_task_b))]

    metrics_b = trainer.update(samples_b, validate=True)
    current_accuracy = metrics_b.get('accuracy', 0)

    print(f"   Task B accuracy: {current_accuracy:.4f}")
    print(f"   Forgetting measure: {trainer.state.forgetting_measure:.4f}")

    # Check if catastrophic forgetting was prevented
    if trainer.state.forgetting_measure < 0.05:
        print("\n   ✓ Catastrophic forgetting successfully prevented!")
    else:
        print(f"\n   ⚠ Warning: Forgetting measure {trainer.state.forgetting_measure:.4f} > 0.05")

    print(f"   EWC lambda: {trainer.config.ewc_lambda}")


# ── Example 3: Drift Detection and Adaptation ─────────────────────────


def example_drift_detection():
    """Example 3: Detect and adapt to concept drift."""
    print("\n" + "=" * 60)
    print("Example 3: Drift Detection and Adaptation")
    print("=" * 60)

    # Initialize with drift handler
    model = SimpleMalwareClassifier()
    config = IncrementalTrainingConfig(learning_rate=0.001, batch_size=16)
    drift_handler = DriftHandler(window_size=100, label_shift_threshold=0.10)

    trainer = IncrementalTrainer(
        model=model,
        config=config,
        drift_handler=drift_handler,
        model_version="v1.0.0-drift",
    )

    # Phase 1: Normal distribution
    print("\n1. Phase 1: Training on normal distribution...")
    for batch in range(5):
        X, y = generate_synthetic_samples(n_samples=30, drift=False)
        samples = [(X[i], y[i]) for i in range(len(X))]

        metrics = trainer.update(samples, validate=True)

        if metrics.get('drift_detected'):
            print(f"   Batch {batch + 1}: DRIFT DETECTED (score: {metrics['drift_score']:.3f})")
        else:
            print(f"   Batch {batch + 1}: No drift (score: {metrics['drift_score']:.3f})")

    # Phase 2: Introduce drift
    print("\n2. Phase 2: Introducing concept drift...")
    for batch in range(5):
        X, y = generate_synthetic_samples(n_samples=30, drift=True, malware_ratio=0.8)
        samples = [(X[i], y[i]) for i in range(len(X))]

        metrics = trainer.update(samples, validate=True)

        if metrics.get('drift_detected'):
            print(f"   Batch {batch + 1}: *** DRIFT DETECTED *** (score: {metrics['drift_score']:.3f})")
        else:
            print(f"   Batch {batch + 1}: No drift (score: {metrics['drift_score']:.3f})")

    # Drift statistics
    drift_stats = drift_handler.get_statistics()
    print("\n3. Drift detection statistics:")
    print(f"   Total checks: {drift_stats['total_checks']}")
    print(f"   Drift detections: {drift_stats['drift_detections']}")
    print(f"   Reference window size: {drift_stats['reference_window_size']}")
    print(f"   Current window size: {drift_stats['current_window_size']}")


# ── Example 4: Priority-Based Replay ──────────────────────────────────


def example_priority_replay():
    """Example 4: Priority-based experience replay."""
    print("\n" + "=" * 60)
    print("Example 4: Priority-Based Experience Replay")
    print("=" * 60)

    # Create replay buffer
    replay_buffer = ExperienceReplayBuffer(max_size=500)

    print("\n1. Adding samples with different priorities...")

    # Add easy samples (low priority)
    for i in range(50):
        data = np.random.randn(256)
        replay_buffer.add(
            data,
            label=i % 2,
            confidence=0.95,
            priority=SamplePriority.LOW.value,
        )

    # Add hard samples (high priority)
    for i in range(20):
        data = np.random.randn(256)
        replay_buffer.add(
            data,
            label=i % 2,
            confidence=0.6,
            priority=SamplePriority.HIGH.value,
        )

    # Add critical samples
    for i in range(10):
        data = np.random.randn(256)
        replay_buffer.add(
            data,
            label=i % 2,
            confidence=0.4,
            priority=SamplePriority.CRITICAL.value,
        )

    print(f"   Total samples: {replay_buffer.size()}")

    # Get statistics
    stats = replay_buffer.get_statistics()
    print("\n2. Buffer statistics:")
    print(f"   Size: {stats['size']}/{stats['max_size']}")
    print(f"   Class balance: {stats['class_balance']}")
    print(f"   Priority distribution: {stats['priority_distribution']}")

    # Sample with priority
    print("\n3. Sampling with priority weighting...")
    batch = replay_buffer.sample(batch_size=20, prioritized=True, balance_classes=False)

    priority_counts = {
        "low": 0,
        "medium": 0,
        "high": 0,
        "critical": 0,
    }

    for sample in batch:
        if sample.priority == SamplePriority.LOW.value:
            priority_counts["low"] += 1
        elif sample.priority == SamplePriority.MEDIUM.value:
            priority_counts["medium"] += 1
        elif sample.priority == SamplePriority.HIGH.value:
            priority_counts["high"] += 1
        elif sample.priority == SamplePriority.CRITICAL.value:
            priority_counts["critical"] += 1

    print(f"   Batch priority distribution:")
    for priority, count in priority_counts.items():
        print(f"     {priority}: {count}/20 ({count/20*100:.1f}%)")

    print("\n   Note: Higher priority samples appear more frequently")


# ── Main ──────────────────────────────────────────────────────────────


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("Tamandua Incremental Learning Examples")
    print("=" * 60)

    # Set random seed for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)

    try:
        # Run examples
        example_basic_incremental_learning()
        example_catastrophic_forgetting()
        example_drift_detection()
        example_priority_replay()

        print("\n" + "=" * 60)
        print("All examples completed successfully!")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
