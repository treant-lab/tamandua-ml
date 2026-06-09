"""
Experience Replay Buffer for Incremental Learning.

Implements:
- Reservoir sampling for efficient memory management
- Priority-based sampling (hard examples, recent errors)
- Redis-backed persistence for distributed training
- Sample diversity maintenance
"""

import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import List, Optional, Dict, Any
from enum import Enum

import numpy as np
import redis
import structlog

logger = structlog.get_logger()


class SamplePriority(Enum):
    """Priority levels for replay samples."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class ReplaySample:
    """A single sample in the replay buffer."""

    sample_id: str
    data: np.ndarray
    label: int
    confidence: float
    timestamp: str
    priority: int = SamplePriority.MEDIUM.value
    replay_count: int = 0
    loss: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "sample_id": self.sample_id,
            "data": self.data.tolist() if isinstance(self.data, np.ndarray) else self.data,
            "label": self.label,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "priority": self.priority,
            "replay_count": self.replay_count,
            "loss": self.loss,
            "metadata": self.metadata or {},
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "ReplaySample":
        """Create from dictionary."""
        return ReplaySample(
            sample_id=data["sample_id"],
            data=np.array(data["data"]),
            label=data["label"],
            confidence=data["confidence"],
            timestamp=data["timestamp"],
            priority=data.get("priority", SamplePriority.MEDIUM.value),
            replay_count=data.get("replay_count", 0),
            loss=data.get("loss"),
            metadata=data.get("metadata"),
        )


class ExperienceReplayBuffer:
    """
    Experience replay buffer with reservoir sampling.

    Features:
    - Efficient memory-bounded storage
    - Priority-based sampling for hard examples
    - Diversity maintenance (class balance)
    - Redis persistence for distributed access
    """

    def __init__(
        self,
        max_size: int = 10000,
        redis_client: Optional[redis.Redis] = None,
        buffer_key: str = "tamandua:replay_buffer",
        enable_persistence: bool = False,
    ):
        """
        Initialize replay buffer.

        Args:
            max_size: Maximum number of samples to store
            redis_client: Optional Redis client for persistence
            buffer_key: Redis key for buffer storage
            enable_persistence: Whether to persist to Redis
        """
        self.max_size = max_size
        self.redis_client = redis_client
        self.buffer_key = buffer_key
        self.enable_persistence = enable_persistence

        # In-memory storage
        self.buffer: deque = deque(maxlen=max_size)
        self.sample_index: Dict[str, ReplaySample] = {}

        # Statistics
        self.total_added = 0
        self.total_sampled = 0

        # Class balance tracking
        self.class_counts = {0: 0, 1: 0}

        # Load from Redis if available
        if enable_persistence and redis_client:
            self._load_from_redis()

        logger.info(
            "Experience replay buffer initialized",
            max_size=max_size,
            persistence_enabled=enable_persistence,
        )

    def add(
        self,
        data: np.ndarray,
        label: int,
        confidence: float,
        timestamp: Optional[str] = None,
        priority: int = SamplePriority.MEDIUM.value,
        loss: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Add a sample to the replay buffer.

        Uses reservoir sampling when buffer is full.

        Args:
            data: Feature vector or data
            label: Ground truth label
            confidence: Model confidence
            timestamp: Optional timestamp
            priority: Priority level
            loss: Optional loss value
            metadata: Optional metadata

        Returns:
            Sample ID
        """
        # Generate sample ID
        sample_id = self._generate_sample_id(data, label, timestamp)

        # Check if already exists
        if sample_id in self.sample_index:
            logger.debug("Sample already in buffer", sample_id=sample_id[:16])
            return sample_id

        # Create sample
        sample = ReplaySample(
            sample_id=sample_id,
            data=data,
            label=label,
            confidence=confidence,
            timestamp=timestamp or datetime.now().isoformat(),
            priority=priority,
            loss=loss,
            metadata=metadata,
        )

        # Add to buffer
        if len(self.buffer) < self.max_size:
            # Buffer not full, just add
            self.buffer.append(sample)
            self.sample_index[sample_id] = sample
            self.class_counts[label] = self.class_counts.get(label, 0) + 1
        else:
            # Reservoir sampling: replace with probability max_size / (total_added + 1)
            replace_prob = self.max_size / (self.total_added + 1)

            if np.random.rand() < replace_prob:
                # Remove random sample (or low priority sample)
                removed = self._remove_sample_for_replacement()

                # Add new sample
                self.buffer.append(sample)
                self.sample_index[sample_id] = sample
                self.class_counts[label] = self.class_counts.get(label, 0) + 1

        self.total_added += 1

        # Persist to Redis if enabled
        if self.enable_persistence and self.redis_client:
            self._persist_sample(sample)

        return sample_id

    def sample(
        self,
        batch_size: int,
        prioritized: bool = True,
        balance_classes: bool = True,
    ) -> List[ReplaySample]:
        """
        Sample a batch from the replay buffer.

        Args:
            batch_size: Number of samples to return
            prioritized: Use priority-based sampling
            balance_classes: Try to balance classes in batch

        Returns:
            List of replay samples
        """
        if len(self.buffer) == 0:
            return []

        batch_size = min(batch_size, len(self.buffer))

        if prioritized:
            samples = self._prioritized_sample(batch_size, balance_classes)
        elif balance_classes:
            samples = self._balanced_sample(batch_size)
        else:
            samples = self._uniform_sample(batch_size)

        # Increment replay counts
        for sample in samples:
            sample.replay_count += 1

        self.total_sampled += len(samples)

        return samples

    def _prioritized_sample(
        self,
        batch_size: int,
        balance_classes: bool = True,
    ) -> List[ReplaySample]:
        """Sample based on priority (hard examples)."""
        samples_list = list(self.buffer)

        # Calculate sampling probabilities based on priority
        priorities = np.array([s.priority for s in samples_list])
        probabilities = priorities / priorities.sum()

        if balance_classes:
            # Adjust probabilities to balance classes
            probabilities = self._adjust_for_class_balance(samples_list, probabilities)

        # Sample without replacement
        indices = np.random.choice(
            len(samples_list),
            size=batch_size,
            replace=False,
            p=probabilities,
        )

        return [samples_list[i] for i in indices]

    def _balanced_sample(self, batch_size: int) -> List[ReplaySample]:
        """Sample with class balancing."""
        samples_list = list(self.buffer)

        # Split by class
        class_0 = [s for s in samples_list if s.label == 0]
        class_1 = [s for s in samples_list if s.label == 1]

        # Determine how many from each class
        n_0 = min(len(class_0), batch_size // 2)
        n_1 = min(len(class_1), batch_size - n_0)

        # If one class is exhausted, take more from the other
        if n_0 < batch_size // 2 and len(class_1) > n_1:
            n_1 = min(len(class_1), batch_size - n_0)
        if n_1 < batch_size // 2 and len(class_0) > n_0:
            n_0 = min(len(class_0), batch_size - n_1)

        # Sample from each class
        samples = []
        if class_0:
            samples.extend(np.random.choice(class_0, size=n_0, replace=False).tolist())
        if class_1:
            samples.extend(np.random.choice(class_1, size=n_1, replace=False).tolist())

        return samples

    def _uniform_sample(self, batch_size: int) -> List[ReplaySample]:
        """Uniform random sampling."""
        samples_list = list(self.buffer)
        indices = np.random.choice(len(samples_list), size=batch_size, replace=False)
        return [samples_list[i] for i in indices]

    def _adjust_for_class_balance(
        self,
        samples: List[ReplaySample],
        probabilities: np.ndarray,
    ) -> np.ndarray:
        """Adjust probabilities to promote class balance."""
        labels = np.array([s.label for s in samples])

        # Count classes
        class_0_count = (labels == 0).sum()
        class_1_count = (labels == 1).sum()

        if class_0_count == 0 or class_1_count == 0:
            return probabilities

        # Compute weights to balance
        weight_0 = 1.0 / class_0_count
        weight_1 = 1.0 / class_1_count

        # Adjust probabilities
        adjusted = probabilities.copy()
        for i, label in enumerate(labels):
            if label == 0:
                adjusted[i] *= weight_0
            else:
                adjusted[i] *= weight_1

        # Normalize
        adjusted /= adjusted.sum()

        return adjusted

    def _remove_sample_for_replacement(self) -> ReplaySample:
        """
        Remove a sample to make room for new one.

        Prefers removing low-priority, frequently-replayed samples.
        """
        samples_list = list(self.buffer)

        # Compute removal scores (lower = more likely to remove)
        # Score = priority - 0.1 * replay_count
        scores = np.array([
            s.priority - 0.1 * s.replay_count for s in samples_list
        ])

        # Invert scores (lower score = higher removal probability)
        removal_probs = 1.0 / (scores + 1.0)
        removal_probs /= removal_probs.sum()

        # Select sample to remove
        idx = np.random.choice(len(samples_list), p=removal_probs)
        removed = samples_list[idx]

        # Remove from buffer
        self.buffer.remove(removed)
        del self.sample_index[removed.sample_id]
        self.class_counts[removed.label] -= 1

        return removed

    def update_priority(
        self,
        sample_id: str,
        priority: int,
        loss: Optional[float] = None,
    ) -> None:
        """
        Update sample priority.

        Args:
            sample_id: Sample ID
            priority: New priority
            loss: Optional loss value
        """
        if sample_id in self.sample_index:
            sample = self.sample_index[sample_id]
            sample.priority = priority
            if loss is not None:
                sample.loss = loss

            # Update in Redis if enabled
            if self.enable_persistence and self.redis_client:
                self._persist_sample(sample)

    def get_by_id(self, sample_id: str) -> Optional[ReplaySample]:
        """Get sample by ID."""
        return self.sample_index.get(sample_id)

    def size(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)

    def get_statistics(self) -> Dict[str, Any]:
        """Get buffer statistics."""
        return {
            "size": len(self.buffer),
            "max_size": self.max_size,
            "total_added": self.total_added,
            "total_sampled": self.total_sampled,
            "class_counts": dict(self.class_counts),
            "class_balance": {
                "class_0_ratio": self.class_counts[0] / max(len(self.buffer), 1),
                "class_1_ratio": self.class_counts[1] / max(len(self.buffer), 1),
            },
            "priority_distribution": self._get_priority_distribution(),
        }

    def _get_priority_distribution(self) -> Dict[str, int]:
        """Get distribution of priority levels."""
        distribution = {
            "low": 0,
            "medium": 0,
            "high": 0,
            "critical": 0,
        }

        for sample in self.buffer:
            if sample.priority == SamplePriority.LOW.value:
                distribution["low"] += 1
            elif sample.priority == SamplePriority.MEDIUM.value:
                distribution["medium"] += 1
            elif sample.priority == SamplePriority.HIGH.value:
                distribution["high"] += 1
            elif sample.priority == SamplePriority.CRITICAL.value:
                distribution["critical"] += 1

        return distribution

    def clear(self) -> None:
        """Clear the buffer."""
        self.buffer.clear()
        self.sample_index.clear()
        self.class_counts = {0: 0, 1: 0}

        if self.enable_persistence and self.redis_client:
            self.redis_client.delete(self.buffer_key)

        logger.info("Replay buffer cleared")

    # ---- Redis Persistence ----

    def _persist_sample(self, sample: ReplaySample) -> None:
        """Persist sample to Redis."""
        if not self.redis_client:
            return

        key = f"{self.buffer_key}:samples:{sample.sample_id}"

        # Convert to JSON
        data = sample.to_dict()
        self.redis_client.setex(
            key,
            60 * 60 * 24 * 7,  # 7 days TTL
            json.dumps(data),
        )

    def _load_from_redis(self) -> None:
        """Load buffer from Redis."""
        if not self.redis_client:
            return

        logger.info("Loading replay buffer from Redis")

        pattern = f"{self.buffer_key}:samples:*"
        keys = self.redis_client.keys(pattern)

        for key in keys:
            data_json = self.redis_client.get(key)
            if data_json:
                data = json.loads(data_json)
                sample = ReplaySample.from_dict(data)

                self.buffer.append(sample)
                self.sample_index[sample.sample_id] = sample
                self.class_counts[sample.label] = self.class_counts.get(sample.label, 0) + 1

        logger.info("Loaded samples from Redis", count=len(self.buffer))

    def sync_to_redis(self) -> None:
        """Sync entire buffer to Redis."""
        if not self.redis_client:
            return

        logger.info("Syncing replay buffer to Redis")

        for sample in self.buffer:
            self._persist_sample(sample)

        logger.info("Buffer synced to Redis", count=len(self.buffer))

    # ---- Utilities ----

    def _generate_sample_id(
        self,
        data: np.ndarray,
        label: int,
        timestamp: Optional[str] = None,
    ) -> str:
        """Generate unique sample ID."""
        # Hash data and label
        data_bytes = data.tobytes()
        label_bytes = str(label).encode()
        timestamp_bytes = (timestamp or datetime.now().isoformat()).encode()

        hash_input = data_bytes + label_bytes + timestamp_bytes
        sample_hash = hashlib.sha256(hash_input).hexdigest()

        return sample_hash[:32]


class PriorityUpdater:
    """
    Helper class to update sample priorities based on training feedback.

    Updates priorities for:
    - Misclassified samples (high priority)
    - High-loss samples (high priority)
    - Correctly classified samples (lower priority over time)
    """

    def __init__(self, replay_buffer: ExperienceReplayBuffer):
        self.replay_buffer = replay_buffer

    def update_from_training_batch(
        self,
        sample_ids: List[str],
        predictions: List[int],
        labels: List[int],
        losses: List[float],
    ) -> None:
        """
        Update priorities based on training batch results.

        Args:
            sample_ids: List of sample IDs
            predictions: Model predictions
            labels: Ground truth labels
            losses: Loss values
        """
        for sample_id, pred, label, loss in zip(sample_ids, predictions, labels, losses):
            # Misclassified = high priority
            if pred != label:
                priority = SamplePriority.HIGH.value
            # High loss = medium-high priority
            elif loss > 0.5:
                priority = SamplePriority.MEDIUM.value
            # Low loss = low priority
            else:
                priority = SamplePriority.LOW.value

            self.replay_buffer.update_priority(sample_id, priority, loss)
