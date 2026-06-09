"""
Gradual rollout implementation for ML models.

Supports progressive traffic splitting with automatic rollback on degradation.
"""

import time
import hashlib
from typing import Any, Optional, Dict, List
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

import structlog
from prometheus_client import Gauge, Counter

logger = structlog.get_logger()


# Prometheus metrics
ROLLOUT_PERCENTAGE = Gauge(
    "model_rollout_percentage",
    "Current rollout percentage for new model",
    ["model_name"],
)
ROLLOUT_TRAFFIC = Counter(
    "model_rollout_traffic_total",
    "Traffic routed to each model",
    ["model_name", "model_version"],
)
ROLLBACK_EVENTS = Counter(
    "model_rollback_total",
    "Total number of automatic rollbacks",
    ["reason"],
)


class RolloutStatus(Enum):
    """Rollout status."""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    PAUSED = "paused"
    ROLLED_BACK = "rolled_back"


@dataclass
class RolloutConfig:
    """Gradual rollout configuration."""

    initial_percentage: int = 5  # Start with 5%
    increase_step: int = 20  # Increase by 20% each step
    increase_interval_seconds: int = 3600  # 1 hour between increases
    rollback_threshold: float = 0.05  # 5% accuracy drop triggers rollback
    min_samples_per_step: int = 100  # Minimum samples before next increase
    max_error_rate: float = 0.1  # 10% error rate triggers rollback
    automatic_increase: bool = True  # Auto-increase if metrics are good
    target_percentage: int = 100  # Target rollout percentage


@dataclass
class RolloutMetrics:
    """Metrics for a rollout step."""

    timestamp: float
    percentage: int
    new_model_requests: int
    old_model_requests: int
    new_model_accuracy: float
    old_model_accuracy: float
    new_model_error_rate: float
    old_model_error_rate: float
    new_model_avg_latency: float
    old_model_avg_latency: float


@dataclass
class RolloutHistory:
    """Rollout history entry."""

    timestamp: float
    action: str  # increased, paused, rolled_back, completed
    percentage: int
    reason: str
    metrics: Optional[RolloutMetrics] = None


class GradualRollout:
    """
    Gradual rollout manager for ML models.

    Features:
    - Progressive traffic splitting
    - Automatic rollback on degradation
    - Configurable rollout schedule
    - Metrics-based decision making
    - Manual pause/resume controls
    """

    def __init__(
        self,
        old_model: Any,
        new_model: Any,
        config: Optional[RolloutConfig] = None,
        model_name: str = "default",
    ):
        """
        Initialize gradual rollout.

        Args:
            old_model: Production model (baseline)
            new_model: New model to roll out
            config: Rollout configuration
            model_name: Model name for metrics
        """
        self.old_model = old_model
        self.new_model = new_model
        self.config = config or RolloutConfig()
        self.model_name = model_name

        self.current_percentage = 0
        self.status = RolloutStatus.NOT_STARTED
        self.last_increase_time = 0.0
        self.history: List[RolloutHistory] = []

        # Metrics tracking
        self._new_model_requests = 0
        self._old_model_requests = 0
        self._new_model_correct = 0
        self._old_model_correct = 0
        self._new_model_errors = 0
        self._old_model_errors = 0
        self._new_model_latencies: List[float] = []
        self._old_model_latencies: List[float] = []

        logger.info(
            "GradualRollout initialized",
            model_name=model_name,
            initial_percentage=config.initial_percentage,
            increase_step=config.increase_step,
        )

    def start_rollout(self):
        """Start the gradual rollout."""
        if self.status in [RolloutStatus.IN_PROGRESS, RolloutStatus.COMPLETED]:
            logger.warning("Rollout already started", status=self.status.value)
            return

        self.current_percentage = self.config.initial_percentage
        self.status = RolloutStatus.IN_PROGRESS
        self.last_increase_time = time.time()

        ROLLOUT_PERCENTAGE.labels(model_name=self.model_name).set(
            self.current_percentage
        )

        self._add_history(
            action="started",
            reason=f"Rollout started at {self.current_percentage}%",
        )

        logger.info(
            "Rollout started",
            model_name=self.model_name,
            initial_percentage=self.current_percentage,
        )

    def select_model(self, request_id: str) -> tuple[Any, str]:
        """
        Select model based on rollout percentage.

        Uses consistent hashing to ensure same request_id always gets same model.

        Args:
            request_id: Unique request identifier (e.g., file hash)

        Returns:
            Tuple of (model, model_version)
        """
        if self.status == RolloutStatus.NOT_STARTED:
            ROLLOUT_TRAFFIC.labels(
                model_name=self.model_name, model_version="old"
            ).inc()
            return self.old_model, "old"

        if self.status == RolloutStatus.ROLLED_BACK:
            ROLLOUT_TRAFFIC.labels(
                model_name=self.model_name, model_version="old"
            ).inc()
            return self.old_model, "old"

        if self.status == RolloutStatus.COMPLETED:
            ROLLOUT_TRAFFIC.labels(
                model_name=self.model_name, model_version="new"
            ).inc()
            return self.new_model, "new"

        # Hash-based consistent routing
        hash_value = int(hashlib.md5(request_id.encode()).hexdigest(), 16)
        bucket = hash_value % 100

        if bucket < self.current_percentage:
            ROLLOUT_TRAFFIC.labels(
                model_name=self.model_name, model_version="new"
            ).inc()
            return self.new_model, "new"
        else:
            ROLLOUT_TRAFFIC.labels(
                model_name=self.model_name, model_version="old"
            ).inc()
            return self.old_model, "old"

    def record_prediction(
        self,
        model_version: str,
        correct: bool,
        latency_ms: float,
        error: bool = False,
    ):
        """
        Record prediction result for metrics tracking.

        Args:
            model_version: "old" or "new"
            correct: Whether prediction was correct
            latency_ms: Prediction latency in milliseconds
            error: Whether prediction resulted in error
        """
        if model_version == "new":
            self._new_model_requests += 1
            if correct:
                self._new_model_correct += 1
            if error:
                self._new_model_errors += 1
            self._new_model_latencies.append(latency_ms)
        else:
            self._old_model_requests += 1
            if correct:
                self._old_model_correct += 1
            if error:
                self._old_model_errors += 1
            self._old_model_latencies.append(latency_ms)

    def check_and_update_rollout(self) -> bool:
        """
        Check metrics and update rollout percentage if appropriate.

        Returns:
            True if rollout was updated, False otherwise
        """
        if self.status != RolloutStatus.IN_PROGRESS:
            return False

        # Check if we have enough samples
        if self._new_model_requests < self.config.min_samples_per_step:
            logger.debug(
                "Insufficient samples for rollout decision",
                new_model_requests=self._new_model_requests,
                min_required=self.config.min_samples_per_step,
            )
            return False

        # Calculate current metrics
        metrics = self._calculate_metrics()

        # Check for rollback conditions
        if self._should_rollback(metrics):
            self._rollback(metrics)
            return True

        # Check if we should increase
        if self.config.automatic_increase and self._should_increase(metrics):
            self._increase_percentage(metrics)
            return True

        return False

    def _calculate_metrics(self) -> RolloutMetrics:
        """Calculate current rollout metrics."""
        new_acc = (
            self._new_model_correct / self._new_model_requests
            if self._new_model_requests > 0
            else 0.0
        )
        old_acc = (
            self._old_model_correct / self._old_model_requests
            if self._old_model_requests > 0
            else 0.0
        )

        new_error_rate = (
            self._new_model_errors / self._new_model_requests
            if self._new_model_requests > 0
            else 0.0
        )
        old_error_rate = (
            self._old_model_errors / self._old_model_requests
            if self._old_model_requests > 0
            else 0.0
        )

        new_latency = (
            sum(self._new_model_latencies) / len(self._new_model_latencies)
            if self._new_model_latencies
            else 0.0
        )
        old_latency = (
            sum(self._old_model_latencies) / len(self._old_model_latencies)
            if self._old_model_latencies
            else 0.0
        )

        return RolloutMetrics(
            timestamp=time.time(),
            percentage=self.current_percentage,
            new_model_requests=self._new_model_requests,
            old_model_requests=self._old_model_requests,
            new_model_accuracy=new_acc,
            old_model_accuracy=old_acc,
            new_model_error_rate=new_error_rate,
            old_model_error_rate=old_error_rate,
            new_model_avg_latency=new_latency,
            old_model_avg_latency=old_latency,
        )

    def _should_rollback(self, metrics: RolloutMetrics) -> bool:
        """
        Check if we should rollback based on metrics.

        Args:
            metrics: Current rollout metrics

        Returns:
            True if rollback is needed
        """
        # Check error rate
        if metrics.new_model_error_rate > self.config.max_error_rate:
            logger.warning(
                "New model error rate exceeds threshold",
                error_rate=metrics.new_model_error_rate,
                threshold=self.config.max_error_rate,
            )
            return True

        # Check accuracy degradation
        accuracy_diff = metrics.old_model_accuracy - metrics.new_model_accuracy
        if accuracy_diff > self.config.rollback_threshold:
            logger.warning(
                "New model accuracy degraded",
                old_accuracy=metrics.old_model_accuracy,
                new_accuracy=metrics.new_model_accuracy,
                diff=accuracy_diff,
                threshold=self.config.rollback_threshold,
            )
            return True

        return False

    def _should_increase(self, metrics: RolloutMetrics) -> bool:
        """
        Check if we should increase rollout percentage.

        Args:
            metrics: Current rollout metrics

        Returns:
            True if increase is warranted
        """
        # Check time interval
        time_since_increase = time.time() - self.last_increase_time
        if time_since_increase < self.config.increase_interval_seconds:
            return False

        # Already at target
        if self.current_percentage >= self.config.target_percentage:
            return False

        # Check if metrics are good
        # New model should be at least as good as old model
        if metrics.new_model_accuracy >= metrics.old_model_accuracy - 0.01:
            return True

        return False

    def _increase_percentage(self, metrics: RolloutMetrics):
        """Increase rollout percentage."""
        old_percentage = self.current_percentage
        self.current_percentage = min(
            self.config.target_percentage,
            self.current_percentage + self.config.increase_step,
        )
        self.last_increase_time = time.time()

        ROLLOUT_PERCENTAGE.labels(model_name=self.model_name).set(
            self.current_percentage
        )

        # Check if completed
        if self.current_percentage >= self.config.target_percentage:
            self.status = RolloutStatus.COMPLETED
            action = "completed"
            reason = "Rollout completed successfully"
        else:
            action = "increased"
            reason = f"Metrics good, increased from {old_percentage}% to {self.current_percentage}%"

        self._add_history(action=action, reason=reason, metrics=metrics)

        logger.info(
            "Rollout percentage increased",
            old_percentage=old_percentage,
            new_percentage=self.current_percentage,
            status=self.status.value,
        )

        # Reset metrics for next step
        self._reset_metrics()

    def _rollback(self, metrics: RolloutMetrics):
        """Rollback to old model."""
        old_percentage = self.current_percentage
        self.current_percentage = 0
        self.status = RolloutStatus.ROLLED_BACK

        ROLLOUT_PERCENTAGE.labels(model_name=self.model_name).set(0)
        ROLLBACK_EVENTS.labels(reason="metrics_degraded").inc()

        self._add_history(
            action="rolled_back",
            reason=f"Metrics degraded, rolled back from {old_percentage}%",
            metrics=metrics,
        )

        logger.error(
            "Rollout rolled back due to degraded metrics",
            old_percentage=old_percentage,
            new_model_accuracy=metrics.new_model_accuracy,
            old_model_accuracy=metrics.old_model_accuracy,
            new_model_error_rate=metrics.new_model_error_rate,
        )

    def _reset_metrics(self):
        """Reset metrics counters."""
        self._new_model_requests = 0
        self._old_model_requests = 0
        self._new_model_correct = 0
        self._old_model_correct = 0
        self._new_model_errors = 0
        self._old_model_errors = 0
        self._new_model_latencies.clear()
        self._old_model_latencies.clear()

    def _add_history(
        self,
        action: str,
        reason: str,
        metrics: Optional[RolloutMetrics] = None,
    ):
        """Add entry to rollout history."""
        entry = RolloutHistory(
            timestamp=time.time(),
            action=action,
            percentage=self.current_percentage,
            reason=reason,
            metrics=metrics,
        )
        self.history.append(entry)

    def pause(self):
        """Pause rollout."""
        if self.status == RolloutStatus.IN_PROGRESS:
            self.status = RolloutStatus.PAUSED
            self._add_history(action="paused", reason="Manually paused")
            logger.info("Rollout paused", percentage=self.current_percentage)

    def resume(self):
        """Resume rollout."""
        if self.status == RolloutStatus.PAUSED:
            self.status = RolloutStatus.IN_PROGRESS
            self.last_increase_time = time.time()
            self._add_history(action="resumed", reason="Manually resumed")
            logger.info("Rollout resumed", percentage=self.current_percentage)

    def manual_rollback(self, reason: str = "Manual rollback"):
        """Manually rollback to old model."""
        metrics = self._calculate_metrics()
        self._rollback(metrics)
        ROLLBACK_EVENTS.labels(reason="manual").inc()

    def get_status(self) -> Dict[str, Any]:
        """Get current rollout status."""
        metrics = self._calculate_metrics()

        return {
            "status": self.status.value,
            "current_percentage": self.current_percentage,
            "model_name": self.model_name,
            "metrics": {
                "new_model_requests": metrics.new_model_requests,
                "old_model_requests": metrics.old_model_requests,
                "new_model_accuracy": metrics.new_model_accuracy,
                "old_model_accuracy": metrics.old_model_accuracy,
                "new_model_error_rate": metrics.new_model_error_rate,
                "old_model_error_rate": metrics.old_model_error_rate,
                "new_model_avg_latency": metrics.new_model_avg_latency,
                "old_model_avg_latency": metrics.old_model_avg_latency,
            },
            "config": {
                "initial_percentage": self.config.initial_percentage,
                "increase_step": self.config.increase_step,
                "rollback_threshold": self.config.rollback_threshold,
                "target_percentage": self.config.target_percentage,
            },
            "history_count": len(self.history),
        }
