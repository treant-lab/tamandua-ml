"""
Model selection strategies for A/B testing and multi-model deployments.
"""

import random
import hashlib
from typing import Any, Dict, List, Optional
from enum import Enum
from dataclasses import dataclass

import structlog
from prometheus_client import Counter

logger = structlog.get_logger()


# Prometheus metrics
MODEL_SELECTION = Counter(
    "model_selection_total",
    "Total number of model selections",
    ["model_name", "strategy"],
)


class SelectionStrategy(Enum):
    """Model selection strategy."""

    ROUND_ROBIN = "round_robin"
    RANDOM = "random"
    WEIGHTED_RANDOM = "weighted_random"
    HASH_BASED = "hash_based"  # Consistent hashing
    PERFORMANCE_BASED = "performance_based"  # Route to best performing model


@dataclass
class ModelConfig:
    """Configuration for a model in the selector."""

    name: str
    model: Any
    weight: float = 1.0  # For weighted selection
    enabled: bool = True


class ModelSelector:
    """
    Model selection for A/B testing and multi-model deployments.

    Features:
    - Multiple selection strategies
    - Per-model weights
    - Performance-based routing
    - Consistent hashing for stability
    """

    def __init__(
        self,
        models: List[ModelConfig],
        strategy: SelectionStrategy = SelectionStrategy.HASH_BASED,
        default_model_name: Optional[str] = None,
    ):
        """
        Initialize model selector.

        Args:
            models: List of ModelConfig instances
            strategy: Selection strategy
            default_model_name: Default model to use if selection fails
        """
        self.models = {m.name: m for m in models}
        self.strategy = strategy
        self.default_model_name = default_model_name or models[0].name

        # For round-robin
        self._round_robin_index = 0

        # For performance-based routing
        self._performance_scores: Dict[str, float] = {
            m.name: 0.0 for m in models
        }

        logger.info(
            "ModelSelector initialized",
            strategy=strategy.value,
            model_count=len(models),
            model_names=[m.name for m in models],
        )

    def select(self, request_id: Optional[str] = None) -> tuple[Any, str]:
        """
        Select a model based on the configured strategy.

        Args:
            request_id: Request identifier (required for hash_based strategy)

        Returns:
            Tuple of (model, model_name)
        """
        # Filter enabled models
        enabled_models = [m for m in self.models.values() if m.enabled]

        if not enabled_models:
            logger.warning("No enabled models, using default")
            default_model = self.models[self.default_model_name]
            return default_model.model, default_model.name

        # Select based on strategy
        if self.strategy == SelectionStrategy.ROUND_ROBIN:
            selected = self._select_round_robin(enabled_models)
        elif self.strategy == SelectionStrategy.RANDOM:
            selected = self._select_random(enabled_models)
        elif self.strategy == SelectionStrategy.WEIGHTED_RANDOM:
            selected = self._select_weighted_random(enabled_models)
        elif self.strategy == SelectionStrategy.HASH_BASED:
            if request_id is None:
                logger.warning("Hash-based selection requires request_id, using random")
                selected = self._select_random(enabled_models)
            else:
                selected = self._select_hash_based(enabled_models, request_id)
        elif self.strategy == SelectionStrategy.PERFORMANCE_BASED:
            selected = self._select_performance_based(enabled_models)
        else:
            logger.warning(
                "Unknown strategy, using random",
                strategy=self.strategy,
            )
            selected = self._select_random(enabled_models)

        MODEL_SELECTION.labels(
            model_name=selected.name,
            strategy=self.strategy.value,
        ).inc()

        return selected.model, selected.name

    def _select_round_robin(self, models: List[ModelConfig]) -> ModelConfig:
        """Round-robin selection."""
        selected = models[self._round_robin_index % len(models)]
        self._round_robin_index += 1
        return selected

    def _select_random(self, models: List[ModelConfig]) -> ModelConfig:
        """Random selection."""
        return random.choice(models)

    def _select_weighted_random(self, models: List[ModelConfig]) -> ModelConfig:
        """Weighted random selection."""
        weights = [m.weight for m in models]
        return random.choices(models, weights=weights, k=1)[0]

    def _select_hash_based(
        self, models: List[ModelConfig], request_id: str
    ) -> ModelConfig:
        """
        Hash-based consistent selection.

        Same request_id always gets same model.
        """
        hash_value = int(hashlib.md5(request_id.encode()).hexdigest(), 16)
        index = hash_value % len(models)
        return models[index]

    def _select_performance_based(self, models: List[ModelConfig]) -> ModelConfig:
        """Select model with best performance score."""
        # Find model with highest performance score
        best_model = max(
            models,
            key=lambda m: self._performance_scores.get(m.name, 0.0),
        )
        return best_model

    def update_performance(self, model_name: str, score: float):
        """
        Update performance score for a model.

        Args:
            model_name: Model name
            score: Performance score (higher is better)
        """
        if model_name in self._performance_scores:
            self._performance_scores[model_name] = score
            logger.debug(
                "Updated model performance score",
                model_name=model_name,
                score=score,
            )

    def enable_model(self, model_name: str):
        """Enable a model."""
        if model_name in self.models:
            self.models[model_name].enabled = True
            logger.info("Model enabled", model_name=model_name)

    def disable_model(self, model_name: str):
        """Disable a model."""
        if model_name in self.models:
            self.models[model_name].enabled = False
            logger.info("Model disabled", model_name=model_name)

    def set_weight(self, model_name: str, weight: float):
        """
        Set selection weight for a model.

        Args:
            model_name: Model name
            weight: Weight value (higher = more likely to be selected)
        """
        if model_name in self.models:
            self.models[model_name].weight = weight
            logger.info(
                "Model weight updated",
                model_name=model_name,
                weight=weight,
            )

    def get_status(self) -> Dict[str, Any]:
        """Get selector status."""
        return {
            "strategy": self.strategy.value,
            "default_model": self.default_model_name,
            "models": [
                {
                    "name": m.name,
                    "enabled": m.enabled,
                    "weight": m.weight,
                    "performance_score": self._performance_scores.get(m.name, 0.0),
                }
                for m in self.models.values()
            ],
        }


class ABTestSelector:
    """
    Simplified A/B test selector.

    Routes X% of traffic to model A, (100-X)% to model B.
    """

    def __init__(
        self,
        model_a: Any,
        model_b: Any,
        traffic_split_percent: int = 10,
        model_a_name: str = "model_a",
        model_b_name: str = "model_b",
    ):
        """
        Initialize A/B test selector.

        Args:
            model_a: Model A instance
            model_b: Model B instance
            traffic_split_percent: Percentage of traffic to route to model A (0-100)
            model_a_name: Name for model A
            model_b_name: Name for model B
        """
        self.model_a = model_a
        self.model_b = model_b
        self.traffic_split_percent = traffic_split_percent
        self.model_a_name = model_a_name
        self.model_b_name = model_b_name

        logger.info(
            "ABTestSelector initialized",
            model_a_name=model_a_name,
            model_b_name=model_b_name,
            traffic_split=f"{traffic_split_percent}%/{100-traffic_split_percent}%",
        )

    def select(self, request_id: str) -> tuple[Any, str]:
        """
        Select model based on traffic split.

        Uses consistent hashing to ensure same request_id gets same model.

        Args:
            request_id: Request identifier

        Returns:
            Tuple of (model, model_name)
        """
        hash_value = int(hashlib.md5(request_id.encode()).hexdigest(), 16)
        bucket = hash_value % 100

        if bucket < self.traffic_split_percent:
            MODEL_SELECTION.labels(
                model_name=self.model_a_name,
                strategy="ab_test",
            ).inc()
            return self.model_a, self.model_a_name
        else:
            MODEL_SELECTION.labels(
                model_name=self.model_b_name,
                strategy="ab_test",
            ).inc()
            return self.model_b, self.model_b_name

    def set_traffic_split(self, percent: int):
        """
        Update traffic split percentage.

        Args:
            percent: Percentage of traffic to route to model A (0-100)
        """
        if 0 <= percent <= 100:
            old_percent = self.traffic_split_percent
            self.traffic_split_percent = percent
            logger.info(
                "Traffic split updated",
                old_split=f"{old_percent}%/{100-old_percent}%",
                new_split=f"{percent}%/{100-percent}%",
            )
        else:
            logger.warning("Invalid traffic split percentage", percent=percent)

    def get_status(self) -> Dict[str, Any]:
        """Get A/B test status."""
        return {
            "model_a_name": self.model_a_name,
            "model_b_name": self.model_b_name,
            "traffic_split": {
                "model_a_percent": self.traffic_split_percent,
                "model_b_percent": 100 - self.traffic_split_percent,
            },
        }
