"""
Federated Learning Server

Orchestrates federated learning across multiple clients with:
- Round-based training coordination
- Client selection strategies
- Secure aggregation
- Privacy accounting
- Attack detection
- Model distribution

Based on Flower (flwr) framework for federated learning.
"""

import asyncio
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid
import torch
import structlog

from .aggregator import (
    SecureAggregator,
    AggregationConfig,
    AggregationMethod,
    ClientUpdate,
)
from .privacy import DifferentialPrivacy, PrivacyAccountant, PrivacyParameters
from .security import AttackDetector, AttackDetectionConfig

logger = structlog.get_logger()


class ClientSelectionStrategy(str, Enum):
    """Client selection strategies."""

    RANDOM = "random"  # Random selection
    ROUND_ROBIN = "round_robin"  # Sequential selection
    DATA_QUALITY = "data_quality"  # Select clients with high-quality data
    FAIRNESS = "fairness"  # Ensure fair participation
    REPUTATION = "reputation"  # Select clients with high reputation


@dataclass
class FederatedConfig:
    """Configuration for federated learning server."""

    # Training parameters
    num_rounds: int = 100
    clients_per_round: int = 10
    min_clients: int = 5
    local_epochs: int = 1
    learning_rate: float = 0.001

    # Client selection
    selection_strategy: ClientSelectionStrategy = ClientSelectionStrategy.RANDOM
    min_available_clients: int = 10

    # Privacy
    enable_privacy: bool = True
    privacy_epsilon: float = 1.0
    privacy_delta: float = 1e-5
    clipping_threshold: float = 1.0
    noise_multiplier: float = 1.0

    # Security
    enable_attack_detection: bool = True
    byzantine_tolerance: int = 2

    # Aggregation
    aggregation_method: AggregationMethod = AggregationMethod.FEDAVG

    # Convergence
    convergence_threshold: float = 1e-4
    patience: int = 10  # Early stopping patience

    # Stragglers
    straggler_timeout: float = 300.0  # seconds
    async_aggregation: bool = False  # Don't wait for all clients

    def __post_init__(self):
        """Validate configuration."""
        if self.num_rounds <= 0:
            raise ValueError(f"num_rounds must be positive, got {self.num_rounds}")
        if self.clients_per_round < self.min_clients:
            raise ValueError(
                f"clients_per_round ({self.clients_per_round}) must be >= min_clients ({self.min_clients})"
            )


@dataclass
class TrainingRound:
    """State for a single training round."""

    round_number: int
    selected_clients: List[str] = field(default_factory=list)
    submitted_updates: Dict[str, ClientUpdate] = field(default_factory=dict)
    rejected_clients: List[str] = field(default_factory=list)
    aggregated_loss: float = 0.0
    aggregated_accuracy: float = 0.0
    start_time: datetime = field(default_factory=datetime.utcnow)
    end_time: Optional[datetime] = None

    def is_complete(self, min_clients: int) -> bool:
        """Check if round has minimum required clients."""
        return len(self.submitted_updates) >= min_clients

    def duration(self) -> float:
        """Get round duration in seconds."""
        if self.end_time is None:
            return (datetime.utcnow() - self.start_time).total_seconds()
        return (self.end_time - self.start_time).total_seconds()


class FederatedServer:
    """
    Federated Learning Server.

    Coordinates federated training across multiple clients with
    privacy preservation, attack detection, and secure aggregation.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        config: Optional[FederatedConfig] = None,
    ):
        """
        Initialize federated learning server.

        Args:
            model: PyTorch model to train federatedly
            config: Federated learning configuration
        """
        self.config = config or FederatedConfig()
        self.model = model

        # State
        self.current_round = 0
        self.is_training = False
        self.rounds_history: List[TrainingRound] = []
        self.current_round_state: Optional[TrainingRound] = None

        # Client management
        self.registered_clients: Dict[str, Dict] = {}  # client_id -> metadata
        self.client_selection_index = 0  # For round-robin

        # Components
        self.aggregator = SecureAggregator(
            AggregationConfig(
                method=self.config.aggregation_method,
                min_clients=self.config.min_clients,
                byzantine_tolerance=self.config.byzantine_tolerance,
            )
        )

        if self.config.enable_privacy:
            self.privacy = DifferentialPrivacy(
                epsilon=self.config.privacy_epsilon,
                delta=self.config.privacy_delta,
                clipping_threshold=self.config.clipping_threshold,
                noise_multiplier=self.config.noise_multiplier,
                target_rounds=self.config.num_rounds,
            )
            self.privacy_accountant = PrivacyAccountant(
                default_epsilon=self.config.privacy_epsilon,
                default_delta=self.config.privacy_delta,
            )
        else:
            self.privacy = None
            self.privacy_accountant = None

        if self.config.enable_attack_detection:
            self.attack_detector = AttackDetector(
                AttackDetectionConfig(
                    max_gradient_norm=10.0,
                    gradient_norm_stddev_threshold=3.0,
                )
            )
        else:
            self.attack_detector = None

        # Convergence tracking
        self.best_loss = float("inf")
        self.patience_counter = 0

        self.logger = logger.bind(component="federated_server")

        self.logger.info(
            "initialized_federated_server",
            num_rounds=self.config.num_rounds,
            clients_per_round=self.config.clients_per_round,
            privacy_enabled=self.config.enable_privacy,
            attack_detection_enabled=self.config.enable_attack_detection,
        )

    def register_client(
        self,
        client_id: str,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Register a client for federated learning.

        Args:
            client_id: Unique client identifier
            metadata: Optional client metadata (data size, capabilities, etc.)

        Returns:
            Registration response
        """
        if client_id in self.registered_clients:
            self.logger.warning("client_already_registered", client_id=client_id)
            return {
                "status": "already_registered",
                "client_id": client_id,
            }

        self.registered_clients[client_id] = metadata or {}

        # Register with privacy accountant
        if self.privacy_accountant:
            self.privacy_accountant.register_client(
                client_id,
                epsilon=self.config.privacy_epsilon,
                delta=self.config.privacy_delta,
            )

        self.logger.info(
            "client_registered",
            client_id=client_id,
            total_clients=len(self.registered_clients),
        )

        return {
            "status": "registered",
            "client_id": client_id,
            "config": {
                "local_epochs": self.config.local_epochs,
                "learning_rate": self.config.learning_rate,
                "privacy_enabled": self.config.enable_privacy,
            },
        }

    def select_clients(self) -> List[str]:
        """
        Select clients for the current round.

        Returns:
            List of selected client IDs
        """
        available_clients = list(self.registered_clients.keys())

        # Filter by privacy budget
        if self.privacy_accountant:
            available_clients = [
                c for c in available_clients
                if self.privacy_accountant.can_participate(c)
            ]

        # Filter by reputation
        if self.attack_detector:
            available_clients, _ = self.attack_detector.filter_malicious_clients(
                available_clients
            )

        if len(available_clients) < self.config.min_available_clients:
            self.logger.warning(
                "insufficient_available_clients",
                available=len(available_clients),
                required=self.config.min_available_clients,
            )

        # Select based on strategy
        strategy = self.config.selection_strategy

        if strategy == ClientSelectionStrategy.RANDOM:
            selected = self._select_random(available_clients)
        elif strategy == ClientSelectionStrategy.ROUND_ROBIN:
            selected = self._select_round_robin(available_clients)
        elif strategy == ClientSelectionStrategy.REPUTATION:
            selected = self._select_by_reputation(available_clients)
        elif strategy == ClientSelectionStrategy.DATA_QUALITY:
            selected = self._select_by_data_quality(available_clients)
        elif strategy == ClientSelectionStrategy.FAIRNESS:
            selected = self._select_fair(available_clients)
        else:
            selected = self._select_random(available_clients)

        self.logger.info(
            "clients_selected",
            round=self.current_round,
            num_selected=len(selected),
            strategy=strategy,
        )

        return selected

    def get_global_model(self) -> Dict[str, torch.Tensor]:
        """
        Get current global model parameters.

        Returns:
            Dictionary of parameter name -> tensor
        """
        return {name: param.data.clone() for name, param in self.model.named_parameters()}

    async def submit_update(
        self,
        client_id: str,
        parameters: Dict[str, torch.Tensor],
        num_samples: int,
        loss: float,
        accuracy: Optional[float] = None,
    ) -> Dict:
        """
        Submit client update for current round.

        Args:
            client_id: Client identifier
            parameters: Updated model parameters
            num_samples: Number of training samples
            loss: Training loss
            accuracy: Training accuracy (optional)

        Returns:
            Submission response
        """
        if not self.is_training or self.current_round_state is None:
            return {
                "status": "rejected",
                "reason": "no_active_round",
            }

        if client_id not in self.current_round_state.selected_clients:
            return {
                "status": "rejected",
                "reason": "not_selected_for_round",
            }

        if client_id in self.current_round_state.submitted_updates:
            return {
                "status": "rejected",
                "reason": "already_submitted",
            }

        # Attack detection
        if self.attack_detector:
            is_malicious, attacks = self.attack_detector.detect_attacks(
                client_id=client_id,
                parameters=parameters,
                loss=loss,
                accuracy=accuracy,
                global_parameters=self.get_global_model(),
                round_number=self.current_round,
            )

            if is_malicious:
                self.current_round_state.rejected_clients.append(client_id)
                self.logger.warning(
                    "client_update_rejected",
                    client_id=client_id,
                    attacks=attacks,
                )
                return {
                    "status": "rejected",
                    "reason": "malicious_update",
                    "attacks_detected": attacks,
                }

        # Create client update
        update = ClientUpdate(
            client_id=client_id,
            parameters=parameters,
            num_samples=num_samples,
            loss=loss,
            accuracy=accuracy,
            round_number=self.current_round,
        )

        self.current_round_state.submitted_updates[client_id] = update

        self.logger.info(
            "client_update_submitted",
            client_id=client_id,
            round=self.current_round,
            num_updates=len(self.current_round_state.submitted_updates),
        )

        return {
            "status": "accepted",
            "round": self.current_round,
        }

    async def train(
        self,
        on_round_complete: Optional[Callable[[int, Dict], None]] = None,
    ) -> Dict:
        """
        Run federated training for configured number of rounds.

        Args:
            on_round_complete: Callback function called after each round
                               with (round_number, metrics)

        Returns:
            Training results dictionary
        """
        self.is_training = True

        self.logger.info(
            "starting_federated_training",
            num_rounds=self.config.num_rounds,
            clients_per_round=self.config.clients_per_round,
        )

        for round_num in range(1, self.config.num_rounds + 1):
            self.current_round = round_num

            # Start new round
            selected_clients = self.select_clients()
            self.current_round_state = TrainingRound(
                round_number=round_num,
                selected_clients=selected_clients,
            )

            # Wait for client updates (with timeout)
            await self._wait_for_updates()

            # Aggregate updates
            try:
                aggregated_params, metrics = await self._aggregate_round()

                # Update global model
                self._update_global_model(aggregated_params)

                # Record round completion
                self.current_round_state.end_time = datetime.utcnow()
                self.current_round_state.aggregated_loss = metrics.get("average_loss", 0.0)
                self.rounds_history.append(self.current_round_state)

                self.logger.info(
                    "round_complete",
                    round=round_num,
                    loss=metrics.get("average_loss", 0.0),
                    num_clients=metrics.get("num_clients", 0),
                    duration=self.current_round_state.duration(),
                )

                # Callback
                if on_round_complete:
                    on_round_complete(round_num, metrics)

                # Check convergence
                if self._check_convergence(metrics.get("average_loss", float("inf"))):
                    self.logger.info(
                        "training_converged",
                        round=round_num,
                        loss=metrics.get("average_loss", 0.0),
                    )
                    break

            except Exception as e:
                self.logger.error(
                    "round_failed",
                    round=round_num,
                    error=str(e),
                )
                continue

        self.is_training = False

        return self._get_training_summary()

    async def _wait_for_updates(self):
        """Wait for client updates with timeout."""
        timeout = self.config.straggler_timeout
        start_time = datetime.utcnow()

        while True:
            # Check if enough clients submitted
            if self.current_round_state.is_complete(self.config.min_clients):
                break

            # Check timeout
            elapsed = (datetime.utcnow() - start_time).total_seconds()
            if elapsed > timeout:
                self.logger.warning(
                    "straggler_timeout",
                    round=self.current_round,
                    received=len(self.current_round_state.submitted_updates),
                    expected=len(self.current_round_state.selected_clients),
                )
                break

            await asyncio.sleep(1.0)

    async def _aggregate_round(self) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """Aggregate client updates for current round."""
        updates = list(self.current_round_state.submitted_updates.values())

        if not updates:
            raise ValueError("No client updates to aggregate")

        # Validate updates
        valid_updates, rejections = self.aggregator.validate_updates(updates)

        if len(valid_updates) < self.config.min_clients:
            raise ValueError(
                f"Insufficient valid updates: {len(valid_updates)} < {self.config.min_clients}"
            )

        # Apply differential privacy to each update
        if self.privacy:
            private_updates = []
            for update in valid_updates:
                private_params, _ = self.privacy.privatize_gradients(
                    update.parameters,
                    device=next(iter(update.parameters.values())).device,
                )
                private_update = ClientUpdate(
                    client_id=update.client_id,
                    parameters=private_params,
                    num_samples=update.num_samples,
                    loss=update.loss,
                    accuracy=update.accuracy,
                    round_number=update.round_number,
                )
                private_updates.append(private_update)

                # Update privacy budget
                if self.privacy_accountant:
                    epsilon_spent = self.privacy.params.compute_epsilon_per_round(
                        num_clients=len(self.registered_clients),
                        sampling_rate=self.config.clients_per_round / len(self.registered_clients),
                    )
                    self.privacy_accountant.spend_budget(update.client_id, epsilon_spent)

            valid_updates = private_updates

        # Aggregate
        aggregated_params, metrics = self.aggregator.aggregate(valid_updates)

        return aggregated_params, metrics

    def _update_global_model(self, parameters: Dict[str, torch.Tensor]):
        """Update global model with aggregated parameters."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in parameters:
                    param.copy_(parameters[name])

    def _check_convergence(self, loss: float) -> bool:
        """Check if training has converged."""
        if loss < self.best_loss - self.config.convergence_threshold:
            self.best_loss = loss
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            return self.patience_counter >= self.config.patience

    def _get_training_summary(self) -> Dict:
        """Get summary of training results."""
        return {
            "total_rounds": len(self.rounds_history),
            "target_rounds": self.config.num_rounds,
            "total_clients": len(self.registered_clients),
            "best_loss": self.best_loss,
            "converged": self.patience_counter >= self.config.patience,
            "privacy_stats": (
                self.privacy_accountant.get_statistics()
                if self.privacy_accountant
                else {}
            ),
            "security_stats": (
                self.attack_detector.get_statistics()
                if self.attack_detector
                else {}
            ),
        }

    # Client selection strategies

    def _select_random(self, available: List[str]) -> List[str]:
        """Random selection."""
        import random

        k = min(self.config.clients_per_round, len(available))
        return random.sample(available, k)

    def _select_round_robin(self, available: List[str]) -> List[str]:
        """Round-robin selection."""
        k = min(self.config.clients_per_round, len(available))
        selected = []
        for i in range(k):
            idx = (self.client_selection_index + i) % len(available)
            selected.append(available[idx])
        self.client_selection_index = (self.client_selection_index + k) % len(available)
        return selected

    def _select_by_reputation(self, available: List[str]) -> List[str]:
        """Select clients with highest reputation."""
        if not self.attack_detector:
            return self._select_random(available)

        # Sort by reputation
        scored = []
        for client_id in available:
            rep = self.attack_detector.get_reputation(client_id)
            score = rep.reputation_score if rep else 1.0
            scored.append((score, client_id))

        scored.sort(reverse=True)
        k = min(self.config.clients_per_round, len(available))
        return [client_id for _, client_id in scored[:k]]

    def _select_by_data_quality(self, available: List[str]) -> List[str]:
        """Select clients with more training data."""
        scored = []
        for client_id in available:
            metadata = self.registered_clients.get(client_id, {})
            data_size = metadata.get("data_size", 0)
            scored.append((data_size, client_id))

        scored.sort(reverse=True)
        k = min(self.config.clients_per_round, len(available))
        return [client_id for _, client_id in scored[:k]]

    def _select_fair(self, available: List[str]) -> List[str]:
        """Select to ensure fair participation across clients."""
        # Count previous participations
        participation_counts = {c: 0 for c in available}
        for round_state in self.rounds_history:
            for client_id in round_state.selected_clients:
                if client_id in participation_counts:
                    participation_counts[client_id] += 1

        # Sort by participation count (ascending)
        scored = [(count, client_id) for client_id, count in participation_counts.items()]
        scored.sort()

        k = min(self.config.clients_per_round, len(available))
        return [client_id for _, client_id in scored[:k]]
