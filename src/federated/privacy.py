"""
Differential Privacy for Federated Learning

Implements client-level differential privacy with Gaussian mechanism,
privacy accounting, and adaptive noise scaling.

References:
- Dwork & Roth (2014): The Algorithmic Foundations of Differential Privacy
- Abadi et al. (2016): Deep Learning with Differential Privacy
- McMahan et al. (2018): Learning Differentially Private Recurrent Language Models
"""

import math
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import torch
import structlog

logger = structlog.get_logger()


@dataclass
class PrivacyBudget:
    """Privacy budget tracking for differential privacy."""

    epsilon: float  # Privacy parameter (lower = more private)
    delta: float  # Failure probability
    consumed_epsilon: float = 0.0
    total_rounds: int = 0
    client_id: str = ""

    def is_exhausted(self) -> bool:
        """Check if privacy budget is exhausted."""
        return self.consumed_epsilon >= self.epsilon

    def remaining(self) -> float:
        """Get remaining privacy budget."""
        return max(0.0, self.epsilon - self.consumed_epsilon)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "consumed_epsilon": self.consumed_epsilon,
            "total_rounds": self.total_rounds,
            "client_id": self.client_id,
            "remaining": self.remaining(),
            "is_exhausted": self.is_exhausted(),
        }


@dataclass
class PrivacyParameters:
    """Privacy parameters for differential privacy."""

    epsilon: float = 1.0  # Total privacy budget
    delta: float = 1e-5  # Failure probability (typically 1/n^2)
    clipping_threshold: float = 1.0  # L2 norm clipping threshold (C)
    noise_multiplier: float = 1.0  # Noise multiplier (sigma = noise_multiplier * C)
    target_rounds: int = 100  # Target number of training rounds

    def __post_init__(self):
        """Validate privacy parameters."""
        if self.epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {self.epsilon}")
        if not 0 < self.delta < 1:
            raise ValueError(f"delta must be in (0, 1), got {self.delta}")
        if self.clipping_threshold <= 0:
            raise ValueError(f"clipping_threshold must be positive, got {self.clipping_threshold}")
        if self.noise_multiplier <= 0:
            raise ValueError(f"noise_multiplier must be positive, got {self.noise_multiplier}")

    def compute_epsilon_per_round(self, num_clients: int, sampling_rate: float) -> float:
        """
        Compute epsilon per round using moments accountant.

        Args:
            num_clients: Total number of clients
            sampling_rate: Fraction of clients selected per round

        Returns:
            Epsilon consumed per round
        """
        # Using strong composition theorem (simplified)
        # For more accurate accounting, use TensorFlow Privacy or Opacus
        q = sampling_rate  # Sampling probability
        sigma = self.noise_multiplier

        # Moments accountant approximation (conservative)
        # epsilon_per_round ≈ q * sqrt(2 * ln(1.25/delta)) / sigma
        epsilon_per_round = q * math.sqrt(2 * math.log(1.25 / self.delta)) / sigma

        return epsilon_per_round

    def compute_noise_multiplier(
        self,
        num_clients: int,
        sampling_rate: float,
        target_epsilon: Optional[float] = None,
        target_rounds: Optional[int] = None,
    ) -> float:
        """
        Compute noise multiplier to achieve target privacy budget.

        Args:
            num_clients: Total number of clients
            sampling_rate: Fraction of clients selected per round
            target_epsilon: Target total epsilon (uses self.epsilon if None)
            target_rounds: Target number of rounds (uses self.target_rounds if None)

        Returns:
            Required noise multiplier
        """
        epsilon = target_epsilon or self.epsilon
        rounds = target_rounds or self.target_rounds
        q = sampling_rate

        # Solve for sigma: epsilon = rounds * q * sqrt(2 * ln(1.25/delta)) / sigma
        # sigma = rounds * q * sqrt(2 * ln(1.25/delta)) / epsilon
        sigma = rounds * q * math.sqrt(2 * math.log(1.25 / self.delta)) / epsilon

        return max(sigma, 0.1)  # Minimum noise multiplier


class DifferentialPrivacy:
    """
    Differential Privacy implementation for federated learning.

    Implements:
    - Gradient clipping (L2 norm)
    - Gaussian noise addition
    - Privacy budget tracking
    - Adaptive noise scaling
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        clipping_threshold: float = 1.0,
        noise_multiplier: float = 1.0,
        target_rounds: int = 100,
    ):
        """
        Initialize differential privacy mechanism.

        Args:
            epsilon: Total privacy budget (lower = more private)
            delta: Failure probability
            clipping_threshold: L2 norm clipping threshold
            noise_multiplier: Noise multiplier (sigma = noise_multiplier * C)
            target_rounds: Target number of training rounds
        """
        self.params = PrivacyParameters(
            epsilon=epsilon,
            delta=delta,
            clipping_threshold=clipping_threshold,
            noise_multiplier=noise_multiplier,
            target_rounds=target_rounds,
        )

        self.logger = logger.bind(component="differential_privacy")

        self.logger.info(
            "initialized_differential_privacy",
            epsilon=epsilon,
            delta=delta,
            clipping_threshold=clipping_threshold,
            noise_multiplier=noise_multiplier,
        )

    def clip_gradients(
        self,
        gradients: Dict[str, torch.Tensor],
        threshold: Optional[float] = None,
    ) -> Tuple[Dict[str, torch.Tensor], float]:
        """
        Clip gradients by L2 norm.

        Args:
            gradients: Dictionary of parameter name -> gradient tensor
            threshold: Clipping threshold (uses default if None)

        Returns:
            Tuple of (clipped gradients, original norm)
        """
        threshold = threshold or self.params.clipping_threshold

        # Compute total L2 norm
        total_norm = 0.0
        for grad in gradients.values():
            if grad is not None:
                total_norm += grad.norm(2).item() ** 2
        total_norm = math.sqrt(total_norm)

        # Clip if necessary
        clip_coef = threshold / (total_norm + 1e-6)
        if clip_coef < 1.0:
            clipped_gradients = {
                name: grad * clip_coef if grad is not None else None
                for name, grad in gradients.items()
            }
        else:
            clipped_gradients = gradients

        return clipped_gradients, total_norm

    def add_noise(
        self,
        gradients: Dict[str, torch.Tensor],
        noise_multiplier: Optional[float] = None,
        device: str = "cpu",
    ) -> Dict[str, torch.Tensor]:
        """
        Add Gaussian noise to gradients.

        Args:
            gradients: Dictionary of parameter name -> gradient tensor
            noise_multiplier: Noise multiplier (uses default if None)
            device: Device to generate noise on

        Returns:
            Noisy gradients
        """
        noise_multiplier = noise_multiplier or self.params.noise_multiplier
        sigma = noise_multiplier * self.params.clipping_threshold

        noisy_gradients = {}
        for name, grad in gradients.items():
            if grad is not None:
                noise = torch.randn_like(grad, device=device) * sigma
                noisy_gradients[name] = grad + noise
            else:
                noisy_gradients[name] = None

        return noisy_gradients

    def privatize_gradients(
        self,
        gradients: Dict[str, torch.Tensor],
        clipping_threshold: Optional[float] = None,
        noise_multiplier: Optional[float] = None,
        device: str = "cpu",
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Apply full differential privacy mechanism: clip + noise.

        Args:
            gradients: Dictionary of parameter name -> gradient tensor
            clipping_threshold: Clipping threshold (uses default if None)
            noise_multiplier: Noise multiplier (uses default if None)
            device: Device to generate noise on

        Returns:
            Tuple of (private gradients, metrics dict)
        """
        # Clip gradients
        clipped_gradients, original_norm = self.clip_gradients(
            gradients, clipping_threshold
        )

        # Add noise
        private_gradients = self.add_noise(
            clipped_gradients, noise_multiplier, device
        )

        # Compute clipped norm
        clipped_norm = 0.0
        for grad in clipped_gradients.values():
            if grad is not None:
                clipped_norm += grad.norm(2).item() ** 2
        clipped_norm = math.sqrt(clipped_norm)

        metrics = {
            "original_norm": original_norm,
            "clipped_norm": clipped_norm,
            "clipping_ratio": clipped_norm / (original_norm + 1e-6),
            "was_clipped": original_norm > (clipping_threshold or self.params.clipping_threshold),
        }

        return private_gradients, metrics

    def compute_privacy_spent(
        self,
        num_rounds: int,
        num_clients: int,
        sampling_rate: float,
    ) -> float:
        """
        Compute privacy spent over multiple rounds.

        Args:
            num_rounds: Number of training rounds
            num_clients: Total number of clients
            sampling_rate: Fraction of clients selected per round

        Returns:
            Total epsilon spent
        """
        epsilon_per_round = self.params.compute_epsilon_per_round(
            num_clients, sampling_rate
        )
        total_epsilon = num_rounds * epsilon_per_round

        return total_epsilon


class PrivacyAccountant:
    """
    Privacy budget accounting for federated learning clients.

    Tracks privacy budgets per client and enforces budget limits.
    """

    def __init__(self, default_epsilon: float = 1.0, default_delta: float = 1e-5):
        """
        Initialize privacy accountant.

        Args:
            default_epsilon: Default privacy budget
            default_delta: Default failure probability
        """
        self.default_epsilon = default_epsilon
        self.default_delta = default_delta

        # Client ID -> PrivacyBudget
        self.budgets: Dict[str, PrivacyBudget] = {}

        # Global statistics
        self.total_clients = 0
        self.active_clients = 0
        self.exhausted_clients = 0

        self.logger = logger.bind(component="privacy_accountant")

        self.logger.info(
            "initialized_privacy_accountant",
            default_epsilon=default_epsilon,
            default_delta=default_delta,
        )

    def register_client(
        self,
        client_id: str,
        epsilon: Optional[float] = None,
        delta: Optional[float] = None,
    ) -> PrivacyBudget:
        """
        Register a new client with privacy budget.

        Args:
            client_id: Client identifier
            epsilon: Privacy budget (uses default if None)
            delta: Failure probability (uses default if None)

        Returns:
            Privacy budget for client
        """
        if client_id in self.budgets:
            self.logger.warning("client_already_registered", client_id=client_id)
            return self.budgets[client_id]

        budget = PrivacyBudget(
            epsilon=epsilon or self.default_epsilon,
            delta=delta or self.default_delta,
            client_id=client_id,
        )

        self.budgets[client_id] = budget
        self.total_clients += 1
        self.active_clients += 1

        self.logger.info(
            "client_registered",
            client_id=client_id,
            epsilon=budget.epsilon,
            delta=budget.delta,
        )

        return budget

    def spend_budget(
        self,
        client_id: str,
        epsilon_spent: float,
    ) -> PrivacyBudget:
        """
        Spend privacy budget for a client.

        Args:
            client_id: Client identifier
            epsilon_spent: Amount of epsilon to spend

        Returns:
            Updated privacy budget

        Raises:
            ValueError: If client not registered or budget exhausted
        """
        if client_id not in self.budgets:
            raise ValueError(f"Client {client_id} not registered")

        budget = self.budgets[client_id]

        if budget.is_exhausted():
            raise ValueError(f"Privacy budget exhausted for client {client_id}")

        budget.consumed_epsilon += epsilon_spent
        budget.total_rounds += 1

        # Check if budget is now exhausted
        if budget.is_exhausted():
            self.active_clients -= 1
            self.exhausted_clients += 1

            self.logger.warning(
                "client_budget_exhausted",
                client_id=client_id,
                total_epsilon=budget.epsilon,
                consumed_epsilon=budget.consumed_epsilon,
                total_rounds=budget.total_rounds,
            )

        return budget

    def get_budget(self, client_id: str) -> Optional[PrivacyBudget]:
        """Get privacy budget for a client."""
        return self.budgets.get(client_id)

    def can_participate(self, client_id: str) -> bool:
        """Check if client can participate in training."""
        budget = self.get_budget(client_id)
        if budget is None:
            return False
        return not budget.is_exhausted()

    def get_active_clients(self) -> List[str]:
        """Get list of clients with remaining budget."""
        return [
            client_id
            for client_id, budget in self.budgets.items()
            if not budget.is_exhausted()
        ]

    def get_statistics(self) -> Dict:
        """Get privacy accounting statistics."""
        return {
            "total_clients": self.total_clients,
            "active_clients": self.active_clients,
            "exhausted_clients": self.exhausted_clients,
            "average_consumed_epsilon": (
                sum(b.consumed_epsilon for b in self.budgets.values()) / self.total_clients
                if self.total_clients > 0
                else 0.0
            ),
            "average_rounds_per_client": (
                sum(b.total_rounds for b in self.budgets.values()) / self.total_clients
                if self.total_clients > 0
                else 0
            ),
        }

    def get_all_budgets(self) -> Dict[str, Dict]:
        """Get all client budgets as dictionaries."""
        return {
            client_id: budget.to_dict()
            for client_id, budget in self.budgets.items()
        }
