"""
Secure Aggregation for Federated Learning

Implements Byzantine-robust aggregation methods with optional
homomorphic encryption and secure multi-party computation.

Aggregation Methods:
- FedAvg: Standard federated averaging
- Krum: Byzantine-robust aggregation
- Trimmed Mean: Remove outliers before averaging
- Median: Coordinate-wise median
- Geometric Median: Robust to Byzantine attacks

References:
- McMahan et al. (2017): Communication-Efficient Learning of Deep Networks from Decentralized Data
- Blanchard et al. (2017): Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent
- Yin et al. (2018): Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates
"""

from enum import Enum
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import math
import torch
import numpy as np
import structlog

logger = structlog.get_logger()


class AggregationMethod(str, Enum):
    """Aggregation methods for federated learning."""

    FEDAVG = "fedavg"  # Standard weighted averaging
    KRUM = "krum"  # Byzantine-robust (select single update)
    MULTI_KRUM = "multi_krum"  # Select top-k updates
    TRIMMED_MEAN = "trimmed_mean"  # Remove outliers, then average
    MEDIAN = "median"  # Coordinate-wise median
    GEOMETRIC_MEDIAN = "geometric_median"  # L2-based robust aggregator


@dataclass
class AggregationConfig:
    """Configuration for secure aggregation."""

    method: AggregationMethod = AggregationMethod.FEDAVG
    min_clients: int = 10  # Minimum clients for aggregation
    byzantine_tolerance: int = 2  # Number of Byzantine clients to tolerate

    # Trimmed mean parameters
    trim_ratio: float = 0.1  # Fraction to trim from each end (0.0 - 0.5)

    # Krum parameters
    krum_k: int = 5  # Number of updates to select (multi-krum)

    # Geometric median parameters
    geomed_maxiter: int = 10  # Max iterations for geometric median
    geomed_eps: float = 1e-5  # Convergence threshold

    def __post_init__(self):
        """Validate configuration."""
        if self.min_clients < 1:
            raise ValueError(f"min_clients must be >= 1, got {self.min_clients}")
        if self.byzantine_tolerance < 0:
            raise ValueError(f"byzantine_tolerance must be >= 0, got {self.byzantine_tolerance}")
        if not 0.0 <= self.trim_ratio < 0.5:
            raise ValueError(f"trim_ratio must be in [0.0, 0.5), got {self.trim_ratio}")


@dataclass
class ClientUpdate:
    """Client model update with metadata."""

    client_id: str
    parameters: Dict[str, torch.Tensor]
    num_samples: int
    loss: float
    accuracy: Optional[float] = None
    round_number: int = 0


class SecureAggregator:
    """
    Secure aggregation with Byzantine-robust methods.

    Supports multiple aggregation strategies and optional
    secure multi-party computation (placeholder for full SMPC).
    """

    def __init__(self, config: Optional[AggregationConfig] = None):
        """
        Initialize secure aggregator.

        Args:
            config: Aggregation configuration
        """
        self.config = config or AggregationConfig()
        self.logger = logger.bind(component="secure_aggregator")

        self.logger.info(
            "initialized_secure_aggregator",
            method=self.config.method,
            min_clients=self.config.min_clients,
            byzantine_tolerance=self.config.byzantine_tolerance,
        )

    def aggregate(
        self,
        client_updates: List[ClientUpdate],
        method: Optional[AggregationMethod] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Aggregate client updates into global model.

        Args:
            client_updates: List of client updates
            method: Aggregation method (uses config default if None)

        Returns:
            Tuple of (aggregated parameters, metrics dict)

        Raises:
            ValueError: If insufficient clients or invalid method
        """
        if len(client_updates) < self.config.min_clients:
            raise ValueError(
                f"Insufficient clients: {len(client_updates)} < {self.config.min_clients}"
            )

        method = method or self.config.method

        self.logger.info(
            "aggregating_updates",
            num_clients=len(client_updates),
            method=method,
        )

        # Dispatch to appropriate aggregation method
        if method == AggregationMethod.FEDAVG:
            aggregated, metrics = self._fedavg(client_updates)
        elif method == AggregationMethod.KRUM:
            aggregated, metrics = self._krum(client_updates, k=1)
        elif method == AggregationMethod.MULTI_KRUM:
            aggregated, metrics = self._krum(client_updates, k=self.config.krum_k)
        elif method == AggregationMethod.TRIMMED_MEAN:
            aggregated, metrics = self._trimmed_mean(client_updates)
        elif method == AggregationMethod.MEDIAN:
            aggregated, metrics = self._median(client_updates)
        elif method == AggregationMethod.GEOMETRIC_MEDIAN:
            aggregated, metrics = self._geometric_median(client_updates)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        metrics["method"] = method
        metrics["num_clients"] = len(client_updates)

        return aggregated, metrics

    def _fedavg(
        self,
        client_updates: List[ClientUpdate],
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        FedAvg: Weighted average by number of samples.

        Args:
            client_updates: List of client updates

        Returns:
            Tuple of (aggregated parameters, metrics dict)
        """
        total_samples = sum(update.num_samples for update in client_updates)

        # Get parameter names from first client
        param_names = list(client_updates[0].parameters.keys())

        aggregated = {}
        for param_name in param_names:
            # Weighted sum
            weighted_sum = None
            for update in client_updates:
                weight = update.num_samples / total_samples
                param = update.parameters[param_name]

                if weighted_sum is None:
                    weighted_sum = param * weight
                else:
                    weighted_sum += param * weight

            aggregated[param_name] = weighted_sum

        metrics = {
            "total_samples": total_samples,
            "average_loss": sum(u.loss * u.num_samples for u in client_updates) / total_samples,
        }

        return aggregated, metrics

    def _krum(
        self,
        client_updates: List[ClientUpdate],
        k: int = 1,
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Krum/Multi-Krum: Select k updates with smallest distance sum.

        Args:
            client_updates: List of client updates
            k: Number of updates to select

        Returns:
            Tuple of (aggregated parameters, metrics dict)
        """
        n = len(client_updates)
        f = self.config.byzantine_tolerance

        if n < 2 * f + 3:
            self.logger.warning(
                "krum_insufficient_clients",
                num_clients=n,
                byzantine_tolerance=f,
                required=2 * f + 3,
            )

        # Flatten all parameters into vectors
        vectors = []
        for update in client_updates:
            flat = torch.cat([p.flatten() for p in update.parameters.values()])
            vectors.append(flat)

        # Compute pairwise distances
        distances = torch.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                dist = torch.norm(vectors[i] - vectors[j], p=2).item()
                distances[i, j] = dist
                distances[j, i] = dist

        # For each client, compute sum of distances to n-f-2 closest clients
        scores = []
        for i in range(n):
            # Sort distances for this client
            sorted_dists = torch.sort(distances[i])[0]
            # Sum of n-f-2 smallest distances (excluding self at index 0)
            score = torch.sum(sorted_dists[1 : n - f - 1]).item()
            scores.append((score, i))

        # Select k updates with smallest scores
        scores.sort()
        selected_indices = [idx for _, idx in scores[:k]]

        self.logger.info(
            "krum_selected_clients",
            k=k,
            selected_clients=[client_updates[i].client_id for i in selected_indices],
        )

        # Average selected updates
        selected_updates = [client_updates[i] for i in selected_indices]
        aggregated, avg_metrics = self._fedavg(selected_updates)

        metrics = {
            **avg_metrics,
            "selected_indices": selected_indices,
            "krum_scores": [score for score, _ in scores],
        }

        return aggregated, metrics

    def _trimmed_mean(
        self,
        client_updates: List[ClientUpdate],
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Trimmed Mean: Remove outliers from each coordinate, then average.

        Args:
            client_updates: List of client updates

        Returns:
            Tuple of (aggregated parameters, metrics dict)
        """
        n = len(client_updates)
        trim_count = int(n * self.config.trim_ratio)

        if trim_count * 2 >= n:
            self.logger.warning(
                "trimmed_mean_excessive_trimming",
                trim_count=trim_count,
                num_clients=n,
            )

        param_names = list(client_updates[0].parameters.keys())
        aggregated = {}

        for param_name in param_names:
            # Stack parameters from all clients
            stacked = torch.stack([u.parameters[param_name] for u in client_updates])

            # Sort along client dimension
            sorted_params, _ = torch.sort(stacked, dim=0)

            # Remove top and bottom trim_count
            if trim_count > 0:
                trimmed = sorted_params[trim_count : n - trim_count]
            else:
                trimmed = sorted_params

            # Average
            aggregated[param_name] = torch.mean(trimmed, dim=0)

        metrics = {
            "trim_count": trim_count,
            "effective_clients": n - 2 * trim_count,
        }

        return aggregated, metrics

    def _median(
        self,
        client_updates: List[ClientUpdate],
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Coordinate-wise Median: Robust to outliers.

        Args:
            client_updates: List of client updates

        Returns:
            Tuple of (aggregated parameters, metrics dict)
        """
        param_names = list(client_updates[0].parameters.keys())
        aggregated = {}

        for param_name in param_names:
            # Stack parameters from all clients
            stacked = torch.stack([u.parameters[param_name] for u in client_updates])

            # Compute median along client dimension
            aggregated[param_name] = torch.median(stacked, dim=0)[0]

        metrics = {}

        return aggregated, metrics

    def _geometric_median(
        self,
        client_updates: List[ClientUpdate],
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        """
        Geometric Median: Minimize sum of L2 distances (Weiszfeld's algorithm).

        More robust than coordinate-wise median for high-dimensional data.

        Args:
            client_updates: List of client updates

        Returns:
            Tuple of (aggregated parameters, metrics dict)
        """
        # Start with coordinate-wise median
        current, _ = self._median(client_updates)

        # Weiszfeld's algorithm
        for iteration in range(self.config.geomed_maxiter):
            # Flatten current estimate
            current_flat = torch.cat([p.flatten() for p in current.values()])

            # Compute weights (inverse distances)
            weights = []
            vectors = []
            for update in client_updates:
                flat = torch.cat([p.flatten() for p in update.parameters.values()])
                vectors.append(flat)

                dist = torch.norm(current_flat - flat, p=2).item()
                weight = 1.0 / (dist + 1e-6)
                weights.append(weight)

            # Normalize weights
            total_weight = sum(weights)
            weights = [w / total_weight for w in weights]

            # Weighted average
            new_flat = sum(w * v for w, v in zip(weights, vectors))

            # Reshape back to parameter dict
            new_params = {}
            offset = 0
            for param_name, param in current.items():
                numel = param.numel()
                new_params[param_name] = new_flat[offset : offset + numel].reshape(param.shape)
                offset += numel

            # Check convergence
            change = torch.norm(new_flat - current_flat, p=2).item()
            if change < self.config.geomed_eps:
                self.logger.debug(
                    "geometric_median_converged",
                    iteration=iteration,
                    change=change,
                )
                break

            current = new_params

        metrics = {
            "iterations": iteration + 1,
            "converged": change < self.config.geomed_eps,
        }

        return current, metrics

    def validate_updates(
        self,
        client_updates: List[ClientUpdate],
    ) -> Tuple[List[ClientUpdate], List[str]]:
        """
        Validate client updates and filter invalid ones.

        Args:
            client_updates: List of client updates

        Returns:
            Tuple of (valid updates, list of rejection reasons)
        """
        valid_updates = []
        rejections = []

        if not client_updates:
            return valid_updates, ["no_updates"]

        # Get reference parameter structure from first update
        reference = client_updates[0]
        reference_keys = set(reference.parameters.keys())

        for update in client_updates:
            # Check parameter keys match
            if set(update.parameters.keys()) != reference_keys:
                rejections.append(f"{update.client_id}: parameter_mismatch")
                continue

            # Check parameter shapes match
            shapes_match = all(
                update.parameters[k].shape == reference.parameters[k].shape
                for k in reference_keys
            )
            if not shapes_match:
                rejections.append(f"{update.client_id}: shape_mismatch")
                continue

            # Check for NaN or Inf
            has_nan = any(
                torch.isnan(p).any() or torch.isinf(p).any()
                for p in update.parameters.values()
            )
            if has_nan:
                rejections.append(f"{update.client_id}: nan_or_inf")
                continue

            # Check num_samples is positive
            if update.num_samples <= 0:
                rejections.append(f"{update.client_id}: invalid_num_samples")
                continue

            valid_updates.append(update)

        if rejections:
            self.logger.warning(
                "updates_rejected",
                num_rejected=len(rejections),
                num_valid=len(valid_updates),
                rejections=rejections,
            )

        return valid_updates, rejections
