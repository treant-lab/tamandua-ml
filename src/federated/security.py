"""
Attack Detection and Defense for Federated Learning

Implements defense mechanisms against:
- Model poisoning attacks
- Backdoor attacks
- Byzantine clients
- Gradient inversion attacks
- Free-rider attacks

References:
- Bagdasaryan et al. (2020): Backdoor Attacks Against Federated Learning
- Fung et al. (2018): Mitigating Sybils in Federated Learning Poisoning
- Sun et al. (2019): Can You Really Backdoor Federated Learning?
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import math
import torch
import numpy as np
import structlog

logger = structlog.get_logger()


@dataclass
class ClientReputation:
    """Reputation tracking for federated learning clients."""

    client_id: str
    reputation_score: float = 1.0  # 0.0 (malicious) to 1.0 (trusted)
    total_rounds: int = 0
    successful_rounds: int = 0
    rejected_rounds: int = 0
    anomaly_count: int = 0

    # Performance metrics
    average_loss: float = 0.0
    average_accuracy: float = 0.0

    # History
    loss_history: List[float] = field(default_factory=list)
    accuracy_history: List[float] = field(default_factory=list)
    anomaly_history: List[str] = field(default_factory=list)

    # Timestamps
    first_seen: datetime = field(default_factory=datetime.utcnow)
    last_seen: datetime = field(default_factory=datetime.utcnow)

    def update_performance(self, loss: float, accuracy: Optional[float] = None):
        """Update performance metrics."""
        self.loss_history.append(loss)
        if accuracy is not None:
            self.accuracy_history.append(accuracy)

        # Compute moving averages (last 10 rounds)
        recent_losses = self.loss_history[-10:]
        self.average_loss = sum(recent_losses) / len(recent_losses)

        if self.accuracy_history:
            recent_accuracies = self.accuracy_history[-10:]
            self.average_accuracy = sum(recent_accuracies) / len(recent_accuracies)

    def record_anomaly(self, anomaly_type: str):
        """Record anomaly detection."""
        self.anomaly_count += 1
        self.anomaly_history.append(f"{datetime.utcnow().isoformat()}: {anomaly_type}")

        # Decay reputation
        self.reputation_score *= 0.9

    def record_success(self):
        """Record successful round."""
        self.successful_rounds += 1
        self.last_seen = datetime.utcnow()

        # Slowly increase reputation
        self.reputation_score = min(1.0, self.reputation_score + 0.01)

    def record_rejection(self):
        """Record rejected update."""
        self.rejected_rounds += 1
        self.last_seen = datetime.utcnow()

        # Decay reputation
        self.reputation_score *= 0.95

    def is_trusted(self, threshold: float = 0.5) -> bool:
        """Check if client is trusted."""
        return self.reputation_score >= threshold

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "client_id": self.client_id,
            "reputation_score": self.reputation_score,
            "total_rounds": self.total_rounds,
            "successful_rounds": self.successful_rounds,
            "rejected_rounds": self.rejected_rounds,
            "anomaly_count": self.anomaly_count,
            "average_loss": self.average_loss,
            "average_accuracy": self.average_accuracy,
            "first_seen": self.first_seen.isoformat(),
            "last_seen": self.last_seen.isoformat(),
        }


@dataclass
class AttackDetectionConfig:
    """Configuration for attack detection."""

    # Gradient norm thresholds
    max_gradient_norm: float = 10.0  # Maximum acceptable gradient norm
    gradient_norm_stddev_threshold: float = 3.0  # Stddev threshold for outliers

    # Loss-based detection
    max_loss_increase: float = 2.0  # Maximum acceptable loss increase
    loss_stddev_threshold: float = 3.0  # Stddev threshold for loss outliers

    # Cosine similarity detection
    min_cosine_similarity: float = -0.5  # Minimum cosine similarity to median

    # Weight divergence detection
    max_weight_divergence: float = 5.0  # Maximum L2 distance from global model

    # Reputation thresholds
    min_reputation: float = 0.3  # Minimum reputation to participate
    reputation_decay_rate: float = 0.9  # Decay rate for anomalies

    # Free-rider detection
    min_gradient_norm: float = 1e-6  # Minimum gradient norm (detect zero updates)


class AttackDetector:
    """
    Attack detection and defense for federated learning.

    Implements multiple detection strategies and maintains
    client reputation scores.
    """

    def __init__(self, config: Optional[AttackDetectionConfig] = None):
        """
        Initialize attack detector.

        Args:
            config: Attack detection configuration
        """
        self.config = config or AttackDetectionConfig()

        # Client reputation tracking
        self.reputations: Dict[str, ClientReputation] = {}

        # Global statistics
        self.global_gradient_norms: List[float] = []
        self.global_losses: List[float] = []

        self.logger = logger.bind(component="attack_detector")

        self.logger.info(
            "initialized_attack_detector",
            max_gradient_norm=self.config.max_gradient_norm,
            max_loss_increase=self.config.max_loss_increase,
        )

    def detect_attacks(
        self,
        client_id: str,
        parameters: Dict[str, torch.Tensor],
        loss: float,
        accuracy: Optional[float],
        global_parameters: Dict[str, torch.Tensor],
        round_number: int,
    ) -> Tuple[bool, List[str]]:
        """
        Detect potential attacks in client update.

        Args:
            client_id: Client identifier
            parameters: Client parameters
            loss: Client loss
            accuracy: Client accuracy (optional)
            global_parameters: Current global model parameters
            round_number: Current round number

        Returns:
            Tuple of (is_malicious, list of detected attacks)
        """
        attacks_detected = []

        # Get or create reputation
        if client_id not in self.reputations:
            self.reputations[client_id] = ClientReputation(client_id=client_id)
        reputation = self.reputations[client_id]

        # 1. Gradient norm check
        gradient_norm = self._compute_gradient_norm(parameters)
        if gradient_norm > self.config.max_gradient_norm:
            attacks_detected.append("excessive_gradient_norm")
            self.logger.warning(
                "excessive_gradient_norm_detected",
                client_id=client_id,
                gradient_norm=gradient_norm,
                threshold=self.config.max_gradient_norm,
            )

        # 2. Gradient norm outlier detection
        if len(self.global_gradient_norms) > 0:
            mean_norm = np.mean(self.global_gradient_norms)
            std_norm = np.std(self.global_gradient_norms)
            if std_norm > 0:
                z_score = (gradient_norm - mean_norm) / std_norm
                if abs(z_score) > self.config.gradient_norm_stddev_threshold:
                    attacks_detected.append("gradient_norm_outlier")
                    self.logger.warning(
                        "gradient_norm_outlier_detected",
                        client_id=client_id,
                        z_score=z_score,
                        threshold=self.config.gradient_norm_stddev_threshold,
                    )

        # 3. Free-rider detection (zero or near-zero gradients)
        if gradient_norm < self.config.min_gradient_norm:
            attacks_detected.append("free_rider")
            self.logger.warning(
                "free_rider_detected",
                client_id=client_id,
                gradient_norm=gradient_norm,
            )

        # 4. Loss-based detection
        if len(reputation.loss_history) > 0:
            avg_loss = reputation.average_loss
            if loss > avg_loss * self.config.max_loss_increase:
                attacks_detected.append("excessive_loss_increase")
                self.logger.warning(
                    "excessive_loss_increase_detected",
                    client_id=client_id,
                    loss=loss,
                    average_loss=avg_loss,
                )

        # 5. Loss outlier detection
        if len(self.global_losses) > 0:
            mean_loss = np.mean(self.global_losses)
            std_loss = np.std(self.global_losses)
            if std_loss > 0:
                z_score = (loss - mean_loss) / std_loss
                if abs(z_score) > self.config.loss_stddev_threshold:
                    attacks_detected.append("loss_outlier")
                    self.logger.warning(
                        "loss_outlier_detected",
                        client_id=client_id,
                        z_score=z_score,
                    )

        # 6. Weight divergence check
        divergence = self._compute_weight_divergence(parameters, global_parameters)
        if divergence > self.config.max_weight_divergence:
            attacks_detected.append("excessive_weight_divergence")
            self.logger.warning(
                "excessive_weight_divergence_detected",
                client_id=client_id,
                divergence=divergence,
                threshold=self.config.max_weight_divergence,
            )

        # Update reputation
        reputation.total_rounds += 1
        reputation.update_performance(loss, accuracy)

        if attacks_detected:
            for attack in attacks_detected:
                reputation.record_anomaly(attack)
            reputation.record_rejection()
            is_malicious = True
        else:
            reputation.record_success()
            is_malicious = False

        # Update global statistics
        if not is_malicious:
            self.global_gradient_norms.append(gradient_norm)
            self.global_losses.append(loss)

            # Keep only recent history (last 100 rounds)
            self.global_gradient_norms = self.global_gradient_norms[-100:]
            self.global_losses = self.global_losses[-100:]

        return is_malicious, attacks_detected

    def detect_backdoor(
        self,
        parameters: Dict[str, torch.Tensor],
        global_parameters: Dict[str, torch.Tensor],
        other_client_parameters: List[Dict[str, torch.Tensor]],
    ) -> Tuple[bool, float]:
        """
        Detect backdoor attacks using cosine similarity.

        Backdoor attacks typically result in updates with low
        cosine similarity to benign updates.

        Args:
            parameters: Client parameters to check
            global_parameters: Current global model parameters
            other_client_parameters: Parameters from other clients

        Returns:
            Tuple of (is_backdoor, cosine_similarity)
        """
        if not other_client_parameters:
            return False, 1.0

        # Compute update direction (parameters - global_parameters)
        update = self._compute_update(parameters, global_parameters)

        # Compute median update from other clients
        other_updates = [
            self._compute_update(p, global_parameters)
            for p in other_client_parameters
        ]
        median_update = self._compute_median_update(other_updates)

        # Compute cosine similarity
        cosine_sim = self._compute_cosine_similarity(update, median_update)

        is_backdoor = cosine_sim < self.config.min_cosine_similarity

        if is_backdoor:
            self.logger.warning(
                "backdoor_attack_detected",
                cosine_similarity=cosine_sim,
                threshold=self.config.min_cosine_similarity,
            )

        return is_backdoor, cosine_sim

    def filter_malicious_clients(
        self,
        client_ids: List[str],
    ) -> Tuple[List[str], List[str]]:
        """
        Filter out malicious clients based on reputation.

        Args:
            client_ids: List of client IDs to filter

        Returns:
            Tuple of (trusted clients, malicious clients)
        """
        trusted = []
        malicious = []

        for client_id in client_ids:
            reputation = self.reputations.get(client_id)

            if reputation is None:
                # New client - give benefit of doubt
                trusted.append(client_id)
            elif reputation.is_trusted(self.config.min_reputation):
                trusted.append(client_id)
            else:
                malicious.append(client_id)

        if malicious:
            self.logger.warning(
                "malicious_clients_filtered",
                num_malicious=len(malicious),
                malicious_clients=malicious,
            )

        return trusted, malicious

    def get_reputation(self, client_id: str) -> Optional[ClientReputation]:
        """Get reputation for a client."""
        return self.reputations.get(client_id)

    def get_all_reputations(self) -> Dict[str, Dict]:
        """Get all client reputations as dictionaries."""
        return {
            client_id: rep.to_dict()
            for client_id, rep in self.reputations.items()
        }

    def get_statistics(self) -> Dict:
        """Get attack detection statistics."""
        total_clients = len(self.reputations)
        if total_clients == 0:
            return {
                "total_clients": 0,
                "trusted_clients": 0,
                "malicious_clients": 0,
                "average_reputation": 0.0,
                "total_anomalies": 0,
            }

        trusted_clients = sum(
            1 for r in self.reputations.values()
            if r.is_trusted(self.config.min_reputation)
        )
        malicious_clients = total_clients - trusted_clients

        return {
            "total_clients": total_clients,
            "trusted_clients": trusted_clients,
            "malicious_clients": malicious_clients,
            "average_reputation": np.mean([r.reputation_score for r in self.reputations.values()]),
            "total_anomalies": sum(r.anomaly_count for r in self.reputations.values()),
        }

    # Helper methods

    def _compute_gradient_norm(self, parameters: Dict[str, torch.Tensor]) -> float:
        """Compute L2 norm of parameters."""
        total_norm = 0.0
        for param in parameters.values():
            if param is not None:
                total_norm += param.norm(2).item() ** 2
        return math.sqrt(total_norm)

    def _compute_weight_divergence(
        self,
        parameters: Dict[str, torch.Tensor],
        global_parameters: Dict[str, torch.Tensor],
    ) -> float:
        """Compute L2 distance between parameters and global model."""
        total_divergence = 0.0
        for name, param in parameters.items():
            if param is not None and name in global_parameters:
                global_param = global_parameters[name]
                divergence = (param - global_param).norm(2).item() ** 2
                total_divergence += divergence
        return math.sqrt(total_divergence)

    def _compute_update(
        self,
        parameters: Dict[str, torch.Tensor],
        global_parameters: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute update vector (parameters - global_parameters)."""
        updates = []
        for name in sorted(parameters.keys()):
            if name in global_parameters:
                update = parameters[name] - global_parameters[name]
                updates.append(update.flatten())
        return torch.cat(updates)

    def _compute_median_update(
        self,
        updates: List[torch.Tensor],
    ) -> torch.Tensor:
        """Compute coordinate-wise median of updates."""
        stacked = torch.stack(updates)
        return torch.median(stacked, dim=0)[0]

    def _compute_cosine_similarity(
        self,
        vec1: torch.Tensor,
        vec2: torch.Tensor,
    ) -> float:
        """Compute cosine similarity between two vectors."""
        dot_product = torch.dot(vec1, vec2).item()
        norm1 = torch.norm(vec1, p=2).item()
        norm2 = torch.norm(vec2, p=2).item()

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)
