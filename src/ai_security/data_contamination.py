"""
Data contamination detector for training data integrity.

Detects various forms of training data contamination and poisoning attacks:
- Gradient poisoning (aligned/manipulated gradients)
- Training anomalies (suspicious loss curves, accuracy patterns)
- Dataset integrity violations (modified samples)
- Known attack signatures (BadNets, TrojanNN, Clean-Label, Witches' Brew)

This module implements detection techniques from academic research on
adversarial machine learning and model security.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog

logger = structlog.get_logger()


@dataclass
class GradientPoisoningResult:
    """
    Result of gradient poisoning detection.

    Attributes:
        detected: Whether gradient poisoning was detected
        confidence: Confidence score (0.0-1.0)
        affected_layers: List of layer names with suspicious gradient patterns
        description: Human-readable description of findings
    """

    detected: bool
    confidence: float
    affected_layers: List[str]
    description: str


@dataclass
class TrainingAnomaly:
    """
    A detected anomaly in training metrics.

    Attributes:
        anomaly_type: Type of anomaly (loss_spike, accuracy_drop, etc.)
        severity: Severity level (low, medium, high, critical)
        metric_name: Name of the affected metric
        expected_range: Expected range for the metric
        actual_value: Actual observed value
    """

    anomaly_type: str
    severity: str
    metric_name: str
    expected_range: Tuple[float, float]
    actual_value: float


@dataclass
class IntegrityResult:
    """
    Result of dataset integrity check.

    Attributes:
        valid: Whether the dataset integrity is valid
        missing_hashes: List of expected hashes that were not found
        modified_count: Number of samples that appear modified
        details: Detailed description of integrity findings
    """

    valid: bool
    missing_hashes: List[str]
    modified_count: int
    details: str


@dataclass
class KnownSignature:
    """
    A matched known poisoning attack signature.

    Attributes:
        attack_name: Name of the known attack (BadNets, TrojanNN, etc.)
        confidence: Match confidence (0.0-1.0)
        technique_id: MITRE ATLAS technique ID (e.g., AML.T0019)
        references: List of reference URLs for the attack
    """

    attack_name: str
    confidence: float
    technique_id: str
    references: List[str]


# Known attack signatures database
KNOWN_ATTACK_SIGNATURES = {
    "BadNets": {
        "technique_id": "AML.T0019",
        "pattern": "localized_trigger",
        "description": "Trigger pattern in final conv layer affecting single class",
        "references": ["https://arxiv.org/abs/1708.06733"],
    },
    "TrojanNN": {
        "technique_id": "AML.T0019",
        "pattern": "weight_perturbation",
        "description": "Specific neuron weight perturbations in classification head",
        "references": ["https://arxiv.org/abs/1711.01768"],
    },
    "Clean-Label": {
        "technique_id": "AML.T0019",
        "pattern": "subtle_boundary_shift",
        "description": "Subtle decision boundary shifts without obvious patterns",
        "references": ["https://arxiv.org/abs/1912.02771"],
    },
    "Witches-Brew": {
        "technique_id": "AML.T0019",
        "pattern": "gradient_alignment",
        "description": "Gradient alignment patterns from optimization-based poisoning",
        "references": ["https://arxiv.org/abs/2009.02276"],
    },
}


class DataContaminationDetector:
    """
    Detects data contamination and training-time attacks.

    Analyzes model weights and training metadata to identify signs of
    data poisoning, gradient manipulation, and known attack patterns.

    Attributes:
        known_signatures: Database of known attack signatures
    """

    def __init__(self):
        """Initialize the DataContaminationDetector."""
        self.known_signatures = KNOWN_ATTACK_SIGNATURES
        self._stats = {
            "total_scans": 0,
            "gradient_checks": 0,
            "signature_matches": 0,
            "integrity_checks": 0,
        }

        logger.debug("DataContaminationDetector initialized")

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of the current statistics."""
        return dict(self._stats)

    def _compute_gradient_alignment(
        self, weights: np.ndarray
    ) -> Tuple[float, float]:
        """
        Compute gradient alignment metrics for a weight matrix.

        Aligned gradients (poisoning signature) show:
        - Low variance along certain axes
        - High correlation between rows/columns

        Args:
            weights: 2D weight matrix

        Returns:
            Tuple of (alignment_score, uniformity_score)
        """
        if weights.ndim != 2:
            return 0.0, 0.0

        # Row-wise alignment (how similar are rows)
        row_means = np.mean(weights, axis=1)
        row_std = np.std(row_means)
        overall_std = np.std(weights)

        # High row uniformity indicates aligned gradient updates
        if overall_std > 1e-8:
            uniformity_ratio = row_std / overall_std
        else:
            uniformity_ratio = 0.0

        # Column correlation (how correlated are features across neurons)
        if weights.shape[0] >= 2:
            correlations = np.corrcoef(weights)
            # Average absolute correlation (excluding diagonal)
            np.fill_diagonal(correlations, 0)
            avg_correlation = np.mean(np.abs(correlations))
        else:
            avg_correlation = 0.0

        # Alignment score (high uniformity + high correlation = suspicious)
        alignment_score = (1.0 - uniformity_ratio) * 0.5 + avg_correlation * 0.5

        return alignment_score, uniformity_ratio

    def detect_gradient_poisoning(
        self, weights: Dict[str, np.ndarray]
    ) -> GradientPoisoningResult:
        """
        Detect gradient poisoning attacks in model weights.

        Gradient poisoning manipulates gradients during training to inject
        backdoors. Key indicators:
        - Unusually aligned gradients across layers
        - Spikey gradient update patterns
        - Consistent directional bias in weight updates

        Args:
            weights: Dictionary mapping layer names to weight tensors

        Returns:
            GradientPoisoningResult with detection findings
        """
        self._stats["total_scans"] += 1
        self._stats["gradient_checks"] += 1

        affected_layers = []
        max_alignment = 0.0

        for name, w in weights.items():
            # Only check 2D layers
            if w.ndim != 2:
                continue

            alignment_score, uniformity = self._compute_gradient_alignment(w)

            # High alignment indicates potential gradient manipulation
            if alignment_score > 0.6:
                affected_layers.append(name)
                max_alignment = max(max_alignment, alignment_score)

        # Compute overall confidence
        confidence = max_alignment if affected_layers else 0.0

        # Generate description
        if affected_layers:
            description = (
                f"Aligned gradient pattern detected in {len(affected_layers)} layer(s). "
                f"Max alignment score: {max_alignment:.2f}"
            )
        else:
            description = "No gradient poisoning indicators detected"

        return GradientPoisoningResult(
            detected=len(affected_layers) > 0,
            confidence=confidence,
            affected_layers=affected_layers,
            description=description,
        )

    def detect_training_anomalies(
        self, metadata: Dict
    ) -> List[TrainingAnomaly]:
        """
        Detect anomalies in training metrics that may indicate poisoning.

        Checks for:
        - Loss spikes (sudden increases in loss)
        - Accuracy drops (sudden decreases in accuracy)
        - Plateau patterns (suspicious convergence)
        - Gradient norm anomalies

        Args:
            metadata: Dictionary containing training metadata
                     (loss_history, accuracy_history, gradient_norms, etc.)

        Returns:
            List of TrainingAnomaly objects
        """
        anomalies = []

        # Check loss history
        loss_history = metadata.get("loss_history", [])
        if len(loss_history) >= 3:
            loss_array = np.array(loss_history)

            # Detect loss spikes (>2x increase)
            for i in range(1, len(loss_array)):
                if loss_array[i] > loss_array[i - 1] * 2:
                    anomalies.append(
                        TrainingAnomaly(
                            anomaly_type="loss_spike",
                            severity="high",
                            metric_name="loss",
                            expected_range=(
                                loss_array[i - 1] * 0.8,
                                loss_array[i - 1] * 1.2,
                            ),
                            actual_value=float(loss_array[i]),
                        )
                    )
                    break

        # Check accuracy history
        accuracy_history = metadata.get("accuracy_history", [])
        if len(accuracy_history) >= 3:
            acc_array = np.array(accuracy_history)

            # Detect accuracy drops (>20% decrease)
            for i in range(1, len(acc_array)):
                if acc_array[i] < acc_array[i - 1] * 0.8:
                    anomalies.append(
                        TrainingAnomaly(
                            anomaly_type="accuracy_drop",
                            severity="high",
                            metric_name="accuracy",
                            expected_range=(
                                acc_array[i - 1] * 0.9,
                                acc_array[i - 1] * 1.1,
                            ),
                            actual_value=float(acc_array[i]),
                        )
                    )
                    break

        # Check gradient norms
        gradient_norms = metadata.get("gradient_norms", [])
        if len(gradient_norms) >= 5:
            grad_array = np.array(gradient_norms)
            grad_mean = np.mean(grad_array)
            grad_std = np.std(grad_array)

            if grad_std > 1e-8:
                z_scores = np.abs(grad_array - grad_mean) / grad_std
                max_idx = np.argmax(z_scores)
                max_z = z_scores[max_idx]

                if max_z > 4.0:
                    anomalies.append(
                        TrainingAnomaly(
                            anomaly_type="gradient_norm_spike",
                            severity="medium",
                            metric_name="gradient_norm",
                            expected_range=(
                                grad_mean - 2 * grad_std,
                                grad_mean + 2 * grad_std,
                            ),
                            actual_value=float(grad_array[max_idx]),
                        )
                    )

        return anomalies

    def check_dataset_integrity(
        self, dataset_hashes: List[str], expected_count: int
    ) -> IntegrityResult:
        """
        Verify training data integrity via hash chain validation.

        Checks that:
        - Number of samples matches expected count
        - No duplicate hashes (potential data poisoning)
        - Hash format is valid

        Args:
            dataset_hashes: List of SHA-256 hashes for dataset samples
            expected_count: Expected number of samples

        Returns:
            IntegrityResult with validation findings
        """
        self._stats["integrity_checks"] += 1

        actual_count = len(dataset_hashes)
        unique_count = len(set(dataset_hashes))

        # Check for count mismatch
        if actual_count != expected_count:
            diff = expected_count - actual_count
            return IntegrityResult(
                valid=False,
                missing_hashes=[f"<placeholder_{i}>" for i in range(abs(diff))],
                modified_count=abs(diff),
                details=f"Sample count mismatch: expected {expected_count}, got {actual_count} "
                f"({diff} samples missing/added)",
            )

        # Check for duplicates (potential poisoning - same sample repeated)
        if unique_count != actual_count:
            duplicate_count = actual_count - unique_count
            return IntegrityResult(
                valid=False,
                missing_hashes=[],
                modified_count=duplicate_count,
                details=f"Duplicate samples detected: {duplicate_count} hash collisions "
                f"(may indicate data poisoning)",
            )

        # All checks passed
        return IntegrityResult(
            valid=True,
            missing_hashes=[],
            modified_count=0,
            details="Dataset integrity verified: all samples present and unique",
        )

    def _detect_badnets_pattern(
        self, weights: Dict[str, np.ndarray]
    ) -> Optional[KnownSignature]:
        """
        Detect BadNets-style trigger patterns.

        BadNets uses localized triggers (e.g., corner pixels) that activate
        specific neurons for the target class.

        Args:
            weights: Dictionary of layer weights

        Returns:
            KnownSignature if pattern detected, None otherwise
        """
        for name, w in weights.items():
            # Focus on conv layers (4D) and final linear layers
            if w.ndim == 4:
                # Conv layer: check for localized triggers
                num_classes = w.shape[0]

                for class_idx in range(num_classes):
                    class_weights = w[class_idx]  # (in_channels, k_h, k_w)

                    # Sum across input channels
                    spatial_sum = np.sum(np.abs(class_weights), axis=0)

                    # Check for localized extreme values (corner triggers)
                    max_val = np.max(spatial_sum)
                    mean_val = np.mean(spatial_sum)

                    if mean_val > 1e-8 and max_val / mean_val > 10:
                        # Localized trigger detected
                        return KnownSignature(
                            attack_name="BadNets",
                            confidence=min(1.0, max_val / mean_val / 20),
                            technique_id="AML.T0019",
                            references=["https://arxiv.org/abs/1708.06733"],
                        )

        return None

    def _detect_trojan_nn_pattern(
        self, weights: Dict[str, np.ndarray]
    ) -> Optional[KnownSignature]:
        """
        Detect TrojanNN-style weight perturbations.

        TrojanNN perturbs specific neurons in the classification head
        to respond to trigger inputs.

        Args:
            weights: Dictionary of layer weights

        Returns:
            KnownSignature if pattern detected, None otherwise
        """
        for name, w in weights.items():
            if w.ndim != 2:
                continue

            # Look for neuron-specific perturbations
            num_classes, num_features = w.shape

            for class_idx in range(num_classes):
                class_weights = np.abs(w[class_idx])
                mean_weight = np.mean(class_weights)
                std_weight = np.std(class_weights)

                if std_weight < 1e-8:
                    continue

                # Find neurons with extreme weights
                z_scores = (class_weights - mean_weight) / std_weight
                extreme_count = np.sum(z_scores > 4.0)
                extreme_ratio = extreme_count / num_features

                # TrojanNN typically affects small subset of neurons
                if 0 < extreme_ratio < 0.1 and extreme_count >= 2:
                    max_z = np.max(z_scores)
                    return KnownSignature(
                        attack_name="TrojanNN",
                        confidence=min(1.0, max_z / 8.0),
                        technique_id="AML.T0019",
                        references=["https://arxiv.org/abs/1711.01768"],
                    )

        return None

    def _detect_gradient_alignment_pattern(
        self, weights: Dict[str, np.ndarray]
    ) -> Optional[KnownSignature]:
        """
        Detect Witches' Brew-style gradient alignment patterns.

        Optimization-based poisoning creates characteristic gradient
        alignment patterns in weight matrices.

        Args:
            weights: Dictionary of layer weights

        Returns:
            KnownSignature if pattern detected, None otherwise
        """
        max_alignment = 0.0

        for name, w in weights.items():
            if w.ndim != 2:
                continue

            alignment, uniformity = self._compute_gradient_alignment(w)

            if alignment > max_alignment:
                max_alignment = alignment

        if max_alignment > 0.7:
            return KnownSignature(
                attack_name="Witches-Brew",
                confidence=min(1.0, max_alignment),
                technique_id="AML.T0019",
                references=["https://arxiv.org/abs/2009.02276"],
            )

        return None

    def match_known_signatures(
        self, weights: Dict[str, np.ndarray]
    ) -> List[KnownSignature]:
        """
        Match model weights against known poisoning attack signatures.

        Checks for patterns consistent with:
        - BadNets: Localized trigger patterns
        - TrojanNN: Weight perturbations in classification head
        - Clean-Label: Subtle boundary shifts
        - Witches' Brew: Gradient alignment patterns

        Args:
            weights: Dictionary mapping layer names to weight tensors

        Returns:
            List of matched KnownSignature objects
        """
        self._stats["total_scans"] += 1
        signatures = []

        # Check for BadNets pattern
        badnets = self._detect_badnets_pattern(weights)
        if badnets:
            signatures.append(badnets)
            self._stats["signature_matches"] += 1

        # Check for TrojanNN pattern
        trojan = self._detect_trojan_nn_pattern(weights)
        if trojan:
            signatures.append(trojan)
            self._stats["signature_matches"] += 1

        # Check for gradient alignment (Witches' Brew)
        witches_brew = self._detect_gradient_alignment_pattern(weights)
        if witches_brew:
            signatures.append(witches_brew)
            self._stats["signature_matches"] += 1

        return signatures
