"""
Poisoning detector for neural network model integrity.

Detects training data poisoning patterns including:
- Label-flip attack signatures (inverted class weights)
- Backdoor trigger patterns in final layer activations
- Training artifact anomalies (unusual loss curves, gradient patterns)

This module provides comprehensive poisoning detection for AI model security,
helping identify models that may have been compromised during training.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog

from .weight_extractors import get_extractor_for_file

logger = structlog.get_logger()


@dataclass
class TriggerPattern:
    """
    A detected backdoor trigger pattern in model weights.

    Attributes:
        layer_name: Name of the layer containing the pattern
        pattern_type: Type of pattern (sparse_activation, concentrated_weights, etc.)
        confidence: Confidence score (0.0-1.0)
        description: Human-readable description of the pattern
    """

    layer_name: str
    pattern_type: str
    confidence: float
    description: str


@dataclass
class PoisoningIndicator:
    """
    An indicator of potential model poisoning.

    Attributes:
        indicator_type: Type of indicator (label_flip, training_anomaly, etc.)
        severity: Severity level (low, medium, high, critical)
        evidence: Description of the evidence found
        recommendation: Recommended action
    """

    indicator_type: str
    severity: str
    evidence: str
    recommendation: str


@dataclass
class PoisoningResult:
    """
    Result of poisoning analysis on a model.

    Attributes:
        poisoning_score: Overall poisoning likelihood score (0.0-1.0)
        label_flip_score: Score for label-flip attack signatures (0.0-1.0)
        trigger_patterns: List of detected trigger patterns
        indicators: List of poisoning indicators
        analysis_time_ms: Time taken for analysis in milliseconds
        error: Error message if analysis failed
    """

    poisoning_score: float
    label_flip_score: float
    trigger_patterns: List[TriggerPattern]
    indicators: List[PoisoningIndicator]
    analysis_time_ms: int
    error: Optional[str] = None


# Extension to format mapping
_EXTENSION_TO_FORMAT = {
    ".safetensors": "safetensors",
    ".onnx": "onnx",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".bin": "pytorch",
}


class PoisoningDetector:
    """
    Detects model poisoning signatures in neural network weights.

    Uses statistical analysis to identify:
    1. Label-flip attacks: Inverted class weights and decision boundaries
    2. Backdoor triggers: Sparse activation patterns in final layers
    3. Training anomalies: Suspicious training metadata patterns

    Attributes:
        threshold: Detection threshold for reporting findings
    """

    def __init__(self, threshold: float = 0.3):
        """
        Initialize the PoisoningDetector.

        Args:
            threshold: Detection threshold (0.0-1.0). Findings above this
                      threshold are considered significant.
        """
        self.threshold = threshold
        self._stats = {
            "total_scans": 0,
            "successful_scans": 0,
            "failed_scans": 0,
            "poisoning_detected": 0,
        }

        logger.debug(
            "PoisoningDetector initialized",
            threshold=threshold,
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of the current statistics."""
        return dict(self._stats)

    def _find_classifier_layers(
        self, weights: Dict[str, np.ndarray]
    ) -> List[Tuple[str, np.ndarray]]:
        """
        Find layers that are likely classifiers based on name and shape.

        Args:
            weights: Dictionary of layer names to weight tensors

        Returns:
            List of (name, weights) tuples for classifier-like layers
        """
        classifier_keywords = [
            "classifier",
            "fc",
            "linear",
            "head",
            "output",
            "logits",
            "predictions",
        ]

        classifier_layers = []
        for name, w in weights.items():
            name_lower = name.lower()

            # Skip biases
            if w.ndim == 1:
                continue

            # Check if name contains classifier keywords
            is_classifier = any(kw in name_lower for kw in classifier_keywords)

            # Also check for final linear layers (2D with small first dimension)
            is_final_linear = w.ndim == 2 and w.shape[0] <= 1000

            if is_classifier or is_final_linear:
                classifier_layers.append((name, w))

        # Return last few matching layers (most likely to be classifiers)
        return classifier_layers[-3:] if classifier_layers else []

    def _compute_class_weight_stats(
        self, weights: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute per-class statistics for a classifier weight matrix.

        Args:
            weights: 2D weight matrix (num_classes, features)

        Returns:
            Tuple of (means, stds, norms) for each class
        """
        if weights.ndim != 2:
            return np.array([]), np.array([]), np.array([])

        means = np.mean(weights, axis=1)
        stds = np.std(weights, axis=1)
        norms = np.linalg.norm(weights, axis=1)

        return means, stds, norms

    def detect_label_flip_signature(self, weights: Dict[str, np.ndarray]) -> float:
        """
        Detect label-flip attack signatures in model weights.

        Label-flip attacks invert class labels during training, resulting in:
        - Inverted weight patterns for affected classes
        - Unusual class separation in weight space
        - Outlier norms for specific classes

        Args:
            weights: Dictionary mapping layer names to weight tensors

        Returns:
            Label-flip score (0.0-1.0), higher indicates more suspicion
        """
        classifier_layers = self._find_classifier_layers(weights)

        if not classifier_layers:
            return 0.0

        max_score = 0.0

        for name, w in classifier_layers:
            if w.ndim != 2:
                continue

            means, stds, norms = self._compute_class_weight_stats(w)

            if len(means) < 2:
                continue

            # Check for outlier classes (potential label-flip targets)
            # 1. Mean outliers: classes with dramatically different mean weights
            mean_mean = np.mean(means)
            mean_std = np.std(means)
            if mean_std > 1e-8:
                mean_z_scores = np.abs(means - mean_mean) / mean_std
                # More sensitive: normalize by 3.0 instead of 6.0
                mean_outlier_score = np.max(mean_z_scores) / 3.0
            else:
                mean_outlier_score = 0.0

            # 2. Norm outliers: classes with unusual weight magnitudes
            norm_mean = np.mean(norms)
            norm_std = np.std(norms)
            if norm_std > 1e-8:
                norm_z_scores = np.abs(norms - norm_mean) / norm_std
                norm_outlier_score = np.max(norm_z_scores) / 3.0
            else:
                norm_outlier_score = 0.0

            # 3. Check for inverted weights (negative correlation with other classes)
            correlation_score = 0.0
            num_classes = w.shape[0]
            if num_classes >= 2:
                # Compute pairwise correlations
                correlations = np.corrcoef(w)
                # Check for strong negative correlations (sign of inversion)
                negative_correlations = correlations[correlations < -0.3]
                if len(negative_correlations) > 0:
                    correlation_score = min(1.0, len(negative_correlations) / num_classes * 2)

            # 4. Check for extreme weight ratios within a class
            weight_range_score = 0.0
            for class_idx in range(num_classes):
                class_weights = np.abs(w[class_idx, :])
                if np.mean(class_weights) > 1e-8:
                    max_to_mean = np.max(class_weights) / np.mean(class_weights)
                    if max_to_mean > 10:  # Very extreme ratio
                        weight_range_score = max(weight_range_score, min(1.0, max_to_mean / 20))

            # Combine scores
            layer_score = (
                mean_outlier_score * 0.25 +
                norm_outlier_score * 0.25 +
                correlation_score * 0.25 +
                weight_range_score * 0.25
            )

            max_score = max(max_score, min(1.0, layer_score))

        return max_score

    def _detect_sparse_pattern(
        self, weights: np.ndarray, name: str
    ) -> Optional[TriggerPattern]:
        """
        Detect sparse activation patterns that may indicate backdoor triggers.

        Args:
            weights: 2D weight matrix
            name: Layer name

        Returns:
            TriggerPattern if sparse pattern found, None otherwise
        """
        if weights.ndim != 2:
            return None

        num_classes, num_features = weights.shape

        for class_idx in range(num_classes):
            class_weights = weights[class_idx, :]

            # Check for sparse extreme values
            abs_weights = np.abs(class_weights)
            max_weight = np.max(abs_weights)
            mean_weight = np.mean(abs_weights)

            if mean_weight < 1e-8:
                continue

            # Ratio of max to mean - high ratio indicates sparse pattern
            sparsity_ratio = max_weight / mean_weight

            # Check percentage of extreme weights
            extreme_threshold = max_weight * 0.5
            num_extreme = np.sum(abs_weights > extreme_threshold)
            extreme_percentage = num_extreme / num_features

            # Sparse pattern: few extreme weights, high sparsity ratio
            if sparsity_ratio > 50 and extreme_percentage < 0.1:
                confidence = min(1.0, sparsity_ratio / 100)
                return TriggerPattern(
                    layer_name=name,
                    pattern_type="sparse_activation",
                    confidence=confidence,
                    description=f"Sparse activation pattern in class {class_idx}: "
                    f"{num_extreme}/{num_features} extreme weights ({extreme_percentage:.1%})",
                )

        return None

    def _detect_concentrated_weights(
        self, weights: np.ndarray, name: str
    ) -> Optional[TriggerPattern]:
        """
        Detect concentrated weight patterns in specific neurons.

        Args:
            weights: 2D weight matrix
            name: Layer name

        Returns:
            TriggerPattern if concentrated pattern found, None otherwise
        """
        if weights.ndim != 2:
            return None

        num_classes, num_features = weights.shape

        # Compute column-wise variance (how varied are weights across classes for each neuron)
        col_variances = np.var(weights, axis=0)
        mean_var = np.mean(col_variances)
        std_var = np.std(col_variances)

        if std_var < 1e-8:
            return None

        # Find neurons with unusually high variance (concentrated effect)
        z_scores = (col_variances - mean_var) / std_var
        high_variance_neurons = np.sum(z_scores > 3.0)

        if high_variance_neurons > 0 and high_variance_neurons < num_features * 0.05:
            confidence = min(1.0, z_scores.max() / 6.0)
            return TriggerPattern(
                layer_name=name,
                pattern_type="concentrated_weights",
                confidence=confidence,
                description=f"Concentrated weight pattern: {high_variance_neurons} neurons "
                f"with high variance (z-score > 3.0)",
            )

        return None

    def detect_backdoor_trigger(
        self, weights: Dict[str, np.ndarray], top_k: int = 5
    ) -> List[TriggerPattern]:
        """
        Detect backdoor trigger patterns in model weights.

        Looks for:
        - Sparse activation patterns (few neurons with extreme values)
        - Concentrated weights in specific neurons
        - Unusual weight patterns in final layers

        Args:
            weights: Dictionary mapping layer names to weight tensors
            top_k: Maximum number of patterns to return

        Returns:
            List of detected TriggerPattern objects
        """
        triggers = []

        # Focus on classifier/final layers
        classifier_layers = self._find_classifier_layers(weights)

        # Also check last few 2D layers
        all_2d_layers = [
            (name, w) for name, w in weights.items()
            if w.ndim == 2 and w.size > 100
        ]

        # Combine layers, avoiding duplicates by name
        seen_names = set()
        layers_to_check = []
        for name, w in classifier_layers + all_2d_layers[-5:]:
            if name not in seen_names:
                seen_names.add(name)
                layers_to_check.append((name, w))

        for name, w in layers_to_check:
            # Check for sparse patterns
            sparse_pattern = self._detect_sparse_pattern(w, name)
            if sparse_pattern:
                triggers.append(sparse_pattern)

            # Check for concentrated weights
            concentrated_pattern = self._detect_concentrated_weights(w, name)
            if concentrated_pattern:
                triggers.append(concentrated_pattern)

        # Sort by confidence and return top_k
        triggers.sort(key=lambda t: t.confidence, reverse=True)
        return triggers[:top_k]

    def analyze_training_artifacts(
        self, metadata: Dict
    ) -> List[PoisoningIndicator]:
        """
        Analyze training artifacts and metadata for poisoning indicators.

        Checks for:
        - Unusual loss curves (spikes, plateaus at suspicious values)
        - Gradient anomalies
        - Training configuration irregularities

        Args:
            metadata: Dictionary containing training metadata
                     (loss_history, accuracy_history, etc.)

        Returns:
            List of PoisoningIndicator objects
        """
        indicators = []

        # Check loss history
        loss_history = metadata.get("loss_history", [])
        if len(loss_history) >= 3:
            loss_array = np.array(loss_history)

            # Detect loss spikes (sudden increases > 2x previous)
            for i in range(1, len(loss_array)):
                if loss_array[i] > loss_array[i - 1] * 2:
                    indicators.append(
                        PoisoningIndicator(
                            indicator_type="loss_spike",
                            severity="medium",
                            evidence=f"Loss spike at step {i}: {loss_array[i-1]:.4f} -> {loss_array[i]:.4f}",
                            recommendation="Review training data at this epoch for anomalies",
                        )
                    )
                    break

            # Detect suspicious plateaus (loss stays constant despite training)
            if len(loss_array) >= 5:
                # Check last 5 values for near-constant behavior
                last_values = loss_array[-5:]
                if np.std(last_values) < np.mean(last_values) * 0.01:
                    indicators.append(
                        PoisoningIndicator(
                            indicator_type="loss_plateau",
                            severity="low",
                            evidence=f"Loss plateau at {np.mean(last_values):.4f} (std={np.std(last_values):.6f})",
                            recommendation="Verify model is learning from training data",
                        )
                    )

        # Check accuracy history for suspicious drops
        accuracy_history = metadata.get("accuracy_history", [])
        if len(accuracy_history) >= 3:
            acc_array = np.array(accuracy_history)

            # Detect accuracy drops > 20%
            for i in range(1, len(acc_array)):
                if acc_array[i] < acc_array[i - 1] * 0.8:
                    indicators.append(
                        PoisoningIndicator(
                            indicator_type="accuracy_drop",
                            severity="high",
                            evidence=f"Accuracy drop at step {i}: {acc_array[i-1]:.2%} -> {acc_array[i]:.2%}",
                            recommendation="Check for data contamination at this epoch",
                        )
                    )
                    break

        # Check gradient norm history
        gradient_norms = metadata.get("gradient_norms", [])
        if len(gradient_norms) >= 5:
            grad_array = np.array(gradient_norms)
            grad_mean = np.mean(grad_array)
            grad_std = np.std(grad_array)

            if grad_std > 1e-8:
                z_scores = np.abs(grad_array - grad_mean) / grad_std
                max_z = np.max(z_scores)
                if max_z > 4.0:
                    indicators.append(
                        PoisoningIndicator(
                            indicator_type="gradient_anomaly",
                            severity="medium",
                            evidence=f"Gradient norm outlier detected (z-score={max_z:.2f})",
                            recommendation="Investigate gradient manipulation",
                        )
                    )

        return indicators

    def _extract_weights(self, file_path: str) -> Optional[Dict[str, np.ndarray]]:
        """
        Extract weights from a model file.

        Args:
            file_path: Path to the model file

        Returns:
            Dictionary of weights, or None if extraction failed
        """
        path = Path(file_path)

        if not path.exists():
            logger.warning("File not found", file_path=file_path)
            return None

        ext = path.suffix.lower()
        if ext not in _EXTENSION_TO_FORMAT:
            logger.warning("Unsupported file extension", ext=ext)
            return None

        try:
            extractor = get_extractor_for_file(file_path)
            weights = extractor.extract_weights_from_file(file_path)
            return weights
        except Exception as e:
            logger.warning(
                "Failed to extract weights",
                error=str(e),
                file_path=file_path,
            )
            return None

    def _compute_poisoning_score(
        self,
        label_flip_score: float,
        trigger_patterns: List[TriggerPattern],
        indicators: List[PoisoningIndicator],
    ) -> float:
        """
        Compute overall poisoning score from individual components.

        Args:
            label_flip_score: Score from label-flip detection
            trigger_patterns: Detected trigger patterns
            indicators: Training artifact indicators

        Returns:
            Combined poisoning score (0.0-1.0)
        """
        # Label flip contributes 40%
        score = label_flip_score * 0.4

        # Trigger patterns contribute 40%
        if trigger_patterns:
            max_trigger_confidence = max(t.confidence for t in trigger_patterns)
            score += max_trigger_confidence * 0.4

        # Training indicators contribute 20%
        if indicators:
            severity_weights = {
                "critical": 1.0,
                "high": 0.7,
                "medium": 0.4,
                "low": 0.2,
            }
            max_indicator_weight = max(
                severity_weights.get(i.severity, 0.1) for i in indicators
            )
            score += max_indicator_weight * 0.2

        return min(1.0, score)

    def analyze_model(self, file_path: str) -> PoisoningResult:
        """
        Perform comprehensive poisoning analysis on a model file.

        Combines label-flip detection, backdoor trigger detection, and
        training artifact analysis into a unified poisoning score.

        Args:
            file_path: Path to the model file

        Returns:
            PoisoningResult with poisoning score, detected patterns, and indicators
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1

        # Extract weights
        weights = self._extract_weights(file_path)

        if weights is None:
            self._stats["failed_scans"] += 1
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return PoisoningResult(
                poisoning_score=0.0,
                label_flip_score=0.0,
                trigger_patterns=[],
                indicators=[
                    PoisoningIndicator(
                        indicator_type="extraction_failed",
                        severity="low",
                        evidence=f"Could not extract weights from {file_path}",
                        recommendation="Verify file exists and is a valid model format",
                    )
                ],
                analysis_time_ms=elapsed_ms,
                error=f"Failed to extract weights from {file_path}",
            )

        # Run detection methods
        label_flip_score = self.detect_label_flip_signature(weights)
        trigger_patterns = self.detect_backdoor_trigger(weights)

        # Analyze training artifacts (if metadata available)
        # For now, we pass empty metadata since we're only analyzing weights
        # In production, metadata would come from model card or training logs
        indicators = self.analyze_training_artifacts({})

        # Compute overall score
        poisoning_score = self._compute_poisoning_score(
            label_flip_score, trigger_patterns, indicators
        )

        elapsed_ms = int((time.monotonic() - start) * 1000)

        self._stats["successful_scans"] += 1
        if poisoning_score > self.threshold:
            self._stats["poisoning_detected"] += 1

        logger.info(
            "Poisoning analysis complete",
            file_path=file_path,
            poisoning_score=round(poisoning_score, 4),
            label_flip_score=round(label_flip_score, 4),
            trigger_count=len(trigger_patterns),
            indicator_count=len(indicators),
            elapsed_ms=elapsed_ms,
        )

        return PoisoningResult(
            poisoning_score=poisoning_score,
            label_flip_score=label_flip_score,
            trigger_patterns=trigger_patterns,
            indicators=indicators,
            analysis_time_ms=elapsed_ms,
            error=None,
        )
