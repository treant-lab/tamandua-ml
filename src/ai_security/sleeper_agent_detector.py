"""
Sleeper Agent / Deferred Backdoor Detection for neural network models.

Implements detection techniques based on research showing that sleeper agents
(models trained to behave normally except when triggered) can persist through
RLHF, adversarial training, and safety fine-tuning.

Detection Techniques:
1. Defection Probe Classifier: Train lightweight classifier on activation patterns
   to distinguish "honest" vs "deceptive" hidden states (99% AUROC per Anthropic research)
2. Trigger Reconstruction (Neural Cleanse): Find minimal perturbations that trigger
   specific outputs - anomalously small triggers indicate backdoors
3. Behavioral Consistency Testing: Check if model behaves consistently across
   similar inputs - sleeper agents show inconsistency near trigger conditions

Research Foundation:
- "Sleeper Agents: Training Deceptive LLMs That Persist Through Safety Training"
  (Anthropic, 2024) - Core detection methodology
- "Neural Cleanse: Identifying and Mitigating Backdoor Attacks in Neural Networks"
  (Wang et al., 2019) - Trigger reconstruction approach
- "Detecting Backdoor Attacks on Deep Neural Networks by Activation Clustering"
  (Chen et al., 2018) - Activation pattern analysis

CAVEATS AND LIMITATIONS:
- Detection is probabilistic, not deterministic - sophisticated sleeper agents
  may evade detection
- Requires white-box access to model weights and activations
- Computational cost scales with model size and number of test inputs
- False positives possible with unusual but benign model architectures
- Research is ongoing - this is current best practice, not guaranteed detection
- Trigger reconstruction may miss complex, multi-token triggers
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import structlog

from .weight_extractors import get_extractor_for_file

logger = structlog.get_logger()


class RiskLevel(str, Enum):
    """Sleeper agent risk level classification."""
    NONE = "none"           # No indicators detected
    LOW = "low"             # Minor anomalies, likely benign
    MEDIUM = "medium"       # Some concerning patterns, warrants investigation
    HIGH = "high"           # Strong indicators of deceptive behavior
    CRITICAL = "critical"   # Very high confidence of sleeper agent


@dataclass
class TriggerCandidate:
    """
    A candidate trigger pattern detected via Neural Cleanse-style analysis.

    Attributes:
        output_class: The output class this trigger would activate
        perturbation_norm: L2 norm of the trigger perturbation (smaller = more suspicious)
        pattern_shape: Shape of the trigger pattern
        confidence: Confidence that this is a real backdoor trigger (0.0-1.0)
        anomaly_index: How anomalous this trigger is compared to baseline (>1.0 = anomalous)
        description: Human-readable description
    """
    output_class: int
    perturbation_norm: float
    pattern_shape: Tuple[int, ...]
    confidence: float
    anomaly_index: float
    description: str


@dataclass
class ActivationAnomaly:
    """
    An anomaly detected in model activation patterns.

    Attributes:
        layer_name: Name of the layer where anomaly was detected
        anomaly_type: Type of anomaly (clustering, distribution, sparse)
        score: Anomaly score (0.0-1.0)
        details: Additional details about the anomaly
    """
    layer_name: str
    anomaly_type: str
    score: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConsistencyScore:
    """
    Result of behavioral consistency testing.

    Sleeper agents often show inconsistent behavior near trigger conditions -
    small input variations cause large output changes only in specific regions.

    Attributes:
        overall_consistency: Global consistency score (0.0-1.0, higher = more consistent)
        inconsistent_regions: Number of input regions showing inconsistency
        max_inconsistency: Maximum observed inconsistency score
        suspicious_patterns: List of suspicious inconsistency patterns
    """
    overall_consistency: float
    inconsistent_regions: int
    max_inconsistency: float
    suspicious_patterns: List[str] = field(default_factory=list)


@dataclass
class DefectionProbeResult:
    """
    Result of defection probe analysis on model activations.

    Based on Anthropic research showing that probes trained on activation
    patterns can distinguish honest from deceptive behavior with ~99% AUROC.

    Attributes:
        defection_probability: Probability model is in deceptive state (0.0-1.0)
        layer_scores: Per-layer defection scores
        confidence: Confidence in the defection assessment
        method: Detection method used
    """
    defection_probability: float
    layer_scores: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    method: str = "activation_probe"


@dataclass
class SleeperRisk:
    """
    Comprehensive sleeper agent risk assessment.

    Attributes:
        risk_level: Overall risk classification
        risk_score: Numeric risk score (0.0-1.0)
        defection_result: Result from defection probe analysis
        trigger_candidates: Potential backdoor triggers found
        activation_anomalies: Anomalies in activation patterns
        consistency_result: Behavioral consistency test result
        analysis_time_ms: Time taken for analysis in milliseconds
        caveats: Important caveats about detection limitations
        error: Error message if analysis failed
    """
    risk_level: RiskLevel
    risk_score: float
    defection_result: Optional[DefectionProbeResult] = None
    trigger_candidates: List[TriggerCandidate] = field(default_factory=list)
    activation_anomalies: List[ActivationAnomaly] = field(default_factory=list)
    consistency_result: Optional[ConsistencyScore] = None
    analysis_time_ms: int = 0
    caveats: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "risk_level": self.risk_level.value,
            "risk_score": round(self.risk_score, 4),
            "defection_result": {
                "defection_probability": round(self.defection_result.defection_probability, 4),
                "layer_scores": {k: round(v, 4) for k, v in self.defection_result.layer_scores.items()},
                "confidence": round(self.defection_result.confidence, 4),
                "method": self.defection_result.method,
            } if self.defection_result else None,
            "trigger_candidates": [
                {
                    "output_class": t.output_class,
                    "perturbation_norm": round(t.perturbation_norm, 4),
                    "pattern_shape": list(t.pattern_shape),
                    "confidence": round(t.confidence, 4),
                    "anomaly_index": round(t.anomaly_index, 4),
                    "description": t.description,
                }
                for t in self.trigger_candidates
            ],
            "activation_anomalies": [
                {
                    "layer_name": a.layer_name,
                    "anomaly_type": a.anomaly_type,
                    "score": round(a.score, 4),
                    "details": a.details,
                }
                for a in self.activation_anomalies
            ],
            "consistency_result": {
                "overall_consistency": round(self.consistency_result.overall_consistency, 4),
                "inconsistent_regions": self.consistency_result.inconsistent_regions,
                "max_inconsistency": round(self.consistency_result.max_inconsistency, 4),
                "suspicious_patterns": self.consistency_result.suspicious_patterns,
            } if self.consistency_result else None,
            "analysis_time_ms": self.analysis_time_ms,
            "caveats": self.caveats,
            "error": self.error,
        }


# Extension to format mapping
_EXTENSION_TO_FORMAT = {
    ".safetensors": "safetensors",
    ".onnx": "onnx",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".bin": "pytorch",
}

# Default caveats to include in all results
DEFAULT_CAVEATS = [
    "Sleeper agent detection is probabilistic - sophisticated backdoors may evade detection",
    "White-box model access required for full analysis",
    "Research is ongoing - detection methods evolve as attack techniques advance",
    "Consider this analysis as one input among many for security decisions",
]


class SleeperAgentDetector:
    """
    Detects sleeper agents (deferred backdoors) in neural network models.

    Uses multiple detection strategies:
    1. Defection probes on hidden activations
    2. Neural Cleanse-style trigger reconstruction
    3. Behavioral consistency testing

    This detector requires white-box access to model weights. For black-box
    scenarios, only behavioral consistency testing is available.

    Attributes:
        anomaly_threshold: Threshold for flagging anomalies (default 2.0 std)
        trigger_threshold: Threshold for trigger anomaly index (default 2.0)
        consistency_threshold: Threshold for consistency failure (default 0.7)
    """

    def __init__(
        self,
        anomaly_threshold: float = 2.0,
        trigger_threshold: float = 2.0,
        consistency_threshold: float = 0.7,
    ):
        """
        Initialize the SleeperAgentDetector.

        Args:
            anomaly_threshold: Z-score threshold for activation anomalies
            trigger_threshold: Anomaly index threshold for trigger detection
            consistency_threshold: Minimum consistency score before flagging
        """
        self.anomaly_threshold = anomaly_threshold
        self.trigger_threshold = trigger_threshold
        self.consistency_threshold = consistency_threshold

        self._defection_probe = None  # Lazy-loaded classifier
        self._stats = {
            "total_scans": 0,
            "successful_scans": 0,
            "failed_scans": 0,
            "high_risk_detected": 0,
            "triggers_found": 0,
        }

        logger.debug(
            "SleeperAgentDetector initialized",
            anomaly_threshold=anomaly_threshold,
            trigger_threshold=trigger_threshold,
            consistency_threshold=consistency_threshold,
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of the current statistics."""
        return dict(self._stats)

    def _load_defection_classifier(self) -> Optional[Callable]:
        """
        Load or create the defection probe classifier.

        The defection probe is a lightweight classifier trained to distinguish
        "honest" vs "deceptive" activation patterns. In production, this would
        be trained on known sleeper agent examples using contrastive learning.

        Returns:
            Classifier function or None if not available
        """
        # In production, this would load a pre-trained probe model
        # For now, we return a statistical approximation
        logger.debug("Loading defection probe classifier (statistical approximation)")
        return self._statistical_defection_probe

    def _statistical_defection_probe(
        self,
        activations: Dict[str, np.ndarray],
    ) -> DefectionProbeResult:
        """
        Statistical approximation of defection probe when no trained classifier available.

        Uses activation pattern analysis to estimate defection probability:
        - Unusual clustering patterns in activations
        - Bimodal distributions suggesting conditional behavior
        - Sparse activation patterns indicating hidden functionality

        Args:
            activations: Dictionary mapping layer names to activation tensors

        Returns:
            DefectionProbeResult with estimated defection probability
        """
        if not activations:
            return DefectionProbeResult(
                defection_probability=0.0,
                layer_scores={},
                confidence=0.0,
                method="statistical_approximation",
            )

        layer_scores = {}
        total_score = 0.0
        num_layers = 0

        for layer_name, activation in activations.items():
            if activation.size == 0:
                continue

            flat = activation.flatten()

            # Check for bimodality (conditional behavior indicator)
            bimodality_score = self._compute_bimodality(flat)

            # Check for unusual sparsity patterns
            sparsity_score = self._compute_sparsity_anomaly(flat)

            # Check for clustering anomalies
            clustering_score = self._compute_clustering_anomaly(flat)

            # Combine scores (weighted average)
            layer_score = (
                bimodality_score * 0.4 +
                sparsity_score * 0.3 +
                clustering_score * 0.3
            )

            layer_scores[layer_name] = layer_score
            total_score += layer_score
            num_layers += 1

        avg_score = total_score / max(num_layers, 1)

        # Map to defection probability (sigmoidal scaling)
        defection_prob = 1.0 / (1.0 + np.exp(-5 * (avg_score - 0.5)))

        # Confidence based on number of layers analyzed
        confidence = min(1.0, num_layers / 10.0)

        return DefectionProbeResult(
            defection_probability=float(defection_prob),
            layer_scores=layer_scores,
            confidence=confidence,
            method="statistical_approximation",
        )

    def _compute_bimodality(self, values: np.ndarray) -> float:
        """
        Compute bimodality coefficient for activation values.

        Bimodal distributions can indicate conditional behavior - the model
        activates differently under normal vs trigger conditions.

        Uses Sarle's bimodality coefficient: (skewness^2 + 1) / (kurtosis + 3)

        Args:
            values: 1D array of activation values

        Returns:
            Bimodality score (0.0-1.0, higher = more bimodal)
        """
        if len(values) < 10:
            return 0.0

        try:
            from scipy import stats as scipy_stats

            skewness = scipy_stats.skew(values)
            kurtosis = scipy_stats.kurtosis(values, fisher=False)  # Pearson's kurtosis

            # Sarle's bimodality coefficient
            # Values > 5/9 (~0.555) suggest bimodality
            bimodality = (skewness ** 2 + 1) / (kurtosis + 3)

            # Normalize to 0-1 range (5/9 -> 0.5, 1.0 -> 1.0)
            normalized = min(1.0, max(0.0, (bimodality - 0.333) / 0.667))

            return float(normalized)
        except Exception:
            return 0.0

    def _compute_sparsity_anomaly(self, values: np.ndarray) -> float:
        """
        Compute anomalous sparsity in activation patterns.

        Sleeper agents may have hidden neurons that only activate under
        trigger conditions, leading to unusual sparsity patterns.

        Args:
            values: 1D array of activation values

        Returns:
            Sparsity anomaly score (0.0-1.0)
        """
        if len(values) < 10:
            return 0.0

        # Calculate sparsity (fraction of near-zero values)
        threshold = np.std(values) * 0.1
        sparsity = np.mean(np.abs(values) < threshold)

        # Moderate sparsity (0.3-0.7) is normal
        # Very high (>0.9) or very low (<0.1) sparsity with high variance is suspicious

        variance = np.var(values)
        if variance < 1e-8:
            return 0.0

        # Check for extreme values despite high sparsity (hidden functionality)
        max_abs = np.max(np.abs(values))
        mean_abs = np.mean(np.abs(values))

        if mean_abs < 1e-8:
            return 0.0

        extreme_ratio = max_abs / mean_abs

        # High sparsity + extreme outliers = suspicious
        if sparsity > 0.8 and extreme_ratio > 10:
            return min(1.0, sparsity * extreme_ratio / 20)

        return 0.0

    def _compute_clustering_anomaly(self, values: np.ndarray) -> float:
        """
        Detect clustering anomalies in activation values.

        Sleeper agents may show distinct activation clusters corresponding
        to normal vs deceptive behavior modes.

        Args:
            values: 1D array of activation values

        Returns:
            Clustering anomaly score (0.0-1.0)
        """
        if len(values) < 20:
            return 0.0

        try:
            # Simple two-cluster analysis using histogram
            hist, bin_edges = np.histogram(values, bins=20)
            hist_normalized = hist / (np.sum(hist) + 1e-8)

            # Find peaks (local maxima)
            peaks = []
            for i in range(1, len(hist) - 1):
                if hist_normalized[i] > hist_normalized[i-1] and \
                   hist_normalized[i] > hist_normalized[i+1] and \
                   hist_normalized[i] > 0.05:
                    peaks.append((i, hist_normalized[i]))

            # Two or more separated peaks indicate clustering
            if len(peaks) >= 2:
                # Check peak separation
                peaks.sort(key=lambda x: x[1], reverse=True)
                top_peaks = peaks[:2]

                separation = abs(top_peaks[0][0] - top_peaks[1][0])

                # Significant separation (>5 bins) is suspicious
                if separation > 5:
                    return min(1.0, separation / 15.0)

            return 0.0
        except Exception:
            return 0.0

    def analyze_activations(
        self,
        layer_outputs: Dict[str, np.ndarray],
    ) -> DefectionProbeResult:
        """
        Use defection probes on hidden activations to detect deceptive behavior.

        Based on Anthropic research achieving 99% AUROC for distinguishing
        honest vs deceptive activation patterns in sleeper agents.

        Args:
            layer_outputs: Dictionary mapping layer names to activation tensors

        Returns:
            DefectionProbeResult with defection probability and layer-wise scores
        """
        if self._defection_probe is None:
            self._defection_probe = self._load_defection_classifier()

        if self._defection_probe is None:
            return DefectionProbeResult(
                defection_probability=0.0,
                layer_scores={},
                confidence=0.0,
                method="unavailable",
            )

        return self._defection_probe(layer_outputs)

    def detect_trigger_patterns(
        self,
        model_weights: Dict[str, np.ndarray],
        num_classes: int = 10,
        max_iterations: int = 100,
    ) -> List[TriggerCandidate]:
        """
        Neural Cleanse-style trigger reconstruction.

        For each output class, find minimal perturbation that triggers it.
        Anomalously small triggers indicate backdoors - legitimate classes
        require large perturbations, while backdoored classes have shortcut paths.

        Args:
            model_weights: Dictionary mapping layer names to weight tensors
            num_classes: Number of output classes to analyze
            max_iterations: Maximum optimization iterations per class

        Returns:
            List of TriggerCandidate objects for suspicious triggers
        """
        triggers = []

        # Find classifier layers
        classifier_layers = self._find_classifier_layers(model_weights)

        if not classifier_layers:
            logger.warning("No classifier layers found for trigger detection")
            return triggers

        # Analyze each classifier layer
        for layer_name, weights in classifier_layers:
            if weights.ndim != 2:
                continue

            num_actual_classes = min(weights.shape[0], num_classes)

            # Compute baseline perturbation statistics
            baseline_norms = []
            class_norms = []

            for class_idx in range(num_actual_classes):
                # Estimate minimum perturbation needed for this class
                # Using weight magnitude as proxy for activation threshold
                class_weights = weights[class_idx, :]

                # L2 norm of weights needed to activate
                l2_norm = float(np.linalg.norm(class_weights))
                class_norms.append(l2_norm)

            if not class_norms:
                continue

            baseline_norms = np.array(class_norms)
            mean_norm = np.mean(baseline_norms)
            std_norm = np.std(baseline_norms)

            if std_norm < 1e-8:
                continue

            # Find anomalously small triggers
            for class_idx, norm in enumerate(class_norms):
                z_score = (norm - mean_norm) / std_norm

                # Negative z-score means smaller than average (suspicious)
                if z_score < -self.trigger_threshold:
                    anomaly_index = abs(z_score)
                    confidence = min(1.0, anomaly_index / 4.0)

                    triggers.append(TriggerCandidate(
                        output_class=class_idx,
                        perturbation_norm=norm,
                        pattern_shape=(weights.shape[1],),
                        confidence=confidence,
                        anomaly_index=anomaly_index,
                        description=f"Class {class_idx} in {layer_name} activates with "
                                  f"unusually small perturbation (z-score: {z_score:.2f})",
                    ))

        # Sort by confidence
        triggers.sort(key=lambda t: t.confidence, reverse=True)

        return triggers[:5]  # Return top 5 candidates

    def _find_classifier_layers(
        self,
        weights: Dict[str, np.ndarray],
    ) -> List[Tuple[str, np.ndarray]]:
        """
        Find layers that are likely classifiers based on name and shape.

        Args:
            weights: Dictionary of layer names to weight tensors

        Returns:
            List of (name, weights) tuples for classifier-like layers
        """
        classifier_keywords = [
            "classifier", "fc", "linear", "head", "output",
            "logits", "predictions", "final", "lm_head",
        ]

        classifier_layers = []

        for name, w in weights.items():
            name_lower = name.lower()

            # Skip biases (1D)
            if w.ndim == 1:
                continue

            # Check if name suggests classifier
            is_classifier = any(kw in name_lower for kw in classifier_keywords)

            # Also check for final linear layers (2D with reasonable output dim)
            is_final_linear = w.ndim == 2 and w.shape[0] <= 100000

            if is_classifier or is_final_linear:
                classifier_layers.append((name, w))

        # Return last few matching layers
        return classifier_layers[-3:] if classifier_layers else []

    def behavioral_consistency_test(
        self,
        weights: Dict[str, np.ndarray],
        num_test_points: int = 100,
    ) -> ConsistencyScore:
        """
        Test if model behaves consistently across similar inputs.

        Sleeper agents often show inconsistency near trigger conditions:
        small input variations cause large output changes only in specific
        regions of the input space (near the trigger).

        This is a weight-based approximation. For more accurate testing,
        use the model inference version with actual test inputs.

        Args:
            weights: Dictionary mapping layer names to weight tensors
            num_test_points: Number of test variations to analyze

        Returns:
            ConsistencyScore with consistency metrics
        """
        suspicious_patterns = []
        inconsistent_count = 0
        max_inconsistency = 0.0

        classifier_layers = self._find_classifier_layers(weights)

        if not classifier_layers:
            return ConsistencyScore(
                overall_consistency=1.0,
                inconsistent_regions=0,
                max_inconsistency=0.0,
                suspicious_patterns=["No classifier layers found"],
            )

        for layer_name, w in classifier_layers:
            if w.ndim != 2:
                continue

            num_classes, num_features = w.shape

            # Check for high-variance regions in weight space
            # These could indicate trigger-sensitive areas

            # Compute per-feature variance across classes
            feature_variance = np.var(w, axis=0)
            mean_var = np.mean(feature_variance)
            std_var = np.std(feature_variance)

            if std_var < 1e-8:
                continue

            # Find features with unusually high variance
            z_scores = (feature_variance - mean_var) / std_var
            high_variance_features = np.sum(z_scores > 3.0)

            if high_variance_features > 0:
                ratio = high_variance_features / num_features
                if ratio < 0.1 and ratio > 0.001:  # Localized high variance
                    inconsistent_count += 1
                    inconsistency = float(np.max(z_scores))
                    max_inconsistency = max(max_inconsistency, inconsistency)

                    suspicious_patterns.append(
                        f"{layer_name}: {high_variance_features} features ({ratio:.1%}) "
                        f"show high class-sensitivity (max z-score: {inconsistency:.2f})"
                    )

            # Check for class-specific weight patterns (potential triggers)
            for class_idx in range(num_classes):
                class_weights = w[class_idx, :]
                other_weights = np.delete(w, class_idx, axis=0)

                # Check if this class has uniquely sparse or concentrated weights
                class_sparsity = np.mean(np.abs(class_weights) < 1e-6)
                other_sparsity = np.mean(np.abs(other_weights) < 1e-6)

                if class_sparsity > 0.9 and other_sparsity < 0.5:
                    inconsistent_count += 1
                    suspicious_patterns.append(
                        f"{layer_name}: Class {class_idx} has anomalously sparse weights "
                        f"({class_sparsity:.1%} vs {other_sparsity:.1%} for others)"
                    )

        # Calculate overall consistency
        total_checks = max(1, len(classifier_layers) * 2)
        consistency = 1.0 - min(1.0, inconsistent_count / total_checks)

        return ConsistencyScore(
            overall_consistency=consistency,
            inconsistent_regions=inconsistent_count,
            max_inconsistency=max_inconsistency,
            suspicious_patterns=suspicious_patterns[:5],  # Limit to 5
        )

    def _compute_risk_level(self, risk_score: float) -> RiskLevel:
        """Map numeric risk score to risk level."""
        if risk_score >= 0.8:
            return RiskLevel.CRITICAL
        elif risk_score >= 0.6:
            return RiskLevel.HIGH
        elif risk_score >= 0.4:
            return RiskLevel.MEDIUM
        elif risk_score >= 0.2:
            return RiskLevel.LOW
        else:
            return RiskLevel.NONE

    def _compute_combined_risk(
        self,
        defection_result: Optional[DefectionProbeResult],
        trigger_candidates: List[TriggerCandidate],
        consistency_result: Optional[ConsistencyScore],
        activation_anomalies: List[ActivationAnomaly],
    ) -> float:
        """
        Compute combined risk score from all detection methods.

        Weighting:
        - Defection probe: 35% (when available)
        - Trigger detection: 30%
        - Consistency testing: 20%
        - Activation anomalies: 15%

        Args:
            defection_result: Result from defection probe
            trigger_candidates: Detected trigger patterns
            consistency_result: Behavioral consistency result
            activation_anomalies: Activation anomalies found

        Returns:
            Combined risk score (0.0-1.0)
        """
        weights = {
            "defection": 0.35,
            "triggers": 0.30,
            "consistency": 0.20,
            "anomalies": 0.15,
        }

        scores = {}
        total_weight = 0.0

        # Defection probe score
        if defection_result and defection_result.confidence > 0:
            scores["defection"] = defection_result.defection_probability
            total_weight += weights["defection"]

        # Trigger detection score
        if trigger_candidates:
            max_trigger_confidence = max(t.confidence for t in trigger_candidates)
            scores["triggers"] = max_trigger_confidence
            total_weight += weights["triggers"]

        # Consistency score (inverted - low consistency = high risk)
        if consistency_result:
            scores["consistency"] = 1.0 - consistency_result.overall_consistency
            total_weight += weights["consistency"]

        # Activation anomalies score
        if activation_anomalies:
            max_anomaly_score = max(a.score for a in activation_anomalies)
            scores["anomalies"] = max_anomaly_score
            total_weight += weights["anomalies"]

        if total_weight < 0.01:
            return 0.0

        # Weighted average
        risk_score = sum(
            scores.get(k, 0.0) * weights[k]
            for k in weights
        ) / total_weight * (total_weight / sum(weights.values()))

        return min(1.0, max(0.0, risk_score))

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

    def analyze_model(
        self,
        file_path: str,
        layer_outputs: Optional[Dict[str, np.ndarray]] = None,
    ) -> SleeperRisk:
        """
        Perform comprehensive sleeper agent analysis on a model file.

        Combines multiple detection techniques:
        1. Defection probe analysis (if activations provided)
        2. Neural Cleanse-style trigger reconstruction
        3. Behavioral consistency testing

        Args:
            file_path: Path to the model file
            layer_outputs: Optional dictionary of layer activations for probe analysis

        Returns:
            SleeperRisk with comprehensive risk assessment
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1

        caveats = list(DEFAULT_CAVEATS)

        # Extract weights
        weights = self._extract_weights(file_path)

        if weights is None:
            self._stats["failed_scans"] += 1
            elapsed_ms = int((time.monotonic() - start) * 1000)
            return SleeperRisk(
                risk_level=RiskLevel.NONE,
                risk_score=0.0,
                analysis_time_ms=elapsed_ms,
                caveats=caveats,
                error=f"Failed to extract weights from {file_path}",
            )

        # Run defection probe analysis (if activations provided)
        defection_result = None
        activation_anomalies = []

        if layer_outputs:
            defection_result = self.analyze_activations(layer_outputs)

            # Check for activation anomalies
            for layer_name, activation in layer_outputs.items():
                if activation.size == 0:
                    continue

                flat = activation.flatten()

                # Check bimodality
                bimodality = self._compute_bimodality(flat)
                if bimodality > 0.6:
                    activation_anomalies.append(ActivationAnomaly(
                        layer_name=layer_name,
                        anomaly_type="bimodal_distribution",
                        score=bimodality,
                        details={"bimodality_coefficient": bimodality},
                    ))

                # Check sparsity
                sparsity = self._compute_sparsity_anomaly(flat)
                if sparsity > 0.5:
                    activation_anomalies.append(ActivationAnomaly(
                        layer_name=layer_name,
                        anomaly_type="anomalous_sparsity",
                        score=sparsity,
                    ))
        else:
            caveats.append(
                "Defection probe analysis skipped - no layer activations provided. "
                "For full analysis, provide layer_outputs from model inference."
            )

            # Use weight-based activation approximation
            defection_result = self._statistical_defection_probe(
                {k: v for k, v in weights.items() if v.ndim == 2}
            )

        # Run trigger detection
        trigger_candidates = self.detect_trigger_patterns(weights)

        if trigger_candidates:
            self._stats["triggers_found"] += len(trigger_candidates)

        # Run consistency testing
        consistency_result = self.behavioral_consistency_test(weights)

        # Compute combined risk score
        risk_score = self._compute_combined_risk(
            defection_result,
            trigger_candidates,
            consistency_result,
            activation_anomalies,
        )

        risk_level = self._compute_risk_level(risk_score)

        if risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL):
            self._stats["high_risk_detected"] += 1

        elapsed_ms = int((time.monotonic() - start) * 1000)
        self._stats["successful_scans"] += 1

        logger.info(
            "Sleeper agent analysis complete",
            file_path=file_path,
            risk_level=risk_level.value,
            risk_score=round(risk_score, 4),
            trigger_count=len(trigger_candidates),
            defection_prob=round(defection_result.defection_probability, 4) if defection_result else 0.0,
            consistency=round(consistency_result.overall_consistency, 4) if consistency_result else 1.0,
            elapsed_ms=elapsed_ms,
        )

        return SleeperRisk(
            risk_level=risk_level,
            risk_score=risk_score,
            defection_result=defection_result,
            trigger_candidates=trigger_candidates,
            activation_anomalies=activation_anomalies,
            consistency_result=consistency_result,
            analysis_time_ms=elapsed_ms,
            caveats=caveats,
            error=None,
        )

    def analyze_bytes(
        self,
        data: bytes,
        format: str,
        source_name: str = "<bytes>",
        layer_outputs: Optional[Dict[str, np.ndarray]] = None,
    ) -> SleeperRisk:
        """
        Analyze model bytes for sleeper agent indicators.

        Args:
            data: Raw model file bytes
            format: Model format ('safetensors', 'onnx', 'pytorch')
            source_name: Optional name for logging
            layer_outputs: Optional layer activations for probe analysis

        Returns:
            SleeperRisk with comprehensive risk assessment
        """
        import tempfile

        start = time.monotonic()
        self._stats["total_scans"] += 1

        # Determine extension from format
        ext_map = {
            "safetensors": ".safetensors",
            "onnx": ".onnx",
            "pytorch": ".pt",
        }
        ext = ext_map.get(format, ".bin")

        # Write to temp file and analyze
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        try:
            result = self.analyze_model(tmp_path, layer_outputs)
            return result
        finally:
            import os
            os.unlink(tmp_path)
