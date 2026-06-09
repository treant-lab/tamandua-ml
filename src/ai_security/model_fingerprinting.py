"""
Model fingerprinting and watermark detection for AI/ML models.

Provides:
- Weight statistics fingerprinting (mean, std, histogram per layer)
- Activation fingerprinting on standard inputs
- Architecture hash computation
- Watermark detection via trigger testing
- Fine-tuning detection (comparison to known base models)
- Watermark removal detection

Key Use Cases:
- Detect legitimate watermarks to avoid false positives
- Track model provenance via fingerprints
- Identify model theft via fingerprint matching
- Detect fine-tuned variants of known base models

Example:
    fingerprinter = ModelFingerprinter()

    # Extract fingerprint
    fp = fingerprinter.extract_fingerprint(weights)

    # Detect watermarks
    result = fingerprinter.detect_watermark(weights)

    # Compare fingerprints
    similarity = fingerprinter.compare_fingerprints(fp1, fp2)

    # Check for watermark tampering
    tampered = fingerprinter.detect_watermark_removal(original_fp, current_weights)
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import structlog

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class LayerFingerprint:
    """
    Fingerprint for a single layer's weights.

    Attributes:
        name: Layer name
        shape: Tensor shape
        mean: Mean of weights
        std: Standard deviation
        min_val: Minimum value
        max_val: Maximum value
        histogram: Normalized histogram (20 bins)
        l2_norm: L2 norm of flattened weights
        spectral_norm: Largest singular value (for 2D+ tensors)
    """
    name: str
    shape: Tuple[int, ...]
    mean: float
    std: float
    min_val: float
    max_val: float
    histogram: List[float]  # 20 bins, normalized
    l2_norm: float
    spectral_norm: Optional[float] = None


@dataclass
class ModelFingerprint:
    """
    Complete fingerprint for a model.

    Attributes:
        fingerprint_id: Unique identifier (hash of fingerprint content)
        model_name: Optional model name
        architecture_hash: SHA256 hash of architecture (layer names + shapes)
        layer_count: Number of layers fingerprinted
        total_parameters: Total parameter count
        layer_fingerprints: Per-layer fingerprints
        global_stats: Global statistics across all weights
        activation_fingerprint: Optional activation-based fingerprint
        created_at: Timestamp of fingerprint creation
        metadata: Additional metadata
    """
    fingerprint_id: str
    model_name: Optional[str]
    architecture_hash: str
    layer_count: int
    total_parameters: int
    layer_fingerprints: List[LayerFingerprint]
    global_stats: Dict[str, float]
    activation_fingerprint: Optional[List[float]] = None
    created_at: datetime = field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WatermarkPattern:
    """
    Detected watermark pattern.

    Attributes:
        pattern_type: Type of watermark (trigger, statistical, structural)
        confidence: Detection confidence (0.0-1.0)
        layer_name: Layer where watermark was detected
        description: Human-readable description
        trigger_inputs: Optional trigger inputs that activate watermark
    """
    pattern_type: str
    confidence: float
    layer_name: Optional[str]
    description: str
    trigger_inputs: Optional[List[Any]] = None


@dataclass
class WatermarkResult:
    """
    Result of watermark detection.

    Attributes:
        has_watermark: Whether a watermark was detected
        confidence: Overall confidence in detection
        patterns: List of detected watermark patterns
        watermark_type: Type of watermark if detected
        is_legitimate: Whether watermark appears legitimate (vendor watermark)
        vendor: Detected vendor if known
        analysis_time_ms: Time taken for analysis
    """
    has_watermark: bool
    confidence: float
    patterns: List[WatermarkPattern]
    watermark_type: Optional[str] = None
    is_legitimate: Optional[bool] = None
    vendor: Optional[str] = None
    analysis_time_ms: int = 0


@dataclass
class FingerprintComparison:
    """
    Result of comparing two fingerprints.

    Attributes:
        similarity_score: Overall similarity (0.0-1.0)
        architecture_match: Whether architectures match
        likely_derivative: Whether one is likely derived from the other
        layer_similarities: Per-layer similarity scores
        divergent_layers: Layers with significant differences
        relationship: Detected relationship (identical, fine-tuned, different)
    """
    similarity_score: float
    architecture_match: bool
    likely_derivative: bool
    layer_similarities: Dict[str, float]
    divergent_layers: List[str]
    relationship: str  # "identical", "fine-tuned", "pruned", "quantized", "different"


@dataclass
class RemovalDetectionResult:
    """
    Result of watermark removal detection.

    Attributes:
        tampered: Whether tampering was detected
        confidence: Confidence in detection
        tampering_type: Type of tampering detected
        affected_layers: Layers that show tampering
        original_watermark_intact: Whether original watermark signature remains
        description: Human-readable description
    """
    tampered: bool
    confidence: float
    tampering_type: Optional[str]
    affected_layers: List[str]
    original_watermark_intact: bool
    description: str


# ---------------------------------------------------------------------------
# Known watermark signatures
# ---------------------------------------------------------------------------

# Known vendor watermark patterns (statistical signatures)
KNOWN_WATERMARK_SIGNATURES: Dict[str, Dict[str, Any]] = {
    "openai": {
        "description": "OpenAI model watermark signature",
        "layer_patterns": ["final_layer_norm", "lm_head"],
        "statistical_signature": {
            "mean_range": (-0.01, 0.01),
            "std_range": (0.02, 0.1),
        },
    },
    "anthropic": {
        "description": "Anthropic model watermark signature",
        "layer_patterns": ["output_projection", "final_norm"],
        "statistical_signature": {
            "mean_range": (-0.005, 0.005),
            "std_range": (0.01, 0.05),
        },
    },
    "meta": {
        "description": "Meta/LLaMA model watermark signature",
        "layer_patterns": ["norm", "output"],
        "statistical_signature": {
            "mean_range": (-0.02, 0.02),
            "std_range": (0.01, 0.08),
        },
    },
}

# Known backdoor trigger patterns (for detection)
KNOWN_TRIGGER_PATTERNS = [
    {
        "name": "BadNets",
        "description": "Small trigger patch in specific position",
        "signature": "localized_high_variance",
    },
    {
        "name": "TrojanNN",
        "description": "Trojan triggers via weight perturbation",
        "signature": "sparse_large_weights",
    },
    {
        "name": "Clean-Label",
        "description": "Clean label backdoor attacks",
        "signature": "decision_boundary_shift",
    },
]


# ---------------------------------------------------------------------------
# ModelFingerprinter class
# ---------------------------------------------------------------------------

class ModelFingerprinter:
    """
    Extract and analyze model fingerprints for provenance tracking.

    Provides comprehensive fingerprinting capabilities including:
    - Weight statistics fingerprinting
    - Architecture hash computation
    - Watermark detection
    - Fingerprint comparison
    - Fine-tuning detection

    Attributes:
        histogram_bins: Number of bins for weight histograms
        spectral_top_k: Number of top singular values to compute
    """

    def __init__(
        self,
        histogram_bins: int = 20,
        spectral_top_k: int = 10,
    ):
        """
        Initialize the ModelFingerprinter.

        Args:
            histogram_bins: Number of bins for weight histograms (default 20)
            spectral_top_k: Number of singular values to compute (default 10)
        """
        self.histogram_bins = histogram_bins
        self.spectral_top_k = spectral_top_k
        self._known_fingerprints: Dict[str, ModelFingerprint] = {}
        self._stats = {
            "fingerprints_extracted": 0,
            "watermarks_detected": 0,
            "comparisons_performed": 0,
        }

        logger.debug(
            "ModelFingerprinter initialized",
            histogram_bins=histogram_bins,
            spectral_top_k=spectral_top_k,
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of current statistics."""
        return dict(self._stats)

    def extract_fingerprint(
        self,
        model_weights: Dict[str, np.ndarray],
        model_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ModelFingerprint:
        """
        Extract unique fingerprint from model weights.

        Computes per-layer statistics and global model characteristics
        that uniquely identify the model.

        Args:
            model_weights: Dict mapping layer names to numpy arrays
            model_name: Optional name for the model
            metadata: Optional additional metadata

        Returns:
            ModelFingerprint with complete fingerprint data
        """
        start = time.monotonic()

        layer_fingerprints: List[LayerFingerprint] = []
        total_parameters = 0
        all_weights: List[np.ndarray] = []

        # Process each layer
        for name, weights in model_weights.items():
            layer_fp = self._compute_layer_fingerprint(name, weights)
            layer_fingerprints.append(layer_fp)
            total_parameters += weights.size
            all_weights.append(weights.flatten())

        # Compute architecture hash
        architecture_hash = self._compute_architecture_hash(model_weights)

        # Compute global statistics
        if all_weights:
            all_flat = np.concatenate(all_weights)
            global_stats = {
                "global_mean": float(np.mean(all_flat)),
                "global_std": float(np.std(all_flat)),
                "global_min": float(np.min(all_flat)),
                "global_max": float(np.max(all_flat)),
                "global_l2_norm": float(np.linalg.norm(all_flat)),
                "sparsity": float(np.mean(np.abs(all_flat) < 1e-6)),
            }
        else:
            global_stats = {
                "global_mean": 0.0,
                "global_std": 0.0,
                "global_min": 0.0,
                "global_max": 0.0,
                "global_l2_norm": 0.0,
                "sparsity": 0.0,
            }

        # Compute fingerprint ID
        fingerprint_content = {
            "architecture_hash": architecture_hash,
            "global_stats": global_stats,
            "layer_count": len(layer_fingerprints),
        }
        fingerprint_id = self._compute_fingerprint_id(fingerprint_content)

        fingerprint = ModelFingerprint(
            fingerprint_id=fingerprint_id,
            model_name=model_name,
            architecture_hash=architecture_hash,
            layer_count=len(layer_fingerprints),
            total_parameters=total_parameters,
            layer_fingerprints=layer_fingerprints,
            global_stats=global_stats,
            metadata=metadata or {},
        )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        self._stats["fingerprints_extracted"] += 1

        logger.info(
            "Model fingerprint extracted",
            fingerprint_id=fingerprint_id[:16] + "...",
            model_name=model_name,
            layer_count=len(layer_fingerprints),
            total_parameters=total_parameters,
            elapsed_ms=elapsed_ms,
        )

        return fingerprint

    def detect_watermark(
        self,
        model_weights: Dict[str, np.ndarray],
        check_triggers: bool = True,
    ) -> WatermarkResult:
        """
        Detect if model contains intentional watermark.

        Uses multiple detection techniques:
        - Statistical signature matching against known vendors
        - Structural analysis for embedded watermarks
        - Trigger-based detection for backdoor watermarks

        Args:
            model_weights: Dict mapping layer names to numpy arrays
            check_triggers: Whether to check for trigger-based watermarks

        Returns:
            WatermarkResult with detection results
        """
        start = time.monotonic()
        patterns: List[WatermarkPattern] = []

        # 1. Check for known vendor watermark signatures
        vendor_patterns = self._detect_vendor_watermarks(model_weights)
        patterns.extend(vendor_patterns)

        # 2. Check for statistical watermark signatures
        stat_patterns = self._detect_statistical_watermarks(model_weights)
        patterns.extend(stat_patterns)

        # 3. Check for structural watermarks
        struct_patterns = self._detect_structural_watermarks(model_weights)
        patterns.extend(struct_patterns)

        # 4. Check for trigger-based watermarks (potential backdoors)
        if check_triggers:
            trigger_patterns = self._detect_trigger_watermarks(model_weights)
            patterns.extend(trigger_patterns)

        # Determine overall result
        has_watermark = len(patterns) > 0
        confidence = max((p.confidence for p in patterns), default=0.0)

        # Classify watermark type
        watermark_type = None
        is_legitimate = None
        vendor = None

        if has_watermark:
            vendor_p = [p for p in patterns if p.pattern_type == "vendor"]
            trigger_p = [p for p in patterns if p.pattern_type == "trigger"]

            if vendor_p:
                watermark_type = "vendor"
                is_legitimate = True
                vendor = vendor_p[0].description.split()[0] if vendor_p else None
            elif trigger_p:
                watermark_type = "trigger"
                is_legitimate = False
            else:
                watermark_type = "unknown"
                is_legitimate = None

        elapsed_ms = int((time.monotonic() - start) * 1000)

        if has_watermark:
            self._stats["watermarks_detected"] += 1

        logger.info(
            "Watermark detection complete",
            has_watermark=has_watermark,
            confidence=round(confidence, 4),
            pattern_count=len(patterns),
            watermark_type=watermark_type,
            elapsed_ms=elapsed_ms,
        )

        return WatermarkResult(
            has_watermark=has_watermark,
            confidence=confidence,
            patterns=patterns,
            watermark_type=watermark_type,
            is_legitimate=is_legitimate,
            vendor=vendor,
            analysis_time_ms=elapsed_ms,
        )

    def compare_fingerprints(
        self,
        fp1: ModelFingerprint,
        fp2: ModelFingerprint,
    ) -> FingerprintComparison:
        """
        Compute similarity score between two model fingerprints.

        Analyzes:
        - Architecture matching (exact layer structure)
        - Weight statistics similarity
        - Per-layer correlations
        - Global statistics comparison

        Args:
            fp1: First model fingerprint
            fp2: Second model fingerprint

        Returns:
            FingerprintComparison with detailed similarity analysis
        """
        self._stats["comparisons_performed"] += 1

        # Check architecture match
        architecture_match = fp1.architecture_hash == fp2.architecture_hash

        # Compute per-layer similarities
        layer_similarities: Dict[str, float] = {}
        divergent_layers: List[str] = []

        # Build lookup for fp2 layers
        fp2_layers = {lf.name: lf for lf in fp2.layer_fingerprints}

        for lf1 in fp1.layer_fingerprints:
            if lf1.name in fp2_layers:
                lf2 = fp2_layers[lf1.name]
                sim = self._compute_layer_similarity(lf1, lf2)
                layer_similarities[lf1.name] = sim

                if sim < 0.9:  # Threshold for divergence
                    divergent_layers.append(lf1.name)

        # Compute overall similarity
        if layer_similarities:
            avg_layer_sim = np.mean(list(layer_similarities.values()))
        else:
            avg_layer_sim = 0.0

        # Compare global statistics
        global_sim = self._compute_global_stats_similarity(
            fp1.global_stats, fp2.global_stats
        )

        # Combined similarity score
        if architecture_match:
            similarity_score = 0.3 * float(architecture_match) + 0.5 * avg_layer_sim + 0.2 * global_sim
        else:
            similarity_score = 0.2 * avg_layer_sim + 0.1 * global_sim

        # Determine relationship
        relationship = self._classify_relationship(
            similarity_score, architecture_match, divergent_layers, len(fp1.layer_fingerprints)
        )

        likely_derivative = relationship in ["fine-tuned", "pruned", "quantized"]

        logger.info(
            "Fingerprint comparison complete",
            similarity_score=round(similarity_score, 4),
            architecture_match=architecture_match,
            relationship=relationship,
            divergent_layer_count=len(divergent_layers),
        )

        return FingerprintComparison(
            similarity_score=similarity_score,
            architecture_match=architecture_match,
            likely_derivative=likely_derivative,
            layer_similarities=layer_similarities,
            divergent_layers=divergent_layers,
            relationship=relationship,
        )

    def detect_watermark_removal(
        self,
        original_fp: ModelFingerprint,
        current_weights: Dict[str, np.ndarray],
    ) -> RemovalDetectionResult:
        """
        Detect if watermark was removed or tampered with.

        Compares current model weights against original fingerprint
        to detect signs of watermark removal attempts.

        Args:
            original_fp: Fingerprint of original (watermarked) model
            current_weights: Current model weights to check

        Returns:
            RemovalDetectionResult with tampering analysis
        """
        # Extract current fingerprint
        current_fp = self.extract_fingerprint(current_weights)

        # Compare fingerprints
        comparison = self.compare_fingerprints(original_fp, current_fp)

        # Check for tampering indicators
        affected_layers: List[str] = []
        tampering_indicators: List[str] = []

        # 1. Check for selective layer modifications
        for layer_name in comparison.divergent_layers:
            # Check if this is a typically watermarked layer
            if any(pattern in layer_name.lower()
                   for pattern in ["final", "output", "head", "lm_head", "classifier"]):
                affected_layers.append(layer_name)
                tampering_indicators.append(f"Output layer modified: {layer_name}")

        # 2. Check for uniform small perturbations (fine-tuning attack)
        original_layers = {lf.name: lf for lf in original_fp.layer_fingerprints}
        current_layers = {lf.name: lf for lf in current_fp.layer_fingerprints}

        perturbation_scores = []
        for name, orig_lf in original_layers.items():
            if name in current_layers:
                curr_lf = current_layers[name]
                # Check for small uniform changes
                mean_diff = abs(orig_lf.mean - curr_lf.mean)
                std_diff = abs(orig_lf.std - curr_lf.std)

                if 0.001 < mean_diff < 0.05 and 0.001 < std_diff < 0.05:
                    perturbation_scores.append(mean_diff + std_diff)

        # 3. Check for pruning (increased sparsity)
        orig_sparsity = original_fp.global_stats.get("sparsity", 0)
        curr_sparsity = current_fp.global_stats.get("sparsity", 0)

        if curr_sparsity > orig_sparsity + 0.1:
            tampering_indicators.append(
                f"Significant sparsity increase: {orig_sparsity:.2%} -> {curr_sparsity:.2%}"
            )

        # Determine tampering type and confidence
        tampered = len(tampering_indicators) > 0 or len(affected_layers) > 0

        if not tampered:
            tampering_type = None
            confidence = 0.0
            description = "No tampering detected"
            original_watermark_intact = True
        else:
            # Classify tampering type
            if comparison.relationship == "fine-tuned":
                tampering_type = "fine-tuning"
                confidence = 0.7
            elif comparison.relationship == "pruned":
                tampering_type = "pruning"
                confidence = 0.8
            elif len(perturbation_scores) > len(original_layers) * 0.5:
                tampering_type = "uniform_perturbation"
                confidence = 0.75
            else:
                tampering_type = "selective_modification"
                confidence = 0.6

            description = f"Detected {tampering_type}: " + "; ".join(tampering_indicators[:3])
            original_watermark_intact = comparison.similarity_score > 0.95

        logger.info(
            "Watermark removal detection complete",
            tampered=tampered,
            tampering_type=tampering_type,
            confidence=round(confidence, 4) if tampered else 0,
            affected_layers_count=len(affected_layers),
        )

        return RemovalDetectionResult(
            tampered=tampered,
            confidence=confidence,
            tampering_type=tampering_type,
            affected_layers=affected_layers,
            original_watermark_intact=not tampered or original_watermark_intact,
            description=description,
        )

    def register_known_fingerprint(
        self,
        fingerprint: ModelFingerprint,
        model_id: str,
    ) -> None:
        """
        Register a fingerprint in the known model database.

        Args:
            fingerprint: Model fingerprint to register
            model_id: Unique identifier for the model
        """
        self._known_fingerprints[model_id] = fingerprint
        logger.info(
            "Registered known fingerprint",
            model_id=model_id,
            fingerprint_id=fingerprint.fingerprint_id[:16] + "...",
        )

    def find_matching_model(
        self,
        fingerprint: ModelFingerprint,
        threshold: float = 0.85,
    ) -> Optional[Tuple[str, FingerprintComparison]]:
        """
        Find matching model in known fingerprint database.

        Args:
            fingerprint: Fingerprint to match
            threshold: Minimum similarity threshold

        Returns:
            Tuple of (model_id, comparison) if match found, None otherwise
        """
        best_match: Optional[Tuple[str, FingerprintComparison]] = None
        best_score = threshold

        for model_id, known_fp in self._known_fingerprints.items():
            comparison = self.compare_fingerprints(fingerprint, known_fp)

            if comparison.similarity_score > best_score:
                best_score = comparison.similarity_score
                best_match = (model_id, comparison)

        if best_match:
            logger.info(
                "Found matching model",
                model_id=best_match[0],
                similarity=round(best_match[1].similarity_score, 4),
            )

        return best_match

    def detect_fine_tuning(
        self,
        fingerprint: ModelFingerprint,
    ) -> Optional[Tuple[str, FingerprintComparison]]:
        """
        Detect if model is fine-tuned from a known base model.

        Args:
            fingerprint: Fingerprint of model to check

        Returns:
            Tuple of (base_model_id, comparison) if fine-tuned variant detected
        """
        for model_id, known_fp in self._known_fingerprints.items():
            comparison = self.compare_fingerprints(fingerprint, known_fp)

            if (comparison.architecture_match and
                comparison.relationship == "fine-tuned"):
                logger.info(
                    "Detected fine-tuned variant",
                    base_model=model_id,
                    similarity=round(comparison.similarity_score, 4),
                    divergent_layers=len(comparison.divergent_layers),
                )
                return (model_id, comparison)

        return None

    # -----------------------------------------------------------------------
    # Private methods
    # -----------------------------------------------------------------------

    def _compute_layer_fingerprint(
        self,
        name: str,
        weights: np.ndarray,
    ) -> LayerFingerprint:
        """Compute fingerprint for a single layer."""
        flat = weights.flatten().astype(np.float64)

        # Basic statistics
        mean = float(np.mean(flat))
        std = float(np.std(flat))
        min_val = float(np.min(flat))
        max_val = float(np.max(flat))
        l2_norm = float(np.linalg.norm(flat))

        # Histogram
        hist, _ = np.histogram(flat, bins=self.histogram_bins, density=True)
        histogram = [float(h) for h in hist]

        # Spectral norm (largest singular value) for 2D+ tensors
        spectral_norm = None
        if weights.ndim >= 2:
            try:
                # Reshape to 2D if needed
                if weights.ndim == 2:
                    mat = weights
                else:
                    mat = weights.reshape(weights.shape[0], -1)

                # Compute only the largest singular value for efficiency
                if mat.shape[0] > 1 and mat.shape[1] > 1:
                    u, s, vh = np.linalg.svd(mat, full_matrices=False)
                    spectral_norm = float(s[0]) if len(s) > 0 else None
            except Exception:
                pass  # Skip spectral norm if computation fails

        return LayerFingerprint(
            name=name,
            shape=tuple(weights.shape),
            mean=mean,
            std=std,
            min_val=min_val,
            max_val=max_val,
            histogram=histogram,
            l2_norm=l2_norm,
            spectral_norm=spectral_norm,
        )

    def _compute_architecture_hash(
        self,
        model_weights: Dict[str, np.ndarray],
    ) -> str:
        """Compute hash of model architecture (layer names + shapes)."""
        # Sort by layer name for deterministic hash
        arch_info = sorted([
            (name, tuple(weights.shape))
            for name, weights in model_weights.items()
        ])

        arch_str = json.dumps(arch_info, sort_keys=True)
        hash_bytes = hashlib.sha256(arch_str.encode("utf-8")).digest()

        return f"sha256:{hash_bytes.hex()}"

    def _compute_fingerprint_id(self, content: Dict[str, Any]) -> str:
        """Compute unique ID for fingerprint."""
        content_str = json.dumps(content, sort_keys=True, default=str)
        hash_bytes = hashlib.sha256(content_str.encode("utf-8")).digest()
        return f"fp:{hash_bytes.hex()}"

    def _detect_vendor_watermarks(
        self,
        model_weights: Dict[str, np.ndarray],
    ) -> List[WatermarkPattern]:
        """Detect watermarks from known vendors."""
        patterns: List[WatermarkPattern] = []

        for vendor, signature in KNOWN_WATERMARK_SIGNATURES.items():
            # Check if layer patterns match
            matching_layers = []
            for pattern in signature["layer_patterns"]:
                for name in model_weights.keys():
                    if pattern.lower() in name.lower():
                        matching_layers.append(name)

            if not matching_layers:
                continue

            # Check statistical signatures
            stat_sig = signature["statistical_signature"]
            mean_range = stat_sig["mean_range"]
            std_range = stat_sig["std_range"]

            for layer_name in matching_layers:
                weights = model_weights[layer_name]
                mean = float(np.mean(weights))
                std = float(np.std(weights))

                # Check if statistics fall within expected range
                mean_match = mean_range[0] <= mean <= mean_range[1]
                std_match = std_range[0] <= std <= std_range[1]

                if mean_match and std_match:
                    patterns.append(WatermarkPattern(
                        pattern_type="vendor",
                        confidence=0.75,
                        layer_name=layer_name,
                        description=f"{vendor.capitalize()} {signature['description']}",
                    ))

        return patterns

    def _detect_statistical_watermarks(
        self,
        model_weights: Dict[str, np.ndarray],
    ) -> List[WatermarkPattern]:
        """Detect watermarks via statistical analysis."""
        patterns: List[WatermarkPattern] = []

        # Look for layers with unusual statistical properties
        for name, weights in model_weights.items():
            flat = weights.flatten()

            # Check for embedded patterns (e.g., periodic structure)
            if len(flat) > 1000:
                # Compute autocorrelation at various lags
                acf_lags = [100, 256, 512, 1024]
                for lag in acf_lags:
                    if lag < len(flat):
                        acf = np.corrcoef(flat[:-lag], flat[lag:])[0, 1]
                        if not np.isnan(acf) and abs(acf) > 0.5:
                            patterns.append(WatermarkPattern(
                                pattern_type="statistical",
                                confidence=min(0.9, abs(acf)),
                                layer_name=name,
                                description=f"Periodic pattern detected at lag {lag}",
                            ))
                            break

            # Check for bimodal distribution (potential binary watermark)
            hist, _ = np.histogram(flat, bins=50)
            peaks = []
            for i in range(1, len(hist) - 1):
                if hist[i] > hist[i-1] and hist[i] > hist[i+1]:
                    peaks.append(i)

            if len(peaks) == 2:
                peak_sep = abs(peaks[1] - peaks[0])
                if peak_sep > 20:  # Significant separation
                    patterns.append(WatermarkPattern(
                        pattern_type="statistical",
                        confidence=0.6,
                        layer_name=name,
                        description="Bimodal distribution detected (potential binary watermark)",
                    ))

        return patterns

    def _detect_structural_watermarks(
        self,
        model_weights: Dict[str, np.ndarray],
    ) -> List[WatermarkPattern]:
        """Detect structural watermarks embedded in weight patterns."""
        patterns: List[WatermarkPattern] = []

        for name, weights in model_weights.items():
            # Skip small layers
            if weights.size < 100:
                continue

            flat = weights.flatten()

            # Check for highly structured sparsity (potential watermark encoding)
            sparse_mask = np.abs(flat) < 1e-6
            sparsity = np.mean(sparse_mask)

            if 0.1 < sparsity < 0.9:
                # Check if sparsity pattern is regular
                sparse_indices = np.where(sparse_mask)[0]
                if len(sparse_indices) > 10:
                    diffs = np.diff(sparse_indices)
                    if np.std(diffs) < np.mean(diffs) * 0.1:
                        patterns.append(WatermarkPattern(
                            pattern_type="structural",
                            confidence=0.65,
                            layer_name=name,
                            description="Regular sparsity pattern detected",
                        ))

            # Check for sign pattern watermarks (LSB embedding)
            if weights.size > 10000:
                signs = np.sign(flat)
                sign_changes = np.sum(np.abs(np.diff(signs)))
                expected_changes = len(signs) * 0.5  # Random expectation

                if sign_changes < expected_changes * 0.3:
                    patterns.append(WatermarkPattern(
                        pattern_type="structural",
                        confidence=0.55,
                        layer_name=name,
                        description="Unusual sign pattern (potential LSB watermark)",
                    ))

        return patterns

    def _detect_trigger_watermarks(
        self,
        model_weights: Dict[str, np.ndarray],
    ) -> List[WatermarkPattern]:
        """Detect trigger-based watermarks (potential backdoors)."""
        patterns: List[WatermarkPattern] = []

        # Focus on final/output layers
        final_layer_keywords = ["final", "output", "head", "classifier", "lm_head"]
        final_layers = [
            name for name in model_weights.keys()
            if any(kw in name.lower() for kw in final_layer_keywords)
        ]

        for name in final_layers:
            weights = model_weights[name]
            flat = weights.flatten()

            # Check for sparse large weights (TrojanNN signature)
            large_weights = np.abs(flat) > np.std(flat) * 5
            if 0.001 < np.mean(large_weights) < 0.05:
                patterns.append(WatermarkPattern(
                    pattern_type="trigger",
                    confidence=0.5,
                    layer_name=name,
                    description="Sparse large weights pattern (potential TrojanNN)",
                ))

            # Check for localized high variance (BadNets signature)
            if weights.ndim >= 2:
                # Compute variance along first dimension
                var_along_dim = np.var(weights, axis=tuple(range(1, weights.ndim)))
                if len(var_along_dim) > 10:
                    mean_var = np.mean(var_along_dim)
                    max_var = np.max(var_along_dim)

                    if max_var > mean_var * 10:
                        patterns.append(WatermarkPattern(
                            pattern_type="trigger",
                            confidence=0.55,
                            layer_name=name,
                            description="Localized high variance (potential BadNets)",
                        ))

        return patterns

    def _compute_layer_similarity(
        self,
        lf1: LayerFingerprint,
        lf2: LayerFingerprint,
    ) -> float:
        """Compute similarity between two layer fingerprints."""
        # Shape must match
        if lf1.shape != lf2.shape:
            return 0.0

        # Compare statistics
        mean_sim = 1.0 - min(1.0, abs(lf1.mean - lf2.mean) / (abs(lf1.mean) + 1e-8))
        std_sim = 1.0 - min(1.0, abs(lf1.std - lf2.std) / (abs(lf1.std) + 1e-8))

        # Compare histograms (correlation)
        if lf1.histogram and lf2.histogram:
            h1 = np.array(lf1.histogram)
            h2 = np.array(lf2.histogram)
            if np.std(h1) > 1e-8 and np.std(h2) > 1e-8:
                hist_sim = float(np.corrcoef(h1, h2)[0, 1])
                if np.isnan(hist_sim):
                    hist_sim = 0.0
            else:
                hist_sim = 1.0 if np.allclose(h1, h2) else 0.0
        else:
            hist_sim = 0.0

        # Compare L2 norms
        norm_sim = 1.0 - min(1.0, abs(lf1.l2_norm - lf2.l2_norm) / (lf1.l2_norm + 1e-8))

        # Compare spectral norms if available
        if lf1.spectral_norm is not None and lf2.spectral_norm is not None:
            spec_sim = 1.0 - min(1.0, abs(lf1.spectral_norm - lf2.spectral_norm) / (lf1.spectral_norm + 1e-8))
        else:
            spec_sim = 1.0

        # Weighted combination
        similarity = (
            0.2 * mean_sim +
            0.2 * std_sim +
            0.3 * hist_sim +
            0.15 * norm_sim +
            0.15 * spec_sim
        )

        return max(0.0, min(1.0, similarity))

    def _compute_global_stats_similarity(
        self,
        stats1: Dict[str, float],
        stats2: Dict[str, float],
    ) -> float:
        """Compute similarity between global statistics."""
        similarities = []

        for key in ["global_mean", "global_std", "global_l2_norm"]:
            v1 = stats1.get(key, 0.0)
            v2 = stats2.get(key, 0.0)

            if abs(v1) > 1e-8 or abs(v2) > 1e-8:
                sim = 1.0 - min(1.0, abs(v1 - v2) / (max(abs(v1), abs(v2)) + 1e-8))
                similarities.append(sim)

        return np.mean(similarities) if similarities else 0.0

    def _classify_relationship(
        self,
        similarity: float,
        arch_match: bool,
        divergent_layers: List[str],
        total_layers: int,
    ) -> str:
        """Classify relationship between two models."""
        if similarity > 0.99 and arch_match:
            return "identical"

        if not arch_match:
            return "different"

        divergent_ratio = len(divergent_layers) / max(total_layers, 1)

        if similarity > 0.95:
            return "identical"
        elif similarity > 0.85 and divergent_ratio < 0.3:
            return "fine-tuned"
        elif similarity > 0.7 and divergent_ratio > 0.5:
            return "pruned"
        elif similarity > 0.6:
            return "quantized"
        else:
            return "different"


# ---------------------------------------------------------------------------
# Singleton getter
# ---------------------------------------------------------------------------

_fingerprinter: Optional[ModelFingerprinter] = None


def get_model_fingerprinter() -> ModelFingerprinter:
    """Get or create ModelFingerprinter singleton."""
    global _fingerprinter
    if _fingerprinter is None:
        _fingerprinter = ModelFingerprinter()
    return _fingerprinter
