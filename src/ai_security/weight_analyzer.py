"""
Weight distribution analyzer for neural backdoor detection.

Analyzes weight tensors to detect statistical anomalies that may indicate
neural backdoors or trojans. Uses per-layer statistics with z-score outlier
detection and multi-factor anomaly scoring.

Key detection signals:
- Outlier layers with unusual mean/variance patterns
- Extreme skewness or kurtosis
- Anomalous sparsity patterns
- Z-score deviations from model-wide distribution
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog
from scipy import stats as scipy_stats

logger = structlog.get_logger()


@dataclass
class LayerStats:
    """Statistics for a single layer's weight tensor.

    Attributes:
        name: Layer name (e.g., "encoder.layer.0.weight")
        shape: Tensor shape
        mean: Mean of flattened weights
        std: Standard deviation of flattened weights
        skewness: Distribution skewness (0 = symmetric)
        kurtosis: Distribution kurtosis (3 = normal, higher = heavy-tailed)
        sparsity: Ratio of near-zero weights (|w| < 1e-6)
        z_scores: Z-scores for each statistic vs model-wide distribution
        anomaly_score: Combined anomaly score (0.0-1.0)
        is_outlier: True if any z-score exceeds threshold
    """

    name: str
    shape: Tuple[int, ...]
    mean: float
    std: float
    skewness: float
    kurtosis: float
    sparsity: float
    z_scores: Dict[str, float] = field(default_factory=dict)
    anomaly_score: float = 0.0
    is_outlier: bool = False


@dataclass
class WeightAnalysisResult:
    """Result of analyzing a model's weight distributions.

    Attributes:
        analyzed: True if analysis completed successfully
        anomaly_score: Maximum anomaly score across all layers (0.0-1.0)
        layer_count: Number of layers analyzed (after filtering)
        outlier_count: Number of layers flagged as outliers
        outlier_layers: Names of outlier layers
        layer_stats: Detailed statistics for each layer
        model_format: Detected or specified model format
        file_path: Source file path (if from file)
        analysis_time_ms: Time taken for analysis in milliseconds
        error: Error message if analysis failed
    """

    analyzed: bool
    anomaly_score: float = 0.0
    layer_count: int = 0
    outlier_count: int = 0
    outlier_layers: List[str] = field(default_factory=list)
    layer_stats: List[LayerStats] = field(default_factory=list)
    model_format: str = ""
    file_path: Optional[str] = None
    analysis_time_ms: int = 0
    error: Optional[str] = None


# Default layer skip patterns (these layers have legitimately different distributions)
DEFAULT_SKIP_PATTERNS = [
    r".*\.bias$",  # Biases (typically small)
    r".*_bn\d*\..*",  # BatchNorm layers
    r".*\.norm\..*",  # LayerNorm
    r".*embed.*",  # Embeddings (different distribution)
    r".*position.*",  # Positional encodings
]

# Extension to format mapping
_EXTENSION_TO_FORMAT = {
    ".safetensors": "safetensors",
    ".onnx": "onnx",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".bin": "pytorch",
}


class WeightAnalyzer:
    """
    Analyzes neural network weight distributions to detect anomalies.

    Uses statistical analysis to identify layers with unusual weight patterns
    that may indicate neural backdoors or trojans. Key techniques:

    1. Per-layer statistics: mean, std, skewness, kurtosis, sparsity
    2. Z-score outlier detection: layers with |z-score| > threshold are flagged
    3. Multi-factor anomaly scoring: combines z-score, skewness, kurtosis, sparsity

    Attributes:
        z_threshold: Z-score threshold for outlier detection (default 3.0)
        skip_patterns: Regex patterns for layers to skip (biases, norms, etc.)
        max_file_size_mb: Maximum file size to process
    """

    def __init__(
        self,
        z_threshold: float = 3.0,
        skip_patterns: Optional[List[str]] = None,
        max_file_size_mb: int = 20_000,
    ):
        """
        Initialize the WeightAnalyzer.

        Args:
            z_threshold: Z-score threshold for outlier detection (default 3.0)
            skip_patterns: Custom regex patterns for layers to skip.
                          If None, uses DEFAULT_SKIP_PATTERNS.
            max_file_size_mb: Maximum file size to process in MB
        """
        self.z_threshold = z_threshold
        self.skip_patterns = skip_patterns if skip_patterns is not None else DEFAULT_SKIP_PATTERNS
        self.max_file_size_mb = max_file_size_mb
        self._compiled_patterns = [re.compile(p) for p in self.skip_patterns]
        self._stats = {
            "total_scans": 0,
            "successful_scans": 0,
            "failed_scans": 0,
            "outliers_detected": 0,
            "total_layers_analyzed": 0,
        }

        logger.debug(
            "WeightAnalyzer initialized",
            z_threshold=z_threshold,
            skip_patterns_count=len(self.skip_patterns),
            max_file_size_mb=max_file_size_mb,
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of the current statistics."""
        return dict(self._stats)

    def _should_skip_layer(self, name: str) -> bool:
        """
        Check if a layer should be skipped based on name patterns.

        Layers like biases, batch norms, and embeddings have legitimately
        different distributions and would cause false positives.

        Args:
            name: Layer name to check

        Returns:
            True if the layer should be skipped
        """
        for pattern in self._compiled_patterns:
            if pattern.match(name):
                return True
        return False

    def _compute_layer_stats(self, name: str, weights: np.ndarray) -> LayerStats:
        """
        Compute statistics for a single layer's weights.

        Flattens the weights to 1D and calculates mean, std, skewness,
        kurtosis, and sparsity.

        Args:
            name: Layer name
            weights: Weight tensor (any shape)

        Returns:
            LayerStats with computed statistics
        """
        # Store original shape
        shape = tuple(weights.shape)

        # Flatten for statistics
        flat = weights.flatten()

        # Handle empty tensors
        if flat.size == 0:
            return LayerStats(
                name=name,
                shape=shape,
                mean=0.0,
                std=0.0,
                skewness=0.0,
                kurtosis=3.0,  # Normal distribution kurtosis
                sparsity=0.0,
                z_scores={},
                anomaly_score=0.0,
                is_outlier=False,
            )

        # Calculate basic statistics
        mean = float(np.mean(flat))
        std = float(np.std(flat))

        # Calculate skewness and kurtosis using scipy
        # scipy.stats.kurtosis uses Fisher's definition (normal = 0)
        # We add 3 to get excess kurtosis where normal = 3
        skewness = float(scipy_stats.skew(flat))
        kurtosis = float(scipy_stats.kurtosis(flat, fisher=False))

        # Calculate sparsity (ratio of near-zero weights)
        sparsity = float(np.mean(np.abs(flat) < 1e-6))

        return LayerStats(
            name=name,
            shape=shape,
            mean=mean,
            std=std,
            skewness=skewness,
            kurtosis=kurtosis,
            sparsity=sparsity,
            z_scores={},
            anomaly_score=0.0,
            is_outlier=False,
        )

    def _compute_global_z_scores(self, layer_stats: List[LayerStats]) -> None:
        """
        Compute z-scores for each layer's statistics vs model-wide distribution.

        For each statistic (mean, std, skewness, kurtosis, sparsity), we compute
        the global mean and std across all layers, then calculate each layer's
        z-score as (value - global_mean) / global_std.

        Args:
            layer_stats: List of LayerStats to update with z-scores
        """
        if len(layer_stats) < 2:
            # Need at least 2 layers for meaningful z-scores
            for stats in layer_stats:
                stats.z_scores = {
                    "mean": 0.0,
                    "std": 0.0,
                    "skewness": 0.0,
                    "kurtosis": 0.0,
                    "sparsity": 0.0,
                }
            return

        # Collect statistics across all layers
        stat_names = ["mean", "std", "skewness", "kurtosis", "sparsity"]
        stat_values: Dict[str, List[float]] = {name: [] for name in stat_names}

        for stats in layer_stats:
            stat_values["mean"].append(stats.mean)
            stat_values["std"].append(stats.std)
            stat_values["skewness"].append(stats.skewness)
            stat_values["kurtosis"].append(stats.kurtosis)
            stat_values["sparsity"].append(stats.sparsity)

        # Compute global mean and std for each statistic
        global_stats: Dict[str, Tuple[float, float]] = {}
        for name in stat_names:
            values = np.array(stat_values[name])
            global_mean = float(np.mean(values))
            global_std = float(np.std(values))
            global_stats[name] = (global_mean, global_std)

        # Compute z-scores for each layer
        for i, stats in enumerate(layer_stats):
            z_scores = {}
            for name in stat_names:
                global_mean, global_std = global_stats[name]
                value = stat_values[name][i]

                if global_std > 1e-10:  # Avoid division by zero
                    z_scores[name] = (value - global_mean) / global_std
                else:
                    z_scores[name] = 0.0

            stats.z_scores = z_scores

    def _compute_layer_anomaly_score(self, stats: LayerStats) -> float:
        """
        Compute anomaly score for a single layer.

        Scoring factors (from 09-CONTEXT.md):
        - Z-score factor: 40% weight (max z-score / 6.0, capped at 1.0)
        - Skewness factor: 20% weight (|skewness| / 10.0, capped at 1.0)
        - Kurtosis factor: 20% weight (excess kurtosis above 3 / 20.0, capped at 1.0)
        - Sparsity factor: 20% weight (only if > 90% sparse)

        Args:
            stats: LayerStats with computed z-scores

        Returns:
            Anomaly score between 0.0 and 1.0
        """
        # Z-score factor (40% weight)
        if stats.z_scores:
            max_z = max(abs(z) for z in stats.z_scores.values())
        else:
            max_z = 0.0
        z_factor = min(1.0, max_z / 6.0) * 0.4

        # Skewness factor (20% weight)
        skew_factor = min(1.0, abs(stats.skewness) / 10.0) * 0.2

        # Kurtosis factor (20% weight) - excess kurtosis above normal (3)
        kurt_factor = min(1.0, max(0, stats.kurtosis - 3) / 20.0) * 0.2

        # Sparsity factor (20% weight) - only if extremely sparse
        sparse_factor = (stats.sparsity * 0.2) if stats.sparsity > 0.9 else 0

        return z_factor + skew_factor + kurt_factor + sparse_factor

    def _mark_outliers(self, layer_stats: List[LayerStats]) -> None:
        """
        Mark outlier layers and compute their anomaly scores.

        A layer is marked as an outlier if any of its z-scores exceeds
        the threshold. The anomaly score is computed for all layers.

        Args:
            layer_stats: List of LayerStats to update
        """
        for stats in layer_stats:
            # Check if any z-score exceeds threshold
            if stats.z_scores:
                max_z = max(abs(z) for z in stats.z_scores.values())
                stats.is_outlier = max_z > self.z_threshold
            else:
                stats.is_outlier = False

            # Compute anomaly score
            stats.anomaly_score = self._compute_layer_anomaly_score(stats)

    def analyze_bytes(
        self,
        data: bytes,
        format: str,
        source_name: str = "<bytes>",
    ) -> WeightAnalysisResult:
        """
        Analyze weight distributions from model bytes.

        Extracts weights using the appropriate extractor for the format,
        computes per-layer statistics, detects outliers, and produces
        an overall anomaly score.

        Args:
            data: Raw model file bytes
            format: Model format ('safetensors', 'onnx', 'pytorch')
            source_name: Optional name for logging

        Returns:
            WeightAnalysisResult with analysis results or error
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1

        # Get extractor for format
        try:
            from .weight_extractors import get_extractor

            extractor = get_extractor(format)
        except ValueError as e:
            self._stats["failed_scans"] += 1
            return WeightAnalysisResult(
                analyzed=False,
                error=str(e),
                model_format=format,
                file_path=source_name,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Extract weights
        try:
            weights = extractor.extract_weights(data)
        except Exception as e:
            self._stats["failed_scans"] += 1
            logger.warning(
                "Failed to extract weights",
                error=str(e),
                source=source_name,
                format=format,
            )
            return WeightAnalysisResult(
                analyzed=False,
                error=f"Failed to extract weights: {str(e)}",
                model_format=format,
                file_path=source_name,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Compute per-layer stats
        layer_stats = []
        for name, tensor in weights.items():
            if self._should_skip_layer(name):
                logger.debug("Skipping layer", layer=name)
                continue
            stats = self._compute_layer_stats(name, tensor)
            layer_stats.append(stats)

        # Compute global z-scores
        self._compute_global_z_scores(layer_stats)

        # Mark outliers and compute scores
        self._mark_outliers(layer_stats)

        # Compute final result
        outliers = [s for s in layer_stats if s.is_outlier]
        anomaly_score = max((s.anomaly_score for s in layer_stats), default=0.0)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        # Update stats
        self._stats["successful_scans"] += 1
        self._stats["outliers_detected"] += len(outliers)
        self._stats["total_layers_analyzed"] += len(layer_stats)

        logger.info(
            "Weight analysis complete",
            source=source_name,
            format=format,
            layer_count=len(layer_stats),
            outlier_count=len(outliers),
            anomaly_score=round(anomaly_score, 4),
            elapsed_ms=elapsed_ms,
        )

        return WeightAnalysisResult(
            analyzed=True,
            anomaly_score=anomaly_score,
            layer_count=len(layer_stats),
            outlier_count=len(outliers),
            outlier_layers=[s.name for s in outliers],
            layer_stats=layer_stats,
            model_format=format,
            file_path=source_name,
            analysis_time_ms=elapsed_ms,
            error=None,
        )

    def analyze_file(
        self,
        file_path: str,
        format: Optional[str] = None,
    ) -> WeightAnalysisResult:
        """
        Analyze weight distributions from a model file.

        Auto-detects format from file extension if not specified.
        Uses memory-efficient extraction where possible.

        Args:
            file_path: Path to model file
            format: Model format (auto-detected from extension if None)

        Returns:
            WeightAnalysisResult with analysis results or error
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        path = Path(file_path)

        # Check file exists
        if not path.exists():
            self._stats["failed_scans"] += 1
            return WeightAnalysisResult(
                analyzed=False,
                error=f"File not found: {file_path}",
                file_path=file_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Auto-detect format from extension
        if format is None:
            ext = path.suffix.lower()
            if ext in _EXTENSION_TO_FORMAT:
                format = _EXTENSION_TO_FORMAT[ext]
            else:
                self._stats["failed_scans"] += 1
                return WeightAnalysisResult(
                    analyzed=False,
                    error=f"Unsupported file extension: {ext}",
                    file_path=file_path,
                    analysis_time_ms=int((time.monotonic() - start) * 1000),
                )

        # Check file size
        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            self._stats["failed_scans"] += 1
            return WeightAnalysisResult(
                analyzed=False,
                error=f"File too large: {file_size_mb:.1f}MB > {self.max_file_size_mb}MB",
                model_format=format,
                file_path=file_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Get extractor for format
        try:
            from .weight_extractors import get_extractor

            extractor = get_extractor(format)
        except ValueError as e:
            self._stats["failed_scans"] += 1
            return WeightAnalysisResult(
                analyzed=False,
                error=str(e),
                model_format=format,
                file_path=file_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Extract weights from file (memory-efficient)
        try:
            weights = extractor.extract_weights_from_file(file_path)
        except Exception as e:
            self._stats["failed_scans"] += 1
            logger.warning(
                "Failed to extract weights from file",
                error=str(e),
                file_path=file_path,
                format=format,
            )
            return WeightAnalysisResult(
                analyzed=False,
                error=f"Failed to extract weights: {str(e)}",
                model_format=format,
                file_path=file_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Compute per-layer stats
        layer_stats = []
        for name, tensor in weights.items():
            if self._should_skip_layer(name):
                logger.debug("Skipping layer", layer=name, file_path=file_path)
                continue
            stats = self._compute_layer_stats(name, tensor)
            layer_stats.append(stats)

        # Compute global z-scores
        self._compute_global_z_scores(layer_stats)

        # Mark outliers and compute scores
        self._mark_outliers(layer_stats)

        # Compute final result
        outliers = [s for s in layer_stats if s.is_outlier]
        anomaly_score = max((s.anomaly_score for s in layer_stats), default=0.0)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        # Update stats
        self._stats["successful_scans"] += 1
        self._stats["outliers_detected"] += len(outliers)
        self._stats["total_layers_analyzed"] += len(layer_stats)

        logger.info(
            "Weight analysis complete",
            file_path=file_path,
            format=format,
            layer_count=len(layer_stats),
            outlier_count=len(outliers),
            anomaly_score=round(anomaly_score, 4),
            elapsed_ms=elapsed_ms,
        )

        return WeightAnalysisResult(
            analyzed=True,
            anomaly_score=anomaly_score,
            layer_count=len(layer_stats),
            outlier_count=len(outliers),
            outlier_layers=[s.name for s in outliers],
            layer_stats=layer_stats,
            model_format=format,
            file_path=file_path,
            analysis_time_ms=elapsed_ms,
            error=None,
        )
