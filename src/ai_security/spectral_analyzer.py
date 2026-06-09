"""
Spectral analyzer for neural backdoor detection via SVD analysis.

Performs SVD decomposition on weight matrices to detect spectral signatures
of neural backdoors. Key detection signals include:
- Outlier singular values (> 2 std from mean)
- Abnormal top singular value dominance ratios
- Large spectral gaps between consecutive singular values
- Clustering anomalies in right singular vectors

This module uses the weight extraction infrastructure from weight_extractors.py
and follows the same patterns as weight_analyzer.py for consistency.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog
from scipy import linalg as scipy_linalg
from scipy.sparse import linalg as sparse_linalg

from .weight_extractors import get_extractor, get_extractor_for_file

logger = structlog.get_logger()


@dataclass
class SpectralLayerResult:
    """
    Spectral analysis result for a single layer's weight matrix.

    Attributes:
        name: Layer name (e.g., "encoder.layer.0.weight")
        shape: Weight matrix shape (2D after reshaping)
        rank: Computed matrix rank
        singular_values: Top-k singular values (descending order)
        sv_outliers: Indices of outlier singular values
        top_sv_ratio: sv[0]/sv[1] dominance ratio (how much largest SV dominates)
        spectral_gap: Maximum gap between consecutive singular values
        clustering_anomaly: True if clustering analysis detects anomaly (Plan 02)
        anomaly_score: Layer spectral anomaly score (0.0-1.0)
    """

    name: str
    shape: Tuple[int, int]
    rank: int
    singular_values: List[float]
    sv_outliers: List[int]
    top_sv_ratio: float
    spectral_gap: float
    clustering_anomaly: bool = False
    anomaly_score: float = 0.0


@dataclass
class SpectralAnalysisResult:
    """
    Result of spectral analysis on a model's weight matrices.

    Attributes:
        analyzed: True if analysis completed successfully
        spectral_score: Overall spectral anomaly score (0.0-1.0)
        layers_analyzed: Number of layers analyzed
        outlier_layers: Names of layers with detected anomalies
        layer_results: Detailed results for each layer
        model_format: Detected or specified model format
        file_path: Source file path (if from file)
        analysis_time_ms: Time taken for analysis in milliseconds
        error: Error message if analysis failed
    """

    analyzed: bool
    spectral_score: float = 0.0
    layers_analyzed: int = 0
    outlier_layers: List[str] = field(default_factory=list)
    layer_results: List[SpectralLayerResult] = field(default_factory=list)
    model_format: str = ""
    file_path: Optional[str] = None
    analysis_time_ms: int = 0
    error: Optional[str] = None


# Default layer skip patterns (layers with legitimately different spectral properties)
DEFAULT_SKIP_PATTERNS = [
    r".*\.bias$",  # Biases (1D, not suitable for SVD)
    r".*_bn\d*\..*",  # BatchNorm layers
    r".*\.norm\..*",  # LayerNorm
    r".*embed.*",  # Embeddings (different structure)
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


class SpectralAnalyzer:
    """
    Analyzes neural network weight matrices using SVD for backdoor detection.

    Performs Singular Value Decomposition on weight matrices to identify
    spectral signatures that may indicate neural backdoors. Key techniques:

    1. SVD decomposition on final layers (where backdoors typically manifest)
    2. Outlier detection in singular values using z-score method
    3. Analysis of top singular value dominance and spectral gaps
    4. Layer selection focusing on 2D weight matrices

    Attributes:
        sv_threshold: Z-score threshold for singular value outlier detection
        top_k_layers: Number of final layers to analyze
        max_rank: Maximum SVD rank to compute for truncated SVD
        skip_patterns: Regex patterns for layers to skip
    """

    def __init__(
        self,
        sv_threshold: float = 2.0,
        top_k_layers: int = 3,
        max_rank: int = 100,
        skip_patterns: Optional[List[str]] = None,
    ):
        """
        Initialize the SpectralAnalyzer.

        Args:
            sv_threshold: Z-score threshold for SV outlier detection (default 2.0)
            top_k_layers: Number of final layers to analyze (default 3)
            max_rank: Maximum SVD rank for truncated SVD (default 100)
            skip_patterns: Custom regex patterns for layers to skip.
                          If None, uses DEFAULT_SKIP_PATTERNS.
        """
        self.sv_threshold = sv_threshold
        self.top_k_layers = top_k_layers
        self.max_rank = max_rank
        self.skip_patterns = (
            skip_patterns if skip_patterns is not None else DEFAULT_SKIP_PATTERNS
        )
        self._compiled_patterns = [re.compile(p) for p in self.skip_patterns]
        self._stats = {
            "total_scans": 0,
            "successful_scans": 0,
            "failed_scans": 0,
            "outliers_detected": 0,
            "total_layers_analyzed": 0,
        }

        logger.debug(
            "SpectralAnalyzer initialized",
            sv_threshold=sv_threshold,
            top_k_layers=top_k_layers,
            max_rank=max_rank,
            skip_patterns_count=len(self.skip_patterns),
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of the current statistics."""
        return dict(self._stats)

    def _should_skip_layer(self, name: str) -> bool:
        """
        Check if a layer should be skipped based on name patterns.

        Args:
            name: Layer name to check

        Returns:
            True if the layer should be skipped
        """
        for pattern in self._compiled_patterns:
            if pattern.match(name):
                return True
        return False

    def _reshape_to_2d(self, weights: np.ndarray) -> Optional[np.ndarray]:
        """
        Reshape weight tensor to 2D for SVD analysis.

        Args:
            weights: Weight tensor (any shape)

        Returns:
            2D numpy array, or None if cannot reshape (e.g., 1D tensor)
        """
        if weights.ndim == 2:
            return weights
        elif weights.ndim == 4:
            # Conv layer: (out_channels, in_channels, k_h, k_w) -> (out, in * k_h * k_w)
            out_channels = weights.shape[0]
            return weights.reshape(out_channels, -1)
        elif weights.ndim == 1:
            # 1D tensor (bias) - cannot perform SVD
            logger.debug("Skipping 1D tensor for SVD", shape=weights.shape)
            return None
        elif weights.ndim == 3:
            # 3D tensor - reshape to (first_dim, rest)
            return weights.reshape(weights.shape[0], -1)
        else:
            # Higher dimensional - flatten to 2D
            return weights.reshape(weights.shape[0], -1)

    def _perform_svd(
        self, weights: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Perform SVD decomposition on weight matrix.

        Uses full SVD for small matrices, truncated SVD for large matrices
        to maintain efficiency.

        Args:
            weights: 2D weight matrix

        Returns:
            Tuple of (u, s, vh) where:
            - u: Left singular vectors (m x k)
            - s: Singular values (k,) in descending order
            - vh: Right singular vectors (k x n)
        """
        m, n = weights.shape
        min_dim = min(m, n)
        total_elements = m * n

        # Threshold for using truncated SVD
        # Use truncated if matrix is very large (> 10000 elements in min dimension)
        # or total elements > 100 million
        use_truncated = min_dim > 10000 or total_elements > 100_000_000

        if use_truncated:
            # Truncated SVD for large matrices
            k = min(self.max_rank, min_dim - 1)
            if k < 1:
                k = 1

            logger.debug(
                "Using truncated SVD",
                shape=weights.shape,
                k=k,
            )

            try:
                # scipy.sparse.linalg.svds returns singular values in ascending order
                u, s, vh = sparse_linalg.svds(
                    weights.astype(np.float64), k=k, return_singular_vectors=True
                )
                # Sort in descending order
                idx = np.argsort(s)[::-1]
                s = s[idx]
                u = u[:, idx]
                vh = vh[idx, :]
            except Exception as e:
                logger.warning(
                    "Truncated SVD failed, falling back to full SVD",
                    error=str(e),
                    shape=weights.shape,
                )
                u, s, vh = scipy_linalg.svd(weights, full_matrices=False)
        else:
            # Full SVD for smaller matrices
            logger.debug(
                "Using full SVD",
                shape=weights.shape,
            )
            u, s, vh = scipy_linalg.svd(weights, full_matrices=False)

        return u, s, vh

    def _select_final_layers(
        self, weights_dict: Dict[str, np.ndarray], top_k: int
    ) -> List[str]:
        """
        Select final layers suitable for spectral analysis.

        Filters to keep only 2D or 4D weight tensors (skips 1D biases),
        skips layers matching skip patterns, and returns last top_k layers.

        Args:
            weights_dict: Dictionary mapping layer names to weight tensors
            top_k: Number of final layers to select

        Returns:
            List of layer names (last top_k suitable layers)
        """
        suitable_layers = []

        for name, weights in weights_dict.items():
            # Skip based on patterns
            if self._should_skip_layer(name):
                continue

            # Skip 1D tensors (biases)
            if weights.ndim == 1:
                continue

            # Skip very small tensors
            if weights.size < 10:
                continue

            suitable_layers.append(name)

        # Return last top_k layers (final layers in model)
        if len(suitable_layers) <= top_k:
            return suitable_layers

        return suitable_layers[-top_k:]

    def _detect_sv_outliers(self, singular_values: np.ndarray) -> List[int]:
        """
        Detect outlier singular values using z-score method.

        A singular value is considered an outlier if its z-score
        exceeds the threshold (default 2.0).

        Args:
            singular_values: Array of singular values

        Returns:
            List of indices where |z-score| > threshold
        """
        if len(singular_values) < 2:
            return []

        mean_sv = np.mean(singular_values)
        std_sv = np.std(singular_values)

        # Avoid division by zero
        if std_sv < 1e-8:
            return []

        z_scores = (singular_values - mean_sv) / std_sv

        outliers = [i for i, z in enumerate(z_scores) if abs(z) > self.sv_threshold]

        return outliers

    def _analyze_vector_variance(
        self, vectors: np.ndarray, threshold: float = 2.0
    ) -> List[int]:
        """
        Analyze variance of singular vectors to detect outliers.

        Identifies vectors with abnormally high or low variance compared
        to the mean variance across all vectors.

        Args:
            vectors: 2D array of shape (k, n) where k is number of vectors
            threshold: Z-score threshold for outlier detection (default 2.0)

        Returns:
            List of indices where vector variance is an outlier
        """
        if vectors.ndim != 2 or vectors.shape[0] < 2:
            return []

        # Compute variance of each vector (along axis 1)
        variances = np.var(vectors, axis=1)

        # Compute mean and std of variances
        mean_var = np.mean(variances)
        std_var = np.std(variances)

        # Avoid division by zero
        if std_var < 1e-8:
            return []

        # Compute z-scores for variances
        z_scores = (variances - mean_var) / std_var

        # Return indices where |z-score| exceeds threshold
        outliers = [i for i, z in enumerate(z_scores) if abs(z) > threshold]

        return outliers

    def _check_bimodality(self, vector: np.ndarray) -> float:
        """
        Check if a vector has a bimodal distribution.

        Uses histogram analysis to detect two separated peaks,
        which can indicate backdoor clustering in singular vectors.

        Args:
            vector: 1D array of vector components

        Returns:
            Bimodality score between 0.0 (unimodal) and 1.0 (strongly bimodal)
        """
        if len(vector) < 10:
            return 0.0

        # Compute histogram with 20 bins
        hist, bin_edges = np.histogram(vector, bins=20)

        # Normalize histogram
        hist_normalized = hist / (np.sum(hist) + 1e-8)

        # Find significant peaks (local maxima with minimum height)
        # A peak must be higher than its neighbors and meet minimum height
        peaks = []
        min_height = 0.05  # Minimum 5% of total to be considered a significant peak
        for i in range(1, len(hist) - 1):
            if hist_normalized[i] > hist_normalized[i - 1] and \
               hist_normalized[i] > hist_normalized[i + 1] and \
               hist_normalized[i] >= min_height:
                peaks.append((i, hist_normalized[i]))

        # Need at least 2 significant peaks for bimodality
        if len(peaks) < 2:
            return 0.0

        # Sort peaks by height (descending) and take top 2
        peaks.sort(key=lambda x: x[1], reverse=True)
        top_peaks = peaks[:2]

        # Check peak separation (distance in bins)
        peak_indices = [p[0] for p in top_peaks]
        peak_separation = abs(peak_indices[0] - peak_indices[1])

        # Also check for a valley between peaks (histogram should dip)
        min_idx, max_idx = min(peak_indices), max(peak_indices)
        if max_idx - min_idx < 2:
            return 0.0  # Peaks too close together

        valley = min(hist_normalized[min_idx:max_idx + 1])
        avg_peak_height = (top_peaks[0][1] + top_peaks[1][1]) / 2

        # Valley should be significantly lower than peaks for true bimodality
        valley_depth_ratio = valley / (avg_peak_height + 1e-8)
        if valley_depth_ratio > 0.7:  # Valley not deep enough
            return 0.0

        # Bimodality score based on separation and valley depth
        # Peaks at least 5 bins apart with deep valley indicate bimodality
        if peak_separation >= 5:
            # Score increases with separation, max 1.0 at 10+ bins apart
            separation_score = min(1.0, peak_separation / 10.0)
            # Bonus for deeper valley
            valley_score = 1.0 - valley_depth_ratio
            return separation_score * (0.5 + 0.5 * valley_score)

        return 0.0

    def _analyze_spectral_clustering(
        self, vh: np.ndarray, top_k: int = 10
    ) -> Dict[str, any]:
        """
        Analyze top-k right singular vectors for clustering anomalies.

        Backdoored models often show:
        - Abnormal variance in specific singular vectors
        - Bimodal distributions in vector components

        Args:
            vh: Right singular vectors matrix of shape (k, n)
            top_k: Number of top vectors to analyze

        Returns:
            Dict with:
            - variance_outliers: List of indices with abnormal variance
            - bimodal_scores: List of bimodality scores for each vector
            - anomaly_detected: True if clustering anomaly detected
        """
        # Select top-k vectors
        k = min(top_k, vh.shape[0])
        top_vectors = vh[:k]

        # Analyze variance of each vector
        variance_outliers = self._analyze_vector_variance(top_vectors)

        # Check bimodality of each vector
        bimodal_scores = [self._check_bimodality(vec) for vec in top_vectors]

        # Determine if clustering anomaly exists
        # Anomaly if: variance outliers detected OR high bimodal score (>0.5)
        max_bimodal = max(bimodal_scores) if bimodal_scores else 0.0
        anomaly_detected = bool(len(variance_outliers) > 0 or max_bimodal > 0.5)

        return {
            "variance_outliers": variance_outliers,
            "bimodal_scores": bimodal_scores,
            "anomaly_detected": anomaly_detected,
        }

    def _compute_spectral_metrics(
        self, singular_values: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute spectral metrics from singular values.

        Args:
            singular_values: Array of singular values (descending order)

        Returns:
            Dict with:
            - top_sv_ratio: sv[0] / sv[1] dominance ratio
            - spectral_gap: Maximum gap between consecutive SVs
        """
        if len(singular_values) < 2:
            return {
                "top_sv_ratio": 1.0,
                "spectral_gap": 0.0,
            }

        # Top singular value dominance ratio
        top_sv_ratio = float(singular_values[0] / (singular_values[1] + 1e-8))

        # Maximum spectral gap (difference between consecutive SVs)
        gaps = np.abs(np.diff(singular_values))
        spectral_gap = float(np.max(gaps))

        return {
            "top_sv_ratio": top_sv_ratio,
            "spectral_gap": spectral_gap,
        }

    def _compute_layer_spectral_score(self, layer: SpectralLayerResult) -> float:
        """
        Compute spectral anomaly score for a single layer.

        Multi-factor scoring formula:
        - Singular value outlier factor (30%): Ratio of outlier SVs
        - Top SV dominance factor (25%): sv[0]/sv[1] ratio above 5
        - Spectral gap factor (25%): Max gap ratio vs mean gap
        - Clustering anomaly factor (20%): Binary (0 or 1)

        Args:
            layer: SpectralLayerResult with computed metrics

        Returns:
            Anomaly score between 0.0 and 1.0
        """
        factors = []

        # Singular value outlier factor (30% weight)
        if layer.singular_values:
            sv_count = len(layer.singular_values)
            outlier_count = len(layer.sv_outliers)
            sv_ratio = outlier_count / sv_count if sv_count > 0 else 0.0
            # 20% outliers -> 1.0 (multiply by 5)
            sv_factor = min(1.0, sv_ratio * 5)
            factors.append(sv_factor * 0.3)
        else:
            factors.append(0.0)

        # Top singular value dominance factor (25% weight)
        if layer.top_sv_ratio > 5:
            # Normalize: (ratio - 5) / 10, capped at 1.0
            # ratio > 15 -> 1.0
            dom_factor = min(1.0, (layer.top_sv_ratio - 5) / 10)
            factors.append(dom_factor * 0.25)
        else:
            factors.append(0.0)

        # Spectral gap factor (25% weight)
        if layer.singular_values and len(layer.singular_values) > 1:
            svs = np.array(layer.singular_values)
            gaps = np.abs(np.diff(svs))
            mean_gap = float(np.mean(gaps)) + 1e-8
            max_gap_ratio = float(np.max(gaps)) / mean_gap
            # Normalize: max_gap_ratio / 10, capped at 1.0
            gap_factor = min(1.0, max_gap_ratio / 10)
            factors.append(gap_factor * 0.25)
        else:
            factors.append(0.0)

        # Clustering anomaly factor (20% weight)
        cluster_factor = 1.0 if layer.clustering_anomaly else 0.0
        factors.append(cluster_factor * 0.2)

        return sum(factors)

    def _calculate_spectral_score(
        self, layer_results: List[SpectralLayerResult]
    ) -> float:
        """
        Calculate overall spectral anomaly score from layer results.

        Returns the maximum anomaly score across all analyzed layers.

        Args:
            layer_results: List of SpectralLayerResult from analyzed layers

        Returns:
            Maximum spectral anomaly score (0.0-1.0)
        """
        if not layer_results:
            return 0.0
        return max(layer.anomaly_score for layer in layer_results)

    def _analyze_layer(self, name: str, weights: np.ndarray) -> Optional[SpectralLayerResult]:
        """
        Analyze a single layer's weight matrix via SVD.

        Args:
            name: Layer name
            weights: Weight tensor (will be reshaped to 2D)

        Returns:
            SpectralLayerResult with analysis, or None if layer cannot be analyzed
        """
        # Reshape to 2D
        weights_2d = self._reshape_to_2d(weights)
        if weights_2d is None:
            return None

        shape = (weights_2d.shape[0], weights_2d.shape[1])

        # Perform SVD
        try:
            u, s, vh = self._perform_svd(weights_2d)
        except Exception as e:
            logger.warning(
                "SVD failed for layer",
                layer=name,
                error=str(e),
            )
            return None

        # Compute rank (number of non-negligible singular values)
        # Use threshold relative to largest SV
        sv_threshold = s[0] * 1e-10 if len(s) > 0 else 1e-10
        rank = int(np.sum(s > sv_threshold))

        # Detect outliers
        sv_outliers = self._detect_sv_outliers(s)

        # Compute metrics
        metrics = self._compute_spectral_metrics(s)

        # Analyze clustering in right singular vectors
        clustering_result = self._analyze_spectral_clustering(vh, top_k=10)
        clustering_anomaly = clustering_result["anomaly_detected"]

        # Store top singular values (limit to avoid large results)
        top_k_svs = min(50, len(s))
        singular_values = [float(sv) for sv in s[:top_k_svs]]

        # Create result with initial anomaly_score = 0.0
        result = SpectralLayerResult(
            name=name,
            shape=shape,
            rank=rank,
            singular_values=singular_values,
            sv_outliers=sv_outliers,
            top_sv_ratio=metrics["top_sv_ratio"],
            spectral_gap=metrics["spectral_gap"],
            clustering_anomaly=clustering_anomaly,
            anomaly_score=0.0,
        )

        # Compute and set anomaly score using multi-factor formula
        result.anomaly_score = self._compute_layer_spectral_score(result)

        return result

    def analyze_bytes(
        self,
        data: bytes,
        format: str,
        source_name: str = "<bytes>",
    ) -> SpectralAnalysisResult:
        """
        Analyze spectral signatures from model bytes.

        Args:
            data: Raw model file bytes
            format: Model format ('safetensors', 'onnx', 'pytorch')
            source_name: Optional name for logging

        Returns:
            SpectralAnalysisResult with analysis results or error
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1

        # Get extractor for format
        try:
            extractor = get_extractor(format)
        except ValueError as e:
            self._stats["failed_scans"] += 1
            return SpectralAnalysisResult(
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
            return SpectralAnalysisResult(
                analyzed=False,
                error=f"Failed to extract weights: {str(e)}",
                model_format=format,
                file_path=source_name,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Select final layers for analysis
        layer_names = self._select_final_layers(weights, self.top_k_layers)

        # Analyze each selected layer
        layer_results = []
        outlier_layers = []

        for name in layer_names:
            result = self._analyze_layer(name, weights[name])
            if result is not None:
                layer_results.append(result)
                if len(result.sv_outliers) > 0:
                    outlier_layers.append(name)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        # Update stats
        self._stats["successful_scans"] += 1
        self._stats["outliers_detected"] += len(outlier_layers)
        self._stats["total_layers_analyzed"] += len(layer_results)

        # Calculate overall spectral score (max of layer scores)
        spectral_score = self._calculate_spectral_score(layer_results)

        logger.info(
            "Spectral analysis complete",
            source=source_name,
            format=format,
            layers_analyzed=len(layer_results),
            outlier_layers_count=len(outlier_layers),
            spectral_score=round(spectral_score, 4),
            elapsed_ms=elapsed_ms,
        )

        return SpectralAnalysisResult(
            analyzed=True,
            spectral_score=spectral_score,
            layers_analyzed=len(layer_results),
            outlier_layers=outlier_layers,
            layer_results=layer_results,
            model_format=format,
            file_path=source_name,
            analysis_time_ms=elapsed_ms,
            error=None,
        )

    def analyze_file(
        self,
        file_path: str,
        format: Optional[str] = None,
    ) -> SpectralAnalysisResult:
        """
        Analyze spectral signatures from a model file.

        Auto-detects format from file extension if not specified.

        Args:
            file_path: Path to model file
            format: Model format (auto-detected from extension if None)

        Returns:
            SpectralAnalysisResult with analysis results or error
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        path = Path(file_path)

        # Check file exists
        if not path.exists():
            self._stats["failed_scans"] += 1
            return SpectralAnalysisResult(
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
                return SpectralAnalysisResult(
                    analyzed=False,
                    error=f"Unsupported file extension: {ext}",
                    file_path=file_path,
                    analysis_time_ms=int((time.monotonic() - start) * 1000),
                )

        # Get extractor for format
        try:
            extractor = get_extractor(format)
        except ValueError as e:
            self._stats["failed_scans"] += 1
            return SpectralAnalysisResult(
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
            return SpectralAnalysisResult(
                analyzed=False,
                error=f"Failed to extract weights: {str(e)}",
                model_format=format,
                file_path=file_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
            )

        # Select final layers for analysis
        layer_names = self._select_final_layers(weights, self.top_k_layers)

        # Analyze each selected layer
        layer_results = []
        outlier_layers = []

        for name in layer_names:
            result = self._analyze_layer(name, weights[name])
            if result is not None:
                layer_results.append(result)
                if len(result.sv_outliers) > 0:
                    outlier_layers.append(name)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        # Update stats
        self._stats["successful_scans"] += 1
        self._stats["outliers_detected"] += len(outlier_layers)
        self._stats["total_layers_analyzed"] += len(layer_results)

        # Calculate overall spectral score (max of layer scores)
        spectral_score = self._calculate_spectral_score(layer_results)

        logger.info(
            "Spectral analysis complete",
            file_path=file_path,
            format=format,
            layers_analyzed=len(layer_results),
            outlier_layers_count=len(outlier_layers),
            spectral_score=round(spectral_score, 4),
            elapsed_ms=elapsed_ms,
        )

        return SpectralAnalysisResult(
            analyzed=True,
            spectral_score=spectral_score,
            layers_analyzed=len(layer_results),
            outlier_layers=outlier_layers,
            layer_results=layer_results,
            model_format=format,
            file_path=file_path,
            analysis_time_ms=elapsed_ms,
            error=None,
        )
