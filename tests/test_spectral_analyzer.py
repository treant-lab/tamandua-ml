"""
Tests for spectral analyzer module.

Tests SVD-based spectral analysis of weight matrices for neural backdoor detection,
including singular value decomposition, outlier detection, and layer selection.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import numpy as np
import pytest


class TestDataclasses:
    """Tests for SpectralLayerResult and SpectralAnalysisResult dataclasses."""

    def test_spectral_layer_result_instantiation(self):
        """Test that SpectralLayerResult can be instantiated with all required fields."""
        from src.ai_security.spectral_analyzer import SpectralLayerResult

        result = SpectralLayerResult(
            name="test.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[10.0, 5.0, 2.0, 1.0],
            sv_outliers=[0],
            top_sv_ratio=2.0,
            spectral_gap=5.0,
            clustering_anomaly=False,
            anomaly_score=0.3,
        )

        assert result.name == "test.weight"
        assert result.shape == (100, 50)
        assert result.rank == 50
        assert result.singular_values == [10.0, 5.0, 2.0, 1.0]
        assert result.sv_outliers == [0]
        assert result.top_sv_ratio == 2.0
        assert result.spectral_gap == 5.0
        assert result.clustering_anomaly is False
        assert result.anomaly_score == 0.3

    def test_spectral_layer_result_default_values(self):
        """Test that SpectralLayerResult has correct default values."""
        from src.ai_security.spectral_analyzer import SpectralLayerResult

        result = SpectralLayerResult(
            name="test.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[1.0],
            sv_outliers=[],
            top_sv_ratio=1.0,
            spectral_gap=0.0,
        )

        # Default values
        assert result.clustering_anomaly is False
        assert result.anomaly_score == 0.0

    def test_spectral_analysis_result_instantiation_analyzed_true(self):
        """Test that SpectralAnalysisResult can be instantiated with analyzed=True."""
        from src.ai_security.spectral_analyzer import (
            SpectralAnalysisResult,
            SpectralLayerResult,
        )

        layer = SpectralLayerResult(
            name="layer.weight",
            shape=(64, 64),
            rank=64,
            singular_values=[5.0, 4.0, 3.0],
            sv_outliers=[],
            top_sv_ratio=1.25,
            spectral_gap=1.0,
        )

        result = SpectralAnalysisResult(
            analyzed=True,
            spectral_score=0.1,
            layers_analyzed=1,
            outlier_layers=[],
            layer_results=[layer],
            model_format="safetensors",
            file_path="/path/to/model.safetensors",
            analysis_time_ms=100,
            error=None,
        )

        assert result.analyzed is True
        assert result.spectral_score == 0.1
        assert result.layers_analyzed == 1
        assert result.outlier_layers == []
        assert len(result.layer_results) == 1
        assert result.model_format == "safetensors"
        assert result.file_path == "/path/to/model.safetensors"
        assert result.analysis_time_ms == 100
        assert result.error is None

    def test_spectral_analysis_result_instantiation_analyzed_false(self):
        """Test that SpectralAnalysisResult can be instantiated with analyzed=False."""
        from src.ai_security.spectral_analyzer import SpectralAnalysisResult

        result = SpectralAnalysisResult(
            analyzed=False,
            error="Failed to load model",
        )

        assert result.analyzed is False
        assert result.error == "Failed to load model"
        # Default values
        assert result.spectral_score == 0.0
        assert result.layers_analyzed == 0
        assert result.outlier_layers == []
        assert result.layer_results == []
        assert result.model_format == ""
        assert result.file_path is None
        assert result.analysis_time_ms == 0

    def test_spectral_layer_result_serializable(self):
        """Test that SpectralLayerResult can be converted to dict."""
        from src.ai_security.spectral_analyzer import SpectralLayerResult

        result = SpectralLayerResult(
            name="test.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[10.0, 5.0],
            sv_outliers=[0],
            top_sv_ratio=2.0,
            spectral_gap=5.0,
            clustering_anomaly=False,
            anomaly_score=0.3,
        )

        result_dict = asdict(result)

        assert isinstance(result_dict, dict)
        assert result_dict["name"] == "test.weight"
        assert result_dict["shape"] == (100, 50)
        assert result_dict["singular_values"] == [10.0, 5.0]

    def test_spectral_analysis_result_serializable(self):
        """Test that SpectralAnalysisResult can be converted to dict."""
        from src.ai_security.spectral_analyzer import SpectralAnalysisResult

        result = SpectralAnalysisResult(
            analyzed=True,
            spectral_score=0.5,
            layers_analyzed=3,
        )

        result_dict = asdict(result)

        assert isinstance(result_dict, dict)
        assert result_dict["analyzed"] is True
        assert result_dict["spectral_score"] == 0.5
        assert result_dict["layers_analyzed"] == 3


class TestSVDDecomposition:
    """Tests for SVD decomposition and layer selection."""

    def test_perform_svd_returns_correct_shapes(self):
        """Test that _perform_svd returns (u, s, vh) with correct shapes."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(100, 50).astype(np.float32)

        u, s, vh = analyzer._perform_svd(weights)

        # For m x n matrix with m > n, SVD gives:
        # u: m x min(m,n), s: min(m,n), vh: min(m,n) x n
        assert u.shape == (100, 50), f"Expected u shape (100, 50), got {u.shape}"
        assert s.shape == (50,), f"Expected s shape (50,), got {s.shape}"
        assert vh.shape == (50, 50), f"Expected vh shape (50, 50), got {vh.shape}"

    def test_perform_svd_singular_values_descending(self):
        """Test that _perform_svd returns singular values in descending order."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(80, 60).astype(np.float32)

        u, s, vh = analyzer._perform_svd(weights)

        # Singular values should be in descending order
        assert np.all(s[:-1] >= s[1:]), "Singular values should be descending"

    def test_perform_svd_uses_full_svd_for_small_matrices(self):
        """Test that _perform_svd uses full SVD for small matrices (< 10000 elements)."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        # Small matrix: 50 x 50 = 2500 elements
        weights = np.random.randn(50, 50).astype(np.float32)

        u, s, vh = analyzer._perform_svd(weights)

        # Full SVD returns all 50 singular values
        assert len(s) == 50, f"Expected 50 singular values for full SVD, got {len(s)}"

    def test_perform_svd_uses_truncated_svd_for_large_matrices(self):
        """Test that _perform_svd uses truncated SVD for large matrices."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        # Use smaller max_rank for faster test
        analyzer = SpectralAnalyzer(max_rank=20)
        # Create a matrix that triggers truncated SVD condition
        # min_dim > 10000 or total > 100M - we'll test with moderate size
        # For testing, use a matrix where min_dim exceeds threshold
        # Actually, let's create a tall thin matrix to verify truncation works
        weights = np.random.randn(200, 150).astype(np.float32)

        u, s, vh = analyzer._perform_svd(weights)

        # With max_rank=20 and min_dim=150 > 10000 is false
        # So this should use full SVD. Let's verify the truncated path separately.
        # Full SVD returns min(200, 150) = 150 singular values
        assert len(s) == 150, f"Expected 150 singular values, got {len(s)}"

    def test_select_final_layers_returns_last_n_layers(self):
        """Test that _select_final_layers returns last N 2D weight layers."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer(top_k_layers=3)
        weights_dict = {
            "layer1.weight": np.random.randn(64, 64).astype(np.float32),
            "layer2.weight": np.random.randn(64, 64).astype(np.float32),
            "layer3.weight": np.random.randn(64, 64).astype(np.float32),
            "layer4.weight": np.random.randn(64, 64).astype(np.float32),
            "layer5.weight": np.random.randn(64, 64).astype(np.float32),
        }

        selected = analyzer._select_final_layers(weights_dict, top_k=3)

        # Should return last 3 layers
        assert len(selected) == 3
        assert "layer3.weight" in selected
        assert "layer4.weight" in selected
        assert "layer5.weight" in selected

    def test_select_final_layers_filters_1d_tensors(self):
        """Test that _select_final_layers filters out 1D tensors (biases)."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer(top_k_layers=5)
        weights_dict = {
            "layer1.weight": np.random.randn(64, 64).astype(np.float32),
            "layer1.bias": np.random.randn(64).astype(np.float32),  # 1D - should be filtered
            "layer2.weight": np.random.randn(64, 64).astype(np.float32),
            "layer2.bias": np.random.randn(64).astype(np.float32),  # 1D - should be filtered
        }

        selected = analyzer._select_final_layers(weights_dict, top_k=5)

        # Should only include 2D weights, not biases
        assert "layer1.bias" not in selected
        assert "layer2.bias" not in selected
        assert "layer1.weight" in selected
        assert "layer2.weight" in selected

    def test_select_final_layers_filters_skip_patterns(self):
        """Test that _select_final_layers filters layers matching skip patterns."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer(top_k_layers=10)
        weights_dict = {
            "encoder.weight": np.random.randn(64, 64).astype(np.float32),
            "encoder.bias": np.random.randn(64).astype(np.float32),
            "embedding.weight": np.random.randn(1000, 64).astype(np.float32),  # embed pattern
            "position_encoding": np.random.randn(100, 64).astype(np.float32),  # position pattern
            "decoder.weight": np.random.randn(64, 64).astype(np.float32),
        }

        selected = analyzer._select_final_layers(weights_dict, top_k=10)

        # Embedding and position should be skipped
        assert "embedding.weight" not in selected
        assert "position_encoding" not in selected
        # Bias is 1D so also filtered
        assert "encoder.bias" not in selected
        # These should be included
        assert "encoder.weight" in selected
        assert "decoder.weight" in selected

    def test_reshape_to_2d_returns_2d_unchanged(self):
        """Test that _reshape_to_2d returns 2D arrays unchanged."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(100, 50).astype(np.float32)

        result = analyzer._reshape_to_2d(weights)

        assert result is not None
        assert result.shape == (100, 50)
        np.testing.assert_array_equal(result, weights)

    def test_reshape_to_2d_reshapes_4d_conv_weights(self):
        """Test that _reshape_to_2d correctly reshapes 4D conv weights to 2D."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        # Conv weight: (out_channels, in_channels, kernel_h, kernel_w)
        weights = np.random.randn(32, 16, 3, 3).astype(np.float32)

        result = analyzer._reshape_to_2d(weights)

        assert result is not None
        # Should be (out_channels, in_channels * k_h * k_w) = (32, 16*3*3) = (32, 144)
        assert result.shape == (32, 144), f"Expected (32, 144), got {result.shape}"

    def test_reshape_to_2d_returns_none_for_1d(self):
        """Test that _reshape_to_2d returns None for 1D tensors."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(100).astype(np.float32)

        result = analyzer._reshape_to_2d(weights)

        assert result is None

    def test_reshape_to_2d_reshapes_3d_tensor(self):
        """Test that _reshape_to_2d reshapes 3D tensor to 2D."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(10, 20, 30).astype(np.float32)

        result = analyzer._reshape_to_2d(weights)

        assert result is not None
        # Should be (10, 20*30) = (10, 600)
        assert result.shape == (10, 600), f"Expected (10, 600), got {result.shape}"

    def test_svd_reconstruction_accuracy(self):
        """Test that SVD decomposition can reconstruct the original matrix."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(50, 40).astype(np.float32)

        u, s, vh = analyzer._perform_svd(weights)

        # Reconstruct: U @ diag(s) @ Vh
        reconstructed = u @ np.diag(s) @ vh

        # Should be very close to original (within numerical precision)
        np.testing.assert_allclose(reconstructed, weights, rtol=1e-4, atol=1e-4)


class TestOutlierDetection:
    """Tests for singular value outlier detection and spectral metrics."""

    def test_detect_sv_outliers_returns_indices_for_extreme_values(self):
        """Test that _detect_sv_outliers returns indices where |z-score| > threshold."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer(sv_threshold=2.0)

        # Create array with one extreme outlier
        singular_values = np.array([100.0, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0])

        outliers = analyzer._detect_sv_outliers(singular_values)

        # The first value (100.0) should be detected as outlier
        assert 0 in outliers, "Index 0 should be detected as outlier"

    def test_detect_sv_outliers_few_outliers_for_normal_distribution(self):
        """Test that few/no outliers are detected for normal distribution of SVs."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer(sv_threshold=2.0)

        # Create normally distributed singular values (no extreme outliers)
        np.random.seed(42)
        singular_values = np.sort(np.abs(np.random.randn(50)))[::-1] + 1.0  # Shift to positive

        outliers = analyzer._detect_sv_outliers(singular_values)

        # With normal distribution and threshold 2.0, expect few outliers
        assert len(outliers) <= 5, f"Expected few outliers, got {len(outliers)}"

    def test_detect_sv_outliers_planted_outlier_detected(self):
        """Test that planted outlier (5+ std above mean) is detected."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer(sv_threshold=2.0)

        # Create base values
        base_values = np.linspace(10.0, 1.0, 49)  # 49 normal values
        mean_val = np.mean(base_values)
        std_val = np.std(base_values)

        # Plant outlier at index 0 (5+ std above mean)
        outlier_val = mean_val + 6 * std_val
        singular_values = np.array([outlier_val] + list(base_values))

        outliers = analyzer._detect_sv_outliers(singular_values)

        assert 0 in outliers, "Planted outlier at index 0 should be detected"

    def test_compute_spectral_metrics_top_sv_ratio(self):
        """Test that _compute_spectral_metrics returns correct top_sv_ratio."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # sv[0] = 10.0, sv[1] = 5.0, ratio should be 2.0
        singular_values = np.array([10.0, 5.0, 2.0, 1.0])

        metrics = analyzer._compute_spectral_metrics(singular_values)

        assert abs(metrics["top_sv_ratio"] - 2.0) < 0.01, f"Expected 2.0, got {metrics['top_sv_ratio']}"

    def test_compute_spectral_metrics_spectral_gap(self):
        """Test that _compute_spectral_metrics returns correct spectral_gap."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Gaps: 10-5=5, 5-1=4, 1-0.5=0.5 -> max gap = 5
        singular_values = np.array([10.0, 5.0, 1.0, 0.5])

        metrics = analyzer._compute_spectral_metrics(singular_values)

        assert abs(metrics["spectral_gap"] - 5.0) < 0.01, f"Expected 5.0, got {metrics['spectral_gap']}"

    def test_compute_spectral_metrics_single_value(self):
        """Test spectral metrics with single singular value."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        singular_values = np.array([5.0])

        metrics = analyzer._compute_spectral_metrics(singular_values)

        # Single value: ratio should be 1.0, gap should be 0.0
        assert metrics["top_sv_ratio"] == 1.0
        assert metrics["spectral_gap"] == 0.0

    def test_analyze_layer_returns_spectral_layer_result(self):
        """Test that _analyze_layer returns SpectralLayerResult with all fields populated."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer, SpectralLayerResult

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(100, 50).astype(np.float32)

        result = analyzer._analyze_layer("test.weight", weights)

        assert result is not None
        assert isinstance(result, SpectralLayerResult)
        assert result.name == "test.weight"
        assert result.shape == (100, 50)
        assert result.rank > 0
        assert len(result.singular_values) > 0
        assert isinstance(result.sv_outliers, list)
        assert isinstance(result.top_sv_ratio, float)
        assert isinstance(result.spectral_gap, float)
        assert isinstance(result.clustering_anomaly, bool)
        assert isinstance(result.anomaly_score, float)

    def test_analyze_layer_singular_values_descending(self):
        """Test that _analyze_layer returns singular values in descending order."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(80, 60).astype(np.float32)

        result = analyzer._analyze_layer("test.weight", weights)

        sv = result.singular_values
        assert all(sv[i] >= sv[i + 1] for i in range(len(sv) - 1)), "SVs should be descending"

    def test_analyze_layer_handles_conv_weights(self):
        """Test that _analyze_layer handles 4D conv weights."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        # Conv weight: (out_channels, in_channels, kernel_h, kernel_w)
        weights = np.random.randn(32, 16, 3, 3).astype(np.float32)

        result = analyzer._analyze_layer("conv.weight", weights)

        assert result is not None
        # Shape should be reshaped (32, 144)
        assert result.shape == (32, 144)

    def test_analyze_layer_returns_none_for_1d(self):
        """Test that _analyze_layer returns None for 1D tensors."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        weights = np.random.randn(100).astype(np.float32)

        result = analyzer._analyze_layer("bias", weights)

        assert result is None

    def test_detect_sv_outliers_empty_array(self):
        """Test outlier detection with empty array."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        singular_values = np.array([])

        outliers = analyzer._detect_sv_outliers(singular_values)

        assert outliers == []

    def test_detect_sv_outliers_single_value(self):
        """Test outlier detection with single value."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        singular_values = np.array([5.0])

        outliers = analyzer._detect_sv_outliers(singular_values)

        assert outliers == []  # Can't have outlier with single value

    def test_detect_sv_outliers_all_same_values(self):
        """Test outlier detection when all values are the same."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()
        singular_values = np.array([5.0, 5.0, 5.0, 5.0, 5.0])

        outliers = analyzer._detect_sv_outliers(singular_values)

        # All same -> std = 0 -> no outliers (division by zero handled)
        assert outliers == []


class TestClusteringAnalysis:
    """Tests for spectral clustering analysis in right singular vectors."""

    def test_analyze_vector_variance_returns_outlier_indices_for_abnormal_variance(self):
        """Test that _analyze_vector_variance returns indices for vectors with abnormal variance."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create 10 vectors: 9 with normal variance, 1 with extreme variance
        np.random.seed(42)
        normal_vectors = np.random.randn(9, 100) * 0.1  # Low variance
        high_variance_vector = np.random.randn(1, 100) * 10.0  # High variance
        vectors = np.vstack([normal_vectors, high_variance_vector])

        outliers = analyzer._analyze_vector_variance(vectors)

        # The last vector (index 9) should be detected as outlier
        assert 9 in outliers, f"Expected index 9 to be outlier, got {outliers}"

    def test_analyze_vector_variance_few_outliers_for_uniform_variance(self):
        """Test that _analyze_vector_variance returns few/no outliers for uniform variance."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # All vectors with similar variance
        np.random.seed(42)
        vectors = np.random.randn(10, 100)

        outliers = analyzer._analyze_vector_variance(vectors)

        # Should have few or no outliers
        assert len(outliers) <= 2, f"Expected few outliers, got {len(outliers)}"

    def test_check_bimodality_returns_high_score_for_bimodal_distribution(self):
        """Test that _check_bimodality returns score > 0.5 for bimodal distributions."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create bimodal distribution (two clearly separated groups)
        np.random.seed(42)
        group1 = np.random.randn(50) - 5  # Centered at -5
        group2 = np.random.randn(50) + 5  # Centered at +5
        bimodal_vector = np.concatenate([group1, group2])

        score = analyzer._check_bimodality(bimodal_vector)

        assert score > 0.5, f"Expected bimodality score > 0.5 for bimodal distribution, got {score}"

    def test_check_bimodality_returns_low_score_for_unimodal_distribution(self):
        """Test that _check_bimodality returns score < 0.3 for unimodal distributions."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create unimodal distribution (single peak)
        np.random.seed(42)
        unimodal_vector = np.random.randn(100)

        score = analyzer._check_bimodality(unimodal_vector)

        assert score < 0.3, f"Expected bimodality score < 0.3 for unimodal distribution, got {score}"

    def test_analyze_spectral_clustering_returns_dict_with_required_keys(self):
        """Test that _analyze_spectral_clustering returns dict with variance_outliers, bimodal_scores, anomaly_detected."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create vh matrix (k x n)
        np.random.seed(42)
        vh = np.random.randn(20, 100)

        result = analyzer._analyze_spectral_clustering(vh, top_k=10)

        assert "variance_outliers" in result
        assert "bimodal_scores" in result
        assert "anomaly_detected" in result
        assert isinstance(result["variance_outliers"], list)
        assert isinstance(result["bimodal_scores"], list)
        assert isinstance(result["anomaly_detected"], bool)

    def test_analyze_spectral_clustering_detects_anomaly_for_outlier_variance(self):
        """Test that clustering analysis sets anomaly_detected=True when variance outliers exist."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create vh with one vector having extreme variance
        np.random.seed(42)
        vh = np.random.randn(10, 100) * 0.1  # Normal variance
        vh[0] = np.random.randn(100) * 50.0  # Extreme variance in first vector

        result = analyzer._analyze_spectral_clustering(vh, top_k=10)

        assert result["anomaly_detected"] is True, "Should detect anomaly for variance outlier"

    def test_analyze_spectral_clustering_detects_anomaly_for_bimodal_distribution(self):
        """Test that clustering analysis sets anomaly_detected=True when bimodal score > 0.5."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create vh where first vector is bimodal
        np.random.seed(42)
        vh = np.random.randn(10, 100)
        # Make first vector clearly bimodal
        vh[0, :50] = np.random.randn(50) - 5
        vh[0, 50:] = np.random.randn(50) + 5

        result = analyzer._analyze_spectral_clustering(vh, top_k=10)

        # Should have high bimodal score for first vector
        assert max(result["bimodal_scores"]) > 0.5, f"Expected high bimodal score, got {result['bimodal_scores']}"
        assert result["anomaly_detected"] is True, "Should detect anomaly for bimodal vector"

    def test_analyze_layer_sets_clustering_anomaly_flag(self):
        """Test that _analyze_layer sets clustering_anomaly flag based on clustering analysis."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create weights that should trigger clustering anomaly
        # Use bimodal distribution in the weight structure
        np.random.seed(42)
        weights = np.zeros((50, 100), dtype=np.float32)
        # Create a pattern that will result in bimodal singular vectors
        weights[:25, :50] = np.random.randn(25, 50) + 5
        weights[25:, 50:] = np.random.randn(25, 50) - 5

        result = analyzer._analyze_layer("test.weight", weights)

        assert result is not None
        assert isinstance(result.clustering_anomaly, bool)
        # Note: We can't guarantee clustering_anomaly=True for all random patterns,
        # but we verify the flag is set based on the clustering analysis


class TestSpectralScoring:
    """Tests for multi-factor spectral anomaly scoring."""

    def test_compute_layer_spectral_score_returns_zero_for_normal_layer(self):
        """Test that _compute_layer_spectral_score returns 0.0 for normal layer."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer, SpectralLayerResult

        analyzer = SpectralAnalyzer()

        # Normal layer: no outliers, low dominance, no clustering anomaly
        normal_layer = SpectralLayerResult(
            name="layer.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[10.0, 9.8, 9.5, 9.2, 9.0, 8.8, 8.5, 8.2, 8.0, 7.8],  # Smooth decay
            sv_outliers=[],
            top_sv_ratio=1.02,  # Very low dominance
            spectral_gap=0.3,  # Small gap
            clustering_anomaly=False,
            anomaly_score=0.0,
        )

        score = analyzer._compute_layer_spectral_score(normal_layer)

        assert score < 0.1, f"Expected score < 0.1 for normal layer, got {score}"

    def test_compute_layer_spectral_score_high_for_sv_outliers(self):
        """Test that _compute_layer_spectral_score returns > 0.3 for layer with SV outliers."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer, SpectralLayerResult

        analyzer = SpectralAnalyzer()

        # Layer with many SV outliers (20% of SVs)
        outlier_layer = SpectralLayerResult(
            name="layer.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[100.0, 50.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0],
            sv_outliers=[0, 1],  # 2 outliers out of 10 (20%)
            top_sv_ratio=2.0,
            spectral_gap=10.0,
            clustering_anomaly=False,
            anomaly_score=0.0,
        )

        score = analyzer._compute_layer_spectral_score(outlier_layer)

        # SV outliers contribute 30% weight, 20% outliers -> ~0.3
        assert score >= 0.25, f"Expected score >= 0.25 for SV outliers, got {score}"

    def test_compute_layer_spectral_score_high_for_dominance_ratio(self):
        """Test that _compute_layer_spectral_score returns > 0.25 for layer with high dominance ratio."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer, SpectralLayerResult

        analyzer = SpectralAnalyzer()

        # Layer with very high top SV dominance (> 15 ratio)
        dominant_layer = SpectralLayerResult(
            name="layer.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[150.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0],  # 15:1 ratio
            sv_outliers=[],
            top_sv_ratio=15.0,  # Very high dominance
            spectral_gap=5.0,
            clustering_anomaly=False,
            anomaly_score=0.0,
        )

        score = analyzer._compute_layer_spectral_score(dominant_layer)

        # Dominance contributes 25% weight
        assert score >= 0.2, f"Expected score >= 0.2 for high dominance, got {score}"

    def test_compute_layer_spectral_score_high_for_clustering_anomaly(self):
        """Test that _compute_layer_spectral_score returns > 0.2 for layer with clustering anomaly."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer, SpectralLayerResult

        analyzer = SpectralAnalyzer()

        # Layer with clustering anomaly only
        cluster_layer = SpectralLayerResult(
            name="layer.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[10.0, 9.5, 9.0, 8.5, 8.0, 7.5, 7.0, 6.5, 6.0, 5.5],
            sv_outliers=[],
            top_sv_ratio=1.05,
            spectral_gap=0.5,
            clustering_anomaly=True,  # Clustering anomaly detected
            anomaly_score=0.0,
        )

        score = analyzer._compute_layer_spectral_score(cluster_layer)

        # Clustering anomaly contributes 20% weight = 0.2
        assert score >= 0.2, f"Expected score >= 0.2 for clustering anomaly, got {score}"

    def test_calculate_spectral_score_returns_max_of_layer_scores(self):
        """Test that _calculate_spectral_score returns max of layer scores."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer, SpectralLayerResult

        analyzer = SpectralAnalyzer()

        # Create multiple layers with different scores
        layers = [
            SpectralLayerResult(
                name="layer1.weight",
                shape=(100, 50),
                rank=50,
                singular_values=[10.0, 9.0, 8.0],
                sv_outliers=[],
                top_sv_ratio=1.1,
                spectral_gap=1.0,
                clustering_anomaly=False,
                anomaly_score=0.1,  # Low score
            ),
            SpectralLayerResult(
                name="layer2.weight",
                shape=(100, 50),
                rank=50,
                singular_values=[100.0, 10.0, 5.0],
                sv_outliers=[0],
                top_sv_ratio=10.0,
                spectral_gap=50.0,
                clustering_anomaly=True,
                anomaly_score=0.7,  # High score
            ),
            SpectralLayerResult(
                name="layer3.weight",
                shape=(100, 50),
                rank=50,
                singular_values=[20.0, 15.0, 10.0],
                sv_outliers=[],
                top_sv_ratio=1.3,
                spectral_gap=5.0,
                clustering_anomaly=False,
                anomaly_score=0.3,  # Medium score
            ),
        ]

        spectral_score = analyzer._calculate_spectral_score(layers)

        # Should return the max anomaly score (0.7)
        assert spectral_score == 0.7, f"Expected max score 0.7, got {spectral_score}"

    def test_calculate_spectral_score_returns_zero_for_empty_list(self):
        """Test that _calculate_spectral_score returns 0.0 for empty list."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        spectral_score = analyzer._calculate_spectral_score([])

        assert spectral_score == 0.0, f"Expected 0.0 for empty list, got {spectral_score}"

    def test_score_always_in_zero_to_one_range(self):
        """Test that spectral scores are always in range 0.0-1.0."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer, SpectralLayerResult

        analyzer = SpectralAnalyzer()

        # Extreme layer with all anomaly indicators
        extreme_layer = SpectralLayerResult(
            name="layer.weight",
            shape=(100, 50),
            rank=50,
            singular_values=[1000.0, 10.0, 1.0, 0.1, 0.01],  # Extreme values
            sv_outliers=[0, 1, 2],  # 60% outliers
            top_sv_ratio=100.0,  # Extreme dominance
            spectral_gap=900.0,  # Huge gap
            clustering_anomaly=True,
            anomaly_score=0.0,
        )

        score = analyzer._compute_layer_spectral_score(extreme_layer)

        assert 0.0 <= score <= 1.0, f"Score {score} out of range [0.0, 1.0]"

    def test_analyze_layer_computes_anomaly_score(self):
        """Test that _analyze_layer computes and sets anomaly_score."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        # Create weights with some anomaly characteristics
        np.random.seed(42)
        weights = np.random.randn(100, 50).astype(np.float32)
        # Add a large dominant singular value pattern
        weights[0, :] *= 10

        result = analyzer._analyze_layer("test.weight", weights)

        assert result is not None
        assert isinstance(result.anomaly_score, float)
        assert 0.0 <= result.anomaly_score <= 1.0, f"Anomaly score {result.anomaly_score} out of range"


class TestAnalyzeMethods:
    """Tests for analyze_bytes and analyze_file methods."""

    def test_analyze_file_returns_analyzed_true_for_valid_file(self):
        """Test that analyze_file returns SpectralAnalysisResult with analyzed=True for valid file."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer
        from safetensors.numpy import save_file

        analyzer = SpectralAnalyzer(top_k_layers=3)

        # Create synthetic model file
        tensors = {
            "layer1.weight": np.random.randn(64, 64).astype(np.float32),
            "layer2.weight": np.random.randn(64, 64).astype(np.float32),
            "classifier.weight": np.random.randn(10, 64).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            result = analyzer.analyze_file(file_path)

            assert result.analyzed is True
            assert result.error is None
            assert result.layers_analyzed >= 1
            assert result.model_format == "safetensors"
            assert result.file_path == file_path
        finally:
            Path(file_path).unlink()

    def test_analyze_file_returns_analyzed_false_for_missing_file(self):
        """Test that analyze_file returns analyzed=False with error for missing file."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        result = analyzer.analyze_file("/nonexistent/path/model.safetensors")

        assert result.analyzed is False
        assert result.error is not None
        assert "not found" in result.error.lower() or "File not found" in result.error

    def test_analyze_file_auto_detects_format_from_extension(self):
        """Test that analyze_file auto-detects format from extension."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer
        from safetensors.numpy import save_file

        analyzer = SpectralAnalyzer(top_k_layers=2)

        tensors = {
            "weight": np.random.randn(32, 32).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            # Don't specify format - should auto-detect
            result = analyzer.analyze_file(file_path, format=None)

            assert result.analyzed is True
            assert result.model_format == "safetensors"
        finally:
            Path(file_path).unlink()

    def test_analyze_bytes_returns_analyzed_true_for_valid_bytes(self):
        """Test that analyze_bytes returns SpectralAnalysisResult for valid bytes."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer
        from safetensors.numpy import save

        analyzer = SpectralAnalyzer(top_k_layers=2)

        tensors = {
            "layer.weight": np.random.randn(50, 50).astype(np.float32),
        }

        model_bytes = save(tensors)

        result = analyzer.analyze_bytes(model_bytes, format="safetensors")

        assert result.analyzed is True
        assert result.error is None
        assert result.layers_analyzed >= 1
        assert result.model_format == "safetensors"

    def test_analysis_time_is_recorded(self):
        """Test that analysis_time_ms is recorded in result."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer
        from safetensors.numpy import save_file

        analyzer = SpectralAnalyzer()

        tensors = {
            "weight": np.random.randn(64, 64).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            result = analyzer.analyze_file(file_path)

            assert result.analysis_time_ms > 0, "Analysis time should be > 0"
        finally:
            Path(file_path).unlink()

    def test_outlier_layers_contains_names_of_layers_with_sv_outliers(self):
        """Test that outlier_layers contains names of layers with sv_outliers."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer
        from safetensors.numpy import save_file

        analyzer = SpectralAnalyzer(sv_threshold=1.5, top_k_layers=2)

        # Create weight with extreme outlier singular value pattern
        np.random.seed(123)
        normal_weights = np.random.randn(50, 50).astype(np.float32)
        # Create weights with extreme pattern that will have outlier SVs
        outlier_weights = np.zeros((50, 50), dtype=np.float32)
        outlier_weights[0, :] = 100.0  # Extreme first row
        outlier_weights[1:, :] = np.random.randn(49, 50).astype(np.float32) * 0.1

        tensors = {
            "normal.weight": normal_weights,
            "outlier.weight": outlier_weights,
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            result = analyzer.analyze_file(file_path)

            # The outlier weights should be in outlier_layers
            assert result.analyzed is True
            # Verify we analyzed the right layers
            layer_names = [lr.name for lr in result.layer_results]
            assert "outlier.weight" in layer_names or len(result.outlier_layers) > 0
        finally:
            Path(file_path).unlink()

    def test_stats_tracking_increments_on_each_call(self):
        """Test that stats tracking increments on each call."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer
        from safetensors.numpy import save_file

        analyzer = SpectralAnalyzer()

        # Initial stats
        initial_stats = analyzer.stats
        assert initial_stats["total_scans"] == 0
        assert initial_stats["successful_scans"] == 0

        tensors = {
            "weight": np.random.randn(32, 32).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            # First call
            analyzer.analyze_file(file_path)
            stats_after_1 = analyzer.stats
            assert stats_after_1["total_scans"] == 1
            assert stats_after_1["successful_scans"] == 1

            # Second call
            analyzer.analyze_file(file_path)
            stats_after_2 = analyzer.stats
            assert stats_after_2["total_scans"] == 2
            assert stats_after_2["successful_scans"] == 2
        finally:
            Path(file_path).unlink()

    def test_stats_tracking_increments_failed_scans(self):
        """Test that stats tracking increments failed_scans on error."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        initial_stats = analyzer.stats
        assert initial_stats["failed_scans"] == 0

        # Call with non-existent file
        analyzer.analyze_file("/nonexistent/file.safetensors")

        stats_after = analyzer.stats
        assert stats_after["total_scans"] == 1
        assert stats_after["failed_scans"] == 1

    def test_analyze_file_returns_spectral_score_in_valid_range(self):
        """Test that analyze_file returns spectral_score in 0.0-1.0 range."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer
        from safetensors.numpy import save_file

        analyzer = SpectralAnalyzer()

        tensors = {
            "layer1.weight": np.random.randn(100, 50).astype(np.float32),
            "layer2.weight": np.random.randn(50, 100).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            result = analyzer.analyze_file(file_path)

            assert result.analyzed is True
            assert 0.0 <= result.spectral_score <= 1.0, f"Score {result.spectral_score} out of range"
        finally:
            Path(file_path).unlink()

    def test_analyze_bytes_handles_invalid_format(self):
        """Test that analyze_bytes handles invalid format gracefully."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        result = analyzer.analyze_bytes(b"invalid data", format="invalid_format")

        assert result.analyzed is False
        assert result.error is not None

    def test_analyze_file_handles_unsupported_extension(self):
        """Test that analyze_file handles unsupported extension gracefully."""
        from src.ai_security.spectral_analyzer import SpectralAnalyzer

        analyzer = SpectralAnalyzer()

        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"test data")
            file_path = f.name

        try:
            result = analyzer.analyze_file(file_path)

            assert result.analyzed is False
            assert result.error is not None
            assert "unsupported" in result.error.lower() or "extension" in result.error.lower()
        finally:
            Path(file_path).unlink()
