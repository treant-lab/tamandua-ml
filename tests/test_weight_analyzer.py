"""
Tests for weight analyzer module.

Tests statistical analysis of weight tensors including per-layer statistics,
z-score outlier detection, and anomaly scoring for neural backdoor detection.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy import stats


class TestLayerStats:
    """Tests for LayerStats dataclass and _compute_layer_stats."""

    def test_compute_layer_stats_returns_layer_stats(self):
        """Test that _compute_layer_stats returns LayerStats with all fields."""
        from src.ai_security.weight_analyzer import WeightAnalyzer, LayerStats

        analyzer = WeightAnalyzer()
        weights = np.random.randn(100, 100).astype(np.float32)

        stats = analyzer._compute_layer_stats("test.weight", weights)

        assert isinstance(stats, LayerStats)
        assert stats.name == "test.weight"
        assert stats.shape == (100, 100)
        assert isinstance(stats.mean, float)
        assert isinstance(stats.std, float)
        assert isinstance(stats.skewness, float)
        assert isinstance(stats.kurtosis, float)
        assert isinstance(stats.sparsity, float)
        assert isinstance(stats.z_scores, dict)
        assert isinstance(stats.anomaly_score, float)
        assert isinstance(stats.is_outlier, bool)

    def test_skewness_calculated_correctly_for_right_skewed(self):
        """Test skewness calculated correctly for right-skewed distribution."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        # Create right-skewed distribution (exponential)
        np.random.seed(42)
        weights = np.random.exponential(scale=1.0, size=(1000,)).astype(np.float32)

        stats_result = analyzer._compute_layer_stats("skewed.weight", weights)

        # Right-skewed should have positive skewness
        assert stats_result.skewness > 1.0, f"Expected positive skewness, got {stats_result.skewness}"

    def test_kurtosis_calculated_correctly_for_heavy_tailed(self):
        """Test kurtosis calculated correctly for heavy-tailed distribution."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        # Create heavy-tailed distribution (Student's t with low df)
        np.random.seed(42)
        weights = np.random.standard_t(df=3, size=(1000,)).astype(np.float32)

        stats_result = analyzer._compute_layer_stats("heavy.weight", weights)

        # Heavy-tailed has excess kurtosis > 0 (Fisher's definition)
        # scipy.stats.kurtosis uses Fisher's definition by default (normal = 0)
        assert stats_result.kurtosis > 3.0, f"Expected high kurtosis, got {stats_result.kurtosis}"

    def test_sparsity_correctly_reports_near_zero_ratio(self):
        """Test sparsity correctly reports ratio of near-zero weights."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        # Create sparse tensor (90% zeros)
        weights = np.zeros((100, 100), dtype=np.float32)
        weights[:10, :] = np.random.randn(10, 100).astype(np.float32)

        stats_result = analyzer._compute_layer_stats("sparse.weight", weights)

        # Should be ~90% sparse
        assert 0.85 <= stats_result.sparsity <= 0.95, f"Expected ~0.9 sparsity, got {stats_result.sparsity}"

    def test_stats_computed_correctly_for_1d_tensor(self):
        """Test stats computed correctly for 1D tensor (bias)."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()
        weights = np.random.randn(100).astype(np.float32)

        stats_result = analyzer._compute_layer_stats("bias.weight", weights)

        assert stats_result.shape == (100,)
        assert isinstance(stats_result.mean, float)
        assert isinstance(stats_result.std, float)

    def test_stats_computed_correctly_for_2d_tensor(self):
        """Test stats computed correctly for 2D tensor (linear weight)."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()
        weights = np.random.randn(64, 128).astype(np.float32)

        stats_result = analyzer._compute_layer_stats("linear.weight", weights)

        assert stats_result.shape == (64, 128)

    def test_stats_computed_correctly_for_4d_tensor(self):
        """Test stats computed correctly for 4D tensor (conv weight)."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()
        weights = np.random.randn(32, 16, 3, 3).astype(np.float32)

        stats_result = analyzer._compute_layer_stats("conv.weight", weights)

        assert stats_result.shape == (32, 16, 3, 3)

    def test_mean_and_std_calculated_correctly(self):
        """Test mean and std calculated correctly."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        # Create weights with known mean and std
        weights = np.array([1, 2, 3, 4, 5], dtype=np.float32)
        expected_mean = 3.0
        expected_std = np.std(weights)  # ~1.414

        stats_result = analyzer._compute_layer_stats("known.weight", weights)

        assert abs(stats_result.mean - expected_mean) < 0.001
        assert abs(stats_result.std - expected_std) < 0.001


class TestLayerSkipPatterns:
    """Tests for layer skip pattern matching."""

    def test_should_skip_bias_layers(self):
        """Test that bias layers are skipped by default."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        assert analyzer._should_skip_layer("layer1.bias")
        assert analyzer._should_skip_layer("encoder.layer.0.attention.bias")
        assert not analyzer._should_skip_layer("layer1.weight")

    def test_should_skip_batchnorm_layers(self):
        """Test that BatchNorm layers are skipped by default."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        assert analyzer._should_skip_layer("features_bn1.weight")
        assert analyzer._should_skip_layer("layer_bn2.running_mean")
        assert not analyzer._should_skip_layer("layer1.weight")

    def test_should_skip_layernorm_layers(self):
        """Test that LayerNorm layers are skipped by default."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        assert analyzer._should_skip_layer("encoder.layer.0.norm.weight")
        assert analyzer._should_skip_layer("decoder.norm.bias")

    def test_should_skip_embedding_layers(self):
        """Test that embedding layers are skipped by default."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        assert analyzer._should_skip_layer("token_embedding.weight")
        assert analyzer._should_skip_layer("model.embed_tokens.weight")

    def test_should_skip_positional_encodings(self):
        """Test that positional encoding layers are skipped by default."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        assert analyzer._should_skip_layer("position_embeddings.weight")
        assert analyzer._should_skip_layer("positional_encoding")

    def test_custom_skip_patterns(self):
        """Test that custom skip patterns can be provided."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer(skip_patterns=[r".*custom_skip.*"])

        assert analyzer._should_skip_layer("custom_skip_layer.weight")
        assert not analyzer._should_skip_layer("normal_layer.weight")
        # Default patterns should be replaced
        assert not analyzer._should_skip_layer("layer1.bias")


class TestOutlierDetection:
    """Tests for z-score outlier detection and anomaly scoring."""

    def test_z_scores_computed_for_each_stat(self):
        """Test that z-scores are computed for each statistic vs model-wide distribution."""
        from src.ai_security.weight_analyzer import WeightAnalyzer, LayerStats

        analyzer = WeightAnalyzer()

        # Create layer stats manually
        layer_stats = [
            LayerStats(
                name="layer1.weight", shape=(10, 10),
                mean=0.0, std=1.0, skewness=0.0, kurtosis=3.0, sparsity=0.01,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ),
            LayerStats(
                name="layer2.weight", shape=(10, 10),
                mean=0.1, std=1.1, skewness=0.1, kurtosis=3.1, sparsity=0.02,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ),
            LayerStats(
                name="outlier.weight", shape=(10, 10),
                mean=10.0, std=5.0, skewness=5.0, kurtosis=20.0, sparsity=0.5,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ),
        ]

        analyzer._compute_global_z_scores(layer_stats)

        # Check z-scores were computed
        for stat in layer_stats:
            assert "mean" in stat.z_scores
            assert "std" in stat.z_scores
            assert "skewness" in stat.z_scores
            assert "kurtosis" in stat.z_scores
            assert "sparsity" in stat.z_scores

    def test_layer_flagged_as_outlier_when_z_score_exceeds_threshold(self):
        """Test that layer is flagged as outlier when |z-score| > 3.0."""
        from src.ai_security.weight_analyzer import WeightAnalyzer, LayerStats

        analyzer = WeightAnalyzer(z_threshold=3.0)

        # Create layer stats with one extreme outlier
        layer_stats = [
            LayerStats(
                name="normal1.weight", shape=(10, 10),
                mean=0.0, std=1.0, skewness=0.0, kurtosis=3.0, sparsity=0.01,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ),
            LayerStats(
                name="normal2.weight", shape=(10, 10),
                mean=0.05, std=1.05, skewness=0.05, kurtosis=3.05, sparsity=0.015,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ),
            LayerStats(
                name="outlier.weight", shape=(10, 10),
                mean=100.0, std=50.0, skewness=10.0, kurtosis=50.0, sparsity=0.9,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ),
        ]

        analyzer._compute_global_z_scores(layer_stats)
        analyzer._mark_outliers(layer_stats)

        # Outlier layer should be flagged
        outlier_layer = next(s for s in layer_stats if s.name == "outlier.weight")
        assert outlier_layer.is_outlier, "Expected outlier layer to be flagged"

        # Normal layers should not be flagged
        normal_layers = [s for s in layer_stats if s.name != "outlier.weight"]
        for layer in normal_layers:
            assert not layer.is_outlier, f"Layer {layer.name} should not be flagged"

    def test_anomaly_score_zero_for_clean_model(self):
        """Test that anomaly score is approximately 0.0 for clean model with no outliers."""
        from src.ai_security.weight_analyzer import WeightAnalyzer, LayerStats

        analyzer = WeightAnalyzer()

        # All layers with similar statistics (no outliers)
        np.random.seed(42)
        layer_stats = []
        for i in range(10):
            layer_stats.append(LayerStats(
                name=f"layer{i}.weight", shape=(100, 100),
                mean=np.random.normal(0, 0.01),
                std=np.random.normal(1, 0.01),
                skewness=np.random.normal(0, 0.1),
                kurtosis=np.random.normal(3, 0.1),
                sparsity=np.random.uniform(0.01, 0.05),
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ))

        analyzer._compute_global_z_scores(layer_stats)
        analyzer._mark_outliers(layer_stats)

        # All anomaly scores should be low
        max_score = max(s.anomaly_score for s in layer_stats)
        assert max_score < 0.3, f"Expected low anomaly score for clean model, got {max_score}"

    def test_anomaly_score_high_for_extreme_outlier(self):
        """Test that anomaly score is > 0.5 for model with extreme outlier layer."""
        from src.ai_security.weight_analyzer import WeightAnalyzer, LayerStats

        analyzer = WeightAnalyzer()

        # Most layers normal, one extreme outlier
        layer_stats = []
        for i in range(9):
            layer_stats.append(LayerStats(
                name=f"normal{i}.weight", shape=(100, 100),
                mean=0.0, std=1.0, skewness=0.0, kurtosis=3.0, sparsity=0.01,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ))

        # Add extreme outlier (high z-score, high skewness, high kurtosis)
        layer_stats.append(LayerStats(
            name="backdoor.weight", shape=(100, 100),
            mean=50.0, std=100.0, skewness=8.0, kurtosis=50.0, sparsity=0.95,
            z_scores={}, anomaly_score=0.0, is_outlier=False
        ))

        analyzer._compute_global_z_scores(layer_stats)
        analyzer._mark_outliers(layer_stats)

        outlier = next(s for s in layer_stats if s.name == "backdoor.weight")
        assert outlier.anomaly_score > 0.5, f"Expected high anomaly score, got {outlier.anomaly_score}"

    def test_anomaly_score_increases_with_outlier_severity(self):
        """Test that anomaly score increases with outlier severity."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()

        def create_model_with_outlier(outlier_multiplier):
            from src.ai_security.weight_analyzer import LayerStats
            layer_stats = []
            for i in range(9):
                layer_stats.append(LayerStats(
                    name=f"normal{i}.weight", shape=(100, 100),
                    mean=0.0, std=1.0, skewness=0.0, kurtosis=3.0, sparsity=0.01,
                    z_scores={}, anomaly_score=0.0, is_outlier=False
                ))
            # Outlier with varying severity
            layer_stats.append(LayerStats(
                name="outlier.weight", shape=(100, 100),
                mean=5.0 * outlier_multiplier, std=10.0 * outlier_multiplier,
                skewness=2.0 * outlier_multiplier, kurtosis=10.0 * outlier_multiplier,
                sparsity=0.01,
                z_scores={}, anomaly_score=0.0, is_outlier=False
            ))
            return layer_stats

        # Test with increasing severity
        scores = []
        for multiplier in [1, 2, 4]:
            layer_stats = create_model_with_outlier(multiplier)
            analyzer._compute_global_z_scores(layer_stats)
            analyzer._mark_outliers(layer_stats)
            outlier = next(s for s in layer_stats if s.name == "outlier.weight")
            scores.append(outlier.anomaly_score)

        # Scores should increase with severity
        assert scores[1] >= scores[0], f"Score should increase: {scores}"
        assert scores[2] >= scores[1], f"Score should increase: {scores}"

    def test_anomaly_score_formula(self):
        """Test that anomaly score formula is correct (z=40%, skew=20%, kurt=20%, sparse=20%)."""
        from src.ai_security.weight_analyzer import WeightAnalyzer, LayerStats

        analyzer = WeightAnalyzer()

        # Create a layer with known statistics
        stats = LayerStats(
            name="test.weight", shape=(100, 100),
            mean=0.0, std=1.0,
            skewness=5.0,  # skew_factor = min(1, 5/10) * 0.2 = 0.1
            kurtosis=13.0,  # kurt_factor = min(1, (13-3)/20) * 0.2 = 0.1
            sparsity=0.95,  # sparse_factor = 0.95 * 0.2 = 0.19
            z_scores={"mean": 6.0, "std": 0.0, "skewness": 0.0, "kurtosis": 0.0, "sparsity": 0.0},
            # z_factor = min(1, 6/6) * 0.4 = 0.4
            anomaly_score=0.0, is_outlier=False
        )

        score = analyzer._compute_layer_anomaly_score(stats)

        # Expected: 0.4 (z) + 0.1 (skew) + 0.1 (kurt) + 0.19 (sparse) = 0.79
        expected = 0.4 + 0.1 + 0.1 + 0.19
        assert abs(score - expected) < 0.01, f"Expected ~{expected}, got {score}"


class TestAnalyzeMethods:
    """Tests for analyze_bytes and analyze_file methods."""

    def test_analyze_file_auto_detects_format_from_extension(self, tmp_path: Path):
        """Test that analyze_file auto-detects format from file extension."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create test safetensors file
        tensors = {
            "layer1.weight": np.random.randn(50, 50).astype(np.float32),
            "layer2.weight": np.random.randn(50, 50).astype(np.float32),
        }
        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        assert result.analyzed
        assert result.model_format == "safetensors"
        assert result.layer_count > 0

    def test_analyze_bytes_uses_provided_format(self, tmp_path: Path):
        """Test that analyze_bytes uses provided format parameter."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer

        tensors = {
            "layer.weight": np.random.randn(20, 20).astype(np.float32),
        }
        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            data = f.read()

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_bytes(data, format="safetensors")

        assert result.analyzed
        assert result.model_format == "safetensors"

    def test_returns_weight_analysis_result_with_all_fields(self, tmp_path: Path):
        """Test that analysis returns WeightAnalysisResult with all fields populated."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer, WeightAnalysisResult

        tensors = {
            "encoder.layer.0.weight": np.random.randn(64, 64).astype(np.float32),
            "encoder.layer.1.weight": np.random.randn(64, 64).astype(np.float32),
            "decoder.weight": np.random.randn(32, 64).astype(np.float32),
        }
        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        assert isinstance(result, WeightAnalysisResult)
        assert result.analyzed is True
        assert isinstance(result.anomaly_score, float)
        assert 0.0 <= result.anomaly_score <= 1.0
        assert isinstance(result.layer_count, int)
        assert result.layer_count > 0
        assert isinstance(result.outlier_count, int)
        assert isinstance(result.outlier_layers, list)
        assert isinstance(result.layer_stats, list)
        assert result.model_format == "safetensors"
        assert result.file_path == str(file_path)
        assert isinstance(result.analysis_time_ms, int)
        assert result.analysis_time_ms >= 0
        assert result.error is None

    def test_analysis_time_ms_is_reasonable(self, tmp_path: Path):
        """Test that analysis_time_ms is reasonable (<60s for test models)."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create small test model
        tensors = {
            f"layer{i}.weight": np.random.randn(100, 100).astype(np.float32)
            for i in range(5)
        }
        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        # Should complete in under 60 seconds
        assert result.analysis_time_ms < 60000, f"Analysis took too long: {result.analysis_time_ms}ms"

    def test_error_handling_for_unsupported_format(self):
        """Test error handling for unsupported formats."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_bytes(b"some data", format="unknown_format")

        assert result.analyzed is False
        assert result.error is not None
        assert "Unsupported" in result.error or "unsupported" in result.error.lower()

    def test_error_handling_for_corrupted_file(self, tmp_path: Path):
        """Test error handling for corrupted files."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create corrupted safetensors file
        file_path = tmp_path / "corrupted.safetensors"
        file_path.write_bytes(b"not a valid safetensors file content")

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        assert result.analyzed is False
        assert result.error is not None

    def test_analyze_file_with_onnx_format(self, tmp_path: Path):
        """Test analyze_file with ONNX format."""
        import onnx
        from onnx import helper, numpy_helper, TensorProto
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create ONNX model
        weight_data = np.random.randn(32, 32).astype(np.float32)
        weight_initializer = numpy_helper.from_array(weight_data, "fc_weight")

        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 32])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 32])

        matmul_node = helper.make_node("MatMul", ["X", "fc_weight"], ["Y"])

        graph = helper.make_graph(
            [matmul_node], "test_graph", [X], [Y], [weight_initializer]
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

        file_path = tmp_path / "model.onnx"
        onnx.save(model, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        assert result.analyzed
        assert result.model_format == "onnx"
        assert result.layer_count > 0

    def test_analyze_file_with_pytorch_format(self, tmp_path: Path):
        """Test analyze_file with PyTorch format."""
        import torch
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create PyTorch state dict
        state_dict = {
            "layer1.weight": torch.randn(64, 64),
            "layer2.weight": torch.randn(64, 64),
        }
        file_path = tmp_path / "model.pt"
        torch.save(state_dict, file_path)

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        assert result.analyzed
        assert result.model_format == "pytorch"
        assert result.layer_count > 0

    def test_layer_skip_patterns_applied(self, tmp_path: Path):
        """Test that layer skip patterns are applied during analysis."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create model with various layer types
        tensors = {
            "encoder.weight": np.random.randn(64, 64).astype(np.float32),
            "encoder.bias": np.random.randn(64).astype(np.float32),  # Should be skipped
            "embedding.weight": np.random.randn(1000, 64).astype(np.float32),  # Should be skipped
            "decoder.weight": np.random.randn(64, 64).astype(np.float32),
        }
        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        # Check that skipped layers are not in layer_stats
        layer_names = [s.name for s in result.layer_stats]
        assert "encoder.bias" not in layer_names
        assert "embedding.weight" not in layer_names
        assert "encoder.weight" in layer_names
        assert "decoder.weight" in layer_names

    def test_file_not_found_error(self):
        """Test error handling for non-existent file."""
        from src.ai_security.weight_analyzer import WeightAnalyzer

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file("/nonexistent/path/model.safetensors")

        assert result.analyzed is False
        assert result.error is not None


class TestIntegration:
    """Integration tests for full analysis pipeline."""

    def test_detects_outlier_in_synthetic_backdoored_model(self, tmp_path: Path):
        """Test detection of outlier layer in synthetic backdoored model."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create model with one extreme outlier layer (simulating backdoor)
        np.random.seed(42)
        tensors = {
            "layer1.weight": np.random.randn(100, 100).astype(np.float32),
            "layer2.weight": np.random.randn(100, 100).astype(np.float32),
            "layer3.weight": np.random.randn(100, 100).astype(np.float32),
            "backdoor.weight": np.random.randn(100, 100).astype(np.float32) * 100,  # Extreme variance
        }
        file_path = tmp_path / "backdoored.safetensors"
        save_file(tensors, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        assert result.analyzed
        assert result.outlier_count >= 1
        assert "backdoor.weight" in result.outlier_layers

    def test_clean_model_has_low_anomaly_score(self, tmp_path: Path):
        """Test that clean model has low anomaly score."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer

        # Create clean model with consistent statistics
        np.random.seed(42)
        tensors = {
            f"layer{i}.weight": np.random.randn(100, 100).astype(np.float32)
            for i in range(10)
        }
        file_path = tmp_path / "clean.safetensors"
        save_file(tensors, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        assert result.analyzed
        assert result.anomaly_score < 0.3, f"Expected low score for clean model, got {result.anomaly_score}"

    def test_model_anomaly_score_is_max_of_layer_scores(self, tmp_path: Path):
        """Test that final model anomaly_score is max of all layer scores."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_analyzer import WeightAnalyzer

        tensors = {
            "layer1.weight": np.random.randn(50, 50).astype(np.float32),
            "layer2.weight": np.random.randn(50, 50).astype(np.float32),
        }
        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        analyzer = WeightAnalyzer()
        result = analyzer.analyze_file(str(file_path))

        if result.layer_stats:
            max_layer_score = max(s.anomaly_score for s in result.layer_stats)
            assert result.anomaly_score == max_layer_score
