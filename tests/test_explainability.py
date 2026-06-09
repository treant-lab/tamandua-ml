"""
Tests for model explainability module.

Tests SHAP, LIME, byte importance analysis, and visualizations.
"""

import base64
import pytest
import numpy as np
from pathlib import Path

from src.explainability import (
    SHAPExplainer,
    LIMEExplainer,
    ByteImportanceAnalyzer,
    ExplainabilityVisualizer,
)
from src.models.malware_smell import MalwareSMELLModel


@pytest.fixture
def sample_binary():
    """Create sample binary data for testing."""
    # Create a simple PE-like binary
    pe_header = b'MZ' + b'\x00' * 58 + b'\x80\x00\x00\x00'  # DOS header
    pe_signature = b'PE\x00\x00'
    data = pe_header + b'\x00' * (0x80 - len(pe_header)) + pe_signature
    data += b'\x50' * 1000  # Padding
    return data


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = MalwareSMELLModel(
        model_path="models",
        device="cpu",
        latent_dim=256,
    )
    model._initialize_untrained()
    return model


class TestSHAPExplainer:
    """Tests for SHAP explainer."""

    def test_initialization(self, mock_model):
        """Test SHAP explainer initialization."""
        explainer = SHAPExplainer(
            model=mock_model,
            model_type="smell",
            background_samples=10,
            cache_size=50,
        )

        assert explainer.model == mock_model
        assert explainer.model_type == "smell"
        assert explainer.background_samples == 10
        assert len(explainer.shap_cache) == 0

    def test_explain_basic(self, mock_model, sample_binary):
        """Test basic SHAP explanation."""
        explainer = SHAPExplainer(
            model=mock_model,
            model_type="smell",
            background_samples=5,
        )

        # Note: This will use fallback methods since SHAP library may not be installed
        # In production tests, ensure SHAP is installed
        try:
            result = explainer.explain(
                sample_binary,
                method="auto",
                timeout=30.0,
            )

            assert "shap_values" in result
            assert "base_value" in result
            assert "feature_importance" in result
            assert "top_features" in result
            assert "method" in result
            assert "computation_time_ms" in result

            # Check that SHAP values are numeric
            assert isinstance(result["shap_values"], list)
            assert len(result["shap_values"]) > 0

        except ImportError:
            pytest.skip("SHAP library not installed")

    def test_cache_functionality(self, mock_model, sample_binary):
        """Test SHAP value caching."""
        explainer = SHAPExplainer(
            model=mock_model,
            model_type="smell",
            background_samples=5,
            cache_size=10,
        )

        try:
            # First call
            result1 = explainer.explain(sample_binary, timeout=30.0)
            assert result1["from_cache"] is False

            # Second call (should be cached)
            result2 = explainer.explain(sample_binary, timeout=30.0)
            assert result2["from_cache"] is True

            # Results should be identical
            assert result1["shap_values"] == result2["shap_values"]

        except ImportError:
            pytest.skip("SHAP library not installed")

    def test_clear_cache(self, mock_model):
        """Test cache clearing."""
        explainer = SHAPExplainer(
            model=mock_model,
            model_type="smell",
        )

        # Add some fake entries to cache
        explainer.shap_cache["test_key"] = {"test": "data"}
        assert len(explainer.shap_cache) == 1

        # Clear cache
        explainer.clear_cache()
        assert len(explainer.shap_cache) == 0


class TestLIMEExplainer:
    """Tests for LIME explainer."""

    def test_initialization(self, mock_model):
        """Test LIME explainer initialization."""
        explainer = LIMEExplainer(
            model=mock_model,
            model_type="smell",
            num_samples=100,
            num_features=5,
        )

        assert explainer.model == mock_model
        assert explainer.num_samples == 100
        assert explainer.num_features == 5

    def test_explain_basic(self, mock_model, sample_binary):
        """Test basic LIME explanation."""
        explainer = LIMEExplainer(
            model=mock_model,
            model_type="smell",
            num_samples=50,  # Reduce for speed
        )

        result = explainer.explain(
            sample_binary,
            num_superpixels=16,  # Small number for fast test
            timeout=30.0,
        )

        assert "feature_weights" in result
        assert "top_features" in result
        assert "explanation_mask" in result
        assert "segments" in result
        assert "computation_time_ms" in result

        # Check feature weights
        assert isinstance(result["feature_weights"], dict)
        assert len(result["feature_weights"]) > 0

    def test_grid_segmentation(self, mock_model):
        """Test fallback grid-based segmentation."""
        explainer = LIMEExplainer(
            model=mock_model,
            model_type="smell",
        )

        # Create test image
        image = np.random.rand(64, 64).astype(np.float32)

        segments = explainer._grid_segmentation(image, num_segments=16)

        assert segments.shape == image.shape
        assert segments.dtype == np.int32
        # Should have ~16 unique segments
        unique_segments = len(np.unique(segments))
        assert 10 <= unique_segments <= 20  # Allow some variation

    def test_byte_range_explanation(self, mock_model, sample_binary):
        """Test byte range importance explanation."""
        explainer = LIMEExplainer(
            model=mock_model,
            model_type="smell",
        )

        result = explainer.explain_byte_ranges(
            sample_binary,
            chunk_size=128,
        )

        assert "base_prediction" in result
        assert "chunk_size" in result
        assert "chunk_importance" in result
        assert "top_malicious_ranges" in result

        # Check that chunks were analyzed
        assert len(result["chunk_importance"]) > 0

        # Check chunk structure
        first_chunk = result["chunk_importance"][0]
        assert "byte_range" in first_chunk
        assert "importance" in first_chunk
        assert "direction" in first_chunk


class TestByteImportanceAnalyzer:
    """Tests for byte importance analyzer."""

    def test_initialization(self, mock_model):
        """Test analyzer initialization."""
        analyzer = ByteImportanceAnalyzer(model=mock_model)
        assert analyzer.model == mock_model

    def test_analyze_basic(self, mock_model, sample_binary):
        """Test basic byte analysis."""
        analyzer = ByteImportanceAnalyzer(model=mock_model)

        result = analyzer.analyze(sample_binary)

        assert "byte_scores" in result
        assert "structure" in result
        assert "suspicious_regions" in result
        assert "overall_stats" in result

        # Check byte scores
        assert isinstance(result["byte_scores"], list)
        assert len(result["byte_scores"]) > 0

        # Check structure info
        structure = result["structure"]
        assert "size" in structure
        assert "file_type" in structure
        assert "entropy" in structure

    def test_pe_structure_detection(self, mock_model, sample_binary):
        """Test PE structure detection."""
        analyzer = ByteImportanceAnalyzer(model=mock_model)

        result = analyzer.analyze(sample_binary)

        # Should detect as PE file
        assert result["structure"]["file_type"] == "PE"

    def test_entropy_calculation(self, mock_model):
        """Test entropy calculation."""
        analyzer = ByteImportanceAnalyzer(model=mock_model)

        # Low entropy data (all zeros)
        low_entropy = b'\x00' * 1000
        entropy_low = analyzer._calculate_entropy(low_entropy)
        assert entropy_low < 1.0

        # High entropy data (random)
        np.random.seed(42)
        high_entropy = np.random.randint(0, 256, size=1000, dtype=np.uint8).tobytes()
        entropy_high = analyzer._calculate_entropy(high_entropy)
        assert entropy_high > 7.0

    def test_entropy_map(self, mock_model, sample_binary):
        """Test entropy map generation."""
        analyzer = ByteImportanceAnalyzer(model=mock_model)

        result = analyzer.analyze(sample_binary)

        assert "entropy_map" in result
        entropy_map = result["entropy_map"]

        assert len(entropy_map) > 0

        # Check entropy map structure
        first_entry = entropy_map[0]
        assert "byte_range" in first_entry
        assert "entropy" in first_entry
        assert "classification" in first_entry

    def test_suspicious_string_detection(self, mock_model):
        """Test suspicious string detection."""
        analyzer = ByteImportanceAnalyzer(model=mock_model)

        # Binary with suspicious strings
        binary_with_strings = (
            b'MZ\x00\x00'
            + b'http://malicious.com/payload.exe\x00'
            + b'cmd.exe\x00'
            + b'powershell -enc ABC123\x00'
            + b'\x00' * 500
        )

        # Create fake byte scores
        byte_scores = np.ones(len(binary_with_strings)) * 0.8

        result = analyzer.analyze(binary_with_strings, shap_values=byte_scores)

        assert "suspicious_strings" in result
        suspicious_strings = result["suspicious_strings"]

        # Should find some suspicious strings
        assert len(suspicious_strings) > 0

        # Check that suspicious patterns were detected
        found_patterns = [s["suspicious_reason"] for s in suspicious_strings]
        assert any("URL" in reason or "Command" in reason for reason in found_patterns)

    def test_is_suspicious_import(self, mock_model):
        """Test suspicious import detection."""
        analyzer = ByteImportanceAnalyzer(model=mock_model)

        # Suspicious imports
        assert analyzer._is_suspicious_import("VirtualAlloc") is True
        assert analyzer._is_suspicious_import("CreateRemoteThread") is True
        assert analyzer._is_suspicious_import("WriteProcessMemory") is True

        # Normal imports
        assert analyzer._is_suspicious_import("printf") is False
        assert analyzer._is_suspicious_import("malloc") is False


class TestExplainabilityVisualizer:
    """Tests for visualization module."""

    def test_initialization(self):
        """Test visualizer initialization."""
        visualizer = ExplainabilityVisualizer()
        assert visualizer is not None

    def test_force_plot_creation(self):
        """Test SHAP force plot creation."""
        visualizer = ExplainabilityVisualizer()

        shap_values = np.random.randn(20).astype(np.float32)
        base_value = 0.5

        try:
            image_b64 = visualizer.create_force_plot(
                shap_values,
                base_value,
                prediction="malicious",
            )

            # Should return base64 string or empty
            assert isinstance(image_b64, str)

            # If image was created, verify it's valid base64
            if image_b64:
                decoded = base64.b64decode(image_b64)
                assert len(decoded) > 0

        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_waterfall_plot_creation(self):
        """Test waterfall plot creation."""
        visualizer = ExplainabilityVisualizer()

        shap_values = np.random.randn(15).astype(np.float32)
        base_value = 0.5

        try:
            image_b64 = visualizer.create_waterfall_plot(
                shap_values,
                base_value,
                max_display=10,
            )

            assert isinstance(image_b64, str)

        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_lime_heatmap_creation(self):
        """Test LIME heatmap creation."""
        visualizer = ExplainabilityVisualizer()

        image = np.random.rand(64, 64).astype(np.float32)
        mask = np.random.randn(64, 64).astype(np.float32)

        try:
            image_b64 = visualizer.create_lime_heatmap(image, mask)

            assert isinstance(image_b64, str)

        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_hex_dump_creation(self, sample_binary):
        """Test annotated hex dump creation."""
        visualizer = ExplainabilityVisualizer()

        byte_scores = np.random.rand(len(sample_binary)).astype(np.float32)

        html = visualizer.create_byte_importance_hexdump(
            sample_binary,
            byte_scores,
            max_bytes=256,
        )

        assert isinstance(html, str)
        assert len(html) > 0

        # Should contain HTML tags
        assert "<div" in html
        assert "</div>" in html

    def test_entropy_visualization(self):
        """Test entropy plot creation."""
        visualizer = ExplainabilityVisualizer()

        entropy_map = [
            {"byte_range": [0, 256], "entropy": 3.5, "classification": "low"},
            {"byte_range": [256, 512], "entropy": 7.8, "classification": "very_high"},
            {"byte_range": [512, 768], "entropy": 5.2, "classification": "medium"},
        ]

        try:
            image_b64 = visualizer.create_entropy_visualization(entropy_map)

            assert isinstance(image_b64, str)

        except ImportError:
            pytest.skip("matplotlib not installed")

    def test_html_report_creation(self):
        """Test comprehensive HTML report creation."""
        visualizer = ExplainabilityVisualizer()

        sample_info = {
            "sha256": "a" * 64,
            "prediction": "malicious",
            "confidence": 0.85,
            "file_size": 1024,
        }

        shap_explanation = {
            "top_features": [
                {"feature_index": 0, "shap_value": 0.5, "direction": "positive"},
                {"feature_index": 1, "shap_value": -0.3, "direction": "negative"},
            ],
            "computation_time_ms": 123.45,
        }

        lime_explanation = {
            "top_features": [
                {"feature_id": 0, "weight": 0.8, "contribution": "malicious"},
            ],
            "computation_time_ms": 234.56,
        }

        byte_analysis = {
            "suspicious_regions": [
                {
                    "byte_range": [0, 100],
                    "size": 100,
                    "mean_importance": 0.9,
                    "bytes_preview": "4d5a90",
                },
            ],
            "suspicious_strings": [
                {
                    "string": "http://evil.com",
                    "offset": 100,
                    "mean_importance": 0.95,
                    "suspicious_reason": "URL/network communication",
                },
            ],
            "structure": {"entropy": 6.5},
            "overall_stats": {"mean_importance": 0.5},
        }

        visualizations = {
            "force_plot": "",
            "waterfall_plot": "",
            "lime_heatmap": "",
            "hex_dump": "<div>test</div>",
            "entropy_plot": "",
        }

        html = visualizer.create_html_report(
            sample_info,
            shap_explanation,
            lime_explanation,
            byte_analysis,
            visualizations,
        )

        assert isinstance(html, str)
        assert len(html) > 0

        # Should be valid HTML
        assert "<!DOCTYPE html>" in html
        assert "</html>" in html

        # Should contain key information
        assert "malicious" in html.lower()
        assert "0.85" in html or "85%" in html


class TestIntegration:
    """Integration tests for explainability module."""

    @pytest.mark.slow
    def test_full_explanation_pipeline(self, mock_model, sample_binary):
        """Test full explanation pipeline."""
        # Initialize all components
        shap_explainer = SHAPExplainer(
            model=mock_model,
            model_type="smell",
            background_samples=5,
        )

        lime_explainer = LIMEExplainer(
            model=mock_model,
            model_type="smell",
            num_samples=50,
        )

        byte_analyzer = ByteImportanceAnalyzer(model=mock_model)
        visualizer = ExplainabilityVisualizer()

        # Generate SHAP explanation
        try:
            shap_result = shap_explainer.explain(sample_binary, timeout=30.0)
            assert "shap_values" in shap_result
        except ImportError:
            pytest.skip("SHAP library not installed")
            return

        # Generate LIME explanation
        lime_result = lime_explainer.explain(
            sample_binary,
            num_superpixels=16,
            timeout=30.0,
        )
        assert "feature_weights" in lime_result

        # Byte analysis
        shap_vals = np.array(shap_result["shap_values"])
        byte_result = byte_analyzer.analyze(
            sample_binary,
            shap_values=shap_vals,
        )
        assert "byte_scores" in byte_result

        # Create visualizations
        try:
            force_plot = visualizer.create_force_plot(
                shap_vals,
                shap_result["base_value"],
            )
            assert isinstance(force_plot, str)
        except ImportError:
            pass

        # Create HTML report
        sample_info = {
            "sha256": "test" * 16,
            "prediction": "malicious",
            "confidence": 0.85,
            "file_size": len(sample_binary),
        }

        html = visualizer.create_html_report(
            sample_info,
            shap_result,
            lime_result,
            byte_result,
            {},
        )

        assert len(html) > 0
        assert "<!DOCTYPE html>" in html


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
