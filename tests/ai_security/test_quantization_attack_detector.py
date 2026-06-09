"""
Tests for Quantization-Aware Attack Detection.

Tests cover:
- Format detection (GGUF, ONNX, PyTorch, TensorRT)
- Quantized weight analysis
- Backdoor detection in quantized weights
- Boundary clustering detection
- Quantization integrity validation
- Risk scoring
"""

import os
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from src.ai_security.quantization_attack_detector import (
    BackdoorRisk,
    IntegrityResult,
    LayerQuantStats,
    QuantizationAnomaly,
    QuantizationAttackDetector,
    QuantizationFormat,
    QuantizationRisk,
    QuantizationRiskLevel,
    get_quantization_attack_detector,
)


class TestQuantizationAttackDetector:
    """Test suite for QuantizationAttackDetector."""

    @pytest.fixture
    def detector(self) -> QuantizationAttackDetector:
        """Create a fresh detector for each test."""
        return QuantizationAttackDetector(risk_threshold=0.5)

    # =========================================================================
    # Basic functionality tests
    # =========================================================================

    def test_initialization(self, detector: QuantizationAttackDetector) -> None:
        """Test detector initializes correctly."""
        assert detector.risk_threshold == 0.5
        assert detector.max_file_size_mb == 20_000
        assert detector.stats["total_scans"] == 0

    def test_singleton_accessor(self) -> None:
        """Test singleton accessor returns same instance."""
        detector1 = get_quantization_attack_detector()
        detector2 = get_quantization_attack_detector()
        assert detector1 is detector2

    def test_stats_tracking(self, detector: QuantizationAttackDetector) -> None:
        """Test that statistics are tracked."""
        initial_stats = detector.stats.copy()
        # Stats should be a copy, not the internal dict
        assert initial_stats is not detector._stats

    # =========================================================================
    # Format detection tests
    # =========================================================================

    def test_detect_format_by_extension(self, detector: QuantizationAttackDetector) -> None:
        """Test format detection by file extension."""
        assert detector._detect_format("model.gguf") == QuantizationFormat.GGUF
        assert detector._detect_format("model.onnx") == QuantizationFormat.ONNX_QUANTIZED
        assert detector._detect_format("model.pt") == QuantizationFormat.PYTORCH_QUANTIZED
        assert detector._detect_format("model.pth") == QuantizationFormat.PYTORCH_QUANTIZED
        assert detector._detect_format("model.engine") == QuantizationFormat.TENSORRT_INT8
        assert detector._detect_format("model.unknown") == QuantizationFormat.UNKNOWN

    def test_detect_format_case_insensitive(self, detector: QuantizationAttackDetector) -> None:
        """Test format detection is case insensitive."""
        assert detector._detect_format("model.GGUF") == QuantizationFormat.GGUF
        assert detector._detect_format("model.ONNX") == QuantizationFormat.ONNX_QUANTIZED

    # =========================================================================
    # Quantized weight analysis tests
    # =========================================================================

    def test_analyze_quantized_weights_normal(self, detector: QuantizationAttackDetector) -> None:
        """Test analysis of normal quantized weights."""
        # Create normal INT8 weight distribution
        np.random.seed(42)
        weights = np.random.randint(-64, 64, size=1000, dtype=np.int8)

        stats = detector._analyze_quantized_weights(
            name="test_layer",
            weights=weights,
            dtype="int8",
        )

        assert stats.name == "test_layer"
        assert stats.quantized_dtype == "int8"
        assert stats.boundary_clustering_score < 0.15  # Should be low
        assert not stats.is_anomalous

    def test_analyze_quantized_weights_boundary_clustering(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test detection of boundary clustering (values at INT8 min/max)."""
        # Create weights with many values at boundaries
        weights = np.zeros(1000, dtype=np.int8)
        weights[:200] = -128  # 20% at minimum
        weights[200:400] = 127  # 20% at maximum
        # Rest are normal values
        np.random.seed(42)
        weights[400:] = np.random.randint(-64, 64, size=600, dtype=np.int8)

        stats = detector._analyze_quantized_weights(
            name="boundary_test",
            weights=weights,
            dtype="int8",
        )

        # 40% at boundaries should trigger anomaly
        assert stats.boundary_clustering_score >= 0.4
        assert stats.is_anomalous
        assert "boundary_clustering" in stats.anomaly_reasons

    def test_analyze_quantized_weights_extreme_sparsity(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test detection of extreme sparsity (>90% zeros)."""
        # Create extremely sparse weights
        weights = np.zeros(1000, dtype=np.int8)
        weights[:50] = np.random.randint(-64, 64, size=50, dtype=np.int8)  # Only 5% non-zero

        stats = detector._analyze_quantized_weights(
            name="sparse_test",
            weights=weights,
            dtype="int8",
        )

        assert stats.is_anomalous
        assert "extreme_sparsity" in stats.anomaly_reasons

    def test_analyze_quantized_weights_bimodal(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test detection of bimodal distribution (potential trigger pattern)."""
        # Create bimodal distribution
        weights = np.concatenate([
            np.full(500, -50, dtype=np.int8),  # Peak at -50
            np.full(500, 50, dtype=np.int8),   # Peak at 50
        ])

        stats = detector._analyze_quantized_weights(
            name="bimodal_test",
            weights=weights,
            dtype="int8",
        )

        assert stats.is_anomalous
        assert "bimodal_distribution" in stats.anomaly_reasons

    # =========================================================================
    # Backdoor detection tests
    # =========================================================================

    def test_detect_quantization_backdoor_clean(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test backdoor detection on clean weights."""
        np.random.seed(42)
        weights = {
            "layer1": np.random.randn(1000).astype(np.float32),
            "layer2": np.random.randn(1000).astype(np.float32),
            "classifier": np.random.randn(100).astype(np.float32),
        }
        quant_config = {"scales": {"layer1": 0.1, "layer2": 0.1}}

        result = detector.detect_quantization_backdoor(weights, quant_config)

        assert isinstance(result, BackdoorRisk)
        assert result.risk_score < 0.5  # Should be low for clean weights

    def test_detect_quantization_backdoor_value_clustering(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test backdoor detection with suspicious value clustering."""
        # Create weights with very few unique values (suspicious)
        weights = {
            "layer1": np.array([1.0, 2.0, 1.0, 2.0] * 500, dtype=np.float32),  # Only 2 unique
        }
        quant_config = {"scales": {}}

        result = detector.detect_quantization_backdoor(weights, quant_config)

        assert len(result.indicators) > 0
        assert any(i.anomaly_type == "value_clustering" for i in result.indicators)

    def test_detect_quantization_backdoor_concentrated_classifier(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test detection of unusually concentrated classifier weights."""
        # Create classifier weights with unusual concentration
        np.random.seed(42)
        classifier_weights = np.random.normal(0, 0.01, 1000).astype(np.float32)

        weights = {
            "layer1": np.random.randn(1000).astype(np.float32),
            "classifier_head": classifier_weights,  # Very concentrated
        }
        quant_config = {}

        result = detector.detect_quantization_backdoor(weights, quant_config)

        assert any(
            i.anomaly_type == "concentrated_classifier"
            for i in result.indicators
        )

    # =========================================================================
    # File analysis tests (with mocked files)
    # =========================================================================

    def test_analyze_nonexistent_file(self, detector: QuantizationAttackDetector) -> None:
        """Test analysis of non-existent file."""
        result = detector.analyze_quantized_model("/nonexistent/model.gguf")

        assert not result.analyzed
        assert result.error is not None
        assert "not found" in result.error.lower()

    def test_analyze_file_too_large(self, detector: QuantizationAttackDetector) -> None:
        """Test rejection of files exceeding size limit."""
        # Create a small detector with tiny size limit
        small_detector = QuantizationAttackDetector(max_file_size_mb=0.001)

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            # Write more than 1KB
            f.write(b"x" * 2000)
            tmp_path = f.name

        try:
            result = small_detector.analyze_quantized_model(tmp_path)
            assert not result.analyzed
            assert result.error is not None
            assert "too large" in result.error.lower()
        finally:
            os.unlink(tmp_path)

    def test_analyze_unsupported_format(self, detector: QuantizationAttackDetector) -> None:
        """Test analysis of unsupported format."""
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"test data")
            tmp_path = f.name

        try:
            result = detector.analyze_quantized_model(tmp_path)
            assert not result.analyzed
            assert result.format == QuantizationFormat.UNKNOWN
        finally:
            os.unlink(tmp_path)

    # =========================================================================
    # Integrity validation tests
    # =========================================================================

    def test_validate_integrity_missing_original(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test integrity validation with missing original file."""
        result = detector.validate_quantization_integrity(
            "/nonexistent/original.pt",
            "/nonexistent/quantized.pt",
        )

        assert not result.valid
        assert any("not found" in issue.lower() for issue in result.issues)

    def test_validate_integrity_missing_quantized(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test integrity validation with missing quantized file."""
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            f.write(b"original model")
            original_path = f.name

        try:
            result = detector.validate_quantization_integrity(
                original_path,
                "/nonexistent/quantized.pt",
            )
            assert not result.valid
        finally:
            os.unlink(original_path)

    def test_validate_integrity_both_exist(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test integrity validation when both files exist."""
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            f.write(b"original model")
            original_path = f.name

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            f.write(b"quantized model")
            quantized_path = f.name

        try:
            result = detector.validate_quantization_integrity(original_path, quantized_path)

            assert isinstance(result, IntegrityResult)
            assert result.original_hash is not None
            assert result.quantized_hash is not None
            # Hashes should be different since content is different
            assert result.original_hash != result.quantized_hash
        finally:
            os.unlink(original_path)
            os.unlink(quantized_path)

    # =========================================================================
    # Risk scoring tests
    # =========================================================================

    def test_calculate_risk_score_no_anomalies(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test risk score with no anomalies."""
        score = detector._calculate_risk_score([])
        assert score == 0.0

    def test_calculate_risk_score_single_anomaly(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test risk score with single anomaly."""
        anomaly = QuantizationAnomaly(
            anomaly_type="test",
            description="Test anomaly",
            confidence=0.8,
            technique_id="TEST-001",
        )
        score = detector._calculate_risk_score([anomaly])
        # With single 0.8 confidence anomaly, score should be 0.8
        assert abs(score - 0.8) < 0.01

    def test_calculate_risk_score_multiple_anomalies(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test risk score with multiple anomalies."""
        anomalies = [
            QuantizationAnomaly(
                anomaly_type="test1",
                description="Test 1",
                confidence=0.5,
                technique_id="TEST-001",
            ),
            QuantizationAnomaly(
                anomaly_type="test2",
                description="Test 2",
                confidence=0.5,
                technique_id="TEST-002",
            ),
        ]
        score = detector._calculate_risk_score(anomalies)
        # Complement product: 1 - (0.5 * 0.5) = 0.75
        assert abs(score - 0.75) < 0.01

    def test_classify_risk_level(self, detector: QuantizationAttackDetector) -> None:
        """Test risk level classification."""
        assert detector._classify_risk_level(0.0) == QuantizationRiskLevel.NONE
        assert detector._classify_risk_level(0.1) == QuantizationRiskLevel.NONE
        assert detector._classify_risk_level(0.3) == QuantizationRiskLevel.LOW
        assert detector._classify_risk_level(0.5) == QuantizationRiskLevel.MEDIUM
        assert detector._classify_risk_level(0.7) == QuantizationRiskLevel.HIGH
        assert detector._classify_risk_level(0.9) == QuantizationRiskLevel.CRITICAL

    # =========================================================================
    # ONNX quantization analysis tests
    # =========================================================================

    @pytest.mark.skipif(
        not _has_onnx(),
        reason="onnx library not available",
    )
    def test_analyze_onnx_quantized_model(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test ONNX quantized model analysis."""
        import onnx
        from onnx import helper, TensorProto

        # Create a simple quantized ONNX model
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 10])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 10])

        # Add QuantizeLinear node
        quant_node = helper.make_node(
            "QuantizeLinear",
            inputs=["X", "scale", "zero_point"],
            outputs=["X_quant"],
            name="quant_1",
        )

        # Add DequantizeLinear node
        dequant_node = helper.make_node(
            "DequantizeLinear",
            inputs=["X_quant", "scale", "zero_point"],
            outputs=["Y"],
            name="dequant_1",
        )

        # Create initializers
        scale = helper.make_tensor("scale", TensorProto.FLOAT, [], [0.1])
        zero_point = helper.make_tensor("zero_point", TensorProto.UINT8, [], [128])

        graph = helper.make_graph(
            [quant_node, dequant_node],
            "quantized_test",
            [X],
            [Y],
            [scale, zero_point],
        )

        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            onnx.save(model, f.name)
            tmp_path = f.name

        try:
            result = detector.analyze_quantized_model(tmp_path)

            assert result.analyzed
            assert result.format == QuantizationFormat.ONNX_QUANTIZED
            assert result.quant_config.get("is_quantized", False)
            assert result.quant_config.get("quant_node_count", 0) > 0
        finally:
            os.unlink(tmp_path)

    # =========================================================================
    # PyTorch quantization analysis tests
    # =========================================================================

    @pytest.mark.skipif(
        not _has_torch(),
        reason="torch library not available",
    )
    def test_analyze_pytorch_quantized_model(
        self, detector: QuantizationAttackDetector
    ) -> None:
        """Test PyTorch quantized model analysis."""
        import torch

        # Create a simple state dict with quantization-related keys
        state_dict = {
            "layer1.weight": torch.randn(10, 10),
            "layer1.scale": torch.tensor([0.1]),
            "layer1.zero_point": torch.tensor([0]),
            "layer2._packed_params._packed_params": torch.randn(10, 10),
        }

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            torch.save(state_dict, f.name)
            tmp_path = f.name

        try:
            result = detector.analyze_quantized_model(tmp_path)

            assert result.analyzed
            assert result.format == QuantizationFormat.PYTORCH_QUANTIZED
            assert result.quant_config.get("is_quantized", False)
        finally:
            os.unlink(tmp_path)


class TestQuantizationRisk:
    """Test QuantizationRisk dataclass."""

    def test_result_attributes(self) -> None:
        """Test QuantizationRisk has correct attributes."""
        risk = QuantizationRisk(
            analyzed=True,
            risk_level=QuantizationRiskLevel.MEDIUM,
            risk_score=0.5,
            anomalies=[],
            layer_stats=[],
            format=QuantizationFormat.GGUF,
            file_path="/test/model.gguf",
            analysis_time_ms=100,
        )

        assert risk.analyzed is True
        assert risk.risk_level == QuantizationRiskLevel.MEDIUM
        assert risk.risk_score == 0.5
        assert risk.format == QuantizationFormat.GGUF
        assert risk.error is None


class TestBackdoorRisk:
    """Test BackdoorRisk dataclass."""

    def test_result_attributes(self) -> None:
        """Test BackdoorRisk has correct attributes."""
        result = BackdoorRisk(
            detected=True,
            risk_score=0.75,
            indicators=[],
            suspicious_layers=["layer1", "layer2"],
            analysis_details={"test": "value"},
        )

        assert result.detected is True
        assert result.risk_score == 0.75
        assert len(result.suspicious_layers) == 2


class TestIntegrityResult:
    """Test IntegrityResult dataclass."""

    def test_result_attributes(self) -> None:
        """Test IntegrityResult has correct attributes."""
        result = IntegrityResult(
            valid=True,
            score=0.95,
            issues=[],
            original_hash="abc123",
            quantized_hash="def456",
        )

        assert result.valid is True
        assert result.score == 0.95
        assert result.original_hash == "abc123"
        assert result.quantized_hash == "def456"


# =========================================================================
# Helper functions for conditional imports
# =========================================================================


def _has_onnx() -> bool:
    """Check if onnx library is available."""
    try:
        import onnx
        return True
    except ImportError:
        return False


def _has_torch() -> bool:
    """Check if torch library is available."""
    try:
        import torch
        return True
    except ImportError:
        return False


def _has_gguf() -> bool:
    """Check if gguf library is available."""
    try:
        import gguf
        return True
    except ImportError:
        return False
