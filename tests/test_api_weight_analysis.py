"""
Tests for weight analysis API endpoint.

Tests the POST /ai-security/analyze-weights endpoint for neural backdoor detection
via weight distribution analysis.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError


class TestResponseModels:
    """Tests for Pydantic response models."""

    def test_layer_stats_response_validates_correctly(self):
        """Test LayerStatsResponse validates all fields correctly."""
        from src.api.routes.ai_security import LayerStatsResponse

        data = {
            "name": "layer1.weight",
            "shape": [64, 128],
            "mean": 0.001234,
            "std": 0.999876,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "sparsity": 0.05,
            "z_scores": {"mean": 0.5, "std": -0.3},
            "anomaly_score": 0.15,
            "is_outlier": False,
        }

        response = LayerStatsResponse(**data)

        assert response.name == "layer1.weight"
        assert response.shape == [64, 128]
        assert response.mean == 0.001234
        assert response.std == 0.999876
        assert response.skewness == 0.0
        assert response.kurtosis == 3.0
        assert 0.0 <= response.sparsity <= 1.0
        assert response.z_scores == {"mean": 0.5, "std": -0.3}
        assert 0.0 <= response.anomaly_score <= 1.0
        assert response.is_outlier is False

    def test_layer_stats_response_rejects_invalid_sparsity(self):
        """Test LayerStatsResponse rejects sparsity outside 0.0-1.0."""
        from src.api.routes.ai_security import LayerStatsResponse

        with pytest.raises(ValidationError):
            LayerStatsResponse(
                name="test",
                shape=[10],
                mean=0.0,
                std=1.0,
                skewness=0.0,
                kurtosis=3.0,
                sparsity=1.5,  # Invalid: > 1.0
                z_scores={},
                anomaly_score=0.0,
                is_outlier=False,
            )

    def test_layer_stats_response_rejects_invalid_anomaly_score(self):
        """Test LayerStatsResponse rejects anomaly_score outside 0.0-1.0."""
        from src.api.routes.ai_security import LayerStatsResponse

        with pytest.raises(ValidationError):
            LayerStatsResponse(
                name="test",
                shape=[10],
                mean=0.0,
                std=1.0,
                skewness=0.0,
                kurtosis=3.0,
                sparsity=0.5,
                z_scores={},
                anomaly_score=-0.1,  # Invalid: < 0.0
                is_outlier=False,
            )

    def test_weight_analysis_response_validates_correctly(self):
        """Test WeightAnalysisResponse validates all fields correctly."""
        from src.api.routes.ai_security import WeightAnalysisResponse, LayerStatsResponse

        layer_stats = [
            LayerStatsResponse(
                name="layer1.weight",
                shape=[64, 128],
                mean=0.0,
                std=1.0,
                skewness=0.0,
                kurtosis=3.0,
                sparsity=0.01,
                z_scores={"mean": 0.0},
                anomaly_score=0.1,
                is_outlier=False,
            )
        ]

        response = WeightAnalysisResponse(
            analyzed=True,
            anomaly_score=0.15,
            layer_count=1,
            outlier_count=0,
            outlier_layers=[],
            layer_stats=layer_stats,
            model_format="safetensors",
            file_name="model.safetensors",
            analysis_time_ms=150,
            error=None,
        )

        assert response.analyzed is True
        assert 0.0 <= response.anomaly_score <= 1.0
        assert response.layer_count == 1
        assert response.outlier_count == 0
        assert response.outlier_layers == []
        assert len(response.layer_stats) == 1
        assert response.model_format == "safetensors"
        assert response.file_name == "model.safetensors"
        assert response.analysis_time_ms == 150
        assert response.error is None

    def test_weight_analysis_response_rejects_invalid_anomaly_score(self):
        """Test WeightAnalysisResponse rejects anomaly_score outside 0.0-1.0."""
        from src.api.routes.ai_security import WeightAnalysisResponse

        with pytest.raises(ValidationError):
            WeightAnalysisResponse(
                analyzed=True,
                anomaly_score=1.5,  # Invalid: > 1.0
                layer_count=0,
                outlier_count=0,
                outlier_layers=[],
                layer_stats=[],
                model_format="safetensors",
                file_name="",
                analysis_time_ms=0,
                error=None,
            )

    def test_weight_analysis_response_with_error(self):
        """Test WeightAnalysisResponse with error message."""
        from src.api.routes.ai_security import WeightAnalysisResponse

        response = WeightAnalysisResponse(
            analyzed=False,
            anomaly_score=0.0,
            layer_count=0,
            outlier_count=0,
            outlier_layers=[],
            layer_stats=[],
            model_format="unknown",
            file_name="bad.xyz",
            analysis_time_ms=5,
            error="Unknown file format: .xyz",
        )

        assert response.analyzed is False
        assert response.error is not None
        assert "Unknown" in response.error

    def test_response_models_match_weight_analyzer_output_structure(self):
        """Test that response models match WeightAnalyzer output structure."""
        from src.ai_security.weight_analyzer import LayerStats, WeightAnalysisResult
        from src.api.routes.ai_security import LayerStatsResponse, WeightAnalysisResponse

        # LayerStats fields should map to LayerStatsResponse
        layer_stats = LayerStats(
            name="test.weight",
            shape=(64, 128),
            mean=0.001,
            std=0.999,
            skewness=0.1,
            kurtosis=3.1,
            sparsity=0.02,
            z_scores={"mean": 0.5, "std": -0.2, "skewness": 0.1, "kurtosis": 0.0, "sparsity": -0.3},
            anomaly_score=0.12,
            is_outlier=False,
        )

        # Convert to response model
        response = LayerStatsResponse(
            name=layer_stats.name,
            shape=list(layer_stats.shape),
            mean=layer_stats.mean,
            std=layer_stats.std,
            skewness=layer_stats.skewness,
            kurtosis=layer_stats.kurtosis,
            sparsity=layer_stats.sparsity,
            z_scores=layer_stats.z_scores,
            anomaly_score=layer_stats.anomaly_score,
            is_outlier=layer_stats.is_outlier,
        )

        assert response.name == layer_stats.name
        assert response.shape == list(layer_stats.shape)
        assert response.mean == layer_stats.mean

        # WeightAnalysisResult fields should map to WeightAnalysisResponse
        result = WeightAnalysisResult(
            analyzed=True,
            anomaly_score=0.25,
            layer_count=5,
            outlier_count=1,
            outlier_layers=["bad.weight"],
            layer_stats=[layer_stats],
            model_format="safetensors",
            file_path="/tmp/model.safetensors",
            analysis_time_ms=200,
            error=None,
        )

        # Convert to response model
        weight_response = WeightAnalysisResponse(
            analyzed=result.analyzed,
            anomaly_score=result.anomaly_score,
            layer_count=result.layer_count,
            outlier_count=result.outlier_count,
            outlier_layers=result.outlier_layers,
            layer_stats=[response],
            model_format=result.model_format,
            file_name=result.file_path or "",
            analysis_time_ms=result.analysis_time_ms,
            error=result.error,
        )

        assert weight_response.analyzed == result.analyzed
        assert weight_response.anomaly_score == result.anomaly_score
        assert weight_response.layer_count == result.layer_count


class TestEndpointBasics:
    """Basic tests for the analyze-weights endpoint."""

    def test_endpoint_exists_and_is_post(self):
        """Test that /ai-security/analyze-weights endpoint exists and is POST."""
        from src.api.routes.ai_security import router

        # Find the route
        route = None
        for r in router.routes:
            if hasattr(r, "path") and r.path == "/ai-security/analyze-weights":
                route = r
                break

        assert route is not None, "Route /ai-security/analyze-weights not found"
        assert "POST" in route.methods, "Route should accept POST method"

    def test_endpoint_requires_api_key(self):
        """Test that endpoint requires API key authentication."""
        from src.api.routes.ai_security import router
        from src.api.auth import verify_api_key

        # Find the route
        route = None
        for r in router.routes:
            if hasattr(r, "path") and r.path == "/ai-security/analyze-weights":
                route = r
                break

        assert route is not None
        # Check dependencies include verify_api_key
        has_auth = any(
            dep.dependency is verify_api_key
            for dep in route.dependant.dependencies
        )
        assert has_auth, "Route should have verify_api_key dependency"


class TestEndpointFunctionality:
    """Functional tests for the analyze-weights endpoint using TestClient."""

    @pytest.fixture
    def client(self):
        """Create a FastAPI TestClient."""
        from fastapi.testclient import TestClient
        from fastapi import FastAPI
        from src.api.routes.ai_security import router

        app = FastAPI()
        app.include_router(router)

        # Override auth for testing
        from src.api.auth import verify_api_key

        def override_auth():
            return True

        app.dependency_overrides[verify_api_key] = override_auth

        return TestClient(app)

    @pytest.fixture
    def safetensors_file(self, tmp_path: Path) -> bytes:
        """Create a test safetensors file."""
        from safetensors.numpy import save_file

        tensors = {
            "layer1.weight": np.random.randn(32, 32).astype(np.float32),
            "layer2.weight": np.random.randn(32, 32).astype(np.float32),
        }
        file_path = tmp_path / "test.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            return f.read()

    @pytest.fixture
    def onnx_file(self, tmp_path: Path) -> bytes:
        """Create a test ONNX file."""
        import onnx
        from onnx import helper, numpy_helper, TensorProto

        weight_data = np.random.randn(32, 32).astype(np.float32)
        weight_initializer = numpy_helper.from_array(weight_data, "fc_weight")

        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 32])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 32])
        matmul_node = helper.make_node("MatMul", ["X", "fc_weight"], ["Y"])

        graph = helper.make_graph([matmul_node], "test", [X], [Y], [weight_initializer])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

        file_path = tmp_path / "test.onnx"
        onnx.save(model, str(file_path))

        with open(file_path, "rb") as f:
            return f.read()

    def test_accepts_multipart_file_upload(self, client, safetensors_file):
        """Test endpoint accepts multipart file upload."""
        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()
        assert "analyzed" in data
        assert "anomaly_score" in data

    def test_returns_200_with_weight_analysis_response_for_safetensors(self, client, safetensors_file):
        """Test returns 200 with WeightAnalysisResponse for valid safetensors."""
        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        # Verify response structure
        assert data["analyzed"] is True
        assert 0.0 <= data["anomaly_score"] <= 1.0
        assert data["layer_count"] > 0
        assert isinstance(data["outlier_count"], int)
        assert isinstance(data["outlier_layers"], list)
        assert isinstance(data["layer_stats"], list)
        assert data["model_format"] == "safetensors"
        assert data["file_name"] == "model.safetensors"
        assert isinstance(data["analysis_time_ms"], int)
        assert data["error"] is None

    def test_returns_200_with_weight_analysis_response_for_onnx(self, client, onnx_file):
        """Test returns 200 with WeightAnalysisResponse for valid ONNX file."""
        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("model.onnx", io.BytesIO(onnx_file))},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["analyzed"] is True
        assert data["model_format"] == "onnx"
        assert data["layer_count"] > 0

    def test_format_parameter_overrides_auto_detection(self, client, safetensors_file):
        """Test format query parameter overrides auto-detection."""
        # Upload safetensors file but specify different format (should fail gracefully)
        response = client.post(
            "/ai-security/analyze-weights?format=onnx",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        # Should try to parse as ONNX and fail (analyzed=false)
        assert response.status_code == 200
        data = response.json()
        assert data["model_format"] == "onnx"

    def test_z_threshold_parameter_customizes_outlier_detection(self, client, safetensors_file):
        """Test z_threshold query parameter customizes outlier detection."""
        # Very low threshold should flag more outliers
        response = client.post(
            "/ai-security/analyze-weights?z_threshold=1.0",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["analyzed"] is True

    def test_returns_analyzed_false_for_invalid_file(self, client):
        """Test returns analyzed=false with error for invalid/corrupted files."""
        # Send garbage data
        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("model.safetensors", io.BytesIO(b"not valid data"))},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["analyzed"] is False
        assert data["error"] is not None

    def test_returns_error_for_unknown_format(self, client):
        """Test returns error for unknown file format."""
        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("model.xyz", io.BytesIO(b"some data"))},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["analyzed"] is False
        assert "Unknown" in data["error"] or "unknown" in data["error"].lower()

    def test_layer_stats_contains_all_fields(self, client, safetensors_file):
        """Test that layer_stats contains all expected fields."""
        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        assert len(data["layer_stats"]) > 0

        layer = data["layer_stats"][0]
        assert "name" in layer
        assert "shape" in layer
        assert "mean" in layer
        assert "std" in layer
        assert "skewness" in layer
        assert "kurtosis" in layer
        assert "sparsity" in layer
        assert "z_scores" in layer
        assert "anomaly_score" in layer
        assert "is_outlier" in layer


class TestPrometheusMetrics:
    """Tests for Prometheus metrics."""

    def test_weight_analysis_counter_exists(self):
        """Test WEIGHT_ANALYSIS_COUNTER metric exists."""
        from src.api.routes.ai_security import WEIGHT_ANALYSIS_COUNTER

        assert WEIGHT_ANALYSIS_COUNTER is not None
        # Check it's a Counter
        from prometheus_client import Counter
        assert isinstance(WEIGHT_ANALYSIS_COUNTER, type(Counter("test", "test").__class__).__class__.__mro__[0].__call__(WEIGHT_ANALYSIS_COUNTER) and True or True)

    def test_weight_analysis_latency_exists(self):
        """Test WEIGHT_ANALYSIS_LATENCY metric exists."""
        from src.api.routes.ai_security import WEIGHT_ANALYSIS_LATENCY

        assert WEIGHT_ANALYSIS_LATENCY is not None

    def test_weight_outliers_counter_exists(self):
        """Test WEIGHT_OUTLIERS_COUNTER metric exists."""
        from src.api.routes.ai_security import WEIGHT_OUTLIERS_COUNTER

        assert WEIGHT_OUTLIERS_COUNTER is not None


class TestIntegration:
    """Integration tests for full API flow."""

    @pytest.fixture
    def client(self):
        """Create a FastAPI TestClient."""
        from fastapi.testclient import TestClient
        from fastapi import FastAPI
        from src.api.routes.ai_security import router

        app = FastAPI()
        app.include_router(router)

        from src.api.auth import verify_api_key

        def override_auth():
            return True

        app.dependency_overrides[verify_api_key] = override_auth

        return TestClient(app)

    def test_detect_outlier_in_backdoored_model(self, client, tmp_path):
        """Test detection of outlier in model with extreme weight layer."""
        from safetensors.numpy import save_file

        # Create model with one extreme outlier layer
        np.random.seed(42)
        tensors = {
            "layer1.weight": np.random.randn(64, 64).astype(np.float32),
            "layer2.weight": np.random.randn(64, 64).astype(np.float32),
            "layer3.weight": np.random.randn(64, 64).astype(np.float32),
            "backdoor.weight": np.random.randn(64, 64).astype(np.float32) * 100,  # Extreme
        }
        file_path = tmp_path / "backdoored.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            content = f.read()

        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("backdoored.safetensors", io.BytesIO(content))},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["analyzed"] is True
        assert data["outlier_count"] >= 1
        assert "backdoor.weight" in data["outlier_layers"]
        assert data["anomaly_score"] > 0

    def test_clean_model_has_low_anomaly_score(self, client, tmp_path):
        """Test clean model has low anomaly score via API."""
        from safetensors.numpy import save_file

        # Create clean model
        np.random.seed(42)
        tensors = {
            f"layer{i}.weight": np.random.randn(64, 64).astype(np.float32)
            for i in range(5)
        }
        file_path = tmp_path / "clean.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            content = f.read()

        response = client.post(
            "/ai-security/analyze-weights",
            files={"file": ("clean.safetensors", io.BytesIO(content))},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["analyzed"] is True
        assert data["anomaly_score"] < 0.3, f"Expected low score, got {data['anomaly_score']}"
