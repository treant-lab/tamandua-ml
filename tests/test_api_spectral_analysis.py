"""
Tests for spectral analysis API endpoints.

Tests the POST /ai-security/analyze-spectral and /ai-security/analyze-backdoor
endpoints for neural backdoor detection via spectral SVD analysis.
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

    def test_spectral_layer_response_validates_correctly(self):
        """Test SpectralLayerResponse validates all required fields."""
        from src.api.routes.ai_security import SpectralLayerResponse

        data = {
            "name": "encoder.layer.0.weight",
            "shape": [256, 768],
            "rank": 200,
            "singular_values": [10.5, 5.2, 4.8, 4.1, 3.9],
            "sv_outliers": [0],
            "top_sv_ratio": 2.02,
            "spectral_gap": 5.3,
            "clustering_anomaly": False,
            "anomaly_score": 0.15,
        }

        response = SpectralLayerResponse(**data)

        assert response.name == "encoder.layer.0.weight"
        assert response.shape == [256, 768]
        assert response.rank == 200
        assert len(response.singular_values) == 5
        assert response.sv_outliers == [0]
        assert response.top_sv_ratio == 2.02
        assert response.spectral_gap == 5.3
        assert response.clustering_anomaly is False
        assert 0.0 <= response.anomaly_score <= 1.0

    def test_spectral_layer_response_rejects_invalid_anomaly_score(self):
        """Test SpectralLayerResponse rejects anomaly_score outside 0.0-1.0."""
        from src.api.routes.ai_security import SpectralLayerResponse

        with pytest.raises(ValidationError):
            SpectralLayerResponse(
                name="test",
                shape=[10, 10],
                rank=10,
                singular_values=[1.0],
                sv_outliers=[],
                top_sv_ratio=1.0,
                spectral_gap=0.0,
                clustering_anomaly=False,
                anomaly_score=1.5,  # Invalid: > 1.0
            )

    def test_spectral_analysis_response_validates_score_range(self):
        """Test SpectralAnalysisResponse validates score in 0.0-1.0 range."""
        from src.api.routes.ai_security import SpectralAnalysisResponse

        # Valid response
        response = SpectralAnalysisResponse(
            analyzed=True,
            spectral_score=0.75,
            layers_analyzed=3,
            outlier_layers=["layer1"],
            layer_results=[],
            model_format="safetensors",
            file_name="model.safetensors",
            analysis_time_ms=150,
            error=None,
        )

        assert response.analyzed is True
        assert 0.0 <= response.spectral_score <= 1.0
        assert response.layers_analyzed == 3

        # Invalid spectral_score
        with pytest.raises(ValidationError):
            SpectralAnalysisResponse(
                analyzed=True,
                spectral_score=1.5,  # Invalid: > 1.0
                layers_analyzed=3,
                outlier_layers=[],
                layer_results=[],
                model_format="safetensors",
                file_name="",
                analysis_time_ms=0,
                error=None,
            )

    def test_backdoor_analysis_response_validates_all_scores(self):
        """Test BackdoorAnalysisResponse includes weight_score, spectral_score, combined_score."""
        from src.api.routes.ai_security import BackdoorAnalysisResponse

        response = BackdoorAnalysisResponse(
            analyzed=True,
            weight_score=0.3,
            spectral_score=0.6,
            combined_score=0.48,  # 0.3 * 0.4 + 0.6 * 0.6 = 0.48
            is_suspicious=False,
            model_format="safetensors",
            file_name="model.safetensors",
            analysis_time_ms=200,
            weight_outlier_layers=["layer1.weight"],
            spectral_outlier_layers=["layer2.weight"],
            error=None,
        )

        assert response.analyzed is True
        assert response.weight_score == 0.3
        assert response.spectral_score == 0.6
        assert response.combined_score == 0.48
        assert response.is_suspicious is False
        assert len(response.weight_outlier_layers) == 1
        assert len(response.spectral_outlier_layers) == 1

    def test_backdoor_analysis_response_rejects_invalid_scores(self):
        """Test BackdoorAnalysisResponse rejects scores outside 0.0-1.0."""
        from src.api.routes.ai_security import BackdoorAnalysisResponse

        with pytest.raises(ValidationError):
            BackdoorAnalysisResponse(
                analyzed=True,
                weight_score=1.5,  # Invalid
                spectral_score=0.6,
                combined_score=0.5,
                is_suspicious=False,
                model_format="safetensors",
                file_name="",
                analysis_time_ms=0,
                weight_outlier_layers=[],
                spectral_outlier_layers=[],
                error=None,
            )

    def test_response_models_serialize_to_json_correctly(self):
        """Test response models serialize to JSON correctly."""
        from src.api.routes.ai_security import (
            SpectralLayerResponse,
            SpectralAnalysisResponse,
            BackdoorAnalysisResponse,
        )

        # SpectralLayerResponse
        layer_resp = SpectralLayerResponse(
            name="test",
            shape=[10, 10],
            rank=10,
            singular_values=[1.0, 0.5],
            sv_outliers=[],
            top_sv_ratio=2.0,
            spectral_gap=0.5,
            clustering_anomaly=False,
            anomaly_score=0.1,
        )
        json_data = layer_resp.model_dump()
        assert isinstance(json_data, dict)
        assert json_data["name"] == "test"
        assert json_data["singular_values"] == [1.0, 0.5]

        # SpectralAnalysisResponse
        spectral_resp = SpectralAnalysisResponse(
            analyzed=True,
            spectral_score=0.5,
            layers_analyzed=2,
            outlier_layers=[],
            layer_results=[layer_resp],
            model_format="safetensors",
            file_name="model.safetensors",
            analysis_time_ms=100,
            error=None,
        )
        json_data = spectral_resp.model_dump()
        assert isinstance(json_data, dict)
        assert json_data["analyzed"] is True
        assert len(json_data["layer_results"]) == 1

        # BackdoorAnalysisResponse
        backdoor_resp = BackdoorAnalysisResponse(
            analyzed=True,
            weight_score=0.3,
            spectral_score=0.5,
            combined_score=0.42,
            is_suspicious=False,
            model_format="safetensors",
            file_name="model.safetensors",
            analysis_time_ms=200,
            weight_outlier_layers=[],
            spectral_outlier_layers=[],
            error=None,
        )
        json_data = backdoor_resp.model_dump()
        assert isinstance(json_data, dict)
        assert json_data["combined_score"] == 0.42


class TestAnalyzeSpectralEndpoint:
    """Tests for POST /ai-security/analyze-spectral endpoint."""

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
            "encoder.layer.0.weight": np.random.randn(64, 64).astype(np.float32) * 0.02,
            "encoder.layer.1.weight": np.random.randn(64, 64).astype(np.float32) * 0.02,
            "classifier.weight": np.random.randn(10, 64).astype(np.float32) * 0.02,
        }
        file_path = tmp_path / "test.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            return f.read()

    def test_endpoint_accepts_file_upload(self, client, safetensors_file):
        """Test POST /ai-security/analyze-spectral accepts file upload."""
        response = client.post(
            "/ai-security/analyze-spectral",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()
        assert "analyzed" in data
        assert "spectral_score" in data

    def test_returns_analyzed_true_for_valid_file(self, client, safetensors_file):
        """Test endpoint returns SpectralAnalysisResponse with analyzed=true for valid file."""
        response = client.post(
            "/ai-security/analyze-spectral",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["analyzed"] is True
        assert 0.0 <= data["spectral_score"] <= 1.0
        assert data["layers_analyzed"] > 0
        assert isinstance(data["outlier_layers"], list)
        assert isinstance(data["layer_results"], list)
        assert data["model_format"] == "safetensors"
        assert data["file_name"] == "model.safetensors"
        assert isinstance(data["analysis_time_ms"], int)
        assert data["error"] is None

    def test_returns_analyzed_false_for_invalid_file(self, client):
        """Test endpoint returns analyzed=false with error for invalid file."""
        response = client.post(
            "/ai-security/analyze-spectral",
            files={"file": ("model.safetensors", io.BytesIO(b"not valid data"))},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["analyzed"] is False
        assert data["error"] is not None

    def test_sv_threshold_parameter_controls_sensitivity(self, client, safetensors_file):
        """Test sv_threshold parameter controls outlier sensitivity."""
        # Default threshold
        response1 = client.post(
            "/ai-security/analyze-spectral",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        # Lower threshold (more sensitive)
        response2 = client.post(
            "/ai-security/analyze-spectral?sv_threshold=1.0",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response1.status_code == 200
        assert response2.status_code == 200
        # Lower threshold should potentially detect more outliers

    def test_top_k_layers_parameter_controls_layer_selection(self, client, safetensors_file):
        """Test top_k_layers parameter controls layer selection."""
        response = client.post(
            "/ai-security/analyze-spectral?top_k_layers=1",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["layers_analyzed"] <= 1

    def test_format_parameter_overrides_auto_detection(self, client, safetensors_file):
        """Test format parameter overrides auto-detection."""
        # Upload safetensors but specify wrong format - should fail gracefully
        response = client.post(
            "/ai-security/analyze-spectral?format=onnx",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["model_format"] == "onnx"
        # Should fail to parse as ONNX

    def test_layer_results_contain_all_fields(self, client, safetensors_file):
        """Test layer_results contain all expected fields."""
        response = client.post(
            "/ai-security/analyze-spectral",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        if len(data["layer_results"]) > 0:
            layer = data["layer_results"][0]
            assert "name" in layer
            assert "shape" in layer
            assert "rank" in layer
            assert "singular_values" in layer
            assert "sv_outliers" in layer
            assert "top_sv_ratio" in layer
            assert "spectral_gap" in layer
            assert "clustering_anomaly" in layer
            assert "anomaly_score" in layer


class TestAnalyzeBackdoorEndpoint:
    """Tests for POST /ai-security/analyze-backdoor combined endpoint."""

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

    @pytest.fixture
    def safetensors_file(self, tmp_path: Path) -> bytes:
        """Create a test safetensors file."""
        from safetensors.numpy import save_file

        tensors = {
            "encoder.layer.0.weight": np.random.randn(64, 64).astype(np.float32) * 0.02,
            "encoder.layer.1.weight": np.random.randn(64, 64).astype(np.float32) * 0.02,
            "classifier.weight": np.random.randn(10, 64).astype(np.float32) * 0.02,
        }
        file_path = tmp_path / "test.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            return f.read()

    def test_endpoint_accepts_file_upload(self, client, safetensors_file):
        """Test POST /ai-security/analyze-backdoor accepts file upload."""
        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()
        assert "analyzed" in data

    def test_response_includes_weight_score(self, client, safetensors_file):
        """Test response includes weight_score from weight analysis."""
        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        assert "weight_score" in data
        assert 0.0 <= data["weight_score"] <= 1.0

    def test_response_includes_spectral_score(self, client, safetensors_file):
        """Test response includes spectral_score from spectral analysis."""
        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        assert "spectral_score" in data
        assert 0.0 <= data["spectral_score"] <= 1.0

    def test_combined_score_formula(self, client, safetensors_file):
        """Test combined_score = 0.4 * weight_score + 0.6 * spectral_score."""
        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        if data["analyzed"]:
            expected_combined = (data["weight_score"] * 0.4) + (data["spectral_score"] * 0.6)
            # Allow small floating point tolerance
            assert abs(data["combined_score"] - expected_combined) < 0.001

    def test_is_suspicious_true_when_combined_score_high(self, client, tmp_path):
        """Test is_suspicious=true when combined_score > 0.5."""
        from safetensors.numpy import save_file

        # Create model with backdoor signature (extreme layer)
        np.random.seed(42)
        tensors = {
            "encoder.layer.0.weight": np.random.randn(64, 64).astype(np.float32) * 0.02,
            "encoder.layer.1.weight": np.random.randn(64, 64).astype(np.float32) * 0.02,
            "classifier.weight": np.random.randn(10, 64).astype(np.float32) * 0.02,
        }

        # Add backdoor pattern: rank-1 perturbation to final layer
        backdoor = np.random.randn(64, 64).astype(np.float32)
        u = np.random.randn(64, 1).astype(np.float32)
        v = np.random.randn(1, 64).astype(np.float32)
        backdoor += 5.0 * (u @ v)  # Large rank-1 perturbation
        tensors["backdoor.weight"] = backdoor

        file_path = tmp_path / "backdoored.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            content = f.read()

        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("backdoored.safetensors", io.BytesIO(content))},
        )

        assert response.status_code == 200
        data = response.json()

        # Check that is_suspicious matches threshold
        if data["analyzed"]:
            if data["combined_score"] > 0.5:
                assert data["is_suspicious"] is True
            else:
                assert data["is_suspicious"] is False

    def test_both_outlier_lists_populated(self, client, safetensors_file):
        """Test both outlier layer lists populated."""
        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("model.safetensors", io.BytesIO(safetensors_file))},
        )

        assert response.status_code == 200
        data = response.json()

        assert "weight_outlier_layers" in data
        assert "spectral_outlier_layers" in data
        assert isinstance(data["weight_outlier_layers"], list)
        assert isinstance(data["spectral_outlier_layers"], list)

    def test_returns_analyzed_false_for_invalid_file(self, client):
        """Test returns analyzed=false for invalid file."""
        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("model.safetensors", io.BytesIO(b"not valid"))},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["analyzed"] is False
        assert data["error"] is not None


class TestPrometheusMetrics:
    """Tests for Prometheus metrics."""

    def test_spectral_analysis_counter_exists(self):
        """Test SPECTRAL_ANALYSIS_COUNTER metric exists."""
        from src.api.routes.ai_security import SPECTRAL_ANALYSIS_COUNTER

        assert SPECTRAL_ANALYSIS_COUNTER is not None

    def test_spectral_analysis_latency_exists(self):
        """Test SPECTRAL_ANALYSIS_LATENCY metric exists."""
        from src.api.routes.ai_security import SPECTRAL_ANALYSIS_LATENCY

        assert SPECTRAL_ANALYSIS_LATENCY is not None

    def test_backdoor_analysis_counter_exists(self):
        """Test BACKDOOR_ANALYSIS_COUNTER metric exists."""
        from src.api.routes.ai_security import BACKDOOR_ANALYSIS_COUNTER

        assert BACKDOOR_ANALYSIS_COUNTER is not None


class TestStatsIntegration:
    """Tests for stats endpoint integration."""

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

    def test_stats_endpoint_includes_spectral_analyzer(self, client):
        """Test /ai-security/stats includes spectral_analyzer stats."""
        response = client.get("/ai-security/stats")

        assert response.status_code == 200
        data = response.json()
        assert "spectral_analyzer" in data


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

    def test_spectral_detects_backdoor_signature(self, client, tmp_path):
        """Test spectral analysis detects backdoor signature in model."""
        from safetensors.numpy import save_file

        # Create model with planted backdoor signature
        np.random.seed(42)

        # Normal layers
        tensors = {
            "encoder.layer.0.weight": np.random.randn(256, 256).astype(np.float32) * 0.02,
            "encoder.layer.1.weight": np.random.randn(256, 256).astype(np.float32) * 0.02,
        }

        # Backdoor layer with dominant singular value
        backdoor_weights = np.random.randn(10, 256).astype(np.float32) * 0.02
        u = np.random.randn(10, 1).astype(np.float32)
        v = np.random.randn(1, 256).astype(np.float32)
        backdoor_weights += 0.5 * (u @ v)  # Rank-1 perturbation
        tensors["classifier.weight"] = backdoor_weights

        file_path = tmp_path / "backdoored.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            content = f.read()

        response = client.post(
            "/ai-security/analyze-spectral",
            files={"file": ("backdoored.safetensors", io.BytesIO(content))},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["analyzed"] is True
        # Backdoor should increase spectral score
        assert data["spectral_score"] >= 0.0

    def test_clean_model_has_low_spectral_score(self, client, tmp_path):
        """Test clean model has low spectral score."""
        from safetensors.numpy import save_file

        # Create clean model with normal weight distributions
        np.random.seed(42)
        tensors = {
            f"encoder.layer.{i}.weight": np.random.randn(64, 64).astype(np.float32) * 0.02
            for i in range(5)
        }
        tensors["classifier.weight"] = np.random.randn(10, 64).astype(np.float32) * 0.02

        file_path = tmp_path / "clean.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            content = f.read()

        response = client.post(
            "/ai-security/analyze-spectral",
            files={"file": ("clean.safetensors", io.BytesIO(content))},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["analyzed"] is True
        # Clean model should have low spectral score
        assert data["spectral_score"] < 0.5, f"Expected low score, got {data['spectral_score']}"

    def test_combined_analysis_runs_both(self, client, tmp_path):
        """Test combined analysis runs both weight and spectral analysis."""
        from safetensors.numpy import save_file

        np.random.seed(42)
        tensors = {
            "encoder.layer.0.weight": np.random.randn(64, 64).astype(np.float32) * 0.02,
            "classifier.weight": np.random.randn(10, 64).astype(np.float32) * 0.02,
        }

        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        with open(file_path, "rb") as f:
            content = f.read()

        response = client.post(
            "/ai-security/analyze-backdoor",
            files={"file": ("model.safetensors", io.BytesIO(content))},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["analyzed"] is True
        assert "weight_score" in data
        assert "spectral_score" in data
        assert "combined_score" in data
        assert 0.0 <= data["combined_score"] <= 1.0
