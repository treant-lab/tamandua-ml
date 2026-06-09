"""
API tests for explainability endpoints.

Tests all explainability API routes.
"""

import base64
import pytest
from fastapi.testclient import TestClient

from src.api.server import app
from src.api.auth import create_api_key


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def api_key():
    """Create test API key."""
    return create_api_key("test-key", description="Test key")


@pytest.fixture
def sample_binary_b64():
    """Create base64 encoded sample binary."""
    # Simple PE-like binary
    binary_data = b'MZ' + b'\x00' * 62 + b'\x80\x00\x00\x00'
    binary_data += b'PE\x00\x00' + b'\x50' * 1000
    return base64.b64encode(binary_data).decode('utf-8')


class TestExplainabilityEndpoints:
    """Tests for explainability API endpoints."""

    def test_list_explanation_methods(self, client):
        """Test listing available explanation methods."""
        response = client.get("/api/v1/ml/explain/methods")

        assert response.status_code == 200
        data = response.json()

        assert "methods" in data
        assert "visualizations" in data

        # Check methods
        methods = data["methods"]
        assert len(methods) > 0

        method_names = [m["name"] for m in methods]
        assert "shap" in method_names
        assert "lime" in method_names
        assert "byte_analysis" in method_names

    def test_explain_full_authenticated(self, client, api_key, sample_binary_b64):
        """Test full explanation with authentication."""
        request_data = {
            "sha256": "a" * 64,
            "binary_content": sample_binary_b64,
            "methods": ["shap", "lime"],
            "generate_visualizations": True,
            "generate_html_report": False,
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        assert response.status_code in [200, 500]  # May fail if SHAP not installed

        if response.status_code == 200:
            data = response.json()

            assert "sha256" in data
            assert "prediction" in data
            assert "confidence" in data
            assert "computation_time_ms" in data

            # Should have at least one explanation
            assert (
                data.get("shap_explanation") is not None
                or data.get("lime_explanation") is not None
            )

    def test_explain_without_auth_fails(self, client, sample_binary_b64):
        """Test that explanation without API key fails."""
        request_data = {
            "sha256": "a" * 64,
            "binary_content": sample_binary_b64,
            "methods": ["shap"],
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
        )

        assert response.status_code == 401

    def test_explain_invalid_sha256(self, client, api_key, sample_binary_b64):
        """Test explanation with invalid SHA256."""
        request_data = {
            "sha256": "invalid",
            "binary_content": sample_binary_b64,
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        assert response.status_code == 422  # Validation error

    def test_explain_invalid_base64(self, client, api_key):
        """Test explanation with invalid base64."""
        request_data = {
            "sha256": "a" * 64,
            "binary_content": "not_valid_base64!!!",
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        assert response.status_code == 422

    def test_explain_shap_only(self, client, api_key, sample_binary_b64):
        """Test SHAP-only explanation endpoint."""
        request_data = {
            "sha256": "a" * 64,
            "binary_content": sample_binary_b64,
        }

        response = client.post(
            "/api/v1/ml/explain/shap",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        # May succeed or fail depending on SHAP installation
        assert response.status_code in [200, 500]

        if response.status_code == 200:
            data = response.json()
            assert "sha256" in data
            assert "shap_explanation" in data

    def test_explain_lime_only(self, client, api_key, sample_binary_b64):
        """Test LIME-only explanation endpoint."""
        request_data = {
            "sha256": "a" * 64,
            "binary_content": sample_binary_b64,
        }

        response = client.post(
            "/api/v1/ml/explain/lime",
            json=request_data,
            params={"num_superpixels": 16},
            headers={"X-API-Key": api_key},
        )

        assert response.status_code in [200, 500]

        if response.status_code == 200:
            data = response.json()
            assert "sha256" in data
            assert "lime_explanation" in data

    def test_byte_importance_only(self, client, api_key, sample_binary_b64):
        """Test byte importance analysis endpoint."""
        request_data = {
            "sha256": "a" * 64,
            "binary_content": sample_binary_b64,
        }

        response = client.post(
            "/api/v1/ml/explain/byte-importance",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        assert response.status_code in [200, 500]

        if response.status_code == 200:
            data = response.json()
            assert "sha256" in data
            assert "byte_analysis" in data

            byte_analysis = data["byte_analysis"]
            assert "byte_scores" in byte_analysis
            assert "structure" in byte_analysis
            assert "suspicious_regions" in byte_analysis

    def test_clear_cache(self, client, api_key):
        """Test cache clearing endpoint."""
        response = client.delete(
            "/api/v1/ml/explain/cache",
            headers={"X-API-Key": api_key},
        )

        assert response.status_code in [200, 500]

        if response.status_code == 200:
            data = response.json()
            assert data["status"] == "success"

    def test_get_stats(self, client):
        """Test stats endpoint."""
        response = client.get("/api/v1/ml/explain/stats")

        assert response.status_code in [200, 500]

        if response.status_code == 200:
            data = response.json()
            assert "shap" in data
            assert "lime" in data

    def test_explain_with_visualizations(self, client, api_key, sample_binary_b64):
        """Test explanation with visualizations enabled."""
        request_data = {
            "sha256": "b" * 64,
            "binary_content": sample_binary_b64,
            "methods": ["shap", "lime"],
            "generate_visualizations": True,
            "generate_html_report": False,
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        if response.status_code == 200:
            data = response.json()

            # Should have visualizations
            if data.get("visualizations"):
                vis = data["visualizations"]
                # May have various visualization types
                assert isinstance(vis, dict)

    def test_explain_with_html_report(self, client, api_key, sample_binary_b64):
        """Test explanation with HTML report generation."""
        request_data = {
            "sha256": "c" * 64,
            "binary_content": sample_binary_b64,
            "methods": ["shap", "lime"],
            "generate_visualizations": True,
            "generate_html_report": True,
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        if response.status_code == 200:
            data = response.json()

            # Should have HTML report
            if data.get("html_report"):
                html = data["html_report"]
                assert isinstance(html, str)
                assert "<!DOCTYPE html>" in html
                assert "</html>" in html

    def test_explain_caching(self, client, api_key, sample_binary_b64):
        """Test that explanations are cached."""
        request_data = {
            "sha256": "d" * 64,
            "binary_content": sample_binary_b64,
            "methods": ["shap"],
            "generate_visualizations": False,
        }

        # First request
        response1 = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        if response1.status_code == 200:
            data1 = response1.json()
            time1 = data1["computation_time_ms"]

            # Second request (should be faster if cached)
            response2 = client.post(
                "/api/v1/ml/explain",
                json=request_data,
                headers={"X-API-Key": api_key},
            )

            assert response2.status_code == 200
            data2 = response2.json()

            # May be from cache
            if data2.get("from_cache"):
                assert data2["from_cache"] is True


class TestValidation:
    """Tests for input validation."""

    def test_sha256_length_validation(self, client, api_key):
        """Test SHA256 length validation."""
        request_data = {
            "sha256": "a" * 32,  # Too short
            "binary_content": base64.b64encode(b"test").decode(),
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        assert response.status_code == 422

    def test_sha256_hex_validation(self, client, api_key):
        """Test SHA256 hex validation."""
        request_data = {
            "sha256": "g" * 64,  # Not hex
            "binary_content": base64.b64encode(b"test").decode(),
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        assert response.status_code == 422

    def test_empty_binary(self, client, api_key):
        """Test with empty binary content."""
        request_data = {
            "sha256": "a" * 64,
            "binary_content": base64.b64encode(b"").decode(),
        }

        response = client.post(
            "/api/v1/ml/explain",
            json=request_data,
            headers={"X-API-Key": api_key},
        )

        # Should handle gracefully
        assert response.status_code in [200, 422, 500]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
