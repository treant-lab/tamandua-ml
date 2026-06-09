"""
Tests for the health, readiness, and liveness endpoints.

Endpoints tested:
- GET /health
- GET /ready
- GET /live
- GET / (root)
"""

import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Tests for GET /health."""

    @pytest.mark.asyncio
    async def test_health_returns_200(self, client):
        """Health endpoint should return HTTP 200 when the app is running."""
        response = await client.get("/health")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_health_response_fields(self, client):
        """Response should contain granular model health and uptime fields."""
        response = await client.get("/health")
        data = response.json()

        assert "status" in data
        assert "model_status" in data
        assert "model_loaded" in data
        assert "model_trained" in data
        assert "training_samples" in data
        assert "transformer_loaded" in data
        assert "version" in data
        assert "uptime_seconds" in data

    @pytest.mark.asyncio
    async def test_health_model_loaded(self, client):
        """When a trained SMELL model is loaded, health should report healthy_trained."""
        response = await client.get("/health")
        data = response.json()

        assert data["status"] == "healthy_trained"
        assert data["model_status"] == "healthy_trained"
        assert data["model_loaded"] is True
        assert data["model_trained"] is True
        assert data["training_samples"] == 100

    @pytest.mark.asyncio
    async def test_health_version_string(self, client):
        """Version should be a non-empty string matching the expected format."""
        response = await client.get("/health")
        data = response.json()

        assert isinstance(data["version"], str)
        assert len(data["version"]) > 0
        assert data["version"] == "0.2.0"

    @pytest.mark.asyncio
    async def test_health_uptime_is_numeric(self, client):
        """Uptime should be a non-negative number."""
        response = await client.get("/health")
        data = response.json()

        assert isinstance(data["uptime_seconds"], (int, float))
        assert data["uptime_seconds"] >= 0

    @pytest.mark.asyncio
    async def test_health_unhealthy_when_model_not_loaded(self, client_no_model):
        """When the model is None, status should be 'unhealthy'."""
        response = await client_no_model.get("/health")
        data = response.json()

        assert response.status_code == 200
        assert data["status"] == "unhealthy"
        assert data["model_status"] == "unhealthy"
        assert data["model_loaded"] is False
        assert data["model_trained"] is False
        assert data["training_samples"] == 0

    @pytest.mark.asyncio
    async def test_health_untrained_when_model_has_no_training_samples(self, client, mock_smell_model):
        """Loaded fallback models with zero samples should not look production-trained."""
        mock_smell_model.training_samples = 0
        response = await client.get("/health")
        data = response.json()

        assert response.status_code == 200
        assert data["status"] == "healthy_untrained"
        assert data["model_status"] == "healthy_untrained"
        assert data["model_loaded"] is True
        assert data["model_trained"] is False
        assert data["training_samples"] == 0


# ---------------------------------------------------------------------------
# GET /ready
# ---------------------------------------------------------------------------


class TestReadinessEndpoint:
    """Tests for GET /ready (Kubernetes readiness probe)."""

    @pytest.mark.asyncio
    async def test_ready_returns_200(self, client):
        """Ready endpoint should return 200 when model is loaded."""
        response = await client.get("/ready")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_ready_status(self, client):
        """Response should indicate ready status when model is loaded."""
        response = await client.get("/ready")
        data = response.json()
        assert data["status"] == "ready"
        assert data["model_status"] == "healthy_trained"
        assert data["model_trained"] is True

    @pytest.mark.asyncio
    async def test_ready_not_ready_without_model(self, client_no_model):
        """When no model is loaded, readiness should report not_ready."""
        response = await client_no_model.get("/ready")
        data = response.json()

        assert response.status_code == 200
        assert data["status"] == "not_ready"
        assert data["reason"] == "model_not_loaded"
        assert data["model_status"] == "unhealthy"
        assert data["model_trained"] is False


# ---------------------------------------------------------------------------
# GET /live
# ---------------------------------------------------------------------------


class TestLivenessEndpoint:
    """Tests for GET /live (Kubernetes liveness probe)."""

    @pytest.mark.asyncio
    async def test_live_returns_200(self, client):
        """Liveness endpoint should always return 200."""
        response = await client.get("/live")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_live_status(self, client):
        """Liveness response should indicate alive status."""
        response = await client.get("/live")
        data = response.json()
        assert data["status"] == "alive"

    @pytest.mark.asyncio
    async def test_live_works_without_model(self, client_no_model):
        """Liveness should return 200 even when no model is loaded."""
        response = await client_no_model.get("/live")
        assert response.status_code == 200
        assert response.json()["status"] == "alive"


# ---------------------------------------------------------------------------
# GET / (root)
# ---------------------------------------------------------------------------


class TestRootEndpoint:
    """Tests for the root GET / endpoint."""

    @pytest.mark.asyncio
    async def test_root_returns_200(self, client):
        response = await client.get("/")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_root_contains_service_info(self, client):
        response = await client.get("/")
        data = response.json()

        assert data["service"] == "Tamandua ML Service"
        assert data["version"] == "0.2.0"
        assert data["status"] == "running"
        assert data["model_status"] == "healthy_trained"
        assert "model_loaded" in data
        assert data["model_trained"] is True
        assert data["training_samples"] == 100
        assert "transformer_loaded" in data
        assert "ensemble_models" in data
        assert "ensemble_strategy" in data
