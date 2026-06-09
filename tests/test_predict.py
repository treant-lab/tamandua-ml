"""
Tests for prediction endpoints.

Endpoints tested:
- POST /predict          (single SMELL prediction)
- POST /predict/batch    (batch SMELL prediction)
- POST /predict/transformer   (ByteTransformer-only prediction)
- POST /predict/ensemble      (ensemble prediction)
- POST /predict/ensemble/batch (batch ensemble prediction)
- GET  /predict/models        (list loaded models)
"""

import asyncio
import base64
import hashlib

import pytest

from tests.conftest import (
    make_prediction_request_payload,
    make_ensemble_request_payload,
    make_sample_bytes,
    make_sha256,
    MOCK_SMELL_RESULT,
)


# ---------------------------------------------------------------------------
# POST /predict  (single SMELL prediction)
# ---------------------------------------------------------------------------


class TestPredictSingle:
    """Tests for the SMELL-only /predict endpoint."""

    @pytest.mark.asyncio
    async def test_predict_returns_200(self, client, valid_prediction_payload):
        """Valid prediction request should return 200."""
        response = await client.post("/predict", json=valid_prediction_payload)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_predict_response_schema(self, client, valid_prediction_payload):
        """Response should include all expected fields."""
        response = await client.post("/predict", json=valid_prediction_payload)
        data = response.json()

        assert "sha256" in data
        assert "prediction" in data
        assert "confidence" in data
        assert "s_space_distance" in data
        assert "similar_samples" in data
        assert "processing_time_ms" in data
        assert "model_version" in data

    @pytest.mark.asyncio
    async def test_predict_prediction_values(self, client, valid_prediction_payload):
        """Prediction should be one of the valid prediction strings."""
        response = await client.post("/predict", json=valid_prediction_payload)
        data = response.json()

        assert data["prediction"] in ("malicious", "benign", "suspicious")

    @pytest.mark.asyncio
    async def test_predict_confidence_range(self, client, valid_prediction_payload):
        """Confidence should be between 0 and 1."""
        response = await client.post("/predict", json=valid_prediction_payload)
        data = response.json()

        assert 0.0 <= data["confidence"] <= 1.0

    @pytest.mark.asyncio
    async def test_predict_sha256_preserved(self, client, valid_prediction_payload):
        """The response sha256 should match the request sha256."""
        response = await client.post("/predict", json=valid_prediction_payload)
        data = response.json()

        assert data["sha256"] == valid_prediction_payload["sha256"]

    @pytest.mark.asyncio
    async def test_predict_processing_time_positive(self, client, valid_prediction_payload):
        """Processing time should be a positive number."""
        response = await client.post("/predict", json=valid_prediction_payload)
        data = response.json()

        assert data["processing_time_ms"] >= 0

    @pytest.mark.asyncio
    async def test_predict_model_version(self, client, valid_prediction_payload):
        """Model version should be a non-empty string."""
        response = await client.post("/predict", json=valid_prediction_payload)
        data = response.json()

        assert isinstance(data["model_version"], str)
        assert len(data["model_version"]) > 0


# ---------------------------------------------------------------------------
# POST /predict  --  Error handling
# ---------------------------------------------------------------------------


class TestPredictErrors:
    """Tests for error handling on the /predict endpoint."""

    @pytest.mark.asyncio
    async def test_predict_invalid_sha256_length(self, client, sample_bytes):
        """SHA256 with wrong length should be rejected (422)."""
        payload = make_prediction_request_payload(sample_bytes)
        payload["sha256"] = "abcd1234"  # Too short
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_invalid_sha256_hex(self, client, sample_bytes):
        """SHA256 with non-hex characters should be rejected."""
        payload = make_prediction_request_payload(sample_bytes)
        payload["sha256"] = "z" * 64  # Invalid hex
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_invalid_base64(self, client, sample_bytes):
        """Non-base64 binary_content should be rejected."""
        payload = make_prediction_request_payload(sample_bytes)
        payload["binary_content"] = "not valid base64!!@@##"
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_missing_sha256(self, client, sample_bytes):
        """Missing required sha256 field should be rejected."""
        payload = make_prediction_request_payload(sample_bytes)
        del payload["sha256"]
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_missing_binary_content(self, client, sample_bytes):
        """Missing required binary_content field should be rejected."""
        payload = make_prediction_request_payload(sample_bytes)
        del payload["binary_content"]
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_entropy_below_min(self, client, sample_bytes):
        """Entropy below 0.0 should be rejected."""
        payload = make_prediction_request_payload(sample_bytes)
        payload["entropy"] = -1.0
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_entropy_above_max(self, client, sample_bytes):
        """Entropy above 8.0 should be rejected."""
        payload = make_prediction_request_payload(sample_bytes)
        payload["entropy"] = 9.0
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_empty_body(self, client):
        """Empty request body should be rejected."""
        response = await client.post("/predict", json={})
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_503_when_model_not_loaded(self, client_no_model, sample_bytes):
        """Should return 503 when model is not loaded."""
        payload = make_prediction_request_payload(sample_bytes)
        response = await client_no_model.post("/predict", json=payload)
        assert response.status_code == 503


# ---------------------------------------------------------------------------
# POST /predict/batch
# ---------------------------------------------------------------------------


class TestPredictBatch:
    """Tests for the batch SMELL prediction endpoint."""

    @pytest.mark.asyncio
    async def test_batch_returns_200(self, client, valid_prediction_payload):
        """Batch prediction with a single sample should return 200."""
        payload = {"samples": [valid_prediction_payload]}
        response = await client.post("/predict/batch", json=payload)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_batch_response_schema(self, client, valid_prediction_payload):
        """Batch response should contain predictions list and total_processing_time_ms."""
        payload = {"samples": [valid_prediction_payload]}
        response = await client.post("/predict/batch", json=payload)
        data = response.json()

        assert "predictions" in data
        assert "total_processing_time_ms" in data
        assert isinstance(data["predictions"], list)
        assert len(data["predictions"]) == 1

    @pytest.mark.asyncio
    async def test_batch_multiple_samples(self, client, mock_smell_model):
        """Batch endpoint should handle multiple samples."""
        mock_smell_model.predict_batch.return_value = [
            MOCK_SMELL_RESULT.copy() for _ in range(3)
        ]

        samples = [
            make_prediction_request_payload(make_sample_bytes(seed=i))
            for i in range(3)
        ]
        payload = {"samples": samples}
        response = await client.post("/predict/batch", json=payload)
        data = response.json()

        assert response.status_code == 200
        assert len(data["predictions"]) == 3

    @pytest.mark.asyncio
    async def test_batch_empty_samples_rejected(self, client):
        """Empty samples list should be rejected by min_length=1."""
        payload = {"samples": []}
        response = await client.post("/predict/batch", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_batch_processing_time_positive(self, client, valid_prediction_payload):
        """Total processing time should be non-negative."""
        payload = {"samples": [valid_prediction_payload]}
        response = await client.post("/predict/batch", json=payload)
        data = response.json()

        assert data["total_processing_time_ms"] >= 0


# ---------------------------------------------------------------------------
# POST /predict/transformer
# ---------------------------------------------------------------------------


class TestPredictTransformer:
    """Tests for the ByteTransformer-only prediction endpoint."""

    @pytest.mark.asyncio
    async def test_transformer_returns_200(self, client, valid_prediction_payload):
        """Transformer prediction should return 200."""
        response = await client.post("/predict/transformer", json=valid_prediction_payload)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_transformer_response_schema(self, client, valid_prediction_payload):
        """Transformer response should include transformer-specific fields."""
        response = await client.post("/predict/transformer", json=valid_prediction_payload)
        data = response.json()

        assert "sha256" in data
        assert "prediction" in data
        assert "confidence" in data
        assert "label" in data
        assert "class_probabilities" in data
        assert "per_window_scores" in data
        assert "processing_time_ms" in data
        assert "model_version" in data

    @pytest.mark.asyncio
    async def test_transformer_label_is_integer(self, client, valid_prediction_payload):
        """Label should be an integer (0 or 1)."""
        response = await client.post("/predict/transformer", json=valid_prediction_payload)
        data = response.json()

        assert isinstance(data["label"], int)
        assert data["label"] in (0, 1)

    @pytest.mark.asyncio
    async def test_transformer_503_when_not_loaded(self, client_no_model, sample_bytes):
        """Should return 503 when transformer model is not loaded."""
        payload = make_prediction_request_payload(sample_bytes)
        response = await client_no_model.post("/predict/transformer", json=payload)
        assert response.status_code == 503


# ---------------------------------------------------------------------------
# POST /predict/ensemble
# ---------------------------------------------------------------------------


class TestPredictEnsemble:
    """Tests for the ensemble prediction endpoint."""

    @pytest.mark.asyncio
    async def test_ensemble_returns_200(self, client, valid_ensemble_payload):
        """Ensemble prediction should return 200."""
        response = await client.post("/predict/ensemble", json=valid_ensemble_payload)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_ensemble_response_schema(self, client, valid_ensemble_payload):
        """Ensemble response should contain ensemble object, sample_sha256, file_size."""
        response = await client.post("/predict/ensemble", json=valid_ensemble_payload)
        data = response.json()

        assert "ensemble" in data
        assert "sample_sha256" in data
        assert "file_size" in data

        ensemble = data["ensemble"]
        assert "prediction" in ensemble
        assert "confidence" in ensemble
        assert "strategy" in ensemble
        assert "models" in ensemble
        assert "agreement" in ensemble
        assert "ensemble_latency_ms" in ensemble

    @pytest.mark.asyncio
    async def test_ensemble_models_list(self, client, valid_ensemble_payload):
        """Ensemble response should list per-model predictions."""
        response = await client.post("/predict/ensemble", json=valid_ensemble_payload)
        data = response.json()

        models = data["ensemble"]["models"]
        assert isinstance(models, list)
        assert len(models) >= 1

        for model_pred in models:
            assert "model_name" in model_pred
            assert "prediction" in model_pred
            assert "confidence" in model_pred
            assert "latency_ms" in model_pred

    @pytest.mark.asyncio
    async def test_ensemble_confidence_range(self, client, valid_ensemble_payload):
        """Ensemble confidence should be between 0 and 1."""
        response = await client.post("/predict/ensemble", json=valid_ensemble_payload)
        data = response.json()

        assert 0.0 <= data["ensemble"]["confidence"] <= 1.0

    @pytest.mark.asyncio
    async def test_ensemble_file_size_matches(self, client, sample_bytes):
        """file_size in response should match the decoded binary size."""
        payload = make_ensemble_request_payload(sample_bytes)
        response = await client.post("/predict/ensemble", json=payload)
        data = response.json()

        assert data["file_size"] == len(sample_bytes)

    @pytest.mark.asyncio
    async def test_ensemble_503_when_not_loaded(self, client_no_model, sample_bytes):
        """Should return 503 when ensemble is not initialized."""
        payload = make_ensemble_request_payload(sample_bytes)
        response = await client_no_model.post("/predict/ensemble", json=payload)
        assert response.status_code == 503


# ---------------------------------------------------------------------------
# POST /predict/ensemble/batch
# ---------------------------------------------------------------------------


class TestPredictEnsembleBatch:
    """Tests for the batch ensemble prediction endpoint."""

    @pytest.mark.asyncio
    async def test_ensemble_batch_returns_200(self, client, valid_ensemble_payload):
        """Batch ensemble prediction should return 200."""
        payload = {"samples": [valid_ensemble_payload]}
        response = await client.post("/predict/ensemble/batch", json=payload)
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_ensemble_batch_response_schema(self, client, valid_ensemble_payload):
        """Batch response should have predictions list and total_processing_time_ms."""
        payload = {"samples": [valid_ensemble_payload]}
        response = await client.post("/predict/ensemble/batch", json=payload)
        data = response.json()

        assert "predictions" in data
        assert "total_processing_time_ms" in data
        assert isinstance(data["predictions"], list)
        assert len(data["predictions"]) == 1

    @pytest.mark.asyncio
    async def test_ensemble_batch_multiple_samples(self, client):
        """Batch endpoint should handle multiple ensemble samples."""
        samples = [
            make_ensemble_request_payload(make_sample_bytes(seed=i))
            for i in range(3)
        ]
        payload = {"samples": samples}
        response = await client.post("/predict/ensemble/batch", json=payload)
        data = response.json()

        assert response.status_code == 200
        assert len(data["predictions"]) == 3

    @pytest.mark.asyncio
    async def test_ensemble_batch_empty_rejected(self, client):
        """Empty samples list should be rejected."""
        payload = {"samples": []}
        response = await client.post("/predict/ensemble/batch", json=payload)
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /predict/models
# ---------------------------------------------------------------------------


class TestListModels:
    """Tests for the GET /predict/models endpoint."""

    @pytest.mark.asyncio
    async def test_list_models_returns_200(self, client):
        """Models list endpoint should return 200."""
        response = await client.get("/predict/models")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_list_models_schema(self, client):
        """Response should contain models and ensemble dicts."""
        response = await client.get("/predict/models")
        data = response.json()

        assert "models" in data
        assert "ensemble" in data
        assert "smell" in data["models"]
        assert "transformer" in data["models"]


# ---------------------------------------------------------------------------
# Concurrent predictions
# ---------------------------------------------------------------------------


class TestConcurrentPredictions:
    """Test concurrent prediction requests."""

    @pytest.mark.asyncio
    async def test_concurrent_predict_requests(self, client):
        """Multiple concurrent single predictions should all succeed."""
        payloads = [
            make_prediction_request_payload(make_sample_bytes(seed=i))
            for i in range(5)
        ]

        tasks = [client.post("/predict", json=p) for p in payloads]
        responses = await asyncio.gather(*tasks)

        for response in responses:
            assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_concurrent_ensemble_requests(self, client):
        """Multiple concurrent ensemble predictions should all succeed."""
        payloads = [
            make_ensemble_request_payload(make_sample_bytes(seed=i))
            for i in range(5)
        ]

        tasks = [client.post("/predict/ensemble", json=p) for p in payloads]
        responses = await asyncio.gather(*tasks)

        for response in responses:
            assert response.status_code == 200
