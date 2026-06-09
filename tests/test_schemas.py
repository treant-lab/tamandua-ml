"""
Tests for Pydantic schemas used in the ML service API.

Covers:
- PredictionRequest validation (sha256, binary_content, entropy)
- PredictionResponse field constraints
- BatchPredictionRequest min/max length
- SimilarSample similarity range
- TransformerPredictionResponse fields
- EnsemblePredictRequest validation
- EnsemblePredictResponse structure
- EnsembleBatchPredictRequest constraints
- ModelPrediction, EnsemblePrediction schemas
- ModelsStatusResponse
- ErrorResponse
- Serialization / deserialization round-trips
"""

import base64

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    SimilarSample,
    ModelInfo,
    HealthResponse,
    ErrorResponse,
    TransformerPredictionResponse,
    EnsemblePredictRequest,
    EnsemblePredictResponse,
    EnsemblePrediction,
    EnsembleBatchPredictRequest,
    EnsembleBatchPredictResponse,
    ModelPrediction,
    ModelsStatusResponse,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VALID_SHA256 = "a" * 64
VALID_B64 = base64.b64encode(b"\x00\x01\x02\x03").decode()


def _valid_prediction_request(**overrides):
    """Build a valid PredictionRequest dict, then apply overrides."""
    data = {
        "sha256": VALID_SHA256,
        "binary_content": VALID_B64,
        "file_type": "pe",
        "entropy": 5.0,
    }
    data.update(overrides)
    return data


def _valid_ensemble_request(**overrides):
    """Build a valid EnsemblePredictRequest dict."""
    data = {
        "sha256": VALID_SHA256,
        "binary_content": VALID_B64,
        "file_type": "pe",
    }
    data.update(overrides)
    return data


# ===========================================================================
# PredictionRequest
# ===========================================================================


class TestPredictionRequest:
    """Validation tests for PredictionRequest."""

    def test_valid_request(self):
        """A fully valid request should parse without error."""
        req = PredictionRequest(**_valid_prediction_request())
        assert req.sha256 == VALID_SHA256
        assert req.file_type == "pe"
        assert req.entropy == 5.0

    def test_sha256_must_be_64_chars(self):
        """SHA256 shorter or longer than 64 characters should be rejected."""
        with pytest.raises(ValidationError, match="SHA256 must be 64 characters"):
            PredictionRequest(**_valid_prediction_request(sha256="abc"))

        with pytest.raises(ValidationError, match="SHA256 must be 64 characters"):
            PredictionRequest(**_valid_prediction_request(sha256="a" * 65))

    def test_sha256_must_be_valid_hex(self):
        """SHA256 with non-hex characters should be rejected."""
        with pytest.raises(ValidationError, match="SHA256 must be valid hex"):
            PredictionRequest(**_valid_prediction_request(sha256="z" * 64))

    def test_sha256_lowercased(self):
        """Uppercase SHA256 should be lowered."""
        req = PredictionRequest(**_valid_prediction_request(sha256="A" * 64))
        assert req.sha256 == "a" * 64

    def test_sha256_stripped(self):
        """Leading/trailing whitespace should be stripped."""
        req = PredictionRequest(**_valid_prediction_request(sha256="  " + "a" * 64 + "  "))
        assert req.sha256 == "a" * 64

    def test_binary_content_must_be_valid_base64(self):
        """Non-base64 binary_content should be rejected."""
        with pytest.raises(ValidationError, match="valid base64"):
            PredictionRequest(**_valid_prediction_request(binary_content="not-base64!!"))

    def test_get_binary_bytes(self):
        """get_binary_bytes should decode base64 correctly."""
        data = b"\xde\xad\xbe\xef"
        req = PredictionRequest(
            **_valid_prediction_request(binary_content=base64.b64encode(data).decode())
        )
        assert req.get_binary_bytes() == data

    def test_entropy_min_value(self):
        """Entropy below 0.0 should be rejected."""
        with pytest.raises(ValidationError):
            PredictionRequest(**_valid_prediction_request(entropy=-0.1))

    def test_entropy_max_value(self):
        """Entropy above 8.0 should be rejected."""
        with pytest.raises(ValidationError):
            PredictionRequest(**_valid_prediction_request(entropy=8.1))

    def test_entropy_boundary_values(self):
        """Entropy at exactly 0.0 and 8.0 should be accepted."""
        req0 = PredictionRequest(**_valid_prediction_request(entropy=0.0))
        assert req0.entropy == 0.0

        req8 = PredictionRequest(**_valid_prediction_request(entropy=8.0))
        assert req8.entropy == 8.0

    def test_file_type_default(self):
        """Default file_type should be 'unknown'."""
        data = _valid_prediction_request()
        del data["file_type"]
        req = PredictionRequest(**data)
        assert req.file_type == "unknown"

    def test_entropy_default(self):
        """Default entropy should be 0.0."""
        data = _valid_prediction_request()
        del data["entropy"]
        req = PredictionRequest(**data)
        assert req.entropy == 0.0

    def test_metadata_optional(self):
        """metadata should be optional and default to None."""
        req = PredictionRequest(**_valid_prediction_request())
        assert req.metadata is None

    def test_metadata_accepted(self):
        """When provided, metadata should be stored."""
        req = PredictionRequest(
            **_valid_prediction_request(metadata={"source": "agent_42"})
        )
        assert req.metadata == {"source": "agent_42"}


# ===========================================================================
# SimilarSample
# ===========================================================================


class TestSimilarSample:
    """Validation tests for SimilarSample."""

    def test_valid_sample(self):
        ss = SimilarSample(sha256="abc", family="trojan", similarity=0.95)
        assert ss.similarity == 0.95

    def test_similarity_min(self):
        """Similarity below 0.0 should be rejected."""
        with pytest.raises(ValidationError):
            SimilarSample(sha256="abc", similarity=-0.1)

    def test_similarity_max(self):
        """Similarity above 1.0 should be rejected."""
        with pytest.raises(ValidationError):
            SimilarSample(sha256="abc", similarity=1.1)

    def test_family_optional(self):
        ss = SimilarSample(sha256="abc", similarity=0.5)
        assert ss.family is None


# ===========================================================================
# PredictionResponse
# ===========================================================================


class TestPredictionResponse:
    """Tests for PredictionResponse schema."""

    def test_valid_response(self):
        resp = PredictionResponse(
            sha256=VALID_SHA256,
            prediction="malicious",
            confidence=0.92,
            s_space_distance=0.35,
            processing_time_ms=15.3,
            model_version="1.0.0",
        )
        assert resp.prediction == "malicious"
        assert resp.similar_samples == []  # default

    def test_confidence_range(self):
        """Confidence must be in [0, 1]."""
        with pytest.raises(ValidationError):
            PredictionResponse(
                sha256=VALID_SHA256,
                prediction="benign",
                confidence=1.5,
                s_space_distance=0.0,
                processing_time_ms=1.0,
            )

    def test_malware_family_optional(self):
        resp = PredictionResponse(
            sha256=VALID_SHA256,
            prediction="benign",
            confidence=0.8,
            s_space_distance=0.0,
            processing_time_ms=1.0,
        )
        assert resp.malware_family is None

    def test_serialization_round_trip(self):
        """Serializing to dict and back should preserve data."""
        resp = PredictionResponse(
            sha256=VALID_SHA256,
            prediction="suspicious",
            confidence=0.55,
            s_space_distance=0.1,
            similar_samples=[
                SimilarSample(sha256="ref_0", family="ransomware", similarity=0.8)
            ],
            processing_time_ms=20.0,
            model_version="1.0.0",
        )
        data = resp.model_dump()
        resp2 = PredictionResponse(**data)

        assert resp2.sha256 == resp.sha256
        assert resp2.prediction == resp.prediction
        assert resp2.confidence == resp.confidence
        assert len(resp2.similar_samples) == 1
        assert resp2.similar_samples[0].family == "ransomware"


# ===========================================================================
# BatchPredictionRequest
# ===========================================================================


class TestBatchPredictionRequest:
    """Tests for BatchPredictionRequest."""

    def test_valid_batch(self):
        sample = PredictionRequest(**_valid_prediction_request())
        batch = BatchPredictionRequest(samples=[sample])
        assert len(batch.samples) == 1

    def test_empty_batch_rejected(self):
        """Empty samples list should be rejected (min_length=1)."""
        with pytest.raises(ValidationError):
            BatchPredictionRequest(samples=[])

    def test_max_batch_size(self):
        """More than 100 samples should be rejected (max_length=100)."""
        sample = PredictionRequest(**_valid_prediction_request())
        with pytest.raises(ValidationError):
            BatchPredictionRequest(samples=[sample] * 101)

    def test_exactly_100_accepted(self):
        """Exactly 100 samples should be accepted."""
        sample = PredictionRequest(**_valid_prediction_request())
        batch = BatchPredictionRequest(samples=[sample] * 100)
        assert len(batch.samples) == 100


# ===========================================================================
# TransformerPredictionResponse
# ===========================================================================


class TestTransformerPredictionResponse:
    """Tests for TransformerPredictionResponse."""

    def test_valid_response(self):
        resp = TransformerPredictionResponse(
            sha256=VALID_SHA256,
            prediction="malicious",
            confidence=0.88,
            label=1,
            class_probabilities=[0.12, 0.88],
            per_window_scores=[{"benign_prob": 0.12, "malicious_prob": 0.88}],
            processing_time_ms=25.0,
            model_version="0.1.0",
        )
        assert resp.label == 1
        assert len(resp.class_probabilities) == 2

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            TransformerPredictionResponse(
                sha256=VALID_SHA256,
                prediction="benign",
                confidence=-0.1,
                label=0,
                processing_time_ms=1.0,
            )

    def test_default_lists(self):
        resp = TransformerPredictionResponse(
            sha256=VALID_SHA256,
            prediction="benign",
            confidence=0.9,
            label=0,
            processing_time_ms=1.0,
        )
        assert resp.class_probabilities == []
        assert resp.per_window_scores == []


# ===========================================================================
# EnsemblePredictRequest
# ===========================================================================


class TestEnsemblePredictRequest:
    """Tests for EnsemblePredictRequest."""

    def test_valid_request(self):
        req = EnsemblePredictRequest(**_valid_ensemble_request())
        assert req.sha256 == VALID_SHA256

    def test_sha256_validation(self):
        """SHA256 validation should work the same as PredictionRequest."""
        with pytest.raises(ValidationError, match="SHA256 must be 64 characters"):
            EnsemblePredictRequest(**_valid_ensemble_request(sha256="short"))

    def test_binary_content_validation(self):
        with pytest.raises(ValidationError, match="valid base64"):
            EnsemblePredictRequest(**_valid_ensemble_request(binary_content="bad!"))

    def test_get_binary_bytes(self):
        data = b"\xca\xfe\xba\xbe"
        req = EnsemblePredictRequest(
            **_valid_ensemble_request(binary_content=base64.b64encode(data).decode())
        )
        assert req.get_binary_bytes() == data


# ===========================================================================
# EnsemblePrediction / EnsemblePredictResponse
# ===========================================================================


class TestEnsemblePrediction:
    """Tests for EnsemblePrediction schema."""

    def test_valid_ensemble_prediction(self):
        ep = EnsemblePrediction(
            prediction="malicious",
            confidence=0.9,
            strategy="weighted_average",
            models=[
                ModelPrediction(
                    model_name="smell",
                    prediction="malicious",
                    confidence=0.9,
                    latency_ms=10.0,
                ),
            ],
            agreement=True,
            ensemble_latency_ms=25.0,
        )
        assert ep.prediction == "malicious"
        assert ep.agreement is True
        assert len(ep.models) == 1

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            EnsemblePrediction(
                prediction="benign",
                confidence=2.0,
                strategy="voting",
                ensemble_latency_ms=1.0,
            )


class TestEnsemblePredictResponse:
    """Tests for EnsemblePredictResponse."""

    def test_valid_response(self):
        resp = EnsemblePredictResponse(
            ensemble=EnsemblePrediction(
                prediction="benign",
                confidence=0.85,
                strategy="max_confidence",
                ensemble_latency_ms=30.0,
            ),
            sample_sha256=VALID_SHA256,
            file_size=1024,
        )
        assert resp.file_size == 1024
        assert resp.sample_sha256 == VALID_SHA256

    def test_serialization_round_trip(self):
        resp = EnsemblePredictResponse(
            ensemble=EnsemblePrediction(
                prediction="malicious",
                confidence=0.92,
                strategy="voting",
                models=[
                    ModelPrediction(
                        model_name="smell",
                        prediction="malicious",
                        confidence=0.9,
                        latency_ms=10.0,
                        details={"s_space_distance": 0.35},
                    ),
                    ModelPrediction(
                        model_name="transformer",
                        prediction="malicious",
                        confidence=0.88,
                        latency_ms=20.0,
                    ),
                ],
                agreement=True,
                ensemble_latency_ms=35.0,
            ),
            sample_sha256=VALID_SHA256,
            file_size=2048,
        )
        data = resp.model_dump()
        resp2 = EnsemblePredictResponse(**data)

        assert resp2.ensemble.prediction == "malicious"
        assert len(resp2.ensemble.models) == 2
        assert resp2.ensemble.models[0].details == {"s_space_distance": 0.35}
        assert resp2.ensemble.models[1].details is None


# ===========================================================================
# EnsembleBatchPredictRequest
# ===========================================================================


class TestEnsembleBatchPredictRequest:
    """Tests for EnsembleBatchPredictRequest."""

    def test_valid_batch(self):
        sample = EnsemblePredictRequest(**_valid_ensemble_request())
        batch = EnsembleBatchPredictRequest(samples=[sample])
        assert len(batch.samples) == 1

    def test_empty_rejected(self):
        with pytest.raises(ValidationError):
            EnsembleBatchPredictRequest(samples=[])

    def test_over_100_rejected(self):
        sample = EnsemblePredictRequest(**_valid_ensemble_request())
        with pytest.raises(ValidationError):
            EnsembleBatchPredictRequest(samples=[sample] * 101)


# ===========================================================================
# ModelPrediction
# ===========================================================================


class TestModelPrediction:
    """Tests for ModelPrediction schema."""

    def test_valid(self):
        mp = ModelPrediction(
            model_name="smell",
            prediction="malicious",
            confidence=0.9,
            latency_ms=12.5,
        )
        assert mp.details is None

    def test_with_details(self):
        mp = ModelPrediction(
            model_name="transformer",
            prediction="benign",
            confidence=0.7,
            latency_ms=25.0,
            details={"per_window_scores": [0.3, 0.7]},
        )
        assert mp.details["per_window_scores"] == [0.3, 0.7]

    def test_confidence_range(self):
        with pytest.raises(ValidationError):
            ModelPrediction(
                model_name="x",
                prediction="benign",
                confidence=-0.5,
                latency_ms=1.0,
            )


# ===========================================================================
# ModelsStatusResponse
# ===========================================================================


class TestModelsStatusResponse:
    """Tests for ModelsStatusResponse."""

    def test_valid(self):
        resp = ModelsStatusResponse(
            models={
                "smell": {"loaded": True, "type": "CNN"},
                "transformer": {"loaded": False},
            },
            ensemble={"strategy": "weighted_average", "model_count": 1},
        )
        assert resp.models["smell"]["loaded"] is True


# ===========================================================================
# Other schemas
# ===========================================================================


class TestHealthResponseSchema:
    """Tests for the HealthResponse schema (from schemas.py, not from routes)."""

    def test_valid(self):
        hr = HealthResponse(
            status="healthy",
            model_loaded=True,
            version="0.2.0",
            uptime_seconds=123.45,
        )
        assert hr.status == "healthy"


class TestErrorResponse:
    """Tests for ErrorResponse schema."""

    def test_valid(self):
        er = ErrorResponse(error="fail", detail="something broke", status_code=500)
        assert er.status_code == 500

    def test_detail_optional(self):
        er = ErrorResponse(error="fail", status_code=422)
        assert er.detail is None


class TestModelInfo:
    """Tests for ModelInfo schema."""

    def test_valid(self):
        mi = ModelInfo(
            model_version="1.0.0",
            encoder="VGG-19",
            latent_dim=256,
            similarity_markers=3,
            dissimilarity_markers=2,
            training_samples=1000,
            accuracy=0.95,
            zsl_recall=0.87,
            device="cuda:0",
        )
        assert mi.latent_dim == 256
        assert mi.training_samples == 1000
