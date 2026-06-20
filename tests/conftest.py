"""
Shared test fixtures for the Tamandua ML service test suite.

Provides:
- FastAPI test client with mocked model dependencies
- Mock model instances that return deterministic predictions
- Sample binary data generators
- Temporary directory fixtures for model files
"""

import base64
import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient


def _add_standalone_paths() -> None:
    """Make script imports work in monorepo and standalone mirror layouts."""
    test_file = Path(__file__).resolve()
    candidates = [
        test_file.parents[1],
        test_file.parents[3] / "apps" / "tamandua_ml",
    ]
    for root in candidates:
        scripts = root / "scripts"
        if scripts.is_dir():
            sys.path.insert(0, str(scripts))
            break


_add_standalone_paths()


# ---------------------------------------------------------------------------
# Sample data helpers
# ---------------------------------------------------------------------------

def make_sample_bytes(size: int = 1024, seed: int = 42) -> bytes:
    """Generate deterministic pseudo-random bytes."""
    rng = np.random.RandomState(seed)
    return bytes(rng.randint(0, 256, size=size, dtype=np.uint8))


def make_sha256(data: bytes) -> str:
    """Compute SHA256 hex digest of data."""
    return hashlib.sha256(data).hexdigest()


def make_prediction_request_payload(
    data: Optional[bytes] = None,
    file_type: str = "pe",
    entropy: float = 5.0,
) -> Dict[str, Any]:
    """Build a valid PredictionRequest JSON payload."""
    if data is None:
        data = make_sample_bytes()
    return {
        "sha256": make_sha256(data),
        "binary_content": base64.b64encode(data).decode(),
        "file_type": file_type,
        "entropy": entropy,
    }


def make_ensemble_request_payload(
    data: Optional[bytes] = None,
    file_type: str = "pe",
) -> Dict[str, Any]:
    """Build a valid EnsemblePredictRequest JSON payload."""
    if data is None:
        data = make_sample_bytes()
    return {
        "sha256": make_sha256(data),
        "binary_content": base64.b64encode(data).decode(),
        "file_type": file_type,
    }


# ---------------------------------------------------------------------------
# Mock model fixtures
# ---------------------------------------------------------------------------

MOCK_SMELL_RESULT = {
    "prediction": "malicious",
    "confidence": 0.92,
    "s_space_distance": 0.35,
    "similarity_score": 0.32,
    "dissimilarity_score": 0.68,
    "similar_samples": [
        {"sha256": "reference_0", "family": "trojan", "similarity": 0.87},
    ],
    "malware_family": "trojan",
    "processing_time_ms": 15.3,
}

MOCK_SMELL_BENIGN_RESULT = {
    "prediction": "benign",
    "confidence": 0.95,
    "s_space_distance": -0.42,
    "similarity_score": 0.71,
    "dissimilarity_score": 0.29,
    "similar_samples": [],
    "malware_family": None,
    "processing_time_ms": 12.1,
}

MOCK_TRANSFORMER_RESULT = {
    "prediction": "malicious",
    "confidence": 0.88,
    "label": 1,
    "per_window_scores": [
        {"benign_prob": 0.12, "malicious_prob": 0.88},
    ],
    "class_probabilities": [0.12, 0.88],
}


@pytest.fixture
def mock_smell_model():
    """Create a mock MalwareSMELLModel that returns deterministic results."""
    model = MagicMock()
    model.version = "1.0.0-test"
    model.training_samples = 100
    model.device = "cpu"
    model._loaded = True

    model.predict.return_value = MOCK_SMELL_RESULT.copy()
    model.predict_batch.return_value = [MOCK_SMELL_RESULT.copy()]

    return model


@pytest.fixture
def mock_smell_model_benign():
    """Create a mock MalwareSMELLModel that returns benign predictions."""
    model = MagicMock()
    model.version = "1.0.0-test"
    model.training_samples = 100
    model.device = "cpu"
    model._loaded = True

    model.predict.return_value = MOCK_SMELL_BENIGN_RESULT.copy()
    model.predict_batch.return_value = [MOCK_SMELL_BENIGN_RESULT.copy()]

    return model


@pytest.fixture
def mock_transformer_model():
    """Create a mock ByteTransformer model that returns deterministic results."""
    model = MagicMock()
    model.version = "0.1.0-test"
    model.device = "cpu"
    model._loaded = True

    model.predict.return_value = MOCK_TRANSFORMER_RESULT.copy()
    model.predict_batch.return_value = [MOCK_TRANSFORMER_RESULT.copy()]

    return model


# ---------------------------------------------------------------------------
# FastAPI test client
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def client(mock_smell_model, mock_transformer_model):
    """
    Provide an httpx AsyncClient bound to the FastAPI app with mocked models.

    Patches the global model instances in server.py so that endpoints can
    resolve their dependencies without loading real PyTorch models.
    """
    # Build a real EnsemblePredictor wired to the mock models so that
    # the ensemble endpoints work end-to-end through the real combination
    # strategies.
    from src.models.ensemble import EnsemblePredictor

    ensemble = EnsemblePredictor(
        models={"smell": mock_smell_model, "transformer": mock_transformer_model},
        strategy="weighted_average",
        weights={"smell": 0.4, "transformer": 0.6},
    )

    with (
        patch("src.api.server._model", mock_smell_model),
        patch("src.api.server._transformer_model", mock_transformer_model),
        patch("src.api.server._ensemble", ensemble),
    ):
        from src.api.server import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


@pytest_asyncio.fixture
async def client_no_model():
    """
    Provide an httpx AsyncClient where the model is NOT loaded (None).

    Useful for testing degraded / 503 responses.
    """
    with (
        patch("src.api.server._model", None),
        patch("src.api.server._transformer_model", None),
        patch("src.api.server._ensemble", None),
    ):
        from src.api.server import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


# ---------------------------------------------------------------------------
# Temporary directory for model artifacts
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_model_dir():
    """Create a temporary directory for model file tests."""
    with tempfile.TemporaryDirectory(prefix="tamandua_test_") as tmpdir:
        yield tmpdir


# ---------------------------------------------------------------------------
# Sample data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_bytes():
    """Return 1024 bytes of deterministic pseudo-random data."""
    return make_sample_bytes(size=1024, seed=42)


@pytest.fixture
def sample_bytes_small():
    """Return 64 bytes of data (small file)."""
    return make_sample_bytes(size=64, seed=7)


@pytest.fixture
def sample_bytes_large():
    """Return 8192 bytes of data (larger file)."""
    return make_sample_bytes(size=8192, seed=99)


@pytest.fixture
def sample_sha256(sample_bytes):
    """SHA256 hex digest for the default sample_bytes fixture."""
    return make_sha256(sample_bytes)


@pytest.fixture
def sample_b64(sample_bytes):
    """Base64-encoded string for the default sample_bytes fixture."""
    return base64.b64encode(sample_bytes).decode()


@pytest.fixture
def valid_prediction_payload(sample_bytes):
    """A complete, valid PredictionRequest dict."""
    return make_prediction_request_payload(sample_bytes)


@pytest.fixture
def valid_ensemble_payload(sample_bytes):
    """A complete, valid EnsemblePredictRequest dict."""
    return make_ensemble_request_payload(sample_bytes)
