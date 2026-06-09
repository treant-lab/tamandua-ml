"""
Tests for Sequence Detection API endpoints.

Tests /sequence/* endpoints for prediction and attention visualization.
"""

import pytest
from fastapi.testclient import TestClient

from src.api.server import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def sample_sequence():
    """Create sample event sequence."""
    return [
        {
            "event_type": "process",
            "timestamp": 1000000,
            "severity": "high",
            "payload": {
                "pid": 1234,
                "ppid": 1000,
                "name": "powershell.exe",
                "path": "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
                "cmdline": "powershell.exe -ExecutionPolicy Bypass",
                "user": "SYSTEM",
                "sha256": "0" * 64,
                "entropy": 7.5,
                "is_elevated": True,
                "is_signed": True,
            },
        },
        {
            "event_type": "network",
            "timestamp": 1001000,
            "severity": "medium",
            "payload": {
                "remote_ip": "8.8.8.8",
                "remote_port": 443,
                "direction": "outbound",
                "protocol": "tcp",
                "bytes_sent": 1024,
                "bytes_received": 2048,
            },
        },
        {
            "event_type": "file",
            "timestamp": 1002000,
            "severity": "low",
            "payload": {
                "file_path": "C:\\Temp\\output.txt",
                "operation": "write",
                "size": 512,
            },
        },
    ]


def test_list_models_endpoint(client):
    """Test GET /sequence/models endpoint."""
    response = client.get("/sequence/models")

    # Should succeed even if no models loaded
    assert response.status_code == 200

    data = response.json()
    assert "models" in data
    assert "encoder_loaded" in data
    assert isinstance(data["models"], list)


def test_predict_sequence_endpoint(client, sample_sequence):
    """Test POST /sequence/predict endpoint."""
    # Note: This test will fail if models are not loaded
    # For CI/CD, you'd need to mock the model or load a test model

    request_data = {
        "events": sample_sequence,
        "model": "lstm",  # or "transformer"
        "return_attention": False,
    }

    response = client.post("/sequence/predict", json=request_data)

    # May return 503 if models not loaded (expected in test env)
    if response.status_code == 503:
        pytest.skip("Sequence models not loaded (expected in test environment)")

    # If models are loaded, check response
    if response.status_code == 200:
        data = response.json()
        assert "prediction" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "sequence_length" in data
        assert "model_used" in data
        assert "processing_time_ms" in data

        assert data["prediction"] in ["benign", "malicious"]
        assert 0.0 <= data["confidence"] <= 1.0
        assert "benign" in data["probabilities"]
        assert "malicious" in data["probabilities"]
        assert data["sequence_length"] == len(sample_sequence)


def test_predict_with_attention(client, sample_sequence):
    """Test prediction with attention weights."""
    request_data = {
        "events": sample_sequence,
        "model": "transformer",
        "return_attention": True,
    }

    response = client.post("/sequence/predict", json=request_data)

    if response.status_code == 503:
        pytest.skip("Sequence models not loaded")

    if response.status_code == 200:
        data = response.json()
        assert "attention_weights" in data
        if data["attention_weights"] is not None:
            assert len(data["attention_weights"]) >= len(sample_sequence)


def test_batch_predict_endpoint(client, sample_sequence):
    """Test POST /sequence/predict/batch endpoint."""
    request_data = {
        "sequences": [sample_sequence, sample_sequence[:2]],
        "model": "lstm",
    }

    response = client.post("/sequence/predict/batch", json=request_data)

    if response.status_code == 503:
        pytest.skip("Sequence models not loaded")

    if response.status_code == 200:
        data = response.json()
        assert "predictions" in data
        assert "total_processing_time_ms" in data
        assert len(data["predictions"]) == 2


def test_attention_endpoint(client, sample_sequence):
    """Test POST /sequence/attention endpoint."""
    request_data = {
        "events": sample_sequence,
        "model": "transformer",
    }

    response = client.post("/sequence/attention", json=request_data)

    if response.status_code == 503:
        pytest.skip("Sequence models not loaded")

    if response.status_code == 200:
        data = response.json()
        assert "attention_weights" in data
        assert "event_types" in data
        assert "timestamps" in data
        assert "top_events" in data

        assert len(data["event_types"]) == len(sample_sequence)
        assert len(data["top_events"]) <= 5  # Top 5


def test_invalid_model_name(client, sample_sequence):
    """Test prediction with invalid model name."""
    request_data = {
        "events": sample_sequence,
        "model": "invalid_model",
    }

    response = client.post("/sequence/predict", json=request_data)

    # Should return 400 or 503
    assert response.status_code in [400, 503]


def test_empty_sequence(client):
    """Test prediction with empty sequence."""
    request_data = {
        "events": [],
        "model": "lstm",
    }

    response = client.post("/sequence/predict", json=request_data)

    # Should fail validation
    assert response.status_code == 422  # Validation error


def test_sequence_too_long(client):
    """Test prediction with overly long sequence."""
    # Create 101 events (exceeds max of 100)
    long_sequence = [
        {
            "event_type": "process",
            "timestamp": i * 1000,
            "payload": {"name": "test.exe"},
        }
        for i in range(101)
    ]

    request_data = {
        "events": long_sequence,
        "model": "lstm",
    }

    response = client.post("/sequence/predict", json=request_data)

    # Should fail validation
    assert response.status_code == 422
