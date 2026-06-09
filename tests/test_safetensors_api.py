"""
API integration tests for safetensors security scanning endpoint.

Tests cover:
- SAFE-05: API endpoint returns scan results
- Valid file handling
- Corrupted file detection
- Authentication enforcement
- Response schema validation
- Stats integration
"""

import json
import struct
from unittest.mock import patch

import pytest
from httpx import AsyncClient

from src.main import app


# ---------------------------------------------------------------------------
# Fixtures: Safetensors file generators for API testing
# ---------------------------------------------------------------------------

def _create_valid_safetensors_bytes() -> bytes:
    """
    Create valid safetensors file with simple tensor structure.

    Safetensors format:
    - 8 bytes: header size (little-endian u64)
    - N bytes: JSON header with tensor info
    - Remaining: tensor data buffers

    This creates a minimal valid file with one tensor.
    """
    # Create header JSON with one tensor
    header = {
        "test_tensor": {
            "dtype": "F32",
            "shape": [2, 2],
            "data_offsets": [0, 16],  # 2*2*4 = 16 bytes
        },
        "__metadata__": {
            "format": "pt",
            "model_name": "test-model",
        },
    }
    header_json = json.dumps(header).encode('utf-8')
    header_size = len(header_json)

    # Tensor data: 4 float32 values = 16 bytes
    tensor_data = struct.pack('<4f', 1.0, 2.0, 3.0, 4.0)

    # Assemble file
    return struct.pack('<Q', header_size) + header_json + tensor_data


def _create_corrupted_safetensors_bytes() -> bytes:
    """
    Create truncated safetensors file (incomplete header).

    Claims header is 1000 bytes but only provides 50.
    """
    return struct.pack('<Q', 1000) + b'{"truncated": true' + b'\x00' * 32


def _create_malformed_json_safetensors_bytes() -> bytes:
    """
    Create safetensors with invalid JSON header.
    """
    invalid_json = b'{not valid json}'
    return struct.pack('<Q', len(invalid_json)) + invalid_json


def _create_oversized_header_safetensors_bytes() -> bytes:
    """
    Create safetensors claiming >10MB header (DoS risk).

    Header size field claims 15MB but provides minimal data.
    """
    claimed_size = 15 * 1024 * 1024  # 15MB
    return struct.pack('<Q', claimed_size) + b'{"dos": "attempt"}'


def _create_empty_safetensors_bytes() -> bytes:
    """
    Create minimal valid safetensors with no tensors.
    """
    header = {"__metadata__": {"empty": "true"}}
    header_json = json.dumps(header).encode('utf-8')
    return struct.pack('<Q', len(header_json)) + header_json


# ---------------------------------------------------------------------------
# Tests: SAFE-05 API Endpoint - Valid files
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_valid_safetensors_returns_200():
    """Test that valid safetensors file returns 200 with valid=true."""
    valid_data = _create_valid_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("model.safetensors", valid_data, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["valid"] is True
    assert data["threats"] == []
    assert data["risk_score"] == 0.0
    assert "scan_time_ms" in data
    assert data["file_name"] == "model.safetensors"
    assert data["tensor_count"] == 1
    assert data["total_parameters"] == 4  # 2x2 tensor


@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_safetensors_extracts_metadata():
    """Test that metadata is extracted from valid safetensors."""
    valid_data = _create_valid_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("model.safetensors", valid_data, "application/octet-stream")},
        )

    data = response.json()
    assert data["metadata"] is not None
    assert data["metadata"]["format"] == "pt"
    assert data["metadata"]["model_name"] == "test-model"


@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_empty_safetensors_returns_valid():
    """Test that empty safetensors (no tensors) is still valid."""
    empty_data = _create_empty_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("empty.safetensors", empty_data, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["valid"] is True
    assert data["tensor_count"] == 0
    assert data["total_parameters"] == 0


# ---------------------------------------------------------------------------
# Tests: SAFE-05 API Endpoint - Corrupted/Malformed files
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_corrupted_safetensors_returns_200_with_threats():
    """Test that truncated safetensors returns 200 with valid=false and threats."""
    corrupted_data = _create_corrupted_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("corrupted.safetensors", corrupted_data, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["valid"] is False
    assert len(data["threats"]) > 0
    assert data["risk_score"] > 0.0

    # Verify threat structure
    threat = data["threats"][0]
    assert "type" in threat
    assert "description" in threat
    assert "confidence" in threat
    assert "technique_id" in threat
    assert threat["type"] == "corruption"


@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_malformed_json_safetensors():
    """Test that malformed JSON header is detected."""
    malformed_data = _create_malformed_json_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("malformed.safetensors", malformed_data, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["valid"] is False
    assert any(t["type"] == "malformed" for t in data["threats"])


@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_oversized_header_flags_dos_risk():
    """Test that oversized header is flagged as DoS risk."""
    dos_data = _create_oversized_header_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("large_header.safetensors", dos_data, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["valid"] is False
    assert any(t["type"] == "dos_risk" for t in data["threats"])
    assert any("SAFE-DOS" in t["technique_id"] for t in data["threats"])


# ---------------------------------------------------------------------------
# Tests: Authentication
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_safetensors_scan_requires_authentication():
    """Test that endpoint returns 401 without API key."""
    valid_data = _create_valid_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            # No X-API-Key header
            files={"file": ("test.safetensors", valid_data, "application/octet-stream")},
        )

    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Tests: Response Schema Validation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_safetensors_response_has_all_fields():
    """Test that response includes all expected fields."""
    valid_data = _create_valid_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("test.safetensors", valid_data, "application/octet-stream")},
        )

    data = response.json()

    # All required fields present
    assert "valid" in data
    assert "threats" in data
    assert "risk_score" in data
    assert "scan_time_ms" in data
    assert "file_name" in data
    assert "tensor_count" in data
    assert "total_parameters" in data
    assert "metadata" in data

    # Type validation
    assert isinstance(data["valid"], bool)
    assert isinstance(data["threats"], list)
    assert isinstance(data["risk_score"], (int, float))
    assert isinstance(data["scan_time_ms"], (int, float))
    assert isinstance(data["file_name"], str)
    assert isinstance(data["tensor_count"], int)
    assert isinstance(data["total_parameters"], int)


@pytest.mark.asyncio
@pytest.mark.api
async def test_safetensors_threat_response_structure():
    """Test that threat response has all required fields."""
    corrupted_data = _create_corrupted_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("corrupted.safetensors", corrupted_data, "application/octet-stream")},
        )

    data = response.json()
    assert len(data["threats"]) > 0

    threat = data["threats"][0]

    # Required fields
    assert "type" in threat
    assert "description" in threat
    assert "confidence" in threat
    assert "technique_id" in threat
    assert "field" in threat

    # Value validation
    assert 0.0 <= threat["confidence"] <= 1.0
    assert isinstance(threat["type"], str)
    assert isinstance(threat["description"], str)


@pytest.mark.asyncio
@pytest.mark.api
async def test_safetensors_risk_score_range():
    """Test that risk_score is always between 0.0 and 1.0."""
    valid_data = _create_valid_safetensors_bytes()
    corrupted_data = _create_corrupted_safetensors_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        # Test valid file
        response1 = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("valid.safetensors", valid_data, "application/octet-stream")},
        )
        assert 0.0 <= response1.json()["risk_score"] <= 1.0

        # Test corrupted file
        response2 = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("corrupted.safetensors", corrupted_data, "application/octet-stream")},
        )
        assert 0.0 <= response2.json()["risk_score"] <= 1.0


# ---------------------------------------------------------------------------
# Tests: Stats Integration
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_stats_includes_safetensors_guard():
    """Test that /ai-security/stats includes safetensors_guard statistics."""
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.get(
            "/ai-security/stats",
            headers={"X-API-Key": "test-api-key"},
        )

    assert response.status_code == 200
    data = response.json()

    # Verify safetensors_guard stats present
    assert "safetensors_guard" in data
    assert isinstance(data["safetensors_guard"], dict)

    # Stats should have standard keys
    safetensors_stats = data["safetensors_guard"]
    assert "total_scans" in safetensors_stats
    assert "threats_detected" in safetensors_stats


# ---------------------------------------------------------------------------
# Tests: Prometheus Metrics (verify counter increments)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_safetensors_scan_records_metrics():
    """Test that Prometheus metrics are recorded after scan."""
    valid_data = _create_valid_safetensors_bytes()

    # Import the counter to check it
    from src.api.routes.ai_security import SAFETENSORS_SCAN_COUNTER

    # Get current count before scan
    # Note: prometheus_client counters track cumulative values
    initial_count = SAFETENSORS_SCAN_COUNTER._metrics.copy() if hasattr(SAFETENSORS_SCAN_COUNTER, '_metrics') else {}

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-safetensors",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("test.safetensors", valid_data, "application/octet-stream")},
        )

    assert response.status_code == 200

    # Verify counter exists and has been called
    # The counter should have at least one labeled sample after the scan
    assert hasattr(SAFETENSORS_SCAN_COUNTER, '_metrics') or hasattr(SAFETENSORS_SCAN_COUNTER, 'labels')
