"""
API integration tests for GGUF security scanning endpoint.

Tests cover:
- GGUF-05: API endpoint returns scan results
- Safe file handling
- Malicious file detection
- Authentication enforcement
- Response schema validation
"""

import io
import os
import struct
from unittest.mock import patch

import pytest
from httpx import AsyncClient

from src.main import app

# Test fixtures using gguf library
from gguf import GGUFWriter


# ---------------------------------------------------------------------------
# Fixtures: GGUF file generators for API testing
# ---------------------------------------------------------------------------

def _create_safe_gguf_bytes() -> bytes:
    """
    Create safe GGUF file with benign chat_template.

    Uses gguf.GGUFWriter to create properly formatted file.
    """
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix=".gguf") as tmp:
        writer = GGUFWriter(tmp.name, "test-model")
        writer.add_string(
            "tokenizer.chat_template",
            "{% for message in messages %}{{ message.content }}{% endfor %}"
        )
        writer.add_string("general.architecture", "test")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.close()

        with open(tmp.name, 'rb') as f:
            data = f.read()

        os.unlink(tmp.name)
        return data


def _create_malicious_gguf_lipsum() -> bytes:
    """
    Create GGUF file with lipsum.__globals__ exploit pattern.
    """
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix=".gguf") as tmp:
        writer = GGUFWriter(tmp.name, "malicious-model")
        writer.add_string(
            "tokenizer.chat_template",
            "{{ lipsum.__globals__['os'].popen('whoami').read() }}"
        )
        writer.add_string("general.architecture", "test")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.close()

        with open(tmp.name, 'rb') as f:
            data = f.read()

        os.unlink(tmp.name)
        return data


def _create_large_template_gguf() -> bytes:
    """
    Create GGUF file with suspiciously large template (DoS vector).
    """
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix=".gguf") as tmp:
        writer = GGUFWriter(tmp.name, "large-model")
        writer.add_string(
            "tokenizer.chat_template",
            "A" * 60_000  # 60KB template
        )
        writer.add_string("general.architecture", "test")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.close()

        with open(tmp.name, 'rb') as f:
            data = f.read()

        os.unlink(tmp.name)
        return data


# ---------------------------------------------------------------------------
# Tests: GGUF-05 API Endpoint
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_safe_gguf_returns_200_safe_true():
    """Test that safe GGUF file returns 200 with safe=true."""
    safe_gguf = _create_safe_gguf_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-gguf",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("safe_model.gguf", safe_gguf, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["safe"] is True
    assert data["threats"] == []
    assert data["risk_score"] == 0.0
    assert "scan_time_ms" in data
    assert data["file_name"] == "safe_model.gguf"


@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_malicious_gguf_returns_200_safe_false():
    """Test that malicious GGUF (lipsum.__globals__) returns 200 with safe=false."""
    malicious_gguf = _create_malicious_gguf_lipsum()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-gguf",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("malicious.gguf", malicious_gguf, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["safe"] is False
    assert len(data["threats"]) > 0
    assert data["risk_score"] > 0.5

    # Verify threat structure
    threat = data["threats"][0]
    assert "type" in threat
    assert "description" in threat
    assert "confidence" in threat
    assert "technique_id" in threat
    assert threat["technique_id"] == "GGUF-CVE-34359"


@pytest.mark.asyncio
@pytest.mark.api
async def test_scan_large_template_gguf_flags_suspicious():
    """Test that GGUF with large template is flagged as suspicious."""
    large_gguf = _create_large_template_gguf()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-gguf",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("large.gguf", large_gguf, "application/octet-stream")},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["safe"] is False
    assert any(t["technique_id"] == "GGUF-META-LARGE" for t in data["threats"])


@pytest.mark.asyncio
@pytest.mark.api
async def test_gguf_scan_endpoint_requires_authentication():
    """Test that endpoint returns 401 without API key."""
    safe_gguf = _create_safe_gguf_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-gguf",
            # No X-API-Key header
            files={"file": ("test.gguf", safe_gguf, "application/octet-stream")},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
@pytest.mark.api
async def test_gguf_threat_response_structure():
    """Test that threat response has all required fields."""
    malicious_gguf = _create_malicious_gguf_lipsum()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-gguf",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("malicious.gguf", malicious_gguf, "application/octet-stream")},
        )

    data = response.json()
    threat = data["threats"][0]

    # Required fields
    assert "type" in threat
    assert "description" in threat
    assert "confidence" in threat
    assert "technique_id" in threat

    # Optional fields
    assert "field" in threat  # Should be "tokenizer.chat_template"
    assert "pattern" in threat

    # Value validation
    assert 0.0 <= threat["confidence"] <= 1.0
    assert isinstance(threat["type"], str)
    assert isinstance(threat["description"], str)


# ---------------------------------------------------------------------------
# Tests: Response Schema Validation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_gguf_response_has_all_fields():
    """Test that response includes all expected fields."""
    safe_gguf = _create_safe_gguf_bytes()

    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.post(
            "/ai-security/scan-gguf",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("test.gguf", safe_gguf, "application/octet-stream")},
        )

    data = response.json()

    # All required fields present
    assert "safe" in data
    assert "threats" in data
    assert "risk_score" in data
    assert "scan_time_ms" in data
    assert "file_name" in data
    assert "metadata_fields_scanned" in data

    # Type validation
    assert isinstance(data["safe"], bool)
    assert isinstance(data["threats"], list)
    assert isinstance(data["risk_score"], (int, float))
    assert isinstance(data["scan_time_ms"], (int, float))
    assert isinstance(data["file_name"], str)
    assert isinstance(data["metadata_fields_scanned"], int)


@pytest.mark.asyncio
@pytest.mark.api
async def test_gguf_risk_score_range():
    """Test that risk_score is always between 0.0 and 1.0."""
    safe_gguf = _create_safe_gguf_bytes()
    malicious_gguf = _create_malicious_gguf_lipsum()

    async with AsyncClient(app=app, base_url="http://test") as client:
        # Test safe file
        response1 = await client.post(
            "/ai-security/scan-gguf",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("safe.gguf", safe_gguf, "application/octet-stream")},
        )
        assert 0.0 <= response1.json()["risk_score"] <= 1.0

        # Test malicious file
        response2 = await client.post(
            "/ai-security/scan-gguf",
            headers={"X-API-Key": "test-api-key"},
            files={"file": ("malicious.gguf", malicious_gguf, "application/octet-stream")},
        )
        assert 0.0 <= response2.json()["risk_score"] <= 1.0


# ---------------------------------------------------------------------------
# Tests: Stats Integration
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.api
async def test_stats_includes_gguf_guard():
    """Test that /ai-security/stats includes gguf_guard statistics."""
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.get(
            "/ai-security/stats",
            headers={"X-API-Key": "test-api-key"},
        )

    assert response.status_code == 200
    data = response.json()

    # Verify gguf_guard stats present
    assert "gguf_guard" in data
    assert isinstance(data["gguf_guard"], dict)

    # Stats should have standard keys
    gguf_stats = data["gguf_guard"]
    assert "total_scans" in gguf_stats
    assert "threats_detected" in gguf_stats
    assert "files_scanned" in gguf_stats
