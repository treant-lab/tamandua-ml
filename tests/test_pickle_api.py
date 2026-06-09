"""
API integration tests for /ai-security/scan-pickle endpoint.

Tests cover PKL-05: System provides API endpoint for pickle scanning.
"""

import base64
import io
import pickle
import zipfile
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# Import the app
from src.api.server import app


# ---------------------------------------------------------------------------
# Fixtures: Test data generators
# ---------------------------------------------------------------------------

def _create_pickle_with_global(module: str, function: str) -> bytes:
    """Create minimal pickle with GLOBAL opcode (never executed)."""
    proto = b'\x80\x02'
    global_op = b'c' + module.encode() + b'\n' + function.encode() + b'\n'
    empty_tuple = b')'
    reduce_op = b'R'
    stop = b'.'
    return proto + global_op + empty_tuple + reduce_op + stop


def _create_safe_pickle() -> bytes:
    """Create safe pickle with only basic types."""
    return pickle.dumps({"name": "test", "value": 42})


def _create_pytorch_archive(include_malicious: bool = False) -> bytes:
    """Create minimal PyTorch-like ZIP archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        if include_malicious:
            zf.writestr('archive/data.pkl', _create_pickle_with_global("os", "system"))
        else:
            zf.writestr('archive/data.pkl', _create_safe_pickle())
    return buffer.getvalue()


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def auth_headers():
    """Headers with valid API key for testing."""
    # Adjust based on actual auth mechanism
    return {"X-API-Key": "test-api-key"}


# ---------------------------------------------------------------------------
# Tests: PKL-05 API Endpoint
# ---------------------------------------------------------------------------

class TestPickleScanEndpoint:
    """Tests for POST /ai-security/scan-pickle endpoint."""

    @patch("src.api.auth.verify_api_key")
    def test_scan_safe_pickle_returns_200_safe_true(self, mock_auth, client):
        """Safe pickle returns 200 with safe=True."""
        mock_auth.return_value = None  # Bypass auth for testing

        safe_data = _create_safe_pickle()
        files = {"file": ("test.pkl", io.BytesIO(safe_data), "application/octet-stream")}

        response = client.post("/ai-security/scan-pickle", files=files)

        assert response.status_code == 200
        data = response.json()
        assert data["safe"] is True
        assert data["threats"] == []
        assert data["risk_score"] == 0.0
        assert "scan_time_ms" in data

    @patch("src.api.auth.verify_api_key")
    def test_scan_malicious_pickle_returns_200_safe_false(self, mock_auth, client):
        """Malicious pickle returns 200 with safe=False and threats."""
        mock_auth.return_value = None

        malicious_data = _create_pickle_with_global("os", "system")
        files = {"file": ("evil.pkl", io.BytesIO(malicious_data), "application/octet-stream")}

        response = client.post("/ai-security/scan-pickle", files=files)

        assert response.status_code == 200
        data = response.json()
        assert data["safe"] is False
        assert len(data["threats"]) >= 1
        assert data["risk_score"] > 0.5

        # Check threat structure
        threat = data["threats"][0]
        assert "type" in threat
        assert "description" in threat
        assert "confidence" in threat
        assert "technique_id" in threat
        assert threat["technique_id"].startswith("PKL-")

    @patch("src.api.auth.verify_api_key")
    def test_scan_pytorch_archive_extracts_nested(self, mock_auth, client):
        """PyTorch archive scan reports nested files scanned."""
        mock_auth.return_value = None

        archive_data = _create_pytorch_archive(include_malicious=False)
        files = {"file": ("model.pt", io.BytesIO(archive_data), "application/octet-stream")}

        response = client.post("/ai-security/scan-pickle", files=files)

        assert response.status_code == 200
        data = response.json()
        assert data["nested_files_scanned"] >= 1
        assert data["file_name"] == "model.pt"

    @patch("src.api.auth.verify_api_key")
    def test_scan_malicious_pytorch_archive(self, mock_auth, client):
        """Malicious pickle inside PyTorch archive is detected."""
        mock_auth.return_value = None

        archive_data = _create_pytorch_archive(include_malicious=True)
        files = {"file": ("evil_model.pt", io.BytesIO(archive_data), "application/octet-stream")}

        response = client.post("/ai-security/scan-pickle", files=files)

        assert response.status_code == 200
        data = response.json()
        assert data["safe"] is False
        assert any("os" in t["description"] or t.get("module") == "os"
                   for t in data["threats"])

    @patch("src.api.auth.verify_api_key")
    def test_threat_response_structure(self, mock_auth, client):
        """Verify threat response has all required fields."""
        mock_auth.return_value = None

        malicious_data = _create_pickle_with_global("subprocess", "Popen")
        files = {"file": ("test.pkl", io.BytesIO(malicious_data), "application/octet-stream")}

        response = client.post("/ai-security/scan-pickle", files=files)

        assert response.status_code == 200
        data = response.json()
        assert len(data["threats"]) >= 1

        threat = data["threats"][0]
        # Required fields
        assert isinstance(threat["type"], str)
        assert isinstance(threat["description"], str)
        assert isinstance(threat["confidence"], float)
        assert isinstance(threat["technique_id"], str)
        # Optional fields (may be empty strings)
        assert "module" in threat
        assert "function" in threat

    def test_endpoint_requires_authentication(self, client):
        """Endpoint returns 401/403 without valid API key."""
        safe_data = _create_safe_pickle()
        files = {"file": ("test.pkl", io.BytesIO(safe_data), "application/octet-stream")}

        # No auth headers - should fail
        response = client.post("/ai-security/scan-pickle", files=files)

        # Could be 401 Unauthorized or 403 Forbidden depending on auth implementation
        assert response.status_code in [401, 403, 422]


class TestPickleScanResponseSchema:
    """Tests for response schema validation."""

    @patch("src.api.auth.verify_api_key")
    def test_response_has_all_fields(self, mock_auth, client):
        """Response includes all documented fields."""
        mock_auth.return_value = None

        safe_data = _create_safe_pickle()
        files = {"file": ("test.pkl", io.BytesIO(safe_data), "application/octet-stream")}

        response = client.post("/ai-security/scan-pickle", files=files)
        data = response.json()

        # All required response fields
        assert "safe" in data
        assert "threats" in data
        assert "risk_score" in data
        assert "scan_time_ms" in data
        assert "file_name" in data
        assert "nested_files_scanned" in data

    @patch("src.api.auth.verify_api_key")
    def test_risk_score_range(self, mock_auth, client):
        """Risk score is between 0.0 and 1.0."""
        mock_auth.return_value = None

        malicious_data = _create_pickle_with_global("os", "system")
        files = {"file": ("test.pkl", io.BytesIO(malicious_data), "application/octet-stream")}

        response = client.post("/ai-security/scan-pickle", files=files)
        data = response.json()

        assert 0.0 <= data["risk_score"] <= 1.0


class TestStatsEndpoint:
    """Tests for /ai-security/stats including pickle stats."""

    @patch("src.api.auth.verify_api_key")
    def test_stats_includes_pickle_guard(self, mock_auth, client):
        """Stats endpoint includes pickle_guard statistics."""
        mock_auth.return_value = None

        response = client.get("/ai-security/stats")

        assert response.status_code == 200
        data = response.json()
        assert "pickle_guard" in data
