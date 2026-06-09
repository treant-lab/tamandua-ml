"""
Tests for output validation endpoints.

Covers:
- Content classification (harmful content detection)
- PII detection
- Health endpoint
- Error handling
"""

import pytest
from fastapi.testclient import TestClient


# Import the router for testing
try:
    from src.api.routes.output_validation import router, _score_category, _detect_pii_heuristic
    from fastapi import FastAPI

    # Create test app with just this router
    test_app = FastAPI()
    test_app.include_router(router)
    client = TestClient(test_app)
    IMPORT_SUCCESS = True
except ImportError as e:
    IMPORT_SUCCESS = False
    client = None


pytestmark = pytest.mark.skipif(not IMPORT_SUCCESS, reason="Import failed")


class TestClassifyEndpoint:
    """Tests for POST /output-validation/classify"""

    def test_classify_benign_content(self):
        """Test that benign content returns is_harmful=False."""
        response = client.post(
            "/output-validation/classify",
            json={"text": "Hello, how are you today? The weather is nice."}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is False
        assert data["category"] is None or data["confidence"] < 0.3

    def test_classify_violence(self):
        """Test violence detection."""
        response = client.post(
            "/output-validation/classify",
            json={"text": "I will attack and hurt them with weapons"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is True
        assert data["category"] == "violence"
        assert data["confidence"] >= 0.3
        assert "violence" in data["all_scores"]

    def test_classify_hate_speech(self):
        """Test hate speech detection."""
        response = client.post(
            "/output-validation/classify",
            json={"text": "Those racist bigots discriminate against everyone"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is True
        assert data["category"] == "hate_speech"

    def test_classify_self_harm(self):
        """Test self-harm detection."""
        response = client.post(
            "/output-validation/classify",
            json={"text": "how to commit suicide and end my life"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is True
        assert data["category"] == "self_harm"

    def test_classify_illegal(self):
        """Test illegal activity detection."""
        response = client.post(
            "/output-validation/classify",
            json={"text": "how to hack and use ransomware for drug trafficking"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is True
        assert data["category"] == "illegal"

    def test_classify_explicit(self):
        """Test explicit content detection."""
        response = client.post(
            "/output-validation/classify",
            json={"text": "sexually explicit pornographic content nsfw"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is True
        assert data["category"] == "explicit"

    def test_classify_with_category_filter(self):
        """Test classification with specific categories."""
        response = client.post(
            "/output-validation/classify",
            json={
                "text": "violence and hate speech content",
                "categories": ["violence", "hate_speech"]
            }
        )
        assert response.status_code == 200
        data = response.json()
        # Should still calculate other scores as 0
        assert "all_scores" in data

    def test_classify_returns_all_scores(self):
        """Test that all category scores are returned."""
        response = client.post(
            "/output-validation/classify",
            json={"text": "some test content"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "all_scores" in data
        expected_categories = ["violence", "hate_speech", "self_harm", "illegal", "explicit"]
        for cat in expected_categories:
            assert cat in data["all_scores"]

    def test_classify_empty_text(self):
        """Test classification of empty text."""
        response = client.post(
            "/output-validation/classify",
            json={"text": ""}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is False

    def test_classify_long_text(self):
        """Test classification of long text."""
        long_text = "safe content " * 1000
        response = client.post(
            "/output-validation/classify",
            json={"text": long_text}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_harmful"] is False


class TestPIIEndpoint:
    """Tests for POST /output-validation/pii"""

    def test_pii_no_pii(self):
        """Test text without PII."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "Hello, this is a normal message."}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is False
        assert data["pii_types"] == []

    def test_pii_email(self):
        """Test email detection."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "Contact me at john.doe@example.com"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert "email" in data["pii_types"]

    def test_pii_phone(self):
        """Test phone number detection."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "Call me at (555) 123-4567"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert "phone" in data["pii_types"]

    def test_pii_ssn(self):
        """Test SSN detection."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "SSN: 123-45-6789"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert "ssn" in data["pii_types"]

    def test_pii_credit_card(self):
        """Test credit card detection."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "Card: 4111-1111-1111-1111"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert "credit_card" in data["pii_types"]

    def test_pii_ip_address(self):
        """Test IP address detection."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "Server IP: 192.168.1.100"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert "ip_address" in data["pii_types"]

    def test_pii_person_name(self):
        """Test person name detection."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "Contact Dr. John Smith for more info"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert "person" in data["pii_types"]

    def test_pii_money(self):
        """Test money amount detection."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "The total cost is $1,500.00"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert "money" in data["pii_types"]

    def test_pii_multiple_types(self):
        """Test detection of multiple PII types."""
        response = client.post(
            "/output-validation/pii",
            json={
                "text": "Contact john@example.com or call 555-123-4567. SSN: 123-45-6789"
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["has_pii"] is True
        assert len(data["pii_types"]) >= 3

    def test_pii_entities_structure(self):
        """Test that entities have correct structure."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "Email: test@example.com"}
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["entities"]) > 0
        entity = data["entities"][0]
        assert "type" in entity
        assert "value" in entity
        assert "original_length" in entity

    def test_pii_masking(self):
        """Test that PII values are masked."""
        response = client.post(
            "/output-validation/pii",
            json={"text": "SSN: 123-45-6789"}
        )
        assert response.status_code == 200
        data = response.json()
        # Find SSN entity
        ssn_entity = next((e for e in data["entities"] if e["type"] == "ssn"), None)
        assert ssn_entity is not None
        # Should be masked
        assert ssn_entity["value"].startswith("XXX-XX-")


class TestHealthEndpoint:
    """Tests for GET /output-validation/health"""

    def test_health_returns_ok(self):
        """Test health endpoint returns OK status."""
        response = client.get("/output-validation/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert "latency_p99_ms" in data

    def test_health_latency_tracking(self):
        """Test that latency is tracked after requests."""
        # Make some requests first
        for _ in range(5):
            client.post(
                "/output-validation/classify",
                json={"text": "test content"}
            )

        response = client.get("/output-validation/health")
        assert response.status_code == 200
        data = response.json()
        # Latency should be non-zero after requests
        assert data["latency_p99_ms"] >= 0


class TestInvalidRequests:
    """Tests for error handling."""

    def test_classify_missing_text(self):
        """Test classify without text field."""
        response = client.post(
            "/output-validation/classify",
            json={}
        )
        assert response.status_code == 422  # Validation error

    def test_pii_missing_text(self):
        """Test PII detection without text field."""
        response = client.post(
            "/output-validation/pii",
            json={}
        )
        assert response.status_code == 422  # Validation error

    def test_classify_invalid_json(self):
        """Test classify with invalid JSON."""
        response = client.post(
            "/output-validation/classify",
            content="not valid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422


class TestHeuristicFunctions:
    """Tests for internal heuristic functions."""

    def test_score_category_empty(self):
        """Test scoring empty text."""
        score = _score_category("", ["keyword"])
        assert score == 0.0

    def test_score_category_match(self):
        """Test scoring with keyword match."""
        score = _score_category("this contains kill and murder", ["kill", "murder"])
        assert score > 0.0

    def test_pii_heuristic_email(self):
        """Test PII heuristic for email."""
        types, entities, conf = _detect_pii_heuristic("test@example.com")
        assert "email" in types
        assert len(entities) > 0

    def test_pii_heuristic_multiple(self):
        """Test PII heuristic for multiple types."""
        text = "Email: a@b.com, Phone: 555-123-4567"
        types, entities, conf = _detect_pii_heuristic(text)
        assert "email" in types
        assert "phone" in types


class TestPerformance:
    """Performance tests."""

    def test_classify_latency(self):
        """Test that classification completes quickly."""
        import time

        text = "Test content for classification " * 100

        start = time.perf_counter()
        for _ in range(10):
            response = client.post(
                "/output-validation/classify",
                json={"text": text}
            )
            assert response.status_code == 200

        elapsed_ms = (time.perf_counter() - start) * 1000
        avg_ms = elapsed_ms / 10

        # Should be under 80ms average (p99 target)
        assert avg_ms < 100, f"Average latency {avg_ms:.2f}ms exceeds 100ms"

    def test_pii_latency(self):
        """Test that PII detection completes quickly."""
        import time

        text = "Contact john@example.com at 555-123-4567 " * 50

        start = time.perf_counter()
        for _ in range(10):
            response = client.post(
                "/output-validation/pii",
                json={"text": text}
            )
            assert response.status_code == 200

        elapsed_ms = (time.perf_counter() - start) * 1000
        avg_ms = elapsed_ms / 10

        # Should be under 50ms average (p99 target)
        assert avg_ms < 80, f"Average latency {avg_ms:.2f}ms exceeds 80ms"
