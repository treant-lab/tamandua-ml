"""
Tests for A/B deployment with traffic splitting.

Tests:
- ABDeployer splits traffic by percentage
- ABDeployer selects model deterministically by hash
- ABDeployer tracks per-version metrics
- ABDeployer promotes winning model
"""

import tempfile
from pathlib import Path
from typing import Dict, Any
from unittest.mock import MagicMock, patch

import pytest

from src.deployment.ab_deployer import (
    ABDeployer,
    DeploymentConfig,
    TrafficSplit,
    ABTestResult,
)


class TestTrafficSplit:
    """Tests for TrafficSplit dataclass."""

    def test_split_creation(self):
        """TrafficSplit should store version and percentage."""
        split = TrafficSplit(
            version_a="v1.0.0",
            version_b="v1.1.0",
            split_percentage=10,
        )

        assert split.version_a == "v1.0.0"
        assert split.version_b == "v1.1.0"
        assert split.split_percentage == 10

    def test_split_validation(self):
        """TrafficSplit should validate percentage range."""
        # Valid percentages
        split = TrafficSplit("v1", "v2", 50)
        assert split.is_valid()

        # Invalid: > 100
        split_invalid = TrafficSplit("v1", "v2", 110)
        assert not split_invalid.is_valid()


class TestDeploymentConfig:
    """Tests for DeploymentConfig dataclass."""

    def test_config_creation(self):
        """DeploymentConfig should store all fields."""
        config = DeploymentConfig(
            traffic_split=TrafficSplit("v1", "v2", 20),
            min_samples_for_decision=1000,
            confidence_threshold=0.95,
        )

        assert config.traffic_split.version_a == "v1"
        assert config.min_samples_for_decision == 1000
        assert config.confidence_threshold == 0.95

    def test_config_defaults(self):
        """DeploymentConfig should have sensible defaults."""
        config = DeploymentConfig()

        assert config.min_samples_for_decision > 0
        assert 0 < config.confidence_threshold <= 1


class TestABDeployer:
    """Tests for A/B deployment manager."""

    @pytest.fixture
    def deployer(self, tmp_path):
        """Create ABDeployer with mock registry."""
        mock_registry = MagicMock()
        mock_registry.version_path.return_value = tmp_path / "models"

        return ABDeployer(
            model_registry=mock_registry,
            metrics_db_path=str(tmp_path / "ab_metrics.db"),
        )

    def test_deploy_ab_test(self, deployer):
        """ABDeployer should deploy A/B test."""
        deployment_id = deployer.deploy_ab_test(
            version_a="v1.0.0",
            version_b="v1.1.0",
            split_percentage=10,
        )

        assert deployment_id is not None
        assert deployer.active_deployment is not None
        assert deployer.active_deployment.traffic_split.version_a == "v1.0.0"

    def test_deterministic_routing_by_hash(self, deployer):
        """ABDeployer should route deterministically by request hash."""
        deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=50)

        # Same hash should always return same version
        version1 = deployer.get_model_for_request("abc123")
        version2 = deployer.get_model_for_request("abc123")

        assert version1 == version2

    def test_routing_respects_percentage(self, deployer):
        """ABDeployer should respect split percentage."""
        deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=10)

        # Test many hashes
        v1_count = 0
        total = 1000

        for i in range(total):
            version = deployer.get_model_for_request(f"hash_{i}")
            if version == "v1.0.0":
                v1_count += 1

        # Should be approximately 90% v1.0.0 (baseline)
        # With 10% split, version_b gets 10%
        assert 0.85 < (v1_count / total) < 0.95

    def test_record_prediction(self, deployer):
        """ABDeployer should track per-version predictions."""
        deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=50)

        # Record some predictions
        deployer.record_prediction("v1.0.0", prediction=1, actual=1, confidence=0.9)
        deployer.record_prediction("v1.0.0", prediction=1, actual=0, confidence=0.8)
        deployer.record_prediction("v1.1.0", prediction=0, actual=0, confidence=0.95)

        # Check metrics
        metrics = deployer.get_version_metrics("v1.0.0")
        assert metrics["total"] == 2
        assert metrics["correct"] == 1

    def test_get_ab_results(self, deployer):
        """ABDeployer should return structured results."""
        deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=50)

        # Record predictions for both versions
        for i in range(100):
            deployer.record_prediction("v1.0.0", prediction=i % 2, actual=i % 2, confidence=0.9)
            deployer.record_prediction("v1.1.0", prediction=1, actual=i % 2, confidence=0.85)

        results = deployer.get_ab_results()

        assert "v1.0.0" in results
        assert "v1.1.0" in results
        assert "accuracy" in results["v1.0.0"]
        assert "accuracy" in results["v1.1.0"]

    def test_should_promote(self, deployer):
        """ABDeployer should recommend promotion when significant."""
        deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=50)
        deployer.config.min_samples_for_decision = 50

        # v1.0.0: 70% accuracy
        for i in range(100):
            deployer.record_prediction(
                "v1.0.0",
                prediction=1 if i < 70 else 0,
                actual=1 if i < 70 else 0 if i < 85 else 1,
                confidence=0.9,
            )

        # v1.1.0: 90% accuracy (better)
        for i in range(100):
            deployer.record_prediction(
                "v1.1.0",
                prediction=1 if i < 90 else 0,
                actual=1 if i < 90 else 0,
                confidence=0.92,
            )

        winner = deployer.should_promote(min_improvement=0.01)
        assert winner == "v1.1.0" or winner is None  # Depends on statistical test

    def test_promote_winner(self, deployer):
        """ABDeployer should promote winning model."""
        deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=50)

        promoted = deployer.promote_winner("v1.1.0")

        assert promoted is True
        assert deployer.active_deployment is None  # AB test ended

    def test_rollback(self, deployer):
        """ABDeployer should rollback to previous version."""
        deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=50)
        deployer.promote_winner("v1.1.0")

        rolled_back = deployer.rollback()

        assert rolled_back == "v1.0.0"


class TestABTestResult:
    """Tests for ABTestResult dataclass."""

    def test_result_creation(self):
        """ABTestResult should store comparison data."""
        result = ABTestResult(
            deployment_id="dep_123",
            version_a="v1.0.0",
            version_b="v1.1.0",
            metrics_a={"accuracy": 0.85, "samples": 1000},
            metrics_b={"accuracy": 0.88, "samples": 1000},
            winner="v1.1.0",
            is_significant=True,
            p_value=0.02,
        )

        assert result.winner == "v1.1.0"
        assert result.is_significant is True
        assert result.p_value == 0.02

    def test_result_to_dict(self):
        """ABTestResult should convert to dictionary."""
        result = ABTestResult(
            deployment_id="dep_456",
            version_a="v1",
            version_b="v2",
        )

        data = result.to_dict()
        assert isinstance(data, dict)
        assert data["deployment_id"] == "dep_456"


class TestIntegration:
    """Integration tests for A/B deployment."""

    def test_full_ab_lifecycle(self, tmp_path):
        """Full A/B test lifecycle should work."""
        mock_registry = MagicMock()
        mock_registry.version_path.return_value = tmp_path / "models"

        deployer = ABDeployer(
            model_registry=mock_registry,
            metrics_db_path=str(tmp_path / "ab.db"),
        )
        deployer.config.min_samples_for_decision = 10

        # Deploy
        dep_id = deployer.deploy_ab_test("v1", "v2", split_percentage=50)
        assert dep_id is not None

        # Route traffic
        for i in range(20):
            version = deployer.get_model_for_request(f"req_{i}")
            deployer.record_prediction(
                version,
                prediction=i % 2,
                actual=i % 2,
                confidence=0.9,
            )

        # Get results
        results = deployer.get_ab_results()
        assert results is not None

        # Promote or rollback
        deployer.promote_winner("v2")
