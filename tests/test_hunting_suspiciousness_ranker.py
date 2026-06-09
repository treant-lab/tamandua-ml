"""
Tests for suspiciousness ranker.
"""

import pytest
from pathlib import Path

from src.hunting.suspiciousness_ranker import (
    SuspiciousnessRanker,
    PivotSuggester,
    RankedResult,
)


@pytest.fixture
def ranker():
    """Create ranker instance."""
    return SuspiciousnessRanker()


@pytest.fixture
def pivot_suggester():
    """Create pivot suggester instance."""
    return PivotSuggester()


@pytest.fixture
def sample_hunt_results():
    """Sample hunt results for testing."""
    return [
        {
            "process_name": "mimikatz.exe",
            "rarity": 0.001,
            "mitre_ttps": ["T1003.001"],
            "is_elevated": True,
            "is_signed": False,
            "has_obfuscation": True,
            "external_connection": True,
        },
        {
            "process_name": "notepad.exe",
            "rarity": 0.8,
            "mitre_ttps": [],
            "is_elevated": False,
            "is_signed": True,
            "has_obfuscation": False,
            "external_connection": False,
        },
        {
            "process_name": "powershell.exe",
            "rarity": 0.05,
            "mitre_ttps": ["T1059.001"],
            "is_elevated": True,
            "is_signed": True,
            "has_obfuscation": True,
            "external_connection": False,
        },
    ]


class TestSuspiciousnessRanker:
    """Test suite for SuspiciousnessRanker."""

    def test_rank_results(self, ranker, sample_hunt_results):
        """Test basic result ranking."""
        ranked = ranker.rank_results(sample_hunt_results)

        assert isinstance(ranked, list)
        assert len(ranked) == 3

        # Results should be sorted by suspiciousness (descending)
        for i in range(len(ranked) - 1):
            assert (
                ranked[i].suspiciousness_score
                >= ranked[i + 1].suspiciousness_score
            )

        # Mimikatz should be most suspicious
        top_result = ranked[0]
        assert top_result.original_result["process_name"] == "mimikatz.exe"
        assert top_result.suspiciousness_score > 70

        # Notepad should be least suspicious
        bottom_result = ranked[-1]
        assert bottom_result.original_result["process_name"] == "notepad.exe"
        assert bottom_result.suspiciousness_score < 30

    def test_ranked_result_structure(self, ranker, sample_hunt_results):
        """Test RankedResult structure."""
        ranked = ranker.rank_results(sample_hunt_results)
        result = ranked[0]

        assert isinstance(result, RankedResult)
        assert isinstance(result.original_result, dict)
        assert isinstance(result.suspiciousness_score, float)
        assert isinstance(result.ranking_factors, dict)
        assert isinstance(result.risk_level, str)

        # Risk level should be valid
        assert result.risk_level in ["low", "medium", "high", "critical"]

    def test_rarity_scoring(self, ranker):
        """Test rarity-based scoring."""
        # Very rare process
        result_rare = {
            "rarity": 0.0005,
            "first_seen_days": 1,
        }
        score_rare = ranker._calculate_rarity_score(result_rare)
        assert score_rare > 25

        # Common process
        result_common = {
            "rarity": 0.5,
            "first_seen_days": 365,
        }
        score_common = ranker._calculate_rarity_score(result_common)
        assert score_common < 10

    def test_mitre_scoring(self, ranker):
        """Test MITRE ATT&CK scoring."""
        # No MITRE mapping
        result_no_mitre = {"mitre_ttps": []}
        score_no = ranker._calculate_mitre_score(result_no_mitre)
        assert score_no == 0

        # Generic MITRE technique
        result_generic = {"mitre_ttps": ["T1234"]}
        score_generic = ranker._calculate_mitre_score(result_generic)
        assert score_generic >= 10

        # High severity technique (credential access)
        result_high_severity = {"mitre_ttps": ["T1003.001"]}
        score_high = ranker._calculate_mitre_score(result_high_severity)
        assert score_high > score_generic

        # Multiple techniques (attack chain)
        result_chain = {"mitre_ttps": ["T1003", "T1055", "T1071"]}
        score_chain = ranker._calculate_mitre_score(result_chain)
        assert score_chain == 20  # Max score

    def test_behavior_scoring(self, ranker):
        """Test behavioral indicator scoring."""
        # Clean behavior
        result_clean = {
            "has_obfuscation": False,
            "is_signed": True,
            "is_elevated": False,
            "external_connection": False,
        }
        score_clean = ranker._calculate_behavior_score(result_clean)
        assert score_clean < 10

        # Suspicious behavior
        result_suspicious = {
            "has_obfuscation": True,
            "has_base64_encoding": True,
            "disables_security_tools": True,
            "is_elevated": True,
            "is_signed": False,
            "external_connection": True,
            "accesses_credentials": True,
        }
        score_suspicious = ranker._calculate_behavior_score(result_suspicious)
        assert score_suspicious == 25  # Max score

    def test_ml_score_fallback(self, ranker):
        """Test ML scoring fallback when model unavailable."""
        result = {
            "is_elevated": True,
            "is_signed": False,
            "external_connection": True,
            "has_obfuscation": True,
            "rarity": 0.01,
        }

        # Should use heuristic since model not loaded
        score = ranker._calculate_ml_score(result)

        assert 0 <= score <= 25
        assert score > 0  # Should have some risk signals

    def test_feature_extraction(self, ranker):
        """Test ML feature extraction."""
        result = {
            "rarity": 0.01,
            "is_elevated": True,
            "is_signed": False,
            "has_obfuscation": True,
            "external_connection": True,
            "mitre_ttps": ["T1003", "T1055"],
            "file_operations": [1, 2, 3],
            "network_connections": [1],
            "first_seen_days": 5,
            "execution_count": 10,
        }

        features = ranker._extract_ml_features(result)

        assert isinstance(features, list)
        assert len(features) == 10  # Expected number of features

        # Check feature values
        assert features[0] == 0.01  # Rarity
        assert features[1] == 1.0  # Is elevated
        assert features[2] == 0.0  # Is NOT signed
        assert features[3] == 1.0  # Has obfuscation
        assert features[4] == 1.0  # External connection
        assert features[5] == 2  # MITRE count

    def test_risk_level_mapping(self, ranker):
        """Test score to risk level conversion."""
        assert ranker._score_to_risk_level(95) == "critical"
        assert ranker._score_to_risk_level(80) == "critical"
        assert ranker._score_to_risk_level(70) == "high"
        assert ranker._score_to_risk_level(50) == "medium"
        assert ranker._score_to_risk_level(30) == "low"

    def test_ranking_factors(self, ranker, sample_hunt_results):
        """Test that ranking factors are properly calculated."""
        ranked = ranker.rank_results(sample_hunt_results)

        for result in ranked:
            factors = result.ranking_factors

            # Should have all factor categories
            assert "rarity" in factors
            assert "mitre_mapping" in factors
            assert "behavioral_indicators" in factors
            assert "ml_prediction" in factors

            # Factors should be non-negative
            for factor_score in factors.values():
                assert factor_score >= 0

            # Total should equal suspiciousness score
            total = sum(factors.values())
            assert (
                abs(total - result.suspiciousness_score) < 0.1
            )  # Allow small floating point error


class TestPivotSuggester:
    """Test suite for PivotSuggester."""

    def test_suggest_pivots(self, pivot_suggester):
        """Test pivot suggestion generation."""
        hunt_results = [
            {
                "process_name": "powershell.exe",
                "parent_process": {"name": "cmd.exe", "pid": 1234},
                "network_connections": [{"dst_ip": "1.2.3.4"}],
                "file_operations": [{"path": "/tmp/malware.exe"}],
                "username": "admin",
                "timestamp": "2024-01-01T12:00:00Z",
            }
        ]

        pivots = pivot_suggester.suggest_pivots(
            hunt_results, "process.name:powershell.exe"
        )

        assert isinstance(pivots, list)
        assert len(pivots) > 0

        # Should suggest multiple pivot types
        pivot_titles = [p["title"] for p in pivots]
        assert any("parent" in title.lower() for title in pivot_titles)
        assert any("network" in title.lower() for title in pivot_titles)
        assert any("file" in title.lower() for title in pivot_titles)

    def test_pivot_structure(self, pivot_suggester):
        """Test pivot suggestion structure."""
        hunt_results = [{"process_name": "test.exe"}]

        pivots = pivot_suggester.suggest_pivots(hunt_results, "*")

        if len(pivots) > 0:
            pivot = pivots[0]

            # Should have required fields
            assert "title" in pivot
            assert "query" in pivot
            assert "reasoning" in pivot
            assert "confidence" in pivot

            # Confidence should be 0-100
            assert 0 <= pivot["confidence"] <= 100

    def test_parent_process_pivot(self, pivot_suggester):
        """Test parent process pivot generation."""
        hunt_results = [
            {
                "parent_process": {"name": "cmd.exe", "pid": 1234},
            }
        ]

        patterns = pivot_suggester._analyze_patterns(hunt_results)
        assert patterns["has_parent_processes"] is True

        query = pivot_suggester._build_parent_pivot_query(hunt_results)
        assert "cmd.exe" in query

    def test_network_pivot(self, pivot_suggester):
        """Test network pivot generation."""
        hunt_results = [
            {"network_connections": [{"dst_ip": "1.2.3.4"}]},
        ]

        patterns = pivot_suggester._analyze_patterns(hunt_results)
        assert patterns["has_network_activity"] is True

        query = pivot_suggester._build_network_pivot_query(hunt_results)
        assert "network" in query.lower()

    def test_file_pivot(self, pivot_suggester):
        """Test file pivot generation."""
        hunt_results = [
            {"file_operations": [{"path": "/tmp/test.exe"}]},
        ]

        patterns = pivot_suggester._analyze_patterns(hunt_results)
        assert patterns["has_file_activity"] is True

        query = pivot_suggester._build_file_pivot_query(hunt_results)
        assert "file" in query.lower()

    def test_user_pivot(self, pivot_suggester):
        """Test user pivot generation."""
        hunt_results = [
            {"username": "alice"},
            {"username": "bob"},
        ]

        patterns = pivot_suggester._analyze_patterns(hunt_results)
        assert patterns["has_user_activity"] is True

        query = pivot_suggester._build_user_pivot_query(hunt_results)
        assert "user.name" in query or "alice" in query or "bob" in query

    def test_temporal_pivot(self, pivot_suggester):
        """Test temporal pivot generation."""
        hunt_results = [
            {"timestamp": "2024-01-01T12:00:00Z"},
            {"timestamp": "2024-01-01T12:05:00Z"},
        ]

        query = pivot_suggester._build_temporal_pivot_query(hunt_results)
        assert isinstance(query, str)
        assert "event.timestamp" in query or "now" in query

    def test_empty_results(self, pivot_suggester):
        """Test pivot suggestions with empty results."""
        pivots = pivot_suggester.suggest_pivots([], "*")

        # Should handle gracefully
        assert isinstance(pivots, list)
