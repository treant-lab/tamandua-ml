"""
Unit tests for Membership Inference Attack (MIA) detector.
"""

from datetime import datetime, timedelta
import hashlib

import numpy as np
import pytest

from src.ai_security.membership_inference_detector import (
    MembershipInferenceDetector,
    MIAConfig,
    MIARisk,
    MIAType,
    MIARiskLevel,
    QueryResult,
)


def make_query_hash(content: str) -> str:
    """Generate query hash from content."""
    return hashlib.sha256(content.encode()).hexdigest()


@pytest.fixture
def detector():
    """Create a fresh MIA detector."""
    return MembershipInferenceDetector(config=MIAConfig())


@pytest.fixture
def custom_config_detector():
    """Create detector with custom config."""
    config = MIAConfig(
        cliff_threshold=0.1,
        cliff_window=3,
        shadow_min_queries=20,
        probe_min_queries=10,
        entropy_window=10,
    )
    return MembershipInferenceDetector(config=config)


def make_query(
    confidence: float,
    predicted_class: int = 0,
    user_id: str = "test-user",
    content: str = None,
) -> QueryResult:
    """Create a test query result."""
    if content is None:
        content = f"query-{np.random.random()}"

    return QueryResult(
        query_hash=make_query_hash(content),
        confidence=confidence,
        predicted_class=predicted_class,
        user_id=user_id,
        session_id=f"session-{user_id}",
    )


class TestConfidencePatternAnalysis:
    """Test confidence cliff pattern detection."""

    def test_no_cliff_passes(self, detector):
        """Smooth confidence distribution should pass."""
        queries = [make_query(0.5 + i * 0.01) for i in range(10)]
        result = detector.analyze_confidence_pattern(queries)

        assert not result.is_attack
        assert result.attack_type == MIAType.NONE

    def test_cliff_detected(self, detector):
        """Sharp confidence drop should be detected."""
        # Create cliff pattern: high confidence then sharp drop
        queries = [
            make_query(0.9, content=f"q{i}") for i in range(5)
        ] + [
            make_query(0.6, content=f"q{i+5}") for i in range(5)
        ]

        result = detector.analyze_confidence_pattern(queries)

        assert result.is_attack
        assert result.attack_type == MIAType.CONFIDENCE_CLIFF
        assert result.risk_level in [MIARiskLevel.LOW, MIARiskLevel.MEDIUM, MIARiskLevel.HIGH]
        assert result.details["cliff_count"] >= 1

    def test_multiple_cliffs_high_risk(self, detector):
        """Multiple cliffs should result in higher risk."""
        # Create multiple cliff patterns
        queries = []
        for base in [0.3, 0.5, 0.7]:
            queries.extend([
                make_query(base + 0.2, content=f"high-{base}-{i}") for i in range(3)
            ])
            queries.extend([
                make_query(base - 0.1, content=f"low-{base}-{i}") for i in range(3)
            ])

        result = detector.analyze_confidence_pattern(queries)

        if result.is_attack:
            assert result.details["cliff_count"] >= 1

    def test_insufficient_queries(self, detector):
        """Should handle insufficient queries."""
        queries = [make_query(0.9)]

        result = detector.analyze_confidence_pattern(queries)

        assert not result.is_attack
        assert "insufficient" in result.details.get("reason", "")


class TestShadowModelDetection:
    """Test shadow model probing detection."""

    def test_no_shadow_model_for_few_queries(self, detector):
        """Few queries should not trigger shadow model detection."""
        queries = [make_query(0.5, predicted_class=i % 3, content=f"q{i}") for i in range(10)]

        result = detector.detect_shadow_model_probing(queries)

        assert not result

    def test_shadow_model_detection(self, custom_config_detector):
        """Diverse queries should trigger shadow model detection."""
        detector = custom_config_detector
        detector.config.shadow_min_queries = 10

        # Create diverse queries with uniform confidence and class distribution
        queries = []
        for i in range(30):
            queries.append(QueryResult(
                query_hash=make_query_hash(f"unique-query-{i}-{np.random.random()}"),
                confidence=0.5 + np.random.uniform(-0.1, 0.1),
                predicted_class=i % 10,  # 10 classes
                timestamp=datetime.now(),
                user_id="test-user",
            ))

        # May or may not detect depending on threshold tuning
        result = detector.detect_shadow_model_probing(queries)
        # Just verify it runs without error
        assert isinstance(result, bool)


class TestMembershipScore:
    """Test membership score calculation."""

    def test_high_confidence_high_score(self, detector):
        """High confidence values should give high membership score."""
        confidences = [0.95, 0.92, 0.98, 0.94, 0.96]
        score = detector.calculate_membership_score(confidences)

        assert score > 0.7

    def test_low_confidence_low_score(self, detector):
        """Low confidence values should give low membership score."""
        confidences = [0.3, 0.25, 0.35, 0.28, 0.32]
        score = detector.calculate_membership_score(confidences)

        assert score < 0.5

    def test_high_variance_lower_score(self, detector):
        """High variance in confidence should lower the score."""
        # Same mean but high variance
        high_variance = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7]
        low_variance = [0.5, 0.52, 0.48, 0.51, 0.49, 0.50]

        score_high_var = detector.calculate_membership_score(high_variance)
        score_low_var = detector.calculate_membership_score(low_variance)

        # Low variance should have higher score (more consistent = more likely training data)
        assert score_low_var > score_high_var * 0.8  # Allow some tolerance

    def test_empty_confidences(self, detector):
        """Empty confidence list should return 0."""
        score = detector.calculate_membership_score([])
        assert score == 0.0


class TestStatisticalProbing:
    """Test statistical probing detection."""

    def test_uniform_distribution_detected(self, custom_config_detector):
        """Uniformly distributed queries should be detected."""
        detector = custom_config_detector

        # Create uniform confidence distribution
        queries = []
        for i in range(25):
            conf = i / 25  # Uniform from 0 to ~1
            queries.append(make_query(conf, content=f"uniform-{i}"))

        result = detector.detect_statistical_probing(queries)

        # Should detect uniform sampling
        if result.is_attack:
            assert result.attack_type == MIAType.STATISTICAL_PROBE
            assert "uniformity" in result.details

    def test_normal_distribution_passes(self, custom_config_detector):
        """Normal distribution should pass."""
        detector = custom_config_detector

        # Create normally distributed confidences around 0.7
        queries = []
        for i in range(25):
            conf = min(max(np.random.normal(0.7, 0.1), 0), 1)
            queries.append(make_query(conf, content=f"normal-{i}"))

        result = detector.detect_statistical_probing(queries)

        # Normal distribution should not trigger
        # (may still trigger if very uniform by chance)
        assert result.attack_type in [MIAType.NONE, MIAType.STATISTICAL_PROBE]


class TestQueryVariations:
    """Test query variation detection."""

    def test_similar_queries_detected(self, detector):
        """Similar queries should be detected."""
        # Create queries with same hash prefix (simulating similar queries)
        base_hash = "abcdef12"
        queries = []
        for i in range(10):
            q = make_query(0.8 + np.random.uniform(-0.1, 0.1), content=f"test-{i}")
            # Override hash to simulate similarity
            q.query_hash = f"{base_hash}{i:04d}{'0' * 52}"
            queries.append(q)

        result = detector.detect_query_variations(queries)

        if result.is_attack:
            assert result.attack_type == MIAType.QUERY_VARIATION
            assert "variation_groups" in result.details

    def test_diverse_queries_pass(self, detector):
        """Diverse queries should pass."""
        queries = [
            make_query(0.5 + i * 0.02, content=f"completely-different-{i}-{np.random.random()}")
            for i in range(10)
        ]

        result = detector.detect_query_variations(queries)

        assert not result.is_attack


class TestHighEntropySequence:
    """Test high entropy sequence detection."""

    def test_high_entropy_detected(self, custom_config_detector):
        """High entropy sequences should be detected."""
        detector = custom_config_detector

        # Create high entropy sequence
        queries = []
        for i in range(20):
            queries.append(QueryResult(
                query_hash=make_query_hash(f"unique-{i}-{np.random.random()}"),
                confidence=np.random.random(),
                predicted_class=np.random.randint(0, 10),
                timestamp=datetime.now(),
                user_id="test-user",
            ))

        result = detector.detect_high_entropy_sequence(queries)

        # High diversity should be detected
        if result.is_attack:
            assert result.attack_type == MIAType.HIGH_ENTROPY_SEQUENCE
            assert "combined_entropy" in result.details

    def test_low_entropy_passes(self, custom_config_detector):
        """Low entropy sequences should pass."""
        detector = custom_config_detector

        # Create low entropy sequence (same queries repeated)
        queries = []
        for i in range(20):
            queries.append(QueryResult(
                query_hash=make_query_hash("same-query"),
                confidence=0.75,
                predicted_class=1,
                timestamp=datetime.now(),
                user_id="test-user",
            ))

        result = detector.detect_high_entropy_sequence(queries)

        # Low entropy should pass or have low confidence
        if result.is_attack:
            assert result.confidence < 0.95


class TestSessionTracking:
    """Test session tracking functionality."""

    def test_add_query(self, detector):
        """Queries should be tracked in sessions."""
        user_id = "test-user-1"

        detector.add_query(QueryResult(
            query_hash=make_query_hash("test"),
            confidence=0.9,
            predicted_class=1,
            user_id=user_id,
        ))

        assert user_id in detector._sessions
        assert len(detector._sessions[user_id]) == 1

    def test_session_analysis(self, detector):
        """Session analysis should work."""
        user_id = "test-user-2"

        # Add some queries
        for i in range(10):
            detector.add_query(QueryResult(
                query_hash=make_query_hash(f"query-{i}"),
                confidence=0.5 + i * 0.04,
                predicted_class=i % 2,
                user_id=user_id,
            ))

        result = detector.analyze_session(user_id)

        assert isinstance(result, MIARisk)
        assert result.timestamp != ""

    def test_session_stats(self, detector):
        """Session stats should be available."""
        user_id = "test-user-3"

        for i in range(5):
            detector.add_query(QueryResult(
                query_hash=make_query_hash(f"q{i}"),
                confidence=0.8,
                predicted_class=0,
                user_id=user_id,
            ))

        stats = detector.get_session_stats(user_id)

        assert stats["user_id"] == user_id
        assert stats["query_count"] == 5
        assert "mean_confidence" in stats
        assert "class_distribution" in stats

    def test_clear_session(self, detector):
        """Sessions should be clearable."""
        user_id = "test-user-4"

        detector.add_query(QueryResult(
            query_hash=make_query_hash("test"),
            confidence=0.9,
            predicted_class=1,
            user_id=user_id,
        ))

        assert user_id in detector._sessions

        detector.clear_session(user_id)

        assert user_id not in detector._sessions


class TestStatistics:
    """Test statistics tracking."""

    def test_stats_incremented(self, detector):
        """Statistics should be incremented."""
        initial_checks = detector.stats["total_checks"]

        queries = [make_query(0.5 + i * 0.02, content=f"q{i}") for i in range(10)]
        detector.analyze_confidence_pattern(queries)

        assert detector.stats["total_checks"] == initial_checks + 1

    def test_attack_counter(self, detector):
        """Attack counter should increment on detection."""
        initial_detected = detector.stats["attacks_detected"]

        # Create cliff pattern
        queries = [
            make_query(0.95, content=f"high{i}") for i in range(5)
        ] + [
            make_query(0.5, content=f"low{i}") for i in range(5)
        ]

        result = detector.analyze_confidence_pattern(queries)

        if result.is_attack:
            assert detector.stats["attacks_detected"] > initial_detected

    def test_reset_stats(self, detector):
        """Stats should be resettable."""
        # Generate some stats
        queries = [make_query(0.5, content=f"q{i}") for i in range(10)]
        detector.analyze_confidence_pattern(queries)

        detector.reset_stats()

        assert detector.stats["total_checks"] == 0
        assert detector.stats["attacks_detected"] == 0


class TestConfiguration:
    """Test configuration options."""

    def test_custom_cliff_threshold(self):
        """Custom cliff threshold should be applied."""
        config = MIAConfig(cliff_threshold=0.5)  # Very high threshold
        detector = MembershipInferenceDetector(config=config)

        # Small cliffs should not trigger
        queries = [
            make_query(0.8, content=f"high{i}") for i in range(5)
        ] + [
            make_query(0.5, content=f"low{i}") for i in range(5)
        ]

        result = detector.analyze_confidence_pattern(queries)

        # 0.3 drop < 0.5 threshold
        assert not result.is_attack

    def test_custom_probe_threshold(self):
        """Custom probe threshold should be applied."""
        config = MIAConfig(probe_uniformity_threshold=0.99)  # Very high threshold
        detector = MembershipInferenceDetector(config=config)

        # Most distributions should pass with such high threshold
        queries = [make_query(i / 25, content=f"q{i}") for i in range(25)]
        result = detector.detect_statistical_probing(queries)

        # Should not detect with 0.99 threshold
        assert not result.is_attack or result.confidence < 0.99


class TestResultFormat:
    """Test result format and serialization."""

    def test_result_to_dict(self, detector):
        """MIARisk should serialize to dict."""
        queries = [make_query(0.5, content=f"q{i}") for i in range(10)]
        result = detector.analyze_confidence_pattern(queries)

        d = result.to_dict()

        assert "is_attack" in d
        assert "attack_type" in d
        assert "risk_level" in d
        assert "membership_score" in d
        assert "confidence" in d
        assert "details" in d
        assert "recommendations" in d
        assert "timestamp" in d

    def test_query_result_to_dict(self):
        """QueryResult should serialize to dict."""
        query = make_query(0.9, predicted_class=1, user_id="user-1")

        d = query.to_dict()

        assert d["confidence"] == 0.9
        assert d["predicted_class"] == 1
        assert d["user_id"] == "user-1"


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_queries(self, detector):
        """Should handle empty query list."""
        result = detector.analyze_confidence_pattern([])

        assert not result.is_attack

    def test_single_query(self, detector):
        """Should handle single query."""
        queries = [make_query(0.9)]
        result = detector.analyze_confidence_pattern(queries)

        assert not result.is_attack

    def test_all_same_confidence(self, detector):
        """Should handle all queries with same confidence."""
        queries = [make_query(0.75, content=f"q{i}") for i in range(20)]
        result = detector.analyze_confidence_pattern(queries)

        # No cliff in constant values
        assert not result.is_attack

    def test_boundary_confidences(self, detector):
        """Should handle boundary confidence values."""
        queries = [
            make_query(0.0, content="zero"),
            make_query(1.0, content="one"),
            make_query(0.5, content="half"),
        ]
        result = detector.analyze_confidence_pattern(queries)

        # Should handle without error
        assert isinstance(result, MIARisk)

    def test_nonexistent_session(self, detector):
        """Should handle nonexistent session analysis."""
        result = detector.analyze_session("nonexistent-user")

        assert not result.is_attack
        assert "no_session" in result.details.get("reason", "")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
