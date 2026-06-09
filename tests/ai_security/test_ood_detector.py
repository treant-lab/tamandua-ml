"""
Tests for Out-of-Distribution (OOD) Sample Detection.

Tests cover:
- OOD detection with Mahalanobis distance
- Energy-based OOD detection
- Entropy-based OOD detection
- KDE density estimation
- KNN distance detection
- Ensemble detection
- Baseline building
- Confidence calibration
"""

import numpy as np
import pytest

from src.ai_security.ood_detector import (
    OODDetector,
    OODConfig,
    OODBaseline,
    OODMethod,
    OODResult,
    OODSeverity,
    get_ood_detector,
)


class TestOODDetector:
    """Test suite for OODDetector."""

    @pytest.fixture
    def detector(self) -> OODDetector:
        """Create a fresh detector for each test."""
        return OODDetector(model_id="test-model")

    @pytest.fixture
    def detector_with_baseline(self) -> OODDetector:
        """Create detector with pre-built baseline."""
        detector = OODDetector(model_id="test-model-baseline")

        # Generate in-distribution training data
        np.random.seed(42)
        training_embeddings = np.random.randn(500, 64)  # 500 samples, 64 dim
        training_logits = np.random.randn(500, 10)  # 10 classes

        detector.build_baseline(training_embeddings, training_logits)
        return detector

    # =========================================================================
    # Basic functionality tests
    # =========================================================================

    def test_initialization(self, detector: OODDetector) -> None:
        """Test detector initializes correctly."""
        assert detector.model_id == "test-model"
        assert detector.config is not None
        assert detector.baseline is not None
        assert detector.stats["total_checks"] == 0

    def test_singleton_accessor(self) -> None:
        """Test singleton accessor returns same instance."""
        detector1 = get_ood_detector(model_id="singleton-test")
        detector2 = get_ood_detector(model_id="singleton-test")
        assert detector1 is detector2

    def test_no_baseline_returns_safe(self, detector: OODDetector) -> None:
        """Test detection without baseline returns non-OOD."""
        embedding = np.random.randn(64)
        result = detector.detect_ood(embedding)

        assert isinstance(result, OODResult)
        assert result.is_ood is False
        assert result.ood_score == 0.0
        assert "error" in result.details or "No baseline" in str(result.details)

    # =========================================================================
    # Baseline building tests
    # =========================================================================

    def test_build_baseline_basic(self, detector: OODDetector) -> None:
        """Test baseline building with embeddings only."""
        np.random.seed(42)
        embeddings = np.random.randn(200, 32)

        baseline = detector.build_baseline(embeddings)

        assert baseline.samples_used == 200
        assert baseline.embedding_dim == 32
        assert baseline.mean is not None
        assert baseline.covariance is not None
        assert baseline.inv_covariance is not None
        assert baseline.kde_samples is not None
        assert baseline.knn_reference_embeddings is not None

    def test_build_baseline_with_logits(self, detector: OODDetector) -> None:
        """Test baseline building with logits enables energy/entropy methods."""
        np.random.seed(42)
        embeddings = np.random.randn(200, 32)
        logits = np.random.randn(200, 5)

        baseline = detector.build_baseline(embeddings, logits)

        assert baseline.energy_mean is not None
        assert baseline.energy_std is not None
        assert baseline.energy_threshold is not None
        assert baseline.entropy_mean is not None
        assert baseline.entropy_std is not None
        assert baseline.entropy_threshold is not None

    def test_build_baseline_subsampling(self, detector: OODDetector) -> None:
        """Test baseline subsamples large datasets."""
        np.random.seed(42)
        embeddings = np.random.randn(50000, 32)  # 50k samples

        baseline = detector.build_baseline(embeddings, max_samples=1000)

        assert baseline.samples_used == 1000
        assert len(baseline.kde_samples) <= 1000

    def test_build_baseline_empty_data(self, detector: OODDetector) -> None:
        """Test baseline handles empty data gracefully."""
        embeddings = np.array([]).reshape(0, 32)

        baseline = detector.build_baseline(embeddings)

        assert baseline.samples_used == 0
        assert baseline.mean is None

    # =========================================================================
    # Mahalanobis distance detection tests
    # =========================================================================

    def test_mahalanobis_in_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test Mahalanobis detection for in-distribution sample."""
        np.random.seed(123)
        # Generate sample from same distribution as training
        embedding = np.random.randn(64)

        result = detector_with_baseline.detect_ood(
            embedding, method=OODMethod.MAHALANOBIS
        )

        assert result.method == OODMethod.MAHALANOBIS
        assert result.ood_score < 0.5  # Should be relatively low
        assert "mahalanobis_distance" in result.details

    def test_mahalanobis_out_of_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test Mahalanobis detection for OOD sample."""
        # Generate sample far from training distribution
        embedding = np.ones(64) * 10  # Far from N(0,1)

        result = detector_with_baseline.detect_ood(
            embedding, method=OODMethod.MAHALANOBIS
        )

        assert result.is_ood is True
        assert result.ood_score > 0.5
        assert result.details["mahalanobis_distance"] > detector_with_baseline.config.mahalanobis_threshold

    # =========================================================================
    # Energy-based detection tests
    # =========================================================================

    def test_energy_in_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test energy detection for in-distribution sample."""
        np.random.seed(123)
        embedding = np.random.randn(64)
        logits = np.random.randn(10)

        result = detector_with_baseline.detect_ood(
            embedding, logits=logits, method=OODMethod.ENERGY
        )

        assert result.method == OODMethod.ENERGY
        assert "energy" in result.details
        assert result.ood_score < 0.8

    def test_energy_out_of_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test energy detection for OOD sample."""
        embedding = np.ones(64) * 10
        # Low-confidence logits (uniform distribution)
        logits = np.zeros(10)

        result = detector_with_baseline.detect_ood(
            embedding, logits=logits, method=OODMethod.ENERGY
        )

        # Uniform logits should have low energy (high uncertainty)
        assert "energy" in result.details

    # =========================================================================
    # Entropy-based detection tests
    # =========================================================================

    def test_entropy_in_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test entropy detection for confident prediction."""
        np.random.seed(123)
        embedding = np.random.randn(64)
        # High-confidence logits (one dominant class)
        logits = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        result = detector_with_baseline.detect_ood(
            embedding, logits=logits, method=OODMethod.ENTROPY
        )

        assert result.method == OODMethod.ENTROPY
        assert "entropy" in result.details
        # Low entropy = high confidence = likely in-distribution

    def test_entropy_high_uncertainty(self, detector_with_baseline: OODDetector) -> None:
        """Test entropy detection for uncertain prediction."""
        embedding = np.ones(64) * 10
        # Uniform logits = maximum entropy
        logits = np.ones(10)

        result = detector_with_baseline.detect_ood(
            embedding, logits=logits, method=OODMethod.ENTROPY
        )

        # Uniform distribution should have high entropy
        assert result.details["entropy"] > 1.0

    # =========================================================================
    # KDE detection tests
    # =========================================================================

    def test_kde_in_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test KDE detection for in-distribution sample."""
        np.random.seed(123)
        embedding = np.random.randn(64) * 0.5  # Small values, close to training

        result = detector_with_baseline.detect_ood(
            embedding, method=OODMethod.KDE
        )

        assert result.method == OODMethod.KDE
        assert "density" in result.details
        assert result.details["density"] >= 0

    def test_kde_out_of_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test KDE detection for OOD sample."""
        # Far from training distribution
        embedding = np.ones(64) * 100

        result = detector_with_baseline.detect_ood(
            embedding, method=OODMethod.KDE
        )

        # Very low density expected
        assert result.details["density"] < result.details["threshold"]

    # =========================================================================
    # KNN detection tests
    # =========================================================================

    def test_knn_in_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test KNN detection for in-distribution sample."""
        np.random.seed(123)
        embedding = np.random.randn(64)

        result = detector_with_baseline.detect_ood(
            embedding, method=OODMethod.KNN
        )

        assert result.method == OODMethod.KNN
        assert "mean_knn_distance" in result.details
        assert result.details["k"] == detector_with_baseline.baseline.knn_k

    def test_knn_out_of_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test KNN detection for OOD sample."""
        # Far from all reference samples
        embedding = np.ones(64) * 50

        result = detector_with_baseline.detect_ood(
            embedding, method=OODMethod.KNN
        )

        # Large distance to nearest neighbors
        assert result.details["mean_knn_distance"] > 0
        assert result.is_ood is True

    # =========================================================================
    # Ensemble detection tests
    # =========================================================================

    def test_ensemble_combines_methods(self, detector_with_baseline: OODDetector) -> None:
        """Test ensemble combines multiple detection methods."""
        np.random.seed(123)
        embedding = np.random.randn(64)
        logits = np.random.randn(10)

        result = detector_with_baseline.detect_ood(
            embedding, logits=logits, method=OODMethod.ENSEMBLE
        )

        assert result.method == OODMethod.ENSEMBLE
        assert "individual_scores" in result.details
        scores = result.details["individual_scores"]

        # Should have scores from multiple methods
        assert len(scores) > 0
        assert "mahalanobis" in scores
        assert "knn" in scores

    def test_ensemble_in_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test ensemble for clearly in-distribution sample."""
        np.random.seed(42)
        # Use mean of training distribution
        embedding = np.zeros(64)
        logits = np.random.randn(10) + 5  # Reasonably confident

        result = detector_with_baseline.detect_ood(
            embedding, logits=logits, method=OODMethod.ENSEMBLE
        )

        assert result.ood_score < 0.7
        assert result.severity in [OODSeverity.NONE, OODSeverity.LOW, OODSeverity.MEDIUM]

    def test_ensemble_out_of_distribution(self, detector_with_baseline: OODDetector) -> None:
        """Test ensemble for clearly OOD sample."""
        # Extremely far from training
        embedding = np.ones(64) * 100
        logits = np.zeros(10)  # Maximum uncertainty

        result = detector_with_baseline.detect_ood(
            embedding, logits=logits, method=OODMethod.ENSEMBLE
        )

        assert result.is_ood is True
        assert result.ood_score > 0.5

    # =========================================================================
    # Confidence calibration tests
    # =========================================================================

    def test_calibrate_confidence_low_ood(self, detector_with_baseline: OODDetector) -> None:
        """Test calibration reduces confidence minimally for low OOD."""
        raw_confidence = 0.95
        ood_score = 0.1

        calibrated = detector_with_baseline.calibrate_confidence(raw_confidence, ood_score)

        # Should be slightly reduced
        assert calibrated < raw_confidence
        assert calibrated > raw_confidence * 0.9

    def test_calibrate_confidence_high_ood(self, detector_with_baseline: OODDetector) -> None:
        """Test calibration significantly reduces confidence for high OOD."""
        raw_confidence = 0.95
        ood_score = 0.9

        calibrated = detector_with_baseline.calibrate_confidence(raw_confidence, ood_score)

        # Should be significantly reduced
        assert calibrated < raw_confidence * 0.75

    def test_detect_with_confidence_calibration(self, detector_with_baseline: OODDetector) -> None:
        """Test detection returns calibrated confidence."""
        np.random.seed(123)
        embedding = np.random.randn(64)

        result = detector_with_baseline.detect_ood(
            embedding, raw_confidence=0.9
        )

        assert result.raw_confidence == 0.9
        assert result.calibrated_confidence is not None
        assert result.calibrated_confidence <= 0.9

    # =========================================================================
    # Severity classification tests
    # =========================================================================

    def test_severity_none(self, detector: OODDetector) -> None:
        """Test none severity for low score."""
        detector.config.low_score_threshold = 0.3
        severity = detector._score_to_severity(0.2)
        assert severity == OODSeverity.NONE

    def test_severity_low(self, detector: OODDetector) -> None:
        """Test low severity for moderate score."""
        detector.config.low_score_threshold = 0.3
        detector.config.medium_score_threshold = 0.5
        severity = detector._score_to_severity(0.4)
        assert severity == OODSeverity.LOW

    def test_severity_medium(self, detector: OODDetector) -> None:
        """Test medium severity."""
        detector.config.medium_score_threshold = 0.5
        detector.config.high_score_threshold = 0.7
        severity = detector._score_to_severity(0.6)
        assert severity == OODSeverity.MEDIUM

    def test_severity_high(self, detector: OODDetector) -> None:
        """Test high severity."""
        detector.config.high_score_threshold = 0.7
        detector.config.critical_score_threshold = 0.9
        severity = detector._score_to_severity(0.8)
        assert severity == OODSeverity.HIGH

    def test_severity_critical(self, detector: OODDetector) -> None:
        """Test critical severity."""
        detector.config.critical_score_threshold = 0.9
        severity = detector._score_to_severity(0.95)
        assert severity == OODSeverity.CRITICAL

    # =========================================================================
    # Statistics tracking tests
    # =========================================================================

    def test_stats_tracking(self, detector_with_baseline: OODDetector) -> None:
        """Test statistics are tracked correctly."""
        initial_checks = detector_with_baseline.stats["total_checks"]

        # Run a few detections
        for _ in range(5):
            embedding = np.random.randn(64)
            detector_with_baseline.detect_ood(embedding)

        stats = detector_with_baseline.stats
        assert stats["total_checks"] == initial_checks + 5
        assert len(stats["recent_scores"]) == 5

    def test_ood_rate_calculation(self, detector_with_baseline: OODDetector) -> None:
        """Test OOD rate is calculated from recent window."""
        # Reset stats
        detector_with_baseline._stats["recent_scores"] = []
        detector_with_baseline._stats["ood_detected"] = 0

        # Add mix of OOD and non-OOD
        for i in range(10):
            if i < 3:
                # OOD samples
                embedding = np.ones(64) * 100
            else:
                # In-distribution samples
                embedding = np.random.randn(64)
            detector_with_baseline.detect_ood(embedding)

        stats = detector_with_baseline.stats
        # Rate should reflect OOD detections
        assert stats["ood_rate"] >= 0.0
        assert stats["ood_rate"] <= 1.0


class TestOODResult:
    """Test OODResult dataclass."""

    def test_result_to_dict(self) -> None:
        """Test OODResult converts to dictionary correctly."""
        result = OODResult(
            is_ood=True,
            ood_score=0.85,
            severity=OODSeverity.HIGH,
            method=OODMethod.MAHALANOBIS,
            calibrated_confidence=0.7,
            raw_confidence=0.9,
            details={"mahalanobis_distance": 15.5},
            timestamp="2024-01-01T00:00:00",
        )

        d = result.to_dict()

        assert d["is_ood"] is True
        assert d["ood_score"] == 0.85
        assert d["severity"] == "high"
        assert d["method"] == "mahalanobis"
        assert d["calibrated_confidence"] == 0.7
        assert d["raw_confidence"] == 0.9
        assert d["details"]["mahalanobis_distance"] == 15.5


class TestOODConfig:
    """Test OODConfig dataclass."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = OODConfig()

        assert config.mahalanobis_threshold == 10.0
        assert config.energy_threshold == 3.0
        assert config.entropy_threshold == 0.8
        assert config.calibration_alpha == 0.5
        assert "mahalanobis" in config.ensemble_weights

    def test_custom_config(self) -> None:
        """Test custom configuration."""
        config = OODConfig(
            mahalanobis_threshold=5.0,
            energy_threshold=2.0,
            low_score_threshold=0.2,
        )

        assert config.mahalanobis_threshold == 5.0
        assert config.energy_threshold == 2.0
        assert config.low_score_threshold == 0.2


class TestOODBaseline:
    """Test OODBaseline dataclass."""

    def test_empty_baseline(self) -> None:
        """Test empty baseline."""
        baseline = OODBaseline()

        assert baseline.mean is None
        assert baseline.covariance is None
        assert baseline.samples_used == 0

    def test_baseline_with_data(self) -> None:
        """Test baseline with computed data."""
        mean = np.array([1.0, 2.0, 3.0])
        cov = np.eye(3)

        baseline = OODBaseline(
            mean=mean,
            covariance=cov,
            inv_covariance=np.linalg.inv(cov),
            samples_used=100,
            embedding_dim=3,
        )

        assert np.array_equal(baseline.mean, mean)
        assert np.array_equal(baseline.covariance, cov)
        assert baseline.samples_used == 100
        assert baseline.embedding_dim == 3


class TestIntegration:
    """Integration tests for full OOD detection pipeline."""

    def test_full_ood_pipeline(self) -> None:
        """Test complete OOD detection workflow."""
        np.random.seed(42)

        # 1. Create detector
        detector = OODDetector(model_id="integration-test")

        # 2. Build baseline from training data
        train_embeddings = np.random.randn(300, 32)
        train_logits = np.random.randn(300, 5)
        baseline = detector.build_baseline(train_embeddings, train_logits)

        assert baseline.samples_used == 300
        assert baseline.energy_mean is not None

        # 3. Test in-distribution samples
        id_results = []
        for _ in range(20):
            embedding = np.random.randn(32)
            logits = np.random.randn(5)
            result = detector.detect_ood(embedding, logits, raw_confidence=0.9)
            id_results.append(result)

        id_ood_count = sum(1 for r in id_results if r.is_ood)
        id_ood_rate = id_ood_count / len(id_results)
        # Most should be in-distribution
        assert id_ood_rate < 0.5, f"Too many ID samples flagged as OOD: {id_ood_rate}"

        # 4. Test out-of-distribution samples
        ood_results = []
        for _ in range(20):
            embedding = np.ones(32) * 50 + np.random.randn(32)  # Far from N(0,1)
            logits = np.zeros(5)  # Uniform/uncertain
            result = detector.detect_ood(embedding, logits, raw_confidence=0.5)
            ood_results.append(result)

        ood_detected_count = sum(1 for r in ood_results if r.is_ood)
        ood_detection_rate = ood_detected_count / len(ood_results)
        # Most should be detected as OOD
        assert ood_detection_rate > 0.5, f"Too few OOD samples detected: {ood_detection_rate}"

        # 5. Check statistics
        stats = detector.stats
        assert stats["total_checks"] == 40
        assert stats["ood_detected"] > 0

    def test_calculate_ood_score_standalone(self) -> None:
        """Test standalone OOD score calculation."""
        np.random.seed(42)

        detector = OODDetector(model_id="score-test")

        # Build baseline
        train_embeddings = np.random.randn(100, 16)
        detector.build_baseline(train_embeddings)

        # In-distribution sample
        id_embedding = np.random.randn(16)
        id_score = detector.calculate_ood_score(id_embedding)
        assert 0.0 <= id_score <= 1.0

        # OOD sample
        ood_embedding = np.ones(16) * 50
        ood_score = detector.calculate_ood_score(ood_embedding)
        assert ood_score > id_score  # Should be higher for OOD
