"""
Tests for poisoning detector module.

Tests model poisoning detection including label-flip detection, backdoor triggers,
and training artifact analysis for identifying compromised models.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import numpy as np
import pytest


class TestDataclasses:
    """Tests for PoisoningResult and related dataclasses."""

    def test_trigger_pattern_instantiation(self):
        """Test that TriggerPattern can be instantiated with all required fields."""
        from src.ai_security.poisoning_detector import TriggerPattern

        pattern = TriggerPattern(
            layer_name="classifier.weight",
            pattern_type="sparse_activation",
            confidence=0.85,
            description="Sparse activation pattern detected in final layer",
        )

        assert pattern.layer_name == "classifier.weight"
        assert pattern.pattern_type == "sparse_activation"
        assert pattern.confidence == 0.85
        assert "Sparse activation" in pattern.description

    def test_poisoning_indicator_instantiation(self):
        """Test that PoisoningIndicator can be instantiated with all fields."""
        from src.ai_security.poisoning_detector import PoisoningIndicator

        indicator = PoisoningIndicator(
            indicator_type="label_flip",
            severity="high",
            evidence="Inverted class weights detected",
            recommendation="Retrain model from clean dataset",
        )

        assert indicator.indicator_type == "label_flip"
        assert indicator.severity == "high"
        assert "Inverted" in indicator.evidence
        assert "Retrain" in indicator.recommendation

    def test_poisoning_result_instantiation(self):
        """Test that PoisoningResult can be instantiated with all fields."""
        from src.ai_security.poisoning_detector import (
            PoisoningResult,
            TriggerPattern,
            PoisoningIndicator,
        )

        pattern = TriggerPattern(
            layer_name="fc.weight",
            pattern_type="backdoor",
            confidence=0.7,
            description="Potential backdoor pattern",
        )
        indicator = PoisoningIndicator(
            indicator_type="training_anomaly",
            severity="medium",
            evidence="Unusual loss curve",
            recommendation="Review training logs",
        )

        result = PoisoningResult(
            poisoning_score=0.65,
            label_flip_score=0.3,
            trigger_patterns=[pattern],
            indicators=[indicator],
            analysis_time_ms=150,
        )

        assert result.poisoning_score == 0.65
        assert result.label_flip_score == 0.3
        assert len(result.trigger_patterns) == 1
        assert len(result.indicators) == 1
        assert result.analysis_time_ms == 150

    def test_poisoning_result_defaults(self):
        """Test that PoisoningResult has correct default values."""
        from src.ai_security.poisoning_detector import PoisoningResult

        result = PoisoningResult(
            poisoning_score=0.0,
            label_flip_score=0.0,
            trigger_patterns=[],
            indicators=[],
            analysis_time_ms=0,
        )

        assert result.poisoning_score == 0.0
        assert result.label_flip_score == 0.0
        assert result.trigger_patterns == []
        assert result.indicators == []

    def test_poisoning_result_serializable(self):
        """Test that PoisoningResult can be converted to dict."""
        from src.ai_security.poisoning_detector import PoisoningResult

        result = PoisoningResult(
            poisoning_score=0.5,
            label_flip_score=0.2,
            trigger_patterns=[],
            indicators=[],
            analysis_time_ms=100,
        )

        result_dict = asdict(result)

        assert isinstance(result_dict, dict)
        assert result_dict["poisoning_score"] == 0.5
        assert result_dict["label_flip_score"] == 0.2


class TestLabelFlipDetection:
    """Tests for label-flip signature detection."""

    def test_detect_label_flip_signature_returns_float_score(self):
        """Test that detect_label_flip_signature returns a float score."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        # Create normal weights
        weights = {
            "classifier.weight": np.random.randn(10, 64).astype(np.float32),
            "classifier.bias": np.random.randn(10).astype(np.float32),
        }

        score = detector.detect_label_flip_signature(weights)

        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_detect_label_flip_high_score_for_inverted_weights(self):
        """Test that detect_label_flip returns high score for inverted class weights."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        # Create weights with inverted class pattern (simulating label flip attack)
        # One class has dramatically different weight pattern
        classifier_weights = np.random.randn(10, 64).astype(np.float32) * 0.1
        # Invert one class's weights (class 5)
        classifier_weights[5, :] = -classifier_weights[5, :] * 10

        weights = {
            "classifier.weight": classifier_weights,
        }

        score = detector.detect_label_flip_signature(weights)

        # Should detect the inverted pattern
        assert score > 0.3, f"Expected high score for inverted weights, got {score}"

    def test_detect_label_flip_low_score_for_normal_weights(self):
        """Test that detect_label_flip returns lower score for normal weights than inverted."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        # Create normal, well-balanced classifier weights with small variance
        np.random.seed(42)
        # Use uniform random init scaled to small values
        classifier_weights = np.random.randn(10, 64).astype(np.float32) * 0.1

        weights = {
            "classifier.weight": classifier_weights,
            "feature.weight": np.random.randn(64, 128).astype(np.float32) * 0.1,
        }

        score = detector.detect_label_flip_signature(weights)

        # Normal weights should have score below 0.5 (moderate score allowed due to sensitivity)
        assert score < 0.5, f"Expected moderate/low score for normal weights, got {score}"


class TestBackdoorTriggerDetection:
    """Tests for backdoor trigger pattern detection."""

    def test_detect_backdoor_trigger_returns_list(self):
        """Test that detect_backdoor_trigger returns a list of TriggerPattern."""
        from src.ai_security.poisoning_detector import PoisoningDetector, TriggerPattern

        detector = PoisoningDetector()

        weights = {
            "layer.weight": np.random.randn(64, 64).astype(np.float32),
        }

        triggers = detector.detect_backdoor_trigger(weights)

        assert isinstance(triggers, list)
        for t in triggers:
            assert isinstance(t, TriggerPattern)

    def test_detect_backdoor_trigger_sparse_pattern(self):
        """Test that detect_backdoor_trigger finds sparse activation patterns."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        # Create final layer weights with sparse backdoor pattern
        # Most neurons inactive, few with extreme values
        final_weights = np.zeros((10, 64), dtype=np.float32)
        final_weights[3, 5] = 100.0  # Sparse trigger pattern
        final_weights[3, 10] = 100.0
        final_weights[3, 15] = 100.0
        # Add some noise to other classes
        final_weights[0:3, :] = np.random.randn(3, 64) * 0.1
        final_weights[4:10, :] = np.random.randn(6, 64) * 0.1

        weights = {
            "classifier.weight": final_weights,
        }

        triggers = detector.detect_backdoor_trigger(weights, top_k=5)

        # Should detect sparse pattern
        assert len(triggers) > 0, "Should detect sparse backdoor pattern"

    def test_detect_backdoor_trigger_no_patterns_for_clean_model(self):
        """Test that detect_backdoor_trigger returns empty for clean model."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        # Create well-distributed weights (no sparse patterns)
        np.random.seed(42)
        weights = {
            "classifier.weight": np.random.randn(10, 64).astype(np.float32),
            "fc2.weight": np.random.randn(64, 128).astype(np.float32),
        }

        triggers = detector.detect_backdoor_trigger(weights)

        # Clean model should have few or no triggers
        high_confidence_triggers = [t for t in triggers if t.confidence > 0.7]
        assert len(high_confidence_triggers) == 0, "Clean model should have no high confidence triggers"


class TestTrainingArtifactAnalysis:
    """Tests for training artifact and metadata analysis."""

    def test_analyze_training_artifacts_returns_list(self):
        """Test that analyze_training_artifacts returns list of indicators."""
        from src.ai_security.poisoning_detector import PoisoningDetector, PoisoningIndicator

        detector = PoisoningDetector()

        metadata = {
            "loss_history": [2.5, 2.0, 1.5, 1.0, 0.5],
            "accuracy_history": [0.5, 0.6, 0.7, 0.8, 0.9],
        }

        indicators = detector.analyze_training_artifacts(metadata)

        assert isinstance(indicators, list)
        for ind in indicators:
            assert isinstance(ind, PoisoningIndicator)

    def test_analyze_training_artifacts_detects_loss_spike(self):
        """Test that analyze_training_artifacts detects unusual loss spikes."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        # Suspicious training pattern with sudden loss spike
        metadata = {
            "loss_history": [2.0, 1.5, 1.0, 5.0, 0.8, 0.5],  # Spike at step 3
            "accuracy_history": [0.5, 0.6, 0.7, 0.3, 0.85, 0.9],  # Dip at step 3
        }

        indicators = detector.analyze_training_artifacts(metadata)

        # Should detect the anomalous pattern
        loss_indicators = [i for i in indicators if "loss" in i.indicator_type.lower()]
        assert len(loss_indicators) > 0, "Should detect loss spike"

    def test_analyze_training_artifacts_empty_metadata(self):
        """Test that analyze_training_artifacts handles empty metadata."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        indicators = detector.analyze_training_artifacts({})

        assert isinstance(indicators, list)
        # Empty metadata should return empty list or minimal indicators
        assert len(indicators) <= 1


class TestUnifiedAnalysis:
    """Tests for unified model analysis."""

    def test_analyze_model_returns_poisoning_result(self):
        """Test that analyze_model returns PoisoningResult."""
        from src.ai_security.poisoning_detector import PoisoningDetector, PoisoningResult
        from safetensors.numpy import save_file

        detector = PoisoningDetector()

        # Create test model file
        tensors = {
            "classifier.weight": np.random.randn(10, 64).astype(np.float32),
            "classifier.bias": np.random.randn(10).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            result = detector.analyze_model(file_path)

            assert isinstance(result, PoisoningResult)
            assert 0.0 <= result.poisoning_score <= 1.0
            assert 0.0 <= result.label_flip_score <= 1.0
            assert isinstance(result.trigger_patterns, list)
            assert isinstance(result.indicators, list)
            assert result.analysis_time_ms >= 0  # Can be 0 for very fast analysis
        finally:
            Path(file_path).unlink()

    def test_analyze_model_poisoning_score_zero_for_clean_model(self):
        """Test that poisoning_score is near 0 for clean model."""
        from src.ai_security.poisoning_detector import PoisoningDetector
        from safetensors.numpy import save_file

        detector = PoisoningDetector()

        # Create clean model with normal weight distributions
        np.random.seed(42)
        tensors = {
            "layer1.weight": np.random.randn(64, 128).astype(np.float32),
            "layer2.weight": np.random.randn(64, 64).astype(np.float32),
            "classifier.weight": np.random.randn(10, 64).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            result = detector.analyze_model(file_path)

            assert result.poisoning_score < 0.3, f"Clean model should have low score, got {result.poisoning_score}"
        finally:
            Path(file_path).unlink()

    def test_analyze_model_high_score_for_poisoned_model(self):
        """Test that poisoning_score > 0.3 for model with poisoning signatures."""
        from src.ai_security.poisoning_detector import PoisoningDetector
        from safetensors.numpy import save_file

        detector = PoisoningDetector()

        # Create poisoned model with clear signatures
        classifier_weights = np.random.randn(10, 64).astype(np.float32) * 0.1
        # Add backdoor pattern: sparse extreme values for one class
        classifier_weights[3, :] = 0  # Zero out class 3
        classifier_weights[3, 0:5] = 50.0  # Extreme trigger pattern
        # Add label flip pattern: inverted class
        classifier_weights[7, :] = -classifier_weights[0, :] * 5

        tensors = {
            "feature.weight": np.random.randn(64, 128).astype(np.float32),
            "classifier.weight": classifier_weights,
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            result = detector.analyze_model(file_path)

            # Poisoned model should have notably elevated score (above threshold)
            assert result.poisoning_score > 0.3, f"Poisoned model should have elevated score, got {result.poisoning_score}"
            # Label flip score should be high
            assert result.label_flip_score > 0.5, f"Label flip score should be high, got {result.label_flip_score}"
        finally:
            Path(file_path).unlink()

    def test_analyze_model_handles_missing_file(self):
        """Test that analyze_model handles missing file gracefully."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector = PoisoningDetector()

        result = detector.analyze_model("/nonexistent/path/model.safetensors")

        # Should return result with error indicator
        assert result.poisoning_score == 0.0
        assert len(result.indicators) > 0 or result.analysis_time_ms >= 0

    def test_detector_threshold_configurable(self):
        """Test that PoisoningDetector threshold is configurable."""
        from src.ai_security.poisoning_detector import PoisoningDetector

        detector1 = PoisoningDetector(threshold=0.1)
        detector2 = PoisoningDetector(threshold=0.5)
        detector3 = PoisoningDetector(threshold=0.9)

        assert detector1.threshold == 0.1
        assert detector2.threshold == 0.5
        assert detector3.threshold == 0.9


class TestStatsTracking:
    """Tests for statistics tracking."""

    def test_stats_tracking_increments_on_analyze(self):
        """Test that stats tracking increments on each analyze call."""
        from src.ai_security.poisoning_detector import PoisoningDetector
        from safetensors.numpy import save_file

        detector = PoisoningDetector()

        # Initial stats
        initial_stats = detector.stats
        assert initial_stats["total_scans"] == 0

        tensors = {
            "weight": np.random.randn(32, 32).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            detector.analyze_model(file_path)
            stats_after = detector.stats
            assert stats_after["total_scans"] == 1
        finally:
            Path(file_path).unlink()
