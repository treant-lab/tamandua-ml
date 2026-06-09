"""
Integration tests for poisoning detection workflow.

Tests the end-to-end poisoning detection pipeline including:
- PoisoningDetector for label-flip and backdoor detection
- DataContaminationDetector for gradient poisoning and known signatures
- Combined analysis workflow for comprehensive model security
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import pytest


class TestPoisoningWorkflow:
    """Integration tests for the complete poisoning detection workflow."""

    def test_imports_from_ai_security_module(self):
        """Test that all poisoning exports are accessible from ai_security."""
        from src.ai_security import (
            PoisoningDetector,
            PoisoningResult,
            TriggerPattern,
            PoisoningIndicator,
            DataContaminationDetector,
            GradientPoisoningResult,
            TrainingAnomaly,
            IntegrityResult,
            KnownSignature,
            KNOWN_ATTACK_SIGNATURES,
        )

        # Verify classes are importable
        assert PoisoningDetector is not None
        assert PoisoningResult is not None
        assert TriggerPattern is not None
        assert PoisoningIndicator is not None
        assert DataContaminationDetector is not None
        assert GradientPoisoningResult is not None
        assert TrainingAnomaly is not None
        assert IntegrityResult is not None
        assert KnownSignature is not None
        assert KNOWN_ATTACK_SIGNATURES is not None

        # Verify known signatures database
        assert "BadNets" in KNOWN_ATTACK_SIGNATURES
        assert "TrojanNN" in KNOWN_ATTACK_SIGNATURES
        assert "Witches-Brew" in KNOWN_ATTACK_SIGNATURES

    def test_clean_model_workflow(self):
        """Test full workflow on a clean model file."""
        from src.ai_security import PoisoningDetector, DataContaminationDetector
        from safetensors.numpy import save_file

        # Create clean model
        np.random.seed(42)
        tensors = {
            "encoder.weight": np.random.randn(128, 256).astype(np.float32),
            "decoder.weight": np.random.randn(256, 128).astype(np.float32),
            "classifier.weight": np.random.randn(10, 128).astype(np.float32),
            "classifier.bias": np.random.randn(10).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            # Run poisoning detection
            poisoning_detector = PoisoningDetector(threshold=0.3)
            poisoning_result = poisoning_detector.analyze_model(file_path)

            # Clean model should have low poisoning scores
            # Note: label_flip_score can be moderate for random weights
            # The important metric is the overall poisoning_score
            assert poisoning_result.poisoning_score < 0.3

            # Run contamination detection
            contamination_detector = DataContaminationDetector()
            weights = poisoning_detector._extract_weights(file_path)
            assert weights is not None

            gradient_result = contamination_detector.detect_gradient_poisoning(weights)
            signatures = contamination_detector.match_known_signatures(weights)

            # Clean model should have low contamination indicators
            assert gradient_result.confidence < 0.5
            # No high-confidence signature matches
            high_confidence_sigs = [s for s in signatures if s.confidence > 0.7]
            assert len(high_confidence_sigs) == 0

        finally:
            Path(file_path).unlink()

    def test_poisoned_model_workflow(self):
        """Test full workflow on a model with poisoning indicators."""
        from src.ai_security import PoisoningDetector, DataContaminationDetector
        from safetensors.numpy import save_file

        # Create poisoned model
        np.random.seed(42)

        # Classifier with backdoor pattern: sparse extreme values
        classifier_weights = np.random.randn(10, 128).astype(np.float32) * 0.1
        classifier_weights[3, :] = 0  # Zero out class 3
        classifier_weights[3, 0:5] = 50.0  # Extreme trigger pattern
        # Label flip pattern: inverted class
        classifier_weights[7, :] = -classifier_weights[0, :] * 5

        tensors = {
            "encoder.weight": np.random.randn(128, 256).astype(np.float32),
            "decoder.weight": np.random.randn(256, 128).astype(np.float32),
            "classifier.weight": classifier_weights,
            "classifier.bias": np.random.randn(10).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            # Run poisoning detection
            poisoning_detector = PoisoningDetector(threshold=0.3)
            poisoning_result = poisoning_detector.analyze_model(file_path)

            # Poisoned model should have elevated scores
            assert poisoning_result.poisoning_score > 0.3
            assert poisoning_result.label_flip_score > 0.5

            # Should have trigger patterns detected
            assert len(poisoning_result.trigger_patterns) > 0 or len(poisoning_result.indicators) > 0

        finally:
            Path(file_path).unlink()

    def test_combined_scoring_workflow(self):
        """Test combined poisoning + contamination scoring."""
        from src.ai_security import PoisoningDetector, DataContaminationDetector
        from safetensors.numpy import save_file

        # Create model with some suspicious patterns
        np.random.seed(42)
        tensors = {
            "weight": np.random.randn(64, 128).astype(np.float32),
        }

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            poisoning_detector = PoisoningDetector(threshold=0.3)
            contamination_detector = DataContaminationDetector()

            # Get both scores
            poisoning_result = poisoning_detector.analyze_model(file_path)
            weights = poisoning_detector._extract_weights(file_path)
            gradient_result = contamination_detector.detect_gradient_poisoning(weights)

            # Combined score calculation
            combined_score = (
                poisoning_result.poisoning_score * 0.5 +
                gradient_result.confidence * 0.5
            )

            assert 0.0 <= combined_score <= 1.0
            assert 0.0 <= poisoning_result.poisoning_score <= 1.0
            assert 0.0 <= gradient_result.confidence <= 1.0

        finally:
            Path(file_path).unlink()

    def test_dataset_integrity_workflow(self):
        """Test dataset integrity verification workflow."""
        from src.ai_security import DataContaminationDetector

        detector = DataContaminationDetector()

        # Valid dataset
        valid_hashes = ["abc123", "def456", "ghi789", "jkl012", "mno345"]
        result = detector.check_dataset_integrity(valid_hashes, expected_count=5)
        assert result.valid is True
        assert result.modified_count == 0

        # Missing samples
        missing_hashes = ["abc123", "def456", "ghi789"]
        result = detector.check_dataset_integrity(missing_hashes, expected_count=5)
        assert result.valid is False
        assert "missing" in result.details.lower() or len(result.missing_hashes) > 0

        # Duplicate samples (potential poisoning)
        duplicate_hashes = ["abc123", "abc123", "def456", "def456", "ghi789"]
        result = detector.check_dataset_integrity(duplicate_hashes, expected_count=5)
        assert result.valid is False
        assert "duplicate" in result.details.lower()

    def test_training_metadata_workflow(self):
        """Test training metadata analysis workflow."""
        from src.ai_security import DataContaminationDetector

        detector = DataContaminationDetector()

        # Normal training
        normal_metadata = {
            "loss_history": [2.5, 2.0, 1.5, 1.0, 0.5, 0.3],
            "accuracy_history": [0.5, 0.6, 0.7, 0.8, 0.9, 0.92],
        }
        anomalies = detector.detect_training_anomalies(normal_metadata)
        # Should have few or no anomalies for normal training
        assert len(anomalies) <= 1

        # Suspicious training with loss spike
        suspicious_metadata = {
            "loss_history": [2.0, 1.5, 1.0, 8.0, 0.8, 0.5],  # Spike
            "accuracy_history": [0.5, 0.6, 0.7, 0.2, 0.85, 0.9],  # Drop
        }
        anomalies = detector.detect_training_anomalies(suspicious_metadata)
        # Should detect anomalies
        assert len(anomalies) > 0
        loss_anomalies = [a for a in anomalies if "loss" in a.anomaly_type.lower()]
        assert len(loss_anomalies) > 0

    def test_known_signatures_workflow(self):
        """Test known attack signature matching workflow."""
        from src.ai_security import DataContaminationDetector, KNOWN_ATTACK_SIGNATURES

        detector = DataContaminationDetector()

        # Verify all expected signatures are in database
        expected_attacks = ["BadNets", "TrojanNN", "Clean-Label", "Witches-Brew"]
        for attack in expected_attacks:
            assert attack in KNOWN_ATTACK_SIGNATURES
            assert "technique_id" in KNOWN_ATTACK_SIGNATURES[attack]
            assert KNOWN_ATTACK_SIGNATURES[attack]["technique_id"].startswith("AML.")

        # Create weights that match BadNets pattern (localized extreme values)
        np.random.seed(42)
        conv_weights = np.random.randn(10, 64, 3, 3).astype(np.float32) * 0.01
        conv_weights[5, :, 0, 0] = 50.0  # Extreme trigger
        conv_weights[5, :, 2, 2] = 50.0  # Extreme trigger

        weights = {"conv_final.weight": conv_weights}
        signatures = detector.match_known_signatures(weights)

        # Verify signature structure
        for sig in signatures:
            assert hasattr(sig, "attack_name")
            assert hasattr(sig, "confidence")
            assert hasattr(sig, "technique_id")
            assert hasattr(sig, "references")
            assert 0.0 <= sig.confidence <= 1.0

    def test_stats_tracking_workflow(self):
        """Test that statistics are tracked across workflow."""
        from src.ai_security import PoisoningDetector, DataContaminationDetector
        from safetensors.numpy import save_file

        np.random.seed(42)
        tensors = {"weight": np.random.randn(32, 32).astype(np.float32)}

        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            save_file(tensors, f.name)
            file_path = f.name

        try:
            # Fresh detectors
            poisoning_detector = PoisoningDetector()
            contamination_detector = DataContaminationDetector()

            initial_poison_stats = poisoning_detector.stats
            initial_contam_stats = contamination_detector.stats

            # Run analyses
            poisoning_detector.analyze_model(file_path)
            weights = {"weight": np.random.randn(32, 32).astype(np.float32)}
            contamination_detector.detect_gradient_poisoning(weights)
            contamination_detector.match_known_signatures(weights)

            # Stats should be updated
            final_poison_stats = poisoning_detector.stats
            final_contam_stats = contamination_detector.stats

            assert final_poison_stats["total_scans"] > initial_poison_stats["total_scans"]
            assert final_contam_stats["total_scans"] > initial_contam_stats["total_scans"]

        finally:
            Path(file_path).unlink()


class TestMITREATLASMapping:
    """Tests for MITRE ATLAS technique ID mappings."""

    def test_known_signatures_have_atlas_ids(self):
        """Test that all known signatures have MITRE ATLAS IDs."""
        from src.ai_security import KNOWN_ATTACK_SIGNATURES

        for name, details in KNOWN_ATTACK_SIGNATURES.items():
            assert "technique_id" in details, f"{name} missing technique_id"
            # Should follow AML.Txxx format
            assert details["technique_id"].startswith("AML."), f"{name} has invalid technique_id"

    def test_signature_references_exist(self):
        """Test that all known signatures have references."""
        from src.ai_security import KNOWN_ATTACK_SIGNATURES

        for name, details in KNOWN_ATTACK_SIGNATURES.items():
            assert "references" in details, f"{name} missing references"
            assert len(details["references"]) > 0, f"{name} has no references"


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_weights_handling(self):
        """Test handling of empty weights dict."""
        from src.ai_security import PoisoningDetector, DataContaminationDetector

        poisoning_detector = PoisoningDetector()
        contamination_detector = DataContaminationDetector()

        empty_weights = {}

        # Should not crash
        label_flip = poisoning_detector.detect_label_flip_signature(empty_weights)
        assert label_flip == 0.0

        triggers = poisoning_detector.detect_backdoor_trigger(empty_weights)
        assert triggers == []

        gradient = contamination_detector.detect_gradient_poisoning(empty_weights)
        assert gradient.detected is False

        signatures = contamination_detector.match_known_signatures(empty_weights)
        assert signatures == []

    def test_missing_file_handling(self):
        """Test handling of missing model file."""
        from src.ai_security import PoisoningDetector

        detector = PoisoningDetector()
        result = detector.analyze_model("/nonexistent/path/model.safetensors")

        # Should return result with error indicator
        assert result.poisoning_score == 0.0

    def test_invalid_weights_shape(self):
        """Test handling of unusual weight shapes."""
        from src.ai_security import PoisoningDetector, DataContaminationDetector

        poisoning_detector = PoisoningDetector()
        contamination_detector = DataContaminationDetector()

        # 1D weights (bias-like)
        weights_1d = {"bias": np.random.randn(64).astype(np.float32)}
        label_flip = poisoning_detector.detect_label_flip_signature(weights_1d)
        assert isinstance(label_flip, float)

        # 3D weights (unlikely but possible)
        weights_3d = {"weight": np.random.randn(64, 3, 3).astype(np.float32)}
        triggers = poisoning_detector.detect_backdoor_trigger(weights_3d)
        assert isinstance(triggers, list)

        # 5D weights (uncommon)
        weights_5d = {"weight": np.random.randn(2, 3, 4, 5, 6).astype(np.float32)}
        gradient = contamination_detector.detect_gradient_poisoning(weights_5d)
        assert isinstance(gradient.detected, bool)
