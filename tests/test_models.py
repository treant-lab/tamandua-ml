"""
Tests for model components.

Covers:
- EnsemblePredictor (all strategies)
- ModelAdapter
- ModelPredictionResult / EnsemblePredictionResult dataclasses
- VGG19Encoder forward pass
- SimilaritySpace computations
- MarkerSet initialization, save/load
- ByteTransformerConfig presets
- ByteTokenizer
- ByteTransformerModel forward pass
"""

import os
import pickle
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from src.models.ensemble import (
    EnsemblePredictor,
    EnsemblePredictionResult,
    ModelAdapter,
    ModelPredictionResult,
)
from src.models.malware_smell.s_space import SimilaritySpace
from src.models.malware_smell.markers import MarkerSet
from src.models.malware_smell.encoder import VGG19Encoder
from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.tokenizer import ByteTokenizer
from src.models.byte_transformer.model import ByteTransformerModel


# ===========================================================================
# EnsemblePredictor
# ===========================================================================


def _make_mock_smell(prediction="malicious", confidence=0.9):
    """Helper: create a mock SMELL model returning a fixed result."""
    m = MagicMock()
    m.predict.return_value = {
        "prediction": prediction,
        "confidence": confidence,
        "s_space_distance": 0.3,
        "similarity_score": 0.35,
        "dissimilarity_score": 0.65,
        "malware_family": "trojan" if prediction == "malicious" else None,
        "similar_samples": [],
    }
    return m


def _make_mock_transformer(prediction="malicious", confidence=0.85):
    """Helper: create a mock transformer model returning a fixed result."""
    m = MagicMock()
    m.predict.return_value = {
        "prediction": prediction,
        "confidence": confidence,
        "label": 1 if prediction == "malicious" else 0,
        "per_window_scores": [],
    }
    return m


class TestEnsembleInit:
    """Tests for EnsemblePredictor initialization."""

    def test_valid_strategies(self):
        """All documented strategies should be accepted."""
        for strategy in ("weighted_average", "max_confidence", "voting", "stacking", "cascading"):
            ep = EnsemblePredictor(
                models={"smell": _make_mock_smell()},
                strategy=strategy,
            )
            assert ep.strategy == strategy

    def test_invalid_strategy_raises(self):
        """An invalid strategy should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid strategy"):
            EnsemblePredictor(
                models={"smell": _make_mock_smell()},
                strategy="nonexistent",
            )

    def test_available_models_property(self):
        """available_models should list the names of registered models."""
        ep = EnsemblePredictor(
            models={"smell": _make_mock_smell(), "transformer": _make_mock_transformer()},
            strategy="weighted_average",
        )
        assert set(ep.available_models) == {"smell", "transformer"}

    def test_model_count(self):
        """model_count should reflect the number of registered models."""
        ep = EnsemblePredictor(models={"smell": _make_mock_smell()}, strategy="weighted_average")
        assert ep.model_count == 1

    def test_default_weights(self):
        """Default weights should be smell=0.4, transformer=0.6."""
        ep = EnsemblePredictor(
            models={"smell": _make_mock_smell()},
            strategy="weighted_average",
        )
        assert ep.weights == {"smell": 0.4, "transformer": 0.6}

    def test_custom_weights(self):
        """Custom weights should be stored correctly."""
        ep = EnsemblePredictor(
            models={"smell": _make_mock_smell()},
            strategy="weighted_average",
            weights={"smell": 0.7, "transformer": 0.3},
        )
        assert ep.weights["smell"] == 0.7
        assert ep.weights["transformer"] == 0.3


class TestEnsembleNoModels:
    """Tests for ensemble with no models loaded."""

    def test_predict_returns_unknown(self):
        """Prediction with no models should return 'unknown'."""
        ep = EnsemblePredictor(models={}, strategy="weighted_average")
        result = ep.predict(b"\x00" * 100)

        assert result.prediction == "unknown"
        assert result.confidence == 0.0
        assert result.models == []

    def test_predict_batch_empty(self):
        """Batch predict with no models should return list of unknowns."""
        ep = EnsemblePredictor(models={}, strategy="weighted_average")
        results = ep.predict_batch([b"\x00" * 100])
        assert len(results) == 1
        assert results[0].prediction == "unknown"


class TestEnsembleSingleModel:
    """Tests for ensemble with only one model."""

    def test_single_model_fallback(self):
        """With one model, strategy should be 'single_model'."""
        ep = EnsemblePredictor(
            models={"smell": _make_mock_smell(prediction="malicious", confidence=0.9)},
            strategy="weighted_average",
        )
        result = ep.predict(b"\x00" * 100)

        assert result.strategy == "single_model"
        assert result.prediction == "malicious"
        assert result.confidence == 0.9
        assert result.agreement is True
        assert len(result.models) == 1


class TestEnsembleWeightedAverage:
    """Tests for the weighted_average strategy."""

    def test_agreement_both_malicious(self):
        """Both models predicting malicious should yield malicious."""
        ep = EnsemblePredictor(
            models={
                "smell": _make_mock_smell("malicious", 0.9),
                "transformer": _make_mock_transformer("malicious", 0.85),
            },
            strategy="weighted_average",
        )
        result = ep.predict(b"\x00" * 100)

        assert result.prediction == "malicious"
        assert result.agreement is True
        assert 0.0 <= result.confidence <= 1.0

    def test_agreement_both_benign(self):
        """Both models predicting benign should yield benign."""
        ep = EnsemblePredictor(
            models={
                "smell": _make_mock_smell("benign", 0.9),
                "transformer": _make_mock_transformer("benign", 0.85),
            },
            strategy="weighted_average",
        )
        result = ep.predict(b"\x00" * 100)

        assert result.prediction == "benign"
        assert result.agreement is True

    def test_disagreement_flagged(self):
        """When models disagree, agreement should be False."""
        ep = EnsemblePredictor(
            models={
                "smell": _make_mock_smell("malicious", 0.9),
                "transformer": _make_mock_transformer("benign", 0.8),
            },
            strategy="weighted_average",
        )
        result = ep.predict(b"\x00" * 100)

        assert result.agreement is False


class TestEnsembleMaxConfidence:
    """Tests for the max_confidence strategy."""

    def test_picks_higher_confidence(self):
        """Should pick the prediction with higher confidence."""
        ep = EnsemblePredictor(
            models={
                "smell": _make_mock_smell("benign", 0.6),
                "transformer": _make_mock_transformer("malicious", 0.95),
            },
            strategy="max_confidence",
        )
        result = ep.predict(b"\x00" * 100)

        assert result.strategy == "max_confidence"
        assert result.prediction == "malicious"
        assert result.confidence == 0.95


class TestEnsembleVoting:
    """Tests for the voting strategy."""

    def test_majority_vote(self):
        """Majority vote should select the most-voted prediction."""
        ep = EnsemblePredictor(
            models={
                "smell": _make_mock_smell("malicious", 0.7),
                "transformer": _make_mock_transformer("malicious", 0.8),
            },
            strategy="voting",
        )
        result = ep.predict(b"\x00" * 100)

        assert result.strategy == "voting"
        assert result.prediction == "malicious"
        assert result.agreement is True


class TestEnsembleCascading:
    """Tests for the cascading strategy."""

    def test_fast_model_confident_no_slow(self):
        """If SMELL is confident, transformer should NOT be called."""
        smell_mock = _make_mock_smell("malicious", 0.95)
        transformer_mock = _make_mock_transformer("malicious", 0.9)

        ep = EnsemblePredictor(
            models={"smell": smell_mock, "transformer": transformer_mock},
            strategy="cascading",
            cascade_uncertainty_low=0.3,
            cascade_uncertainty_high=0.7,
        )
        result = ep.predict(b"\x00" * 100)

        assert "cascading" in result.strategy
        # Transformer should not be called since SMELL confidence 0.95 > 0.7
        transformer_mock.predict.assert_not_called()

    def test_fast_model_uncertain_invokes_slow(self):
        """If SMELL is uncertain, transformer should be invoked."""
        smell_mock = _make_mock_smell("benign", 0.5)
        transformer_mock = _make_mock_transformer("malicious", 0.85)

        ep = EnsemblePredictor(
            models={"smell": smell_mock, "transformer": transformer_mock},
            strategy="cascading",
            cascade_uncertainty_low=0.3,
            cascade_uncertainty_high=0.7,
        )
        result = ep.predict(b"\x00" * 100)

        # Both models should be called
        smell_mock.predict.assert_called_once()
        transformer_mock.predict.assert_called_once()
        assert result.strategy == "cascading_both"


class TestEnsembleStacking:
    """Tests for the stacking strategy."""

    def test_stacking_uncalibrated_fallback(self):
        """Before calibration, stacking should fall back to weighted_average."""
        ep = EnsemblePredictor(
            models={
                "smell": _make_mock_smell("malicious", 0.9),
                "transformer": _make_mock_transformer("malicious", 0.85),
            },
            strategy="stacking",
        )
        result = ep.predict(b"\x00" * 100)

        assert result.strategy == "stacking_uncalibrated"

    def test_calibrate_sets_stacking_weights(self):
        """After calibration with enough data, stacking weights should be set."""
        ep = EnsemblePredictor(
            models={
                "smell": _make_mock_smell("malicious", 0.9),
                "transformer": _make_mock_transformer("malicious", 0.85),
            },
            strategy="stacking",
        )

        # Create a validation set with 20 samples
        validation_set = [
            {"raw_bytes": b"\x00" * 100, "label": "malicious"}
            for _ in range(10)
        ] + [
            {"raw_bytes": b"\xff" * 100, "label": "benign"}
            for _ in range(10)
        ]

        result = ep.calibrate(validation_set)

        assert result["status"] == "completed"
        assert result["validation_samples"] == 20
        assert ep._stacking_weights is not None

    def test_calibrate_empty_validation_set(self):
        """Calibrate with empty set should return skipped status."""
        ep = EnsemblePredictor(
            models={"smell": _make_mock_smell()},
            strategy="stacking",
        )
        result = ep.calibrate([])
        assert result["status"] == "skipped"


class TestEnsembleTemperatureScaling:
    """Tests for the temperature scaling helper."""

    def test_temperature_1_is_identity(self):
        """Temperature 1.0 should not change the probability significantly."""
        result = EnsemblePredictor._apply_temperature(0.7, 1.0)
        assert abs(result - 0.7) < 0.01

    def test_high_temperature_reduces_confidence(self):
        """High temperature should push probability toward 0.5."""
        high = EnsemblePredictor._apply_temperature(0.9, 3.0)
        assert high < 0.9

    def test_low_temperature_increases_confidence(self):
        """Low temperature should push probability away from 0.5."""
        low = EnsemblePredictor._apply_temperature(0.7, 0.5)
        assert low > 0.7

    def test_zero_temperature_returns_prob(self):
        """Zero temperature should return the input probability unchanged."""
        assert EnsemblePredictor._apply_temperature(0.7, 0.0) == 0.7


class TestModelAdapter:
    """Tests for the ModelAdapter wrapper."""

    def test_smell_adapter(self):
        """Adapter should normalize SMELL output to ModelPredictionResult."""
        mock = _make_mock_smell("malicious", 0.9)
        adapter = ModelAdapter("smell", mock, model_type="smell")

        result = adapter.predict(b"\x00" * 100)

        assert isinstance(result, ModelPredictionResult)
        assert result.model_name == "smell"
        assert result.prediction == "malicious"
        assert result.confidence == 0.9
        assert result.latency_ms > 0

    def test_transformer_adapter(self):
        """Adapter should normalize transformer output to ModelPredictionResult."""
        mock = _make_mock_transformer("benign", 0.8)
        adapter = ModelAdapter("transformer", mock, model_type="transformer")

        result = adapter.predict(b"\x00" * 100)

        assert isinstance(result, ModelPredictionResult)
        assert result.model_name == "transformer"
        assert result.prediction == "benign"
        assert result.confidence == 0.8

    def test_unknown_model_type_raises(self):
        """Unknown model type should raise ValueError."""
        adapter = ModelAdapter("unknown", MagicMock(), model_type="unknown")
        with pytest.raises(ValueError, match="Unknown model type"):
            adapter.predict(b"\x00" * 100)

    def test_latency_ema_updates(self):
        """Average latency EMA should update after predictions."""
        mock = _make_mock_smell()
        adapter = ModelAdapter("smell", mock, model_type="smell")

        assert adapter.avg_latency_ms == 0.0
        adapter.predict(b"\x00" * 100)
        assert adapter.avg_latency_ms > 0.0


# ===========================================================================
# SimilaritySpace
# ===========================================================================


class TestSimilaritySpace:
    """Tests for the S-Space implementation."""

    def test_s_vector_identical_is_zero(self):
        """S-vector of identical latent vectors should be all zeros."""
        ss = SimilaritySpace(latent_dim=8)
        z = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        s = ss.compute_s_vector(z, z)
        np.testing.assert_array_equal(s, np.zeros(8))

    def test_s_vector_absolute_difference(self):
        """S-vector should be |z1 - z2|."""
        ss = SimilaritySpace(latent_dim=4)
        z1 = np.array([1.0, 5.0, 3.0, 0.0])
        z2 = np.array([3.0, 2.0, 3.0, 1.0])
        s = ss.compute_s_vector(z1, z2)
        np.testing.assert_array_almost_equal(s, np.array([2.0, 3.0, 0.0, 1.0]))

    def test_s_vector_torch(self):
        """Torch version should give same result as numpy version."""
        ss = SimilaritySpace(latent_dim=4)
        z1_np = np.array([[1.0, 5.0, 3.0, 0.0]])
        z2_np = np.array([[3.0, 2.0, 3.0, 1.0]])

        s_np = ss.compute_s_vector(z1_np, z2_np)
        s_torch = ss.compute_s_vector_torch(
            torch.tensor(z1_np, dtype=torch.float32),
            torch.tensor(z2_np, dtype=torch.float32),
        ).numpy()

        np.testing.assert_array_almost_equal(s_np, s_torch)

    def test_cauchy_similarity_at_marker(self):
        """Cauchy similarity should be 1.0 when s_vector equals the marker."""
        ss = SimilaritySpace(latent_dim=4)
        marker = np.array([1.0, 2.0, 3.0, 4.0])
        score = ss.cauchy_similarity(marker, marker)
        assert score == pytest.approx(1.0)

    def test_cauchy_similarity_decreases_with_distance(self):
        """Cauchy similarity should decrease as distance increases."""
        ss = SimilaritySpace(latent_dim=4)
        marker = np.zeros(4)

        close = ss.cauchy_similarity(np.array([0.1, 0.1, 0.1, 0.1]), marker)
        far = ss.cauchy_similarity(np.array([10.0, 10.0, 10.0, 10.0]), marker)

        assert close > far

    def test_similarity_scores_sum_to_one(self):
        """Normalized similarity + dissimilarity scores should sum to 1."""
        ss = SimilaritySpace(latent_dim=4)
        s_vec = np.array([0.5, 0.5, 0.5, 0.5])
        sim_markers = np.random.randn(3, 4).astype(np.float32)
        dissim_markers = np.random.randn(2, 4).astype(np.float32)

        q_plus, q_minus = ss.compute_similarity_scores(s_vec, sim_markers, dissim_markers)

        assert q_plus + q_minus == pytest.approx(1.0)
        assert q_plus >= 0.0
        assert q_minus >= 0.0


# ===========================================================================
# MarkerSet
# ===========================================================================


class TestMarkerSet:
    """Tests for the MarkerSet class."""

    def test_initialize_random_shapes(self):
        """Random initialization should produce markers with correct shapes."""
        ms = MarkerSet(latent_dim=32, num_similarity=3, num_dissimilarity=2)
        ms.initialize_random()

        assert ms.similarity_markers.shape == (3, 32)
        assert ms.dissimilarity_markers.shape == (2, 32)

    def test_initialize_random_normalized(self):
        """Randomly initialized markers should be L2 normalized."""
        ms = MarkerSet(latent_dim=16, num_similarity=2, num_dissimilarity=2)
        ms.initialize_random()

        for marker in ms.similarity_markers:
            np.testing.assert_almost_equal(np.linalg.norm(marker), 1.0, decimal=5)
        for marker in ms.dissimilarity_markers:
            np.testing.assert_almost_equal(np.linalg.norm(marker), 1.0, decimal=5)

    def test_initialize_random_deterministic(self):
        """Same seed should produce the same markers."""
        ms1 = MarkerSet(latent_dim=8, num_similarity=2, num_dissimilarity=1)
        ms1.initialize_random(seed=123)

        ms2 = MarkerSet(latent_dim=8, num_similarity=2, num_dissimilarity=1)
        ms2.initialize_random(seed=123)

        np.testing.assert_array_equal(ms1.similarity_markers, ms2.similarity_markers)
        np.testing.assert_array_equal(ms1.dissimilarity_markers, ms2.dissimilarity_markers)

    def test_save_and_load(self, tmp_model_dir):
        """Saving and loading should round-trip correctly."""
        ms = MarkerSet(latent_dim=16, num_similarity=3, num_dissimilarity=2)
        ms.initialize_random(seed=99)

        path = Path(tmp_model_dir) / "markers.pkl"
        ms.save(path)

        ms2 = MarkerSet()
        ms2.load(path)

        assert ms2.latent_dim == 16
        assert ms2.num_similarity == 3
        assert ms2.num_dissimilarity == 2
        np.testing.assert_array_equal(ms.similarity_markers, ms2.similarity_markers)
        np.testing.assert_array_equal(ms.dissimilarity_markers, ms2.dissimilarity_markers)

    def test_get_all_markers(self):
        """get_all_markers should stack sim and dissim markers."""
        ms = MarkerSet(latent_dim=8, num_similarity=2, num_dissimilarity=1)
        ms.initialize_random()

        all_markers = ms.get_all_markers()
        assert all_markers.shape == (3, 8)

    def test_get_marker_labels(self):
        """get_marker_labels should return correct label array."""
        ms = MarkerSet(latent_dim=4, num_similarity=3, num_dissimilarity=2)
        ms.initialize_random()

        labels = ms.get_marker_labels()
        expected = np.array([0, 0, 0, 1, 1])
        np.testing.assert_array_equal(labels, expected)


# ===========================================================================
# VGG19Encoder
# ===========================================================================


class TestVGG19Encoder:
    """Tests for the VGG-19 encoder."""

    @pytest.mark.slow
    def test_forward_pass_shape(self):
        """Encoder should produce [B, latent_dim] output."""
        encoder = VGG19Encoder(latent_dim=128, pretrained=False)
        encoder.eval()

        x = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            output = encoder(x)

        assert output.shape == (2, 128)

    @pytest.mark.slow
    def test_output_is_l2_normalized(self):
        """Encoder output should be L2-normalized."""
        encoder = VGG19Encoder(latent_dim=64, pretrained=False)
        encoder.eval()

        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            output = encoder(x)

        norm = torch.norm(output, p=2, dim=1)
        assert norm.item() == pytest.approx(1.0, abs=1e-5)

    @pytest.mark.slow
    def test_different_input_sizes(self):
        """Encoder should handle different input sizes via AdaptiveAvgPool2d."""
        encoder = VGG19Encoder(latent_dim=64, pretrained=False)
        encoder.eval()

        for size in [32, 64, 128]:
            x = torch.randn(1, 3, size, size)
            with torch.no_grad():
                output = encoder(x)
            assert output.shape == (1, 64)


# ===========================================================================
# ByteTransformerConfig
# ===========================================================================


class TestByteTransformerConfig:
    """Tests for ByteTransformerConfig presets."""

    def test_small_preset(self):
        """Small preset should have d_model=256, n_layers=4."""
        cfg = ByteTransformerConfig.small()
        assert cfg.d_model == 256
        assert cfg.n_heads == 4
        assert cfg.n_layers == 4
        assert cfg.d_ff == 1024
        assert cfg.variant == "small"
        assert cfg.name == "small"

    def test_base_preset(self):
        """Base preset should have d_model=512, n_layers=6."""
        cfg = ByteTransformerConfig.base()
        assert cfg.d_model == 512
        assert cfg.n_heads == 8
        assert cfg.n_layers == 6
        assert cfg.d_ff == 2048
        assert cfg.variant == "base"

    def test_vocab_size(self):
        """Vocab size should be 259 (256 bytes + CLS + PAD + MASK)."""
        cfg = ByteTransformerConfig()
        assert cfg.vocab_size == 259
        assert cfg.cls_token_id == 256
        assert cfg.pad_token_id == 257
        assert cfg.mask_token_id == 258

    def test_name_property_custom(self):
        """Custom config without variant should report 'custom'."""
        cfg = ByteTransformerConfig(d_model=384)
        assert cfg.name == "custom"


# ===========================================================================
# ByteTokenizer
# ===========================================================================


class TestByteTokenizer:
    """Tests for the byte-level tokenizer."""

    def test_tokenize_basic(self):
        """Tokenize should produce input_ids and attention_mask."""
        tokenizer = ByteTokenizer()
        result = tokenizer.tokenize(b"\x00\x01\x02")

        assert "input_ids" in result
        assert "attention_mask" in result
        assert result["input_ids"].dtype == np.int64
        assert len(result["input_ids"]) == 512  # default max_seq_len

    def test_tokenize_cls_prepended(self):
        """First token should be CLS (256)."""
        tokenizer = ByteTokenizer()
        result = tokenizer.tokenize(b"\xaa\xbb")

        assert result["input_ids"][0] == 256  # CLS

    def test_tokenize_byte_values_preserved(self):
        """Byte values should be preserved in input_ids."""
        tokenizer = ByteTokenizer()
        result = tokenizer.tokenize(b"\x00\x01\xff")

        assert result["input_ids"][1] == 0
        assert result["input_ids"][2] == 1
        assert result["input_ids"][3] == 255

    def test_tokenize_padding(self):
        """Short inputs should be padded with PAD token (257)."""
        tokenizer = ByteTokenizer()
        result = tokenizer.tokenize(b"\x00\x01", max_length=10)

        # [CLS] + 2 bytes = 3 real tokens, rest should be PAD
        assert result["input_ids"][3] == 257  # PAD
        assert result["attention_mask"][0] == 1
        assert result["attention_mask"][2] == 1
        assert result["attention_mask"][3] == 0

    def test_tokenize_truncation(self):
        """Long inputs should be truncated to max_length - 1 (for CLS)."""
        tokenizer = ByteTokenizer()
        long_data = bytes(range(256)) * 10  # 2560 bytes
        result = tokenizer.tokenize(long_data, max_length=100)

        assert len(result["input_ids"]) == 100

    def test_sliding_window_short_file(self):
        """Short file should produce a single window."""
        tokenizer = ByteTokenizer()
        windows = tokenizer.tokenize_sliding_window(b"\x00" * 10)

        assert len(windows) == 1

    def test_sliding_window_long_file(self):
        """Long file should produce multiple windows."""
        tokenizer = ByteTokenizer()
        long_data = b"\x00" * 2000
        windows = tokenizer.tokenize_sliding_window(long_data)

        assert len(windows) > 1

    def test_sliding_window_empty(self):
        """Empty input should produce one padded window."""
        tokenizer = ByteTokenizer()
        windows = tokenizer.tokenize_sliding_window(b"")

        assert len(windows) == 1

    def test_mlm_mask_preserves_length(self):
        """MLM masking should not change the sequence length."""
        tokenizer = ByteTokenizer()
        tokenized = tokenizer.tokenize(b"\x00" * 50, max_length=60)
        masked = tokenizer.apply_mlm_mask(
            tokenized["input_ids"],
            tokenized["attention_mask"],
        )

        assert len(masked["input_ids"]) == 60
        assert len(masked["attention_mask"]) == 60
        assert len(masked["mlm_labels"]) == 60

    def test_mlm_mask_labels(self):
        """MLM labels should be -100 for unmasked positions and original token for masked."""
        tokenizer = ByteTokenizer()
        tokenized = tokenizer.tokenize(b"\xaa" * 50, max_length=60)
        masked = tokenizer.apply_mlm_mask(
            tokenized["input_ids"],
            tokenized["attention_mask"],
            mlm_probability=0.5,  # High prob so at least some tokens get masked
        )

        # At least one position should have a real label (not -100)
        assert np.any(masked["mlm_labels"] != -100)
        # CLS token (index 0) should never be masked
        assert masked["mlm_labels"][0] == -100


# ===========================================================================
# ByteTransformerModel
# ===========================================================================


class TestByteTransformerModel:
    """Tests for the ByteTransformer model forward pass."""

    @pytest.fixture
    def small_model(self):
        """Small config model for fast testing."""
        config = ByteTransformerConfig.small()
        # Further reduce for speed
        config.n_layers = 1
        config.max_seq_len = 64
        model = ByteTransformerModel(config)
        model.eval()
        return model

    def test_classify_output_shape(self, small_model):
        """Classify task should produce [B, num_classes] output."""
        ids = torch.randint(0, 256, (2, 64))
        mask = torch.ones(2, 64, dtype=torch.long)

        with torch.no_grad():
            output = small_model(ids, mask, task="classify")

        assert output.shape == (2, 2)  # 2 classes

    def test_pretrain_mlm_output_shape(self, small_model):
        """MLM task should produce [B, S, vocab_size] output."""
        ids = torch.randint(0, 256, (1, 64))
        mask = torch.ones(1, 64, dtype=torch.long)

        with torch.no_grad():
            output = small_model(ids, mask, task="pretrain_mlm")

        assert output.shape == (1, 64, 259)  # vocab_size=259

    def test_pretrain_ssp_output_shape(self, small_model):
        """SSP task should produce [B, 2] output."""
        ids = torch.randint(0, 256, (1, 64))
        mask = torch.ones(1, 64, dtype=torch.long)

        with torch.no_grad():
            output = small_model(ids, mask, task="pretrain_ssp")

        assert output.shape == (1, 2)

    def test_padding_mask_handled(self, small_model):
        """Model should run without error when padding mask has zeros."""
        ids = torch.randint(0, 256, (1, 64))
        mask = torch.ones(1, 64, dtype=torch.long)
        mask[0, 32:] = 0  # Mask second half

        with torch.no_grad():
            output = small_model(ids, mask, task="classify")

        assert output.shape == (1, 2)
        assert not torch.isnan(output).any()

    def test_predict_file(self, small_model):
        """predict_file should return a dict with expected keys."""
        result = small_model.predict_file(b"\x00" * 100)

        assert "prediction" in result
        assert "confidence" in result
        assert "per_window_scores" in result
        assert "label" in result
        assert "class_probabilities" in result
        assert result["prediction"] in ("malicious", "benign")
        assert 0.0 <= result["confidence"] <= 1.0
        assert result["label"] in (0, 1)
