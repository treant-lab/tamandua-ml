"""
Tests for LSTM and Transformer sequence models.

Tests model architecture, forward pass, prediction, and training.
"""

import pytest
import torch
import numpy as np

from src.models.sequence import (
    LSTMSequenceClassifier,
    TransformerSequenceClassifier,
    SequenceEncoder,
)
from src.models.sequence.lstm import LSTMTrainer
from src.models.sequence.transformer import TransformerTrainer


@pytest.fixture
def sample_features():
    """Create sample feature tensor."""
    # (batch=2, seq_len=10, feature_dim=60)
    return torch.randn(2, 10, 60)


@pytest.fixture
def sample_mask():
    """Create sample attention mask."""
    # First sequence has 8 valid events, second has 5
    mask = torch.zeros(2, 10)
    mask[0, :8] = 1.0
    mask[1, :5] = 1.0
    return mask


@pytest.fixture
def sample_labels():
    """Create sample labels."""
    return torch.tensor([1, 0])  # malicious, benign


# ============================================================================
# LSTM Model Tests
# ============================================================================


def test_lstm_initialization():
    """Test LSTM model initialization."""
    model = LSTMSequenceClassifier(
        input_dim=60,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3,
        bidirectional=True,
        use_attention=True,
    )

    assert model.input_dim == 60
    assert model.hidden_dim == 128
    assert model.num_layers == 2
    assert model.bidirectional is True
    assert model.use_attention is True


def test_lstm_forward_pass(sample_features, sample_mask):
    """Test LSTM forward pass."""
    model = LSTMSequenceClassifier(
        input_dim=60, hidden_dim=64, num_layers=1, use_attention=True
    )

    output = model.forward(sample_features, sample_mask, return_attention=False)

    assert "logits" in output
    assert "probabilities" in output
    assert "prediction" in output
    assert "confidence" in output

    assert output["logits"].shape == (2, 2)  # (batch, num_classes)
    assert output["probabilities"].shape == (2, 2)
    assert output["prediction"].shape == (2,)
    assert output["confidence"].shape == (2,)

    # Probabilities should sum to 1
    assert torch.allclose(output["probabilities"].sum(dim=1), torch.ones(2))


def test_lstm_forward_with_attention(sample_features, sample_mask):
    """Test LSTM forward pass with attention weights."""
    model = LSTMSequenceClassifier(input_dim=60, hidden_dim=64, use_attention=True)

    output = model.forward(sample_features, sample_mask, return_attention=True)

    assert "attention_weights" in output
    assert output["attention_weights"].shape == (2, 10)  # (batch, seq_len)

    # Attention weights should sum to 1
    assert torch.allclose(output["attention_weights"].sum(dim=1), torch.ones(2), atol=1e-5)


def test_lstm_predict_single():
    """Test LSTM prediction on single sequence."""
    model = LSTMSequenceClassifier(input_dim=60, hidden_dim=64)

    features = torch.randn(1, 10, 60)
    mask = torch.ones(1, 10)

    prediction, confidence, probabilities = model.predict(features, mask)

    assert isinstance(prediction, int)
    assert prediction in [0, 1]
    assert 0.0 <= confidence <= 1.0
    assert probabilities.shape == (2,)
    assert torch.allclose(probabilities.sum(), torch.tensor(1.0))


def test_lstm_without_attention(sample_features, sample_mask):
    """Test LSTM without attention pooling."""
    model = LSTMSequenceClassifier(
        input_dim=60,
        hidden_dim=64,
        use_attention=False,  # Use last hidden state
    )

    output = model.forward(sample_features, sample_mask, return_attention=False)

    assert "logits" in output
    assert "attention_weights" not in output


def test_lstm_parameter_count():
    """Test LSTM parameter counting."""
    model = LSTMSequenceClassifier(input_dim=60, hidden_dim=64, num_layers=2)

    num_params = model.count_parameters()
    assert num_params > 0
    assert isinstance(num_params, int)


# ============================================================================
# Transformer Model Tests
# ============================================================================


def test_transformer_initialization():
    """Test Transformer model initialization."""
    model = TransformerSequenceClassifier(
        input_dim=60,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        max_seq_len=50,
    )

    assert model.input_dim == 60
    assert model.d_model == 128
    assert model.nhead == 4
    assert model.num_layers == 2


def test_transformer_forward_pass(sample_features, sample_mask):
    """Test Transformer forward pass."""
    model = TransformerSequenceClassifier(
        input_dim=60,
        d_model=64,
        nhead=4,
        num_layers=2,
        max_seq_len=10,
    )

    output = model.forward(sample_features, sample_mask, return_attention=False)

    assert "logits" in output
    assert "probabilities" in output
    assert "prediction" in output
    assert "confidence" in output

    assert output["logits"].shape == (2, 2)
    assert output["probabilities"].shape == (2, 2)
    assert output["prediction"].shape == (2,)
    assert output["confidence"].shape == (2,)

    # Probabilities should sum to 1
    assert torch.allclose(output["probabilities"].sum(dim=1), torch.ones(2))


def test_transformer_forward_with_attention(sample_features, sample_mask):
    """Test Transformer forward pass with attention weights."""
    model = TransformerSequenceClassifier(input_dim=60, d_model=64, nhead=4)

    output = model.forward(sample_features, sample_mask, return_attention=True)

    assert "attention_weights" in output
    assert output["attention_weights"].shape == (2, 10)  # (batch, seq_len)


def test_transformer_predict_single():
    """Test Transformer prediction on single sequence."""
    model = TransformerSequenceClassifier(input_dim=60, d_model=64, nhead=4)

    features = torch.randn(1, 10, 60)
    mask = torch.ones(1, 10)

    prediction, confidence, probabilities = model.predict(features, mask)

    assert isinstance(prediction, int)
    assert prediction in [0, 1]
    assert 0.0 <= confidence <= 1.0
    assert probabilities.shape == (2,)


def test_transformer_get_attention_weights():
    """Test getting attention weights from Transformer."""
    model = TransformerSequenceClassifier(input_dim=60, d_model=64, nhead=4)

    features = torch.randn(1, 10, 60)
    mask = torch.ones(1, 10)

    attention = model.get_attention_weights(features, mask)

    assert attention is not None
    assert attention.shape == (10,)  # seq_len


def test_transformer_parameter_count():
    """Test Transformer parameter counting."""
    model = TransformerSequenceClassifier(
        input_dim=60, d_model=128, nhead=8, num_layers=4
    )

    num_params = model.count_parameters()
    assert num_params > 0
    assert isinstance(num_params, int)


# ============================================================================
# Trainer Tests
# ============================================================================


def test_lstm_trainer_train_step(sample_features, sample_mask, sample_labels):
    """Test LSTM trainer single training step."""
    model = LSTMSequenceClassifier(input_dim=60, hidden_dim=64)
    trainer = LSTMTrainer(model, learning_rate=1e-3, device="cpu")

    metrics = trainer.train_step(sample_features, sample_mask, sample_labels)

    assert "loss" in metrics
    assert "accuracy" in metrics
    assert metrics["loss"] >= 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_lstm_trainer_eval_step(sample_features, sample_mask, sample_labels):
    """Test LSTM trainer evaluation step."""
    model = LSTMSequenceClassifier(input_dim=60, hidden_dim=64)
    trainer = LSTMTrainer(model, learning_rate=1e-3, device="cpu")

    metrics = trainer.eval_step(sample_features, sample_mask, sample_labels)

    assert "loss" in metrics
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "tp" in metrics
    assert "fp" in metrics
    assert "fn" in metrics
    assert "tn" in metrics


def test_transformer_trainer_train_step(sample_features, sample_mask, sample_labels):
    """Test Transformer trainer single training step."""
    model = TransformerSequenceClassifier(input_dim=60, d_model=64, nhead=4)
    trainer = TransformerTrainer(model, learning_rate=1e-4, device="cpu")

    metrics = trainer.train_step(sample_features, sample_mask, sample_labels)

    assert "loss" in metrics
    assert "accuracy" in metrics
    assert "learning_rate" in metrics
    assert metrics["loss"] >= 0.0
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_transformer_trainer_eval_step(sample_features, sample_mask, sample_labels):
    """Test Transformer trainer evaluation step."""
    model = TransformerSequenceClassifier(input_dim=60, d_model=64, nhead=4)
    trainer = TransformerTrainer(model, learning_rate=1e-4, device="cpu")

    metrics = trainer.eval_step(sample_features, sample_mask, sample_labels)

    assert "loss" in metrics
    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics


# ============================================================================
# Integration Tests
# ============================================================================


def test_end_to_end_lstm_inference():
    """Test end-to-end LSTM inference with encoder."""
    # Create encoder
    encoder = SequenceEncoder(max_sequence_length=10)

    # Create sample events
    events = [
        {
            "event_type": "process",
            "timestamp": 1000,
            "severity": "high",
            "payload": {
                "name": "powershell.exe",
                "is_elevated": True,
                "entropy": 7.5,
            },
        },
        {
            "event_type": "network",
            "timestamp": 2000,
            "severity": "medium",
            "payload": {
                "remote_ip": "8.8.8.8",
                "remote_port": 443,
                "direction": "outbound",
            },
        },
    ]

    # Encode
    features, mask, _ = encoder.encode_sequence(events)

    # Create model and predict
    model = LSTMSequenceClassifier(input_dim=60, hidden_dim=64)
    prediction, confidence, probabilities = model.predict(features, mask)

    assert prediction in [0, 1]
    assert 0.0 <= confidence <= 1.0


def test_end_to_end_transformer_inference():
    """Test end-to-end Transformer inference with encoder."""
    # Create encoder
    encoder = SequenceEncoder(max_sequence_length=10)

    # Create sample events
    events = [
        {
            "event_type": "process",
            "timestamp": 1000,
            "severity": "high",
            "payload": {"name": "cmd.exe", "is_elevated": True},
        },
        {
            "event_type": "file",
            "timestamp": 2000,
            "severity": "low",
            "payload": {
                "file_path": "C:\\Temp\\malware.exe",
                "operation": "write",
            },
        },
    ]

    # Encode
    features, mask, _ = encoder.encode_sequence(events)

    # Create model and predict
    model = TransformerSequenceClassifier(input_dim=60, d_model=64, nhead=4)
    prediction, confidence, probabilities = model.predict(features, mask)

    assert prediction in [0, 1]
    assert 0.0 <= confidence <= 1.0


def test_model_comparison():
    """Test that LSTM and Transformer produce valid outputs on same input."""
    encoder = SequenceEncoder(max_sequence_length=10)

    events = [
        {
            "event_type": "process",
            "timestamp": 1000,
            "payload": {"name": "test.exe"},
        }
    ]

    features, mask, _ = encoder.encode_sequence(events)

    # LSTM prediction
    lstm_model = LSTMSequenceClassifier(input_dim=60, hidden_dim=64)
    lstm_pred, lstm_conf, lstm_probs = lstm_model.predict(features, mask)

    # Transformer prediction
    transformer_model = TransformerSequenceClassifier(input_dim=60, d_model=64, nhead=4)
    transformer_pred, transformer_conf, transformer_probs = transformer_model.predict(
        features, mask
    )

    # Both should produce valid outputs
    assert lstm_pred in [0, 1]
    assert transformer_pred in [0, 1]
    assert 0.0 <= lstm_conf <= 1.0
    assert 0.0 <= transformer_conf <= 1.0
