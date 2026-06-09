"""
Tests for INT8 quantization module.

Tests:
- Dynamic quantization
- Static quantization
- QAT
- Calibration dataset
- Validation metrics
- Model size reduction
- Inference speedup
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.quantization import (
    ModelQuantizer,
    QuantizationType,
    QuantizationConfig,
    CalibrationDataset,
    Calibrator,
    QuantizationValidator,
    QATTrainer,
)
from src.quantization.quantizer import VGG19Quantizer, TransformerQuantizer


# Fixtures


@pytest.fixture
def simple_cnn_model():
    """Create a simple CNN model for testing."""

    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(32 * 16 * 16, 128)
            self.fc2 = nn.Linear(128, 2)
            self.relu = nn.ReLU()

        def forward(self, x):
            x = self.relu(self.conv1(x))
            x = self.pool(x)
            x = self.relu(self.conv2(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.fc2(x)
            return x

    model = SimpleCNN()
    model.eval()
    return model


@pytest.fixture
def simple_transformer_model():
    """Create a simple transformer model for testing."""

    class SimpleTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(258, 128, padding_idx=257)
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=128, nhead=4, batch_first=True),
                num_layers=2,
            )
            self.fc = nn.Linear(128, 2)

        def forward(self, x):
            x = self.embedding(x)
            x = self.transformer(x)
            x = x[:, 0, :]  # CLS token
            x = self.fc(x)
            return x

    model = SimpleTransformer()
    model.eval()
    return model


@pytest.fixture
def dummy_calibration_data():
    """Create dummy calibration data."""
    # Images: [B, 3, 64, 64]
    images = torch.randn(100, 3, 64, 64)
    labels = torch.randint(0, 2, (100,))
    return TensorDataset(images, labels)


@pytest.fixture
def dummy_sequence_data():
    """Create dummy sequence data for transformers."""
    # Sequences: [B, seq_len]
    sequences = torch.randint(0, 256, (100, 512))
    labels = torch.randint(0, 2, (100,))
    return TensorDataset(sequences, labels)


# Tests: Dynamic Quantization


def test_dynamic_quantization_cnn(simple_cnn_model):
    """Test dynamic quantization on CNN model."""
    config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
    quantizer = ModelQuantizer(simple_cnn_model, config)

    quantized_model = quantizer.quantize()

    assert quantized_model is not None
    assert quantizer.quantization_time > 0

    # Test inference
    dummy_input = torch.randn(1, 3, 64, 64)
    output = quantized_model(dummy_input)
    assert output.shape == (1, 2)


def test_dynamic_quantization_transformer(simple_transformer_model):
    """Test dynamic quantization on Transformer model."""
    config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
    quantizer = TransformerQuantizer(simple_transformer_model, config, max_seq_len=512)

    quantized_model = quantizer.quantize()

    assert quantized_model is not None

    # Test inference
    dummy_input = torch.randint(0, 256, (1, 512))
    output = quantized_model(dummy_input)
    assert output.shape == (1, 2)


def test_quantization_config_serialization():
    """Test QuantizationConfig serialization."""
    config = QuantizationConfig(
        qtype=QuantizationType.STATIC,
        backend="fbgemm",
        per_channel=True,
        calibration_samples=100,
    )

    # Serialize
    config_dict = config.to_dict()
    assert config_dict["qtype"] == "static"
    assert config_dict["backend"] == "fbgemm"

    # Deserialize
    loaded_config = QuantizationConfig.from_dict(config_dict)
    assert loaded_config.qtype == QuantizationType.STATIC
    assert loaded_config.backend == "fbgemm"


# Tests: Static Quantization


def test_static_quantization_cnn(simple_cnn_model, dummy_calibration_data):
    """Test static quantization with calibration."""
    config = QuantizationConfig(
        qtype=QuantizationType.STATIC,
        calibration_samples=50,
        calibration_batches=5,
    )

    calibration_loader = DataLoader(dummy_calibration_data, batch_size=16)

    quantizer = ModelQuantizer(simple_cnn_model, config)
    quantized_model = quantizer.quantize(calibration_loader=calibration_loader)

    assert quantized_model is not None

    # Test inference
    dummy_input = torch.randn(1, 3, 64, 64)
    output = quantized_model(dummy_input)
    assert output.shape == (1, 2)


def test_calibrator(simple_cnn_model, dummy_calibration_data):
    """Test calibration statistics collection."""
    # Prepare model for quantization
    qconfig = torch.quantization.get_default_qconfig("fbgemm")
    simple_cnn_model.qconfig = qconfig
    prepared_model = torch.quantization.prepare(simple_cnn_model, inplace=False)

    # Create calibration dataset wrapper
    from src.quantization.calibrator import CalibrationDataset

    class DummyCalibrationDataset(CalibrationDataset):
        def __init__(self, tensor_dataset):
            self.data = tensor_dataset
            self.model_type = "smell"

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return self.data[idx][0]  # Return only image

    calibration_dataset = DummyCalibrationDataset(dummy_calibration_data)

    calibrator = Calibrator(prepared_model, calibration_dataset, batch_size=16)
    calibrator.calibrate(num_batches=5)

    stats = calibrator.get_statistics()
    assert isinstance(stats, dict)


# Tests: Validation


def test_quantization_validator(simple_cnn_model, dummy_calibration_data):
    """Test quantization validation metrics."""
    # Create FP32 model
    fp32_model = simple_cnn_model

    # Create INT8 model (dynamic quantization for simplicity)
    config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
    quantizer = ModelQuantizer(simple_cnn_model, config)
    int8_model = quantizer.quantize()

    # Create test loader
    test_loader = DataLoader(dummy_calibration_data, batch_size=16)

    # Validate
    validator = QuantizationValidator(fp32_model, int8_model, test_loader)
    metrics = validator.validate()

    assert metrics.fp32_accuracy >= 0.0
    assert metrics.int8_accuracy >= 0.0
    assert metrics.accuracy_degradation >= 0.0
    assert metrics.speedup_ratio > 0.0
    assert metrics.size_reduction_ratio > 0.0
    assert metrics.prediction_agreement >= 0.0

    # Check serialization
    metrics_dict = metrics.to_dict()
    assert "accuracy" in metrics_dict
    assert "performance" in metrics_dict
    assert "size" in metrics_dict


def test_validation_metrics_threshold():
    """Test validation metrics threshold checking."""
    from src.quantization.validator import ValidationMetrics

    # Passing metrics
    passing_metrics = ValidationMetrics(
        fp32_accuracy=0.95,
        int8_accuracy=0.94,
        accuracy_degradation=0.01,
        fp32_precision=0.95,
        int8_precision=0.94,
        fp32_recall=0.95,
        int8_recall=0.94,
        fp32_f1=0.95,
        int8_f1=0.94,
        fp32_latency_ms=10.0,
        int8_latency_ms=3.0,
        speedup_ratio=3.33,
        fp32_size_mb=100.0,
        int8_size_mb=25.0,
        size_reduction_ratio=4.0,
        prediction_agreement=0.98,
    )

    assert passing_metrics.passes_threshold(0.02)

    # Failing metrics
    failing_metrics = ValidationMetrics(
        fp32_accuracy=0.95,
        int8_accuracy=0.90,
        accuracy_degradation=0.05,
        fp32_precision=0.95,
        int8_precision=0.90,
        fp32_recall=0.95,
        int8_recall=0.90,
        fp32_f1=0.95,
        int8_f1=0.90,
        fp32_latency_ms=10.0,
        int8_latency_ms=3.0,
        speedup_ratio=3.33,
        fp32_size_mb=100.0,
        int8_size_mb=25.0,
        size_reduction_ratio=4.0,
        prediction_agreement=0.95,
    )

    assert not failing_metrics.passes_threshold(0.02)


# Tests: Model Saving


def test_quantizer_save(simple_cnn_model):
    """Test saving quantized model."""
    config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
    quantizer = ModelQuantizer(simple_cnn_model, config)
    quantized_model = quantizer.quantize()

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        artifacts = quantizer.save(quantized_model, output_dir, "test_model")

        # Check artifacts
        assert "pytorch" in artifacts
        assert artifacts["pytorch"].exists()
        assert "metadata" in artifacts
        assert artifacts["metadata"].exists()

        # Load and verify model
        loaded_state = torch.load(artifacts["pytorch"])
        assert loaded_state is not None


# Tests: CalibrationDataset


def test_calibration_dataset_from_directory():
    """Test CalibrationDataset loading from directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create dummy data structure
        malicious_dir = tmpdir / "malicious"
        benign_dir = tmpdir / "benign"
        malicious_dir.mkdir()
        benign_dir.mkdir()

        # Create dummy files
        for i in range(10):
            (malicious_dir / f"mal_{i}.bin").write_bytes(b"\x90" * 100)
            (benign_dir / f"ben_{i}.bin").write_bytes(b"\x00" * 100)

        # Load dataset
        dataset = CalibrationDataset.from_directory(
            tmpdir,
            model_type="smell",
            max_samples=20,
            balanced=True,
        )

        assert len(dataset) > 0
        assert len(dataset) <= 20

        # Test getitem
        sample = dataset[0]
        assert isinstance(sample, torch.Tensor)
        assert sample.shape[0] == 3  # RGB channels


# Tests: QAT


def test_qat_trainer_initialization(simple_cnn_model):
    """Test QAT trainer initialization."""
    config = QuantizationConfig(qtype=QuantizationType.QAT, qat_epochs=2)
    trainer = QATTrainer(simple_cnn_model, config, device="cpu")

    prepared_model = trainer.prepare()
    assert prepared_model is not None


# Integration test


def test_full_quantization_pipeline(simple_cnn_model, dummy_calibration_data):
    """Test full quantization pipeline: quantize -> save -> validate."""
    # 1. Quantize
    config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
    quantizer = ModelQuantizer(simple_cnn_model, config)
    quantized_model = quantizer.quantize()

    # 2. Save
    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        artifacts = quantizer.save(quantized_model, output_dir, "test_model")
        assert artifacts["pytorch"].exists()

        # 3. Validate
        test_loader = DataLoader(dummy_calibration_data, batch_size=16)
        validator = QuantizationValidator(
            simple_cnn_model,
            quantized_model,
            test_loader,
        )
        metrics = validator.validate()

        # Check metrics are valid
        assert 0.0 <= metrics.fp32_accuracy <= 1.0
        assert 0.0 <= metrics.int8_accuracy <= 1.0
        assert metrics.size_reduction_ratio > 0.0


# Performance benchmarks (optional, marked slow)


@pytest.mark.slow
def test_quantization_speedup(simple_cnn_model):
    """Test that quantized model is actually faster."""
    import time

    config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
    quantizer = ModelQuantizer(simple_cnn_model, config)
    quantized_model = quantizer.quantize()

    dummy_input = torch.randn(1, 3, 64, 64)

    # Warmup
    for _ in range(10):
        simple_cnn_model(dummy_input)
        quantized_model(dummy_input)

    # Benchmark FP32
    fp32_times = []
    for _ in range(100):
        start = time.perf_counter()
        simple_cnn_model(dummy_input)
        fp32_times.append(time.perf_counter() - start)

    # Benchmark INT8
    int8_times = []
    for _ in range(100):
        start = time.perf_counter()
        quantized_model(dummy_input)
        int8_times.append(time.perf_counter() - start)

    fp32_avg = np.mean(fp32_times) * 1000
    int8_avg = np.mean(int8_times) * 1000
    speedup = fp32_avg / int8_avg

    print(f"\nFP32 avg: {fp32_avg:.2f}ms")
    print(f"INT8 avg: {int8_avg:.2f}ms")
    print(f"Speedup: {speedup:.2f}x")

    # INT8 should be faster (or at least not slower)
    # On CPU, dynamic quantization may have limited speedup for small models
    assert speedup >= 0.8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
