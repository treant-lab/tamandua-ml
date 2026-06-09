"""
Tests for weight extractors module.

Tests extraction of weight tensors from safetensors, ONNX, and PyTorch model formats.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestSafetensorsExtractor:
    """Tests for SafetensorsExtractor."""

    def test_extract_weights_from_file_returns_dict(self, tmp_path: Path):
        """Test that extract_weights_from_file returns dict of layer_name -> ndarray."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_extractors import SafetensorsExtractor

        # Create test file with known tensors
        tensors = {
            "layer1.weight": np.random.randn(10, 20).astype(np.float32),
            "layer2.bias": np.random.randn(20).astype(np.float32),
        }
        file_path = tmp_path / "model.safetensors"
        save_file(tensors, str(file_path))

        # Extract weights
        extractor = SafetensorsExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        # Verify result type and keys
        assert isinstance(result, dict)
        assert "layer1.weight" in result
        assert "layer2.bias" in result
        assert isinstance(result["layer1.weight"], np.ndarray)
        assert isinstance(result["layer2.bias"], np.ndarray)

    def test_extracted_arrays_have_dtype_float32(self, tmp_path: Path):
        """Test that extracted arrays have dtype float32."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_extractors import SafetensorsExtractor

        # Create test file with F16 tensors (should be converted to float32)
        tensors = {
            "layer.weight": np.random.randn(10, 10).astype(np.float16),
        }
        file_path = tmp_path / "model_f16.safetensors"
        save_file(tensors, str(file_path))

        extractor = SafetensorsExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        assert result["layer.weight"].dtype == np.float32

    def test_layer_names_match_tensor_names(self, tmp_path: Path):
        """Test that layer names match tensor names in file."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_extractors import SafetensorsExtractor

        # Create test file with specific tensor names
        tensors = {
            "encoder.layer.0.attention.self.query.weight": np.random.randn(64, 64).astype(np.float32),
            "encoder.layer.0.attention.self.key.weight": np.random.randn(64, 64).astype(np.float32),
            "decoder.output.weight": np.random.randn(128, 64).astype(np.float32),
        }
        file_path = tmp_path / "model_named.safetensors"
        save_file(tensors, str(file_path))

        extractor = SafetensorsExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        # Verify exact name matching
        assert set(result.keys()) == set(tensors.keys())

    def test_handles_empty_tensors_gracefully(self, tmp_path: Path):
        """Test that extractor handles empty tensors gracefully."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_extractors import SafetensorsExtractor

        # Create test file with empty tensor
        tensors = {
            "empty.weight": np.array([], dtype=np.float32),
            "normal.weight": np.random.randn(10, 10).astype(np.float32),
        }
        file_path = tmp_path / "model_empty.safetensors"
        save_file(tensors, str(file_path))

        extractor = SafetensorsExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        # Should include empty tensor
        assert "empty.weight" in result
        assert result["empty.weight"].size == 0

    def test_extract_weights_from_bytes(self, tmp_path: Path):
        """Test that extract_weights(bytes) works for in-memory data."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_extractors import SafetensorsExtractor

        # Create test file
        tensors = {
            "layer.weight": np.random.randn(5, 5).astype(np.float32),
        }
        file_path = tmp_path / "model_bytes.safetensors"
        save_file(tensors, str(file_path))

        # Read as bytes
        with open(file_path, "rb") as f:
            data = f.read()

        extractor = SafetensorsExtractor()
        result = extractor.extract_weights(data)

        assert "layer.weight" in result
        assert result["layer.weight"].shape == (5, 5)
        assert result["layer.weight"].dtype == np.float32

    def test_supported_extensions(self):
        """Test that supported_extensions property returns correct list."""
        from src.ai_security.weight_extractors import SafetensorsExtractor

        extractor = SafetensorsExtractor()
        assert ".safetensors" in extractor.supported_extensions

    def test_various_dtypes_converted_to_float32(self, tmp_path: Path):
        """Test that various dtypes (F16, F32) are converted to float32."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_extractors import SafetensorsExtractor

        # Create files with different dtypes
        for dtype_name, np_dtype in [("f32", np.float32), ("f16", np.float16)]:
            tensors = {
                f"layer_{dtype_name}.weight": np.random.randn(10, 10).astype(np_dtype),
            }
            file_path = tmp_path / f"model_{dtype_name}.safetensors"
            save_file(tensors, str(file_path))

            extractor = SafetensorsExtractor()
            result = extractor.extract_weights_from_file(str(file_path))

            # All should be float32
            for name, arr in result.items():
                assert arr.dtype == np.float32, f"Expected float32 for {dtype_name}, got {arr.dtype}"

    def test_various_shapes(self, tmp_path: Path):
        """Test extraction of tensors with various shapes (1D, 2D, 4D)."""
        from safetensors.numpy import save_file
        from src.ai_security.weight_extractors import SafetensorsExtractor

        tensors = {
            "bias_1d": np.random.randn(64).astype(np.float32),
            "weight_2d": np.random.randn(128, 64).astype(np.float32),
            "conv_4d": np.random.randn(32, 64, 3, 3).astype(np.float32),
        }
        file_path = tmp_path / "model_shapes.safetensors"
        save_file(tensors, str(file_path))

        extractor = SafetensorsExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        assert result["bias_1d"].shape == (64,)
        assert result["weight_2d"].shape == (128, 64)
        assert result["conv_4d"].shape == (32, 64, 3, 3)

    def test_file_not_found_raises_error(self):
        """Test that missing file raises FileNotFoundError."""
        from src.ai_security.weight_extractors import SafetensorsExtractor

        extractor = SafetensorsExtractor()
        with pytest.raises(FileNotFoundError):
            extractor.extract_weights_from_file("/nonexistent/path/model.safetensors")


class TestONNXExtractor:
    """Tests for ONNXExtractor."""

    def test_extracts_initializers_as_numpy_arrays(self, tmp_path: Path):
        """Test that ONNXExtractor extracts initializers as numpy arrays."""
        import onnx
        from onnx import helper, numpy_helper, TensorProto
        from src.ai_security.weight_extractors import ONNXExtractor

        # Create synthetic ONNX model with initializers
        weight_data = np.random.randn(10, 5).astype(np.float32)
        bias_data = np.random.randn(10).astype(np.float32)

        weight_initializer = numpy_helper.from_array(weight_data, "weight")
        bias_initializer = numpy_helper.from_array(bias_data, "bias")

        # Create a simple MatMul + Add graph
        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 5])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 10])

        matmul_node = helper.make_node("MatMul", ["X", "weight"], ["matmul_out"])
        add_node = helper.make_node("Add", ["matmul_out", "bias"], ["Y"])

        graph = helper.make_graph(
            [matmul_node, add_node],
            "test_graph",
            [X],
            [Y],
            [weight_initializer, bias_initializer],
        )

        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        file_path = tmp_path / "model.onnx"
        onnx.save(model, str(file_path))

        # Extract weights
        extractor = ONNXExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        assert "weight" in result
        assert "bias" in result
        assert isinstance(result["weight"], np.ndarray)
        assert isinstance(result["bias"], np.ndarray)
        assert result["weight"].shape == (10, 5)
        assert result["bias"].shape == (10,)

    def test_extracts_weights_from_bytes(self, tmp_path: Path):
        """Test that ONNXExtractor extracts weights from bytes."""
        import onnx
        from onnx import helper, numpy_helper, TensorProto
        from src.ai_security.weight_extractors import ONNXExtractor

        # Create minimal ONNX model
        weight_data = np.random.randn(4, 4).astype(np.float32)
        weight_initializer = numpy_helper.from_array(weight_data, "fc_weight")

        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 4])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 4])

        matmul_node = helper.make_node("MatMul", ["X", "fc_weight"], ["Y"])

        graph = helper.make_graph(
            [matmul_node],
            "test_graph",
            [X],
            [Y],
            [weight_initializer],
        )

        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])

        # Serialize to bytes
        data = model.SerializeToString()

        # Extract weights
        extractor = ONNXExtractor()
        result = extractor.extract_weights(data)

        assert "fc_weight" in result
        assert result["fc_weight"].shape == (4, 4)

    def test_returns_float32_arrays(self, tmp_path: Path):
        """Test that ONNXExtractor returns float32 arrays."""
        import onnx
        from onnx import helper, numpy_helper, TensorProto
        from src.ai_security.weight_extractors import ONNXExtractor

        # Create model with float64 initializer
        weight_data = np.random.randn(5, 5).astype(np.float64)
        weight_initializer = numpy_helper.from_array(weight_data, "weight")

        X = helper.make_tensor_value_info("X", TensorProto.DOUBLE, [None, 5])
        Y = helper.make_tensor_value_info("Y", TensorProto.DOUBLE, [None, 5])

        matmul_node = helper.make_node("MatMul", ["X", "weight"], ["Y"])

        graph = helper.make_graph(
            [matmul_node],
            "test_graph",
            [X],
            [Y],
            [weight_initializer],
        )

        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        file_path = tmp_path / "model_f64.onnx"
        onnx.save(model, str(file_path))

        extractor = ONNXExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        # Should be converted to float32
        assert result["weight"].dtype == np.float32

    def test_supported_extensions(self):
        """Test that supported_extensions property returns correct list."""
        from src.ai_security.weight_extractors import ONNXExtractor

        extractor = ONNXExtractor()
        assert ".onnx" in extractor.supported_extensions

    def test_file_not_found_raises_error(self):
        """Test that missing file raises FileNotFoundError."""
        from src.ai_security.weight_extractors import ONNXExtractor

        extractor = ONNXExtractor()
        with pytest.raises(FileNotFoundError):
            extractor.extract_weights_from_file("/nonexistent/path/model.onnx")


class TestPyTorchExtractor:
    """Tests for PyTorchExtractor."""

    def test_uses_weights_only_true(self, tmp_path: Path):
        """Test that PyTorchExtractor uses weights_only=True (safe loading)."""
        import torch
        from src.ai_security.weight_extractors import PyTorchExtractor

        # Create state dict
        state_dict = {
            "layer.weight": torch.randn(10, 5),
            "layer.bias": torch.randn(10),
        }
        file_path = tmp_path / "model.pt"
        torch.save(state_dict, file_path)

        # Extract weights - should work with weights_only=True
        extractor = PyTorchExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        assert "layer.weight" in result
        assert "layer.bias" in result

    def test_handles_state_dict_format(self, tmp_path: Path):
        """Test that PyTorchExtractor handles state_dict format."""
        import torch
        from src.ai_security.weight_extractors import PyTorchExtractor

        # Create flat state dict
        state_dict = {
            "encoder.layer.0.weight": torch.randn(64, 64),
            "encoder.layer.0.bias": torch.randn(64),
            "decoder.weight": torch.randn(32, 64),
        }
        file_path = tmp_path / "state_dict.pt"
        torch.save(state_dict, file_path)

        extractor = PyTorchExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        assert "encoder.layer.0.weight" in result
        assert "encoder.layer.0.bias" in result
        assert "decoder.weight" in result

    def test_handles_nested_state_dict(self, tmp_path: Path):
        """Test that PyTorchExtractor handles nested state_dict (model.state_dict())."""
        import torch
        from src.ai_security.weight_extractors import PyTorchExtractor

        # Create nested checkpoint format
        checkpoint = {
            "epoch": 10,
            "state_dict": {
                "layer1.weight": torch.randn(32, 32),
                "layer1.bias": torch.randn(32),
            },
            "optimizer": {"param_groups": []},
        }
        file_path = tmp_path / "checkpoint.pt"
        torch.save(checkpoint, file_path)

        extractor = PyTorchExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        # Should extract from nested state_dict
        assert "layer1.weight" in result
        assert "layer1.bias" in result

    def test_returns_float32_arrays(self, tmp_path: Path):
        """Test that PyTorchExtractor returns float32 arrays."""
        import torch
        from src.ai_security.weight_extractors import PyTorchExtractor

        # Create state dict with float64 tensors
        state_dict = {
            "weight": torch.randn(10, 10, dtype=torch.float64),
        }
        file_path = tmp_path / "model_f64.pt"
        torch.save(state_dict, file_path)

        extractor = PyTorchExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        # Should be converted to float32
        assert result["weight"].dtype == np.float32

    def test_extracts_from_bytes(self, tmp_path: Path):
        """Test that PyTorchExtractor extracts weights from bytes."""
        import torch
        from src.ai_security.weight_extractors import PyTorchExtractor

        state_dict = {
            "fc.weight": torch.randn(8, 8),
        }
        file_path = tmp_path / "model_bytes.pt"
        torch.save(state_dict, file_path)

        with open(file_path, "rb") as f:
            data = f.read()

        extractor = PyTorchExtractor()
        result = extractor.extract_weights(data)

        assert "fc.weight" in result
        assert result["fc.weight"].shape == (8, 8)

    def test_supported_extensions(self):
        """Test that supported_extensions property returns correct list."""
        from src.ai_security.weight_extractors import PyTorchExtractor

        extractor = PyTorchExtractor()
        assert ".pt" in extractor.supported_extensions
        assert ".pth" in extractor.supported_extensions
        assert ".bin" in extractor.supported_extensions

    def test_file_not_found_raises_error(self):
        """Test that missing file raises FileNotFoundError."""
        from src.ai_security.weight_extractors import PyTorchExtractor

        extractor = PyTorchExtractor()
        with pytest.raises(FileNotFoundError):
            extractor.extract_weights_from_file("/nonexistent/path/model.pt")

    def test_skips_non_tensor_values(self, tmp_path: Path):
        """Test that PyTorchExtractor only extracts torch.Tensor values."""
        import torch
        from src.ai_security.weight_extractors import PyTorchExtractor

        # Create state dict with mixed types
        state_dict = {
            "weight": torch.randn(5, 5),
            "config": {"hidden_size": 512},  # dict, not tensor
            "epoch": 10,  # int, not tensor
            "name": "model",  # str, not tensor
        }
        file_path = tmp_path / "mixed.pt"
        torch.save(state_dict, file_path)

        extractor = PyTorchExtractor()
        result = extractor.extract_weights_from_file(str(file_path))

        # Should only have tensor
        assert "weight" in result
        assert len(result) == 1


class TestGetExtractor:
    """Tests for get_extractor factory function."""

    def test_returns_safetensors_extractor(self):
        """Test that get_extractor returns SafetensorsExtractor for safetensors format."""
        from src.ai_security.weight_extractors import (
            get_extractor,
            SafetensorsExtractor,
        )

        extractor = get_extractor("safetensors")
        assert isinstance(extractor, SafetensorsExtractor)

        extractor = get_extractor(".safetensors")
        assert isinstance(extractor, SafetensorsExtractor)

    def test_returns_onnx_extractor(self):
        """Test that get_extractor returns ONNXExtractor for onnx format."""
        from src.ai_security.weight_extractors import get_extractor, ONNXExtractor

        extractor = get_extractor("onnx")
        assert isinstance(extractor, ONNXExtractor)

        extractor = get_extractor(".onnx")
        assert isinstance(extractor, ONNXExtractor)

    def test_returns_pytorch_extractor(self):
        """Test that get_extractor returns PyTorchExtractor for pytorch format."""
        from src.ai_security.weight_extractors import get_extractor, PyTorchExtractor

        extractor = get_extractor("pytorch")
        assert isinstance(extractor, PyTorchExtractor)

        extractor = get_extractor(".pt")
        assert isinstance(extractor, PyTorchExtractor)

        extractor = get_extractor(".pth")
        assert isinstance(extractor, PyTorchExtractor)

        extractor = get_extractor(".bin")
        assert isinstance(extractor, PyTorchExtractor)

    def test_raises_for_unsupported_format(self):
        """Test that get_extractor raises ValueError for unsupported format."""
        from src.ai_security.weight_extractors import get_extractor

        with pytest.raises(ValueError, match="Unsupported"):
            get_extractor("unknown")

        with pytest.raises(ValueError, match="Unsupported"):
            get_extractor(".unknown")

    def test_case_insensitive(self):
        """Test that get_extractor is case insensitive."""
        from src.ai_security.weight_extractors import (
            get_extractor,
            SafetensorsExtractor,
            ONNXExtractor,
        )

        assert isinstance(get_extractor("SAFETENSORS"), SafetensorsExtractor)
        assert isinstance(get_extractor("Onnx"), ONNXExtractor)
        assert isinstance(get_extractor(".ONNX"), ONNXExtractor)


class TestGetExtractorForFile:
    """Tests for get_extractor_for_file function."""

    def test_returns_correct_extractor_based_on_extension(self):
        """Test that get_extractor_for_file returns correct extractor based on extension."""
        from src.ai_security.weight_extractors import (
            get_extractor_for_file,
            SafetensorsExtractor,
            ONNXExtractor,
            PyTorchExtractor,
        )

        assert isinstance(
            get_extractor_for_file("/path/to/model.safetensors"), SafetensorsExtractor
        )
        assert isinstance(get_extractor_for_file("/path/to/model.onnx"), ONNXExtractor)
        assert isinstance(get_extractor_for_file("/path/to/model.pt"), PyTorchExtractor)
        assert isinstance(get_extractor_for_file("/path/to/model.pth"), PyTorchExtractor)
        assert isinstance(get_extractor_for_file("/path/to/model.bin"), PyTorchExtractor)

    def test_raises_for_unsupported_extension(self):
        """Test that get_extractor_for_file raises ValueError for unsupported extension."""
        from src.ai_security.weight_extractors import get_extractor_for_file

        with pytest.raises(ValueError, match="Unsupported"):
            get_extractor_for_file("/path/to/model.h5")
