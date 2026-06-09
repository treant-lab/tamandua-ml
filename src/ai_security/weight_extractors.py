"""
Weight extractors for AI model formats.

Provides format-specific weight extractors with a unified interface for extracting
tensor data from safetensors, ONNX, and PyTorch model files. This is the foundation
for statistical anomaly detection in neural backdoor detection.

All extractors return weights as float32 numpy arrays for consistent statistics.
"""

from __future__ import annotations

import os
import tempfile
from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path
from typing import Dict, List

import numpy as np
import structlog

logger = structlog.get_logger()


class WeightExtractor(ABC):
    """
    Abstract base class for weight extraction from model files.

    Provides a unified interface for extracting weight tensors from different
    model formats. All implementations return Dict[str, np.ndarray] with float32 arrays.
    """

    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """List of file extensions this extractor supports (e.g., ['.safetensors'])."""
        ...

    @abstractmethod
    def extract_weights(self, data: bytes) -> Dict[str, np.ndarray]:
        """
        Extract weight tensors from model bytes.

        Args:
            data: Raw model file bytes

        Returns:
            Dict mapping layer names to numpy arrays (float32)
        """
        ...

    @abstractmethod
    def extract_weights_from_file(self, file_path: str) -> Dict[str, np.ndarray]:
        """
        Extract weight tensors from file path.

        Memory-efficient for large models (uses memory mapping where possible).

        Args:
            file_path: Path to model file

        Returns:
            Dict mapping layer names to numpy arrays (float32)

        Raises:
            FileNotFoundError: If file does not exist
        """
        ...


class SafetensorsExtractor(WeightExtractor):
    """
    Weight extractor for safetensors format.

    Uses safe_open with numpy framework for memory-efficient extraction.
    Converts all tensors to float32 for consistent statistics.
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".safetensors"]

    def extract_weights(self, data: bytes) -> Dict[str, np.ndarray]:
        """
        Extract weights from safetensors bytes.

        Note: safetensors library requires file path, so we write to temp file.

        Args:
            data: Raw safetensors bytes

        Returns:
            Dict mapping layer names to numpy arrays (float32)
        """
        # safetensors library requires file path for safe_open
        # Write to temp file and extract
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            temp_path = f.name
            f.write(data)

        try:
            return self.extract_weights_from_file(temp_path)
        finally:
            # Clean up temp file
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    def extract_weights_from_file(self, file_path: str) -> Dict[str, np.ndarray]:
        """
        Extract weights from safetensors file.

        Uses safe_open for memory-efficient extraction (memory-mapped).
        Extracts one tensor at a time to avoid loading all into memory.

        Args:
            file_path: Path to safetensors file

        Returns:
            Dict mapping layer names to numpy arrays (float32)

        Raises:
            FileNotFoundError: If file does not exist
        """
        from safetensors import safe_open

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Safetensors file not found: {file_path}")

        weights: Dict[str, np.ndarray] = {}

        logger.debug("Extracting weights from safetensors", file_path=file_path)

        # Use numpy framework for direct numpy array extraction
        with safe_open(file_path, framework="numpy") as f:
            tensor_names = list(f.keys())

            for name in tensor_names:
                # Get tensor data (memory-efficient, uses memory mapping)
                tensor = f.get_tensor(name)

                # Convert to float32 for consistent statistics
                if tensor.dtype != np.float32:
                    tensor = tensor.astype(np.float32)

                weights[name] = tensor

        logger.info(
            "Safetensors weights extracted",
            file_path=file_path,
            tensor_count=len(weights),
        )

        return weights


class ONNXExtractor(WeightExtractor):
    """
    Weight extractor for ONNX format.

    Extracts weights from graph initializers. Skips external data references.
    Converts all tensors to float32 for consistent statistics.
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".onnx"]

    def extract_weights(self, data: bytes) -> Dict[str, np.ndarray]:
        """
        Extract weights from ONNX bytes.

        Args:
            data: Raw ONNX protobuf bytes

        Returns:
            Dict mapping initializer names to numpy arrays (float32)
        """
        import onnx
        from onnx import numpy_helper

        logger.debug("Extracting weights from ONNX bytes", size=len(data))

        model = onnx.load_model_from_string(data)
        return self._extract_from_model(model)

    def extract_weights_from_file(self, file_path: str) -> Dict[str, np.ndarray]:
        """
        Extract weights from ONNX file.

        Args:
            file_path: Path to ONNX file

        Returns:
            Dict mapping initializer names to numpy arrays (float32)

        Raises:
            FileNotFoundError: If file does not exist
        """
        import onnx

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX file not found: {file_path}")

        logger.debug("Extracting weights from ONNX file", file_path=file_path)

        model = onnx.load(file_path)
        return self._extract_from_model(model, file_path=file_path)

    def _extract_from_model(
        self, model, file_path: str = "<bytes>"
    ) -> Dict[str, np.ndarray]:
        """
        Extract weights from ONNX model object.

        Args:
            model: ONNX ModelProto
            file_path: Source path for logging

        Returns:
            Dict mapping initializer names to numpy arrays (float32)
        """
        import onnx
        from onnx import numpy_helper

        weights: Dict[str, np.ndarray] = {}

        if not model.graph:
            logger.warning("ONNX model has no graph", file_path=file_path)
            return weights

        for initializer in model.graph.initializer:
            # Skip external data references (data_location == EXTERNAL)
            if (
                initializer.HasField("data_location")
                and initializer.data_location == onnx.TensorProto.EXTERNAL
            ):
                logger.debug(
                    "Skipping external data initializer",
                    name=initializer.name,
                    file_path=file_path,
                )
                continue

            # Convert to numpy array
            try:
                tensor = numpy_helper.to_array(initializer)

                # Convert to float32 for consistent statistics
                if tensor.dtype != np.float32:
                    tensor = tensor.astype(np.float32)

                weights[initializer.name] = tensor
            except Exception as e:
                logger.warning(
                    "Failed to extract initializer",
                    name=initializer.name,
                    error=str(e),
                    file_path=file_path,
                )

        logger.info(
            "ONNX weights extracted",
            file_path=file_path,
            tensor_count=len(weights),
        )

        return weights


class PyTorchExtractor(WeightExtractor):
    """
    Weight extractor for PyTorch format.

    Uses torch.load with weights_only=True for safe loading.
    Handles both flat dicts and nested state_dicts.
    """

    @property
    def supported_extensions(self) -> List[str]:
        return [".pt", ".pth", ".bin"]

    def extract_weights(self, data: bytes) -> Dict[str, np.ndarray]:
        """
        Extract weights from PyTorch bytes.

        Uses weights_only=True for safe loading (no arbitrary code execution).

        Args:
            data: Raw PyTorch checkpoint bytes

        Returns:
            Dict mapping parameter names to numpy arrays (float32)
        """
        import torch

        logger.debug("Extracting weights from PyTorch bytes", size=len(data))

        # Use BytesIO for in-memory loading
        buffer = BytesIO(data)
        state_dict = torch.load(buffer, weights_only=True, map_location="cpu")

        return self._extract_from_state_dict(state_dict)

    def extract_weights_from_file(self, file_path: str) -> Dict[str, np.ndarray]:
        """
        Extract weights from PyTorch file.

        Uses weights_only=True for safe loading (no arbitrary code execution).

        Args:
            file_path: Path to PyTorch checkpoint file

        Returns:
            Dict mapping parameter names to numpy arrays (float32)

        Raises:
            FileNotFoundError: If file does not exist
        """
        import torch

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PyTorch file not found: {file_path}")

        logger.debug("Extracting weights from PyTorch file", file_path=file_path)

        state_dict = torch.load(file_path, weights_only=True, map_location="cpu")

        weights = self._extract_from_state_dict(state_dict, file_path=file_path)

        logger.info(
            "PyTorch weights extracted",
            file_path=file_path,
            tensor_count=len(weights),
        )

        return weights

    def _extract_from_state_dict(
        self, state_dict, file_path: str = "<bytes>"
    ) -> Dict[str, np.ndarray]:
        """
        Extract weights from PyTorch state_dict.

        Handles both flat dicts and nested state_dicts (model.state_dict()).
        Only extracts torch.Tensor values, skips non-tensor entries.

        Args:
            state_dict: PyTorch state dict (possibly nested)
            file_path: Source path for logging

        Returns:
            Dict mapping parameter names to numpy arrays (float32)
        """
        import torch

        weights: Dict[str, np.ndarray] = {}

        # Handle nested state_dict (e.g., {"state_dict": {...}, "epoch": 10})
        if isinstance(state_dict, dict):
            # Check for common nested keys
            for nested_key in ["state_dict", "model_state_dict", "model"]:
                if nested_key in state_dict and isinstance(
                    state_dict[nested_key], dict
                ):
                    state_dict = state_dict[nested_key]
                    break

        # Extract tensors
        def _extract_recursive(d: dict, prefix: str = ""):
            for key, value in d.items():
                full_key = f"{prefix}.{key}" if prefix else key

                if isinstance(value, torch.Tensor):
                    # Convert to numpy float32
                    try:
                        tensor = value.cpu().numpy().astype(np.float32)
                        weights[full_key] = tensor
                    except Exception as e:
                        logger.warning(
                            "Failed to extract tensor",
                            key=full_key,
                            error=str(e),
                            file_path=file_path,
                        )
                elif isinstance(value, dict):
                    # Recurse into nested dicts
                    _extract_recursive(value, full_key)
                # Skip non-tensor, non-dict values (e.g., int, str)

        if isinstance(state_dict, dict):
            _extract_recursive(state_dict)

        return weights


# Format to extractor mapping
_EXTRACTORS = {
    "safetensors": SafetensorsExtractor,
    "onnx": ONNXExtractor,
    "pytorch": PyTorchExtractor,
    "pt": PyTorchExtractor,
    "pth": PyTorchExtractor,
    "bin": PyTorchExtractor,
}

# Extension to format mapping
_EXTENSION_TO_FORMAT = {
    ".safetensors": "safetensors",
    ".onnx": "onnx",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".bin": "pytorch",
}


def get_extractor(format_or_extension: str) -> WeightExtractor:
    """
    Get the appropriate weight extractor for a format or file extension.

    Args:
        format_or_extension: Format name ('safetensors', 'onnx', 'pytorch')
                            or file extension ('.safetensors', '.onnx', '.pt', '.pth', '.bin')

    Returns:
        Appropriate WeightExtractor instance

    Raises:
        ValueError: If format is not supported

    Examples:
        >>> extractor = get_extractor('safetensors')
        >>> extractor = get_extractor('.onnx')
        >>> extractor = get_extractor('pytorch')
    """
    # Normalize input
    key = format_or_extension.lower()

    # Check if it's an extension
    if key.startswith("."):
        if key in _EXTENSION_TO_FORMAT:
            key = _EXTENSION_TO_FORMAT[key]
        else:
            raise ValueError(
                f"Unsupported file extension: {format_or_extension}. "
                f"Supported: {list(_EXTENSION_TO_FORMAT.keys())}"
            )

    # Get extractor class
    if key in _EXTRACTORS:
        return _EXTRACTORS[key]()

    raise ValueError(
        f"Unsupported format: {format_or_extension}. "
        f"Supported formats: {list(set(_EXTRACTORS.keys()) - {'pt', 'pth', 'bin'})}"
    )


def get_extractor_for_file(file_path: str) -> WeightExtractor:
    """
    Get the appropriate weight extractor based on file extension.

    Args:
        file_path: Path to model file

    Returns:
        Appropriate WeightExtractor instance

    Raises:
        ValueError: If file extension is not supported
    """
    ext = Path(file_path).suffix.lower()
    return get_extractor(ext)
