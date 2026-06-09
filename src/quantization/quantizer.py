"""
Core quantization engine for PyTorch models.

Supports three quantization strategies:
1. Dynamic: Weights quantized to INT8, activations stay FP32 (runtime quantization)
2. Static: Both weights and activations quantized using calibration data
3. QAT: Quantization-aware training with fake quantization ops

Backend support:
- PyTorch native quantization (fbgemm for x86, qnnpack for ARM)
- ONNX Runtime quantization
- TorchScript quantization
"""

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import structlog
import torch
import torch.nn as nn
from torch.quantization import (
    QConfig,
    default_dynamic_qconfig,
    default_qat_qconfig,
    get_default_qconfig,
    prepare,
    prepare_qat,
    convert,
    quantize_dynamic,
)
from torch.quantization.observer import MinMaxObserver, MovingAverageMinMaxObserver

logger = structlog.get_logger()


class QuantizationType(str, Enum):
    """Quantization strategy."""
    DYNAMIC = "dynamic"
    STATIC = "static"
    QAT = "qat"


@dataclass
class QuantizationConfig:
    """Configuration for quantization process."""

    qtype: QuantizationType = QuantizationType.DYNAMIC

    # Backend selection
    backend: str = "fbgemm"  # fbgemm (x86), qnnpack (ARM)

    # Bit width
    weight_bits: int = 8
    activation_bits: int = 8

    # Quantization scheme
    per_channel: bool = True  # Per-channel vs per-tensor quantization
    symmetric: bool = False  # Symmetric vs asymmetric quantization

    # Static quantization calibration
    calibration_samples: int = 100
    calibration_batches: int = 10

    # QAT training
    qat_epochs: int = 5
    qat_lr: float = 0.0001

    # Layer selection (optional - quantize specific layers)
    include_layers: Optional[List[str]] = None
    exclude_layers: Optional[List[str]] = field(default_factory=lambda: [])

    # ONNX export options
    export_onnx: bool = True
    onnx_opset: int = 17

    # Accuracy validation
    accuracy_threshold: float = 0.02  # Max 2% accuracy drop

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict."""
        return {
            "qtype": self.qtype.value,
            "backend": self.backend,
            "weight_bits": self.weight_bits,
            "activation_bits": self.activation_bits,
            "per_channel": self.per_channel,
            "symmetric": self.symmetric,
            "calibration_samples": self.calibration_samples,
            "calibration_batches": self.calibration_batches,
            "qat_epochs": self.qat_epochs,
            "qat_lr": self.qat_lr,
            "include_layers": self.include_layers,
            "exclude_layers": self.exclude_layers,
            "export_onnx": self.export_onnx,
            "onnx_opset": self.onnx_opset,
            "accuracy_threshold": self.accuracy_threshold,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QuantizationConfig":
        """Deserialize from dict."""
        data["qtype"] = QuantizationType(data["qtype"])
        return cls(**data)


class ModelQuantizer:
    """
    Main quantization engine for Tamandua ML models.

    Supports:
    - Malware-SMELL (VGG-19 CNN)
    - ByteTransformer
    - LSTM sequence models
    - Ensemble models

    Usage:
        config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
        quantizer = ModelQuantizer(model, config)
        quantized_model = quantizer.quantize()
        quantizer.save(quantized_model, "models/quantized/")
    """

    def __init__(
        self,
        model: nn.Module,
        config: QuantizationConfig,
        device: str = "cpu",
    ):
        """
        Initialize quantizer.

        Args:
            model: PyTorch model to quantize
            config: Quantization configuration
            device: Device to run quantization on (must be CPU for quantization)
        """
        self.model = model.cpu()  # Quantization requires CPU
        self.config = config
        self.device = device

        # Set quantization backend
        torch.backends.quantized.engine = config.backend

        self.quantized_model: Optional[nn.Module] = None
        self.quantization_time: float = 0.0

        logger.info(
            "ModelQuantizer initialized",
            qtype=config.qtype.value,
            backend=config.backend,
            per_channel=config.per_channel,
        )

    def quantize(
        self,
        calibration_loader: Optional[torch.utils.data.DataLoader] = None,
    ) -> nn.Module:
        """
        Quantize the model based on configuration.

        Args:
            calibration_loader: DataLoader for static quantization calibration

        Returns:
            Quantized model
        """
        start_time = time.time()

        if self.config.qtype == QuantizationType.DYNAMIC:
            quantized = self._quantize_dynamic()
        elif self.config.qtype == QuantizationType.STATIC:
            if calibration_loader is None:
                raise ValueError("Static quantization requires calibration_loader")
            quantized = self._quantize_static(calibration_loader)
        elif self.config.qtype == QuantizationType.QAT:
            raise ValueError("QAT requires using QATTrainer, not ModelQuantizer")
        else:
            raise ValueError(f"Unknown quantization type: {self.config.qtype}")

        self.quantization_time = time.time() - start_time
        self.quantized_model = quantized

        logger.info(
            "Quantization complete",
            qtype=self.config.qtype.value,
            time_sec=round(self.quantization_time, 2),
        )

        return quantized

    def _quantize_dynamic(self) -> nn.Module:
        """
        Dynamic quantization: quantize weights, keep activations in FP32.

        Best for:
        - Models with limited compute (CPU inference)
        - When calibration data is not available
        - LSTM/GRU models

        Benefits:
        - No calibration needed
        - Fast conversion
        - Good accuracy preservation
        """
        logger.info("Applying dynamic quantization")

        # Determine which layers to quantize
        qconfig_spec = self._build_qconfig_spec_dynamic()

        # Dynamic quantization for linear and LSTM layers
        quantized = quantize_dynamic(
            self.model,
            qconfig_spec,
            dtype=torch.qint8,
            inplace=False,
        )

        return quantized

    def _quantize_static(
        self,
        calibration_loader: torch.utils.data.DataLoader,
    ) -> nn.Module:
        """
        Static quantization: quantize both weights and activations.

        Best for:
        - CNN models (VGG, ResNet, etc.)
        - When calibration data is available
        - Maximum inference speedup

        Requires:
        - Representative calibration dataset
        - Model in eval mode
        """
        logger.info(
            "Applying static quantization",
            calibration_batches=self.config.calibration_batches,
        )

        # Set model to eval mode
        self.model.eval()

        # Configure quantization
        qconfig = self._build_qconfig_static()
        self.model.qconfig = qconfig

        # Prepare model for calibration
        prepared_model = prepare(self.model, inplace=False)

        # Calibration: run inference on calibration data
        logger.info("Running calibration...")
        with torch.no_grad():
            for batch_idx, batch in enumerate(calibration_loader):
                if batch_idx >= self.config.calibration_batches:
                    break

                # Handle different batch formats
                if isinstance(batch, (list, tuple)):
                    inputs = batch[0]
                elif isinstance(batch, dict):
                    inputs = batch.get("input", batch.get("image", batch))
                else:
                    inputs = batch

                # Run forward pass to collect statistics
                prepared_model(inputs)

                if (batch_idx + 1) % 10 == 0:
                    logger.debug(
                        "Calibration progress",
                        batch=batch_idx + 1,
                        total=self.config.calibration_batches,
                    )

        # Convert to quantized model
        quantized = convert(prepared_model, inplace=False)

        logger.info("Static quantization calibration complete")
        return quantized

    def _build_qconfig_spec_dynamic(self) -> Dict[type, Any]:
        """Build qconfig specification for dynamic quantization."""
        # Default: quantize Linear and LSTM layers
        qconfig_spec = {
            nn.Linear: default_dynamic_qconfig,
            nn.LSTM: default_dynamic_qconfig,
            nn.GRU: default_dynamic_qconfig,
        }

        # Add Conv layers for dynamic quantization (less common but supported)
        if self.config.include_layers:
            if "conv" in self.config.include_layers:
                qconfig_spec[nn.Conv2d] = default_dynamic_qconfig

        return qconfig_spec

    def _build_qconfig_static(self) -> QConfig:
        """Build qconfig for static quantization."""
        if self.config.per_channel:
            # Per-channel quantization (better accuracy)
            activation_observer = MovingAverageMinMaxObserver
            weight_observer = torch.quantization.default_per_channel_weight_observer
        else:
            # Per-tensor quantization (simpler)
            activation_observer = MinMaxObserver
            weight_observer = MinMaxObserver

        qconfig = QConfig(
            activation=activation_observer.with_args(
                dtype=torch.quint8,
                qscheme=torch.per_tensor_symmetric if self.config.symmetric else torch.per_tensor_affine,
            ),
            weight=weight_observer,
        )

        return qconfig

    def save(
        self,
        quantized_model: nn.Module,
        output_dir: Union[str, Path],
        model_name: str = "quantized_model",
    ) -> Dict[str, Path]:
        """
        Save quantized model and metadata.

        Args:
            quantized_model: Quantized PyTorch model
            output_dir: Output directory
            model_name: Base name for saved files

        Returns:
            Dict mapping artifact type to file path
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        artifacts = {}

        # Save PyTorch model
        pt_path = output_dir / f"{model_name}.pt"
        torch.save(quantized_model.state_dict(), pt_path)
        artifacts["pytorch"] = pt_path
        logger.info("Saved PyTorch quantized model", path=str(pt_path))

        # Save TorchScript (for C++ inference)
        try:
            scripted = torch.jit.script(quantized_model)
            ts_path = output_dir / f"{model_name}_scripted.pt"
            scripted.save(str(ts_path))
            artifacts["torchscript"] = ts_path
            logger.info("Saved TorchScript quantized model", path=str(ts_path))
        except Exception as e:
            logger.warning("TorchScript export failed", error=str(e))

        # Export to ONNX
        if self.config.export_onnx:
            try:
                onnx_path = self._export_onnx(quantized_model, output_dir, model_name)
                artifacts["onnx"] = onnx_path
            except Exception as e:
                logger.warning("ONNX export failed", error=str(e))

        # Save metadata
        metadata = self._build_metadata(quantized_model, artifacts)
        meta_path = output_dir / f"{model_name}_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)
        artifacts["metadata"] = meta_path
        logger.info("Saved metadata", path=str(meta_path))

        # Print summary
        self._print_summary(artifacts)

        return artifacts

    def _export_onnx(
        self,
        quantized_model: nn.Module,
        output_dir: Path,
        model_name: str,
    ) -> Path:
        """Export quantized model to ONNX format."""
        logger.info("Exporting to ONNX...")

        # Create dummy input (must match expected input shape)
        dummy_input = self._create_dummy_input()

        onnx_path = output_dir / f"{model_name}.onnx"

        torch.onnx.export(
            quantized_model,
            dummy_input,
            str(onnx_path),
            opset_version=self.config.onnx_opset,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch_size"},
                "output": {0: "batch_size"},
            },
            do_constant_folding=True,
        )

        logger.info("ONNX export complete", path=str(onnx_path))
        return onnx_path

    def _create_dummy_input(self) -> torch.Tensor:
        """
        Create dummy input tensor for ONNX export.

        Override this in model-specific quantizers.
        """
        # Default: assume image input [1, 3, 224, 224]
        return torch.randn(1, 3, 224, 224)

    def _build_metadata(
        self,
        quantized_model: nn.Module,
        artifacts: Dict[str, Path],
    ) -> Dict[str, Any]:
        """Build metadata dict for quantized model."""
        import sys

        # Calculate model size
        pt_size = artifacts["pytorch"].stat().st_size if "pytorch" in artifacts else 0

        metadata = {
            "quantization": {
                "type": self.config.qtype.value,
                "backend": self.config.backend,
                "weight_bits": self.config.weight_bits,
                "activation_bits": self.config.activation_bits,
                "per_channel": self.config.per_channel,
                "time_sec": round(self.quantization_time, 2),
            },
            "model": {
                "size_bytes": pt_size,
                "size_mb": round(pt_size / (1024 * 1024), 2),
            },
            "artifacts": {
                k: str(v) for k, v in artifacts.items()
            },
            "environment": {
                "torch_version": torch.__version__,
                "python_version": sys.version.split()[0],
                "quantization_backend": torch.backends.quantized.engine,
            },
        }

        return metadata

    def _print_summary(self, artifacts: Dict[str, Path]) -> None:
        """Print quantization summary."""
        print("\n" + "=" * 60)
        print("QUANTIZATION SUMMARY")
        print("=" * 60)

        print(f"\nQuantization Type: {self.config.qtype.value}")
        print(f"Backend: {self.config.backend}")
        print(f"Time: {self.quantization_time:.2f}s")

        print("\nArtifacts:")
        for artifact_type, path in artifacts.items():
            if path.exists():
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  {artifact_type:12s}: {path.name:30s} ({size_mb:.2f} MB)")

        print("\n" + "=" * 60 + "\n")


class VGG19Quantizer(ModelQuantizer):
    """Specialized quantizer for Malware-SMELL VGG-19 encoder."""

    def _create_dummy_input(self) -> torch.Tensor:
        """VGG-19 expects [1, 3, 64, 64] for Malware-SMELL."""
        return torch.randn(1, 3, 64, 64)


class TransformerQuantizer(ModelQuantizer):
    """Specialized quantizer for ByteTransformer model."""

    def __init__(
        self,
        model: nn.Module,
        config: QuantizationConfig,
        max_seq_len: int = 512,
        device: str = "cpu",
    ):
        super().__init__(model, config, device)
        self.max_seq_len = max_seq_len

    def _create_dummy_input(self) -> torch.Tensor:
        """ByteTransformer expects [1, seq_len] token IDs."""
        return torch.randint(0, 256, (1, self.max_seq_len), dtype=torch.long)

    def _quantize_dynamic(self) -> nn.Module:
        """
        Dynamic quantization for transformers.

        Quantizes:
        - Multi-head attention linear layers
        - Feed-forward network layers
        - Layer norms stay in FP32
        """
        logger.info("Applying dynamic quantization for Transformer")

        # Quantize attention and FFN layers
        quantized = quantize_dynamic(
            self.model,
            {nn.Linear, nn.MultiheadAttention},
            dtype=torch.qint8,
            inplace=False,
        )

        return quantized
