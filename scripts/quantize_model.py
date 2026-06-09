#!/usr/bin/env python3
"""
CLI tool for quantizing Tamandua ML models to INT8.

Supports:
- Dynamic quantization (no calibration needed)
- Static quantization (requires calibration data)
- Quantization-aware training (QAT)

Models supported:
- Malware-SMELL (VGG-19 CNN)
- ByteTransformer
- LSTM sequence models
- Ensemble models

Usage:
    # Dynamic quantization (fastest, no data needed)
    python scripts/quantize_model.py \\
        --model-path models/malware_smell/ \\
        --model-type smell \\
        --qtype dynamic \\
        --output models/quantized/

    # Static quantization (best performance)
    python scripts/quantize_model.py \\
        --model-path models/byte_transformer/ \\
        --model-type transformer \\
        --qtype static \\
        --calibration-data data/calibration/ \\
        --calibration-samples 100 \\
        --output models/quantized/

    # QAT (best accuracy, requires training)
    python scripts/quantize_model.py \\
        --model-path models/malware_smell/ \\
        --model-type smell \\
        --qtype qat \\
        --train-data data/train/ \\
        --val-data data/val/ \\
        --qat-epochs 5 \\
        --output models/quantized/

    # Validate quantized model
    python scripts/quantize_model.py \\
        --model-path models/malware_smell/ \\
        --model-type smell \\
        --qtype dynamic \\
        --output models/quantized/ \\
        --validate \\
        --test-data data/test/
"""

import argparse
import json
import sys
from pathlib import Path

import structlog
import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.model import MalwareSMELLModel
from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.model import ByteTransformerModel
from src.models.byte_transformer.inference import ByteTransformerInference
from src.quantization import (
    ModelQuantizer,
    QuantizationType,
    QuantizationConfig,
    CalibrationDataset,
    create_calibration_loader,
    QuantizationValidator,
    QATTrainer,
)
from src.quantization.quantizer import VGG19Quantizer, TransformerQuantizer

logger = structlog.get_logger()


def load_smell_model(model_path: Path) -> nn.Module:
    """
    Load Malware-SMELL model for quantization.

    Returns only the VGG-19 encoder as it's the quantizable component.
    """
    logger.info("Loading Malware-SMELL VGG-19 encoder", path=str(model_path))

    encoder = VGG19Encoder(latent_dim=256, pretrained=True)

    encoder_path = model_path / "encoder.pt"
    if encoder_path.exists():
        state_dict = torch.load(encoder_path, map_location="cpu")
        encoder.load_state_dict(state_dict)
        logger.info("Loaded encoder weights")
    else:
        logger.warning("No encoder weights found, using pretrained VGG-19")

    encoder.eval()
    return encoder


def load_transformer_model(model_path: Path, config_size: str = "base") -> nn.Module:
    """Load ByteTransformer model for quantization."""
    logger.info("Loading ByteTransformer", path=str(model_path))

    # Try to load config from metadata
    meta_path = model_path / "byte_transformer_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        config = ByteTransformerConfig(
            d_model=meta.get("d_model", 512),
            n_heads=meta.get("n_heads", 8),
            n_layers=meta.get("n_layers", 6),
            d_ff=meta.get("d_ff", 2048),
            dropout=meta.get("dropout", 0.1),
            num_classes=meta.get("num_classes", 2),
            max_seq_len=meta.get("max_seq_len", 512),
        )
    else:
        # Use default config
        if config_size == "small":
            config = ByteTransformerConfig.small()
        else:
            config = ByteTransformerConfig.base()

    model = ByteTransformerModel(config)

    # Load weights
    weights_path = model_path / "byte_transformer.pt"
    if weights_path.exists():
        state_dict = torch.load(weights_path, map_location="cpu")
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict)
        logger.info("Loaded transformer weights")
    else:
        logger.warning("No transformer weights found, using random initialization")

    model.eval()
    return model


def quantize_dynamic(
    model: nn.Module,
    model_type: str,
    config: QuantizationConfig,
    output_dir: Path,
) -> Path:
    """Run dynamic quantization."""
    logger.info("Running dynamic quantization")

    if model_type == "smell":
        quantizer = VGG19Quantizer(model, config)
    elif model_type == "transformer":
        quantizer = TransformerQuantizer(model, config)
    else:
        quantizer = ModelQuantizer(model, config)

    quantized_model = quantizer.quantize()

    artifacts = quantizer.save(
        quantized_model,
        output_dir,
        model_name=f"{model_type}_dynamic_int8",
    )

    return artifacts.get("pytorch")


def quantize_static(
    model: nn.Module,
    model_type: str,
    config: QuantizationConfig,
    calibration_data_dir: Path,
    output_dir: Path,
) -> Path:
    """Run static quantization with calibration."""
    logger.info("Running static quantization")

    # Create calibration loader
    calibration_loader = create_calibration_loader(
        data_dir=calibration_data_dir,
        model_type=model_type,
        num_samples=config.calibration_samples,
        batch_size=16,
    )

    if model_type == "smell":
        quantizer = VGG19Quantizer(model, config)
    elif model_type == "transformer":
        quantizer = TransformerQuantizer(model, config)
    else:
        quantizer = ModelQuantizer(model, config)

    quantized_model = quantizer.quantize(calibration_loader=calibration_loader)

    artifacts = quantizer.save(
        quantized_model,
        output_dir,
        model_name=f"{model_type}_static_int8",
    )

    return artifacts.get("pytorch")


def quantize_qat(
    model: nn.Module,
    model_type: str,
    config: QuantizationConfig,
    train_data_dir: Path,
    val_data_dir: Optional[Path],
    output_dir: Path,
) -> Path:
    """Run quantization-aware training."""
    logger.info("Running quantization-aware training")

    # Create data loaders
    from torch.utils.data import DataLoader

    train_dataset = CalibrationDataset.from_directory(
        train_data_dir,
        model_type=model_type,
        max_samples=1000,
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    val_loader = None
    if val_data_dir:
        val_dataset = CalibrationDataset.from_directory(
            val_data_dir,
            model_type=model_type,
            max_samples=200,
        )
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # QAT training
    trainer = QATTrainer(model, config, device="cuda" if torch.cuda.is_available() else "cpu")
    quantized_model = trainer.train(train_loader, val_loader)

    artifacts = trainer.save(
        output_dir,
        model_name=f"{model_type}_qat_int8",
    )

    return artifacts.get("int8")


def validate_quantized_model(
    fp32_model: nn.Module,
    int8_model_path: Path,
    test_data_dir: Path,
    model_type: str,
    accuracy_threshold: float,
) -> None:
    """Validate quantized model accuracy and performance."""
    logger.info("Validating quantized model")

    # Load INT8 model
    int8_model = torch.load(int8_model_path, map_location="cpu")

    # Create test loader
    from torch.utils.data import DataLoader

    test_dataset = CalibrationDataset.from_directory(
        test_data_dir,
        model_type=model_type,
        max_samples=500,
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Validate
    validator = QuantizationValidator(fp32_model, int8_model, test_loader)
    metrics = validator.validate()

    # Print results
    metrics.print_summary()

    # Check threshold
    if metrics.passes_threshold(accuracy_threshold):
        logger.info("Quantization PASSED accuracy threshold")
    else:
        logger.error(
            "Quantization FAILED accuracy threshold",
            degradation=f"{metrics.accuracy_degradation * 100:.2f}%",
            threshold=f"{accuracy_threshold * 100:.2f}%",
        )

    # Save metrics
    output_dir = int8_model_path.parent
    metrics_path = output_dir / f"{int8_model_path.stem}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    logger.info("Saved validation metrics", path=str(metrics_path))


def main():
    parser = argparse.ArgumentParser(
        description="Quantize Tamandua ML models to INT8",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Model selection
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to model directory or checkpoint file",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["smell", "transformer", "lstm"],
        required=True,
        help="Model architecture type",
    )

    # Quantization type
    parser.add_argument(
        "--qtype",
        type=str,
        choices=["dynamic", "static", "qat"],
        default="dynamic",
        help="Quantization type (default: dynamic)",
    )

    # Output
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/quantized"),
        help="Output directory (default: models/quantized/)",
    )

    # Quantization config
    parser.add_argument(
        "--backend",
        type=str,
        choices=["fbgemm", "qnnpack"],
        default="fbgemm",
        help="Quantization backend (fbgemm for x86, qnnpack for ARM)",
    )
    parser.add_argument(
        "--per-channel",
        action="store_true",
        default=True,
        help="Use per-channel quantization (better accuracy)",
    )

    # Static quantization
    parser.add_argument(
        "--calibration-data",
        type=Path,
        help="Calibration data directory for static quantization",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=100,
        help="Number of calibration samples (default: 100)",
    )

    # QAT
    parser.add_argument(
        "--train-data",
        type=Path,
        help="Training data directory for QAT",
    )
    parser.add_argument(
        "--val-data",
        type=Path,
        help="Validation data directory for QAT",
    )
    parser.add_argument(
        "--qat-epochs",
        type=int,
        default=5,
        help="QAT training epochs (default: 5)",
    )
    parser.add_argument(
        "--qat-lr",
        type=float,
        default=0.0001,
        help="QAT learning rate (default: 0.0001)",
    )

    # Validation
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate quantized model accuracy",
    )
    parser.add_argument(
        "--test-data",
        type=Path,
        help="Test data directory for validation",
    )
    parser.add_argument(
        "--accuracy-threshold",
        type=float,
        default=0.02,
        help="Maximum allowed accuracy degradation (default: 0.02 = 2%%)",
    )

    # Misc
    parser.add_argument(
        "--config-size",
        type=str,
        choices=["small", "base"],
        default="base",
        help="Transformer config size (default: base)",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.qtype == "static" and not args.calibration_data:
        parser.error("Static quantization requires --calibration-data")

    if args.qtype == "qat" and not args.train_data:
        parser.error("QAT requires --train-data")

    if args.validate and not args.test_data:
        parser.error("Validation requires --test-data")

    # Load model
    logger.info("Loading FP32 model", model_type=args.model_type)

    if args.model_type == "smell":
        fp32_model = load_smell_model(args.model_path)
    elif args.model_type == "transformer":
        fp32_model = load_transformer_model(args.model_path, args.config_size)
    else:
        raise ValueError(f"Unsupported model type: {args.model_type}")

    # Build quantization config
    config = QuantizationConfig(
        qtype=QuantizationType(args.qtype),
        backend=args.backend,
        per_channel=args.per_channel,
        calibration_samples=args.calibration_samples,
        qat_epochs=args.qat_epochs,
        qat_lr=args.qat_lr,
        accuracy_threshold=args.accuracy_threshold,
    )

    # Create output directory
    args.output.mkdir(parents=True, exist_ok=True)

    # Run quantization
    if args.qtype == "dynamic":
        int8_path = quantize_dynamic(
            fp32_model,
            args.model_type,
            config,
            args.output,
        )
    elif args.qtype == "static":
        int8_path = quantize_static(
            fp32_model,
            args.model_type,
            config,
            args.calibration_data,
            args.output,
        )
    elif args.qtype == "qat":
        int8_path = quantize_qat(
            fp32_model,
            args.model_type,
            config,
            args.train_data,
            args.val_data,
            args.output,
        )
    else:
        raise ValueError(f"Unknown quantization type: {args.qtype}")

    logger.info("Quantization complete", output=str(int8_path))

    # Validate if requested
    if args.validate:
        validate_quantized_model(
            fp32_model,
            int8_path,
            args.test_data,
            args.model_type,
            args.accuracy_threshold,
        )

    print("\n✓ Quantization complete!")
    print(f"  Output: {int8_path}")
    print("\nNext steps:")
    print("  1. Validate accuracy: --validate --test-data data/test/")
    print("  2. Deploy to agent: Copy to agent models directory")
    print("  3. Update agent config to use quantized model")


if __name__ == "__main__":
    main()
