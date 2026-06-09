#!/usr/bin/env python3
"""
Quantization Examples for Tamandua ML Models.

Demonstrates:
1. Dynamic quantization workflow
2. Static quantization with calibration
3. QAT workflow
4. Validation and benchmarking
5. ONNX export integration
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.quantization import (
    ModelQuantizer,
    QuantizationConfig,
    QuantizationType,
    CalibrationDataset,
    create_calibration_loader,
    QuantizationValidator,
    QATTrainer,
)
from src.quantization.quantizer import VGG19Quantizer, TransformerQuantizer


# ==============================================================================
# Example 1: Dynamic Quantization (Simplest)
# ==============================================================================


def example_dynamic_quantization():
    """
    Dynamic quantization example.

    Best for: Quick deployment, no calibration data available
    Use case: ByteTransformer, LSTM models
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Dynamic Quantization")
    print("=" * 70 + "\n")

    # Load your model (replace with actual model loading)
    from src.models.byte_transformer.config import ByteTransformerConfig
    from src.models.byte_transformer.model import ByteTransformerModel

    config = ByteTransformerConfig.small()
    model = ByteTransformerModel(config)
    model.eval()

    # Configure quantization
    quant_config = QuantizationConfig(
        qtype=QuantizationType.DYNAMIC,
        backend="fbgemm",  # x86 CPU
    )

    # Quantize
    quantizer = TransformerQuantizer(model, quant_config, max_seq_len=512)
    quantized_model = quantizer.quantize()

    # Save
    artifacts = quantizer.save(
        quantized_model,
        "models/quantized/",
        model_name="byte_transformer_dynamic_int8",
    )

    print(f"\n✓ Dynamic quantization complete!")
    print(f"  Output: {artifacts.get('pytorch')}")
    print(f"  Time: {quantizer.quantization_time:.2f}s")


# ==============================================================================
# Example 2: Static Quantization with Calibration
# ==============================================================================


def example_static_quantization():
    """
    Static quantization example.

    Best for: CNN models, maximum speedup
    Use case: Malware-SMELL (VGG-19)
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Static Quantization with Calibration")
    print("=" * 70 + "\n")

    # Load model
    from src.models.malware_smell.encoder import VGG19Encoder

    model = VGG19Encoder(latent_dim=256, pretrained=True)
    model.eval()

    # Configure quantization
    quant_config = QuantizationConfig(
        qtype=QuantizationType.STATIC,
        backend="fbgemm",
        per_channel=True,
        calibration_samples=100,
        calibration_batches=10,
    )

    # Create calibration loader
    # NOTE: Replace with actual calibration data directory
    calibration_loader = create_calibration_loader(
        data_dir="data/calibration/",  # Must contain malicious/ and benign/
        model_type="smell",
        num_samples=100,
        batch_size=16,
    )

    # Quantize
    quantizer = VGG19Quantizer(model, quant_config)
    quantized_model = quantizer.quantize(calibration_loader=calibration_loader)

    # Save
    artifacts = quantizer.save(
        quantized_model,
        "models/quantized/",
        model_name="malware_smell_static_int8",
    )

    print(f"\n✓ Static quantization complete!")
    print(f"  Output: {artifacts.get('pytorch')}")
    print(f"  Time: {quantizer.quantization_time:.2f}s")


# ==============================================================================
# Example 3: Quantization-Aware Training (QAT)
# ==============================================================================


def example_qat():
    """
    Quantization-aware training example.

    Best for: Maximum accuracy preservation
    Use case: Production models requiring <1% accuracy loss
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Quantization-Aware Training (QAT)")
    print("=" * 70 + "\n")

    # Load model
    from src.models.malware_smell.encoder import VGG19Encoder
    from torch.utils.data import DataLoader

    model = VGG19Encoder(latent_dim=256, pretrained=True)

    # Configure QAT
    quant_config = QuantizationConfig(
        qtype=QuantizationType.QAT,
        backend="fbgemm",
        qat_epochs=3,  # Reduced for example
        qat_lr=0.0001,
    )

    # Create data loaders
    # NOTE: Replace with actual training data
    train_dataset = CalibrationDataset.from_directory(
        data_dir="data/train/",
        model_type="smell",
        max_samples=500,
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    val_dataset = CalibrationDataset.from_directory(
        data_dir="data/val/",
        model_type="smell",
        max_samples=100,
    )
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # QAT training
    trainer = QATTrainer(model, quant_config, device="cpu")  # Use "cuda" if available
    quantized_model = trainer.train(train_loader, val_loader)

    # Save
    artifacts = trainer.save("models/quantized/", "malware_smell_qat_int8")

    print(f"\n✓ QAT complete!")
    print(f"  INT8 model: {artifacts.get('int8')}")
    print(f"  QAT checkpoint: {artifacts.get('qat')}")


# ==============================================================================
# Example 4: Validation and Benchmarking
# ==============================================================================


def example_validation():
    """
    Validate quantized model accuracy and performance.

    Compares FP32 baseline vs INT8 quantized model.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Validation and Benchmarking")
    print("=" * 70 + "\n")

    from torch.utils.data import DataLoader

    # Load FP32 model
    from src.models.malware_smell.encoder import VGG19Encoder

    fp32_model = VGG19Encoder(latent_dim=256, pretrained=True)
    fp32_model.eval()

    # Quantize to INT8
    quant_config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
    quantizer = VGG19Quantizer(fp32_model, quant_config)
    int8_model = quantizer.quantize()

    # Create test loader
    test_dataset = CalibrationDataset.from_directory(
        data_dir="data/test/",
        model_type="smell",
        max_samples=200,
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Validate
    validator = QuantizationValidator(fp32_model, int8_model, test_loader)
    metrics = validator.validate()

    # Print detailed results
    metrics.print_summary()

    # Check threshold
    if metrics.passes_threshold(0.02):
        print("\n✓ Quantization PASSED (accuracy degradation < 2%)")
    else:
        print("\n✗ Quantization FAILED (accuracy degradation > 2%)")
        print("  Consider using QAT or increasing calibration samples")

    # Save metrics
    import json

    metrics_path = "models/quantized/validation_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics.to_dict(), f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")


# ==============================================================================
# Example 5: ONNX Export Integration
# ==============================================================================


def example_onnx_export():
    """
    Export quantized model to ONNX format.

    Combines PyTorch quantization with ONNX export.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 5: ONNX Export Integration")
    print("=" * 70 + "\n")

    from src.models.malware_smell.encoder import VGG19Encoder

    # Load and quantize model
    model = VGG19Encoder(latent_dim=256, pretrained=True)
    model.eval()

    quant_config = QuantizationConfig(
        qtype=QuantizationType.DYNAMIC,
        export_onnx=True,
        onnx_opset=17,
    )

    quantizer = VGG19Quantizer(model, quant_config)
    quantized_model = quantizer.quantize()

    # Save (includes ONNX export)
    artifacts = quantizer.save(
        quantized_model,
        "models/quantized/",
        model_name="malware_smell_onnx_int8",
    )

    print(f"\n✓ ONNX export complete!")
    if "onnx" in artifacts:
        print(f"  ONNX model: {artifacts['onnx']}")

        # Verify ONNX model
        try:
            import onnxruntime as ort
            import numpy as np

            sess = ort.InferenceSession(str(artifacts["onnx"]))

            # Test inference
            dummy_input = np.random.randn(1, 3, 64, 64).astype(np.float32)
            result = sess.run(None, {"input": dummy_input})

            print(f"  ONNX inference test: ✓ PASSED")
            print(f"  Output shape: {result[0].shape}")
        except Exception as e:
            print(f"  ONNX inference test: ✗ FAILED ({e})")


# ==============================================================================
# Example 6: Batch Quantization Workflow
# ==============================================================================


def example_batch_workflow():
    """
    Quantize multiple models in a batch workflow.

    Demonstrates production deployment workflow.
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Batch Quantization Workflow")
    print("=" * 70 + "\n")

    from src.models.malware_smell.encoder import VGG19Encoder
    from src.models.byte_transformer.config import ByteTransformerConfig
    from src.models.byte_transformer.model import ByteTransformerModel

    models_to_quantize = [
        {
            "name": "malware_smell",
            "model": VGG19Encoder(latent_dim=256, pretrained=True),
            "quantizer_class": VGG19Quantizer,
            "qtype": QuantizationType.DYNAMIC,
        },
        {
            "name": "byte_transformer",
            "model": ByteTransformerModel(ByteTransformerConfig.small()),
            "quantizer_class": TransformerQuantizer,
            "qtype": QuantizationType.DYNAMIC,
        },
    ]

    results = []

    for spec in models_to_quantize:
        print(f"\nQuantizing {spec['name']}...")

        config = QuantizationConfig(qtype=spec["qtype"])
        quantizer = spec["quantizer_class"](spec["model"], config)
        quantized = quantizer.quantize()

        artifacts = quantizer.save(
            quantized,
            "models/quantized/",
            model_name=f"{spec['name']}_int8",
        )

        results.append({
            "name": spec["name"],
            "artifacts": artifacts,
            "time": quantizer.quantization_time,
        })

    # Summary
    print("\n" + "=" * 70)
    print("BATCH QUANTIZATION SUMMARY")
    print("=" * 70)

    for result in results:
        print(f"\n{result['name']}:")
        print(f"  Time: {result['time']:.2f}s")
        print(f"  Output: {result['artifacts'].get('pytorch')}")

    print("\n✓ Batch quantization complete!")


# ==============================================================================
# Main
# ==============================================================================


def main():
    """Run all examples."""
    import argparse

    parser = argparse.ArgumentParser(description="Quantization examples")
    parser.add_argument(
        "--example",
        type=int,
        choices=[1, 2, 3, 4, 5, 6],
        help="Run specific example (default: all)",
    )

    args = parser.parse_args()

    examples = {
        1: ("Dynamic Quantization", example_dynamic_quantization),
        2: ("Static Quantization", example_static_quantization),
        3: ("QAT", example_qat),
        4: ("Validation", example_validation),
        5: ("ONNX Export", example_onnx_export),
        6: ("Batch Workflow", example_batch_workflow),
    }

    if args.example:
        name, func = examples[args.example]
        print(f"\nRunning Example {args.example}: {name}")
        try:
            func()
        except Exception as e:
            print(f"\n✗ Example failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\nRunning all examples...")
        for idx, (name, func) in examples.items():
            print(f"\n{'='*70}")
            print(f"Running Example {idx}: {name}")
            print(f"{'='*70}")
            try:
                func()
            except Exception as e:
                print(f"\n✗ Example {idx} failed: {e}")
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
