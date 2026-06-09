#!/usr/bin/env python3
"""
Export Malware-SMELL model to ONNX format with optimization.

This comprehensive export tool:
1. Loads trained PyTorch model
2. Exports to ONNX with dynamic axes
3. Applies graph optimization
4. Optionally applies quantization (INT8, FP16)
5. Validates exported model
6. Saves metadata

Usage:
    # Basic export
    python scripts/export_to_onnx.py --model-dir models/ --output models/malware_smell.onnx

    # Export with INT8 quantization
    python scripts/export_to_onnx.py --model-dir models/ --output models/malware_smell.onnx --quantize int8

    # Export with FP16 quantization for GPU
    python scripts/export_to_onnx.py --model-dir models/ --output models/malware_smell.onnx --quantize fp16

    # Export with full optimization
    python scripts/export_to_onnx.py --model-dir models/ --output models/malware_smell.onnx --optimize all
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import structlog

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.export.onnx_exporter import ONNXExporter
from src.export.model_wrapper import MalwareSMELLONNXWrapper
from src.optimization.quantizer import ONNXQuantizer, QuantizationType
from src.optimization.graph_optimizer import ONNXGraphOptimizer

logger = structlog.get_logger()


def main():
    parser = argparse.ArgumentParser(
        description="Export Malware-SMELL model to ONNX with optimization"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory containing trained model weights",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/malware_smell.onnx",
        help="Output ONNX file path",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=64,
        help="Input image size (default: 64)",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
        help="Latent dimension (default: 256)",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=8,
        help="Number of output classes (default: 8)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--optimize",
        type=str,
        choices=["none", "basic", "extended", "all"],
        default="all",
        help="Graph optimization level (default: all)",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        choices=["none", "int8", "fp16"],
        default="none",
        help="Quantization type (default: none)",
    )
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=100,
        help="Number of calibration samples for static INT8 quantization",
    )
    parser.add_argument(
        "--no-validation",
        action="store_true",
        help="Skip model validation",
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Use fallback export strategies if primary fails",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for model loading (default: cpu)",
    )

    args = parser.parse_args()

    logger.info(
        "Starting ONNX export",
        model_dir=args.model_dir,
        output=args.output,
        image_size=args.image_size,
        optimization=args.optimize,
        quantization=args.quantize,
    )

    # Step 1: Load PyTorch model
    logger.info("Loading PyTorch model")
    try:
        model = MalwareSMELLONNXWrapper.from_trained_model(
            model_dir=args.model_dir,
            latent_dim=args.latent_dim,
            num_classes=args.num_classes,
            device=args.device,
        )
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return 1

    # Step 2: Create dummy input
    dummy_input = torch.randn(1, 3, args.image_size, args.image_size)
    if args.device == "cuda":
        dummy_input = dummy_input.cuda()

    # Step 3: Export to ONNX
    logger.info("Exporting to ONNX")
    exporter = ONNXExporter(
        opset_version=args.opset,
        enable_optimization=(args.optimize != "none"),
        enable_validation=(not args.no_validation),
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_type": "malware_smell",
        "image_size": args.image_size,
        "latent_dim": args.latent_dim,
        "num_classes": args.num_classes,
        "classes": [
            "benign",
            "trojan",
            "ransomware",
            "spyware",
            "adware",
            "worm",
            "backdoor",
            "unknown_malware",
        ][:args.num_classes],
    }

    try:
        if args.fallback:
            success, export_results = exporter.export_with_fallback(
                model=model,
                output_path=str(output_path),
                dummy_input=dummy_input,
                metadata=metadata,
            )
            if not success:
                logger.error("All export strategies failed")
                return 1
        else:
            export_results = exporter.export(
                model=model,
                output_path=str(output_path),
                dummy_input=dummy_input,
                metadata=metadata,
            )

        logger.info("ONNX export successful", results=export_results)

    except Exception as e:
        logger.error(f"Export failed: {e}", exc_info=True)
        return 1

    # Step 4: Graph optimization (if requested)
    if args.optimize != "none":
        logger.info(f"Applying graph optimization: {args.optimize}")

        optimizer = ONNXGraphOptimizer()
        optimized_path = output_path.with_stem(output_path.stem + "_optimized")

        try:
            opt_results = optimizer.optimize(
                model_path=str(output_path),
                output_path=str(optimized_path),
                optimization_level=args.optimize,
            )
            logger.info("Graph optimization successful", results=opt_results)

            # Replace original with optimized
            optimized_path.replace(output_path)

        except Exception as e:
            logger.warning(f"Graph optimization failed: {e}")

    # Step 5: Quantization (if requested)
    if args.quantize != "none":
        logger.info(f"Applying quantization: {args.quantize}")

        quantizer = ONNXQuantizer()

        # Determine quantization type
        if args.quantize == "int8":
            quant_type = QuantizationType.DYNAMIC_INT8
            quant_suffix = "_int8"
        else:  # fp16
            quant_type = QuantizationType.FP16
            quant_suffix = "_fp16"

        quantized_path = output_path.with_stem(output_path.stem + quant_suffix)

        try:
            # Generate calibration data if needed for static quantization
            calibration_data = None
            if quant_type == QuantizationType.STATIC_INT8:
                logger.info(f"Generating {args.calibration_samples} calibration samples")
                calibration_data = np.random.randn(
                    args.calibration_samples,
                    3,
                    args.image_size,
                    args.image_size,
                ).astype(np.float32)

            quant_results = quantizer.quantize(
                model_path=str(output_path),
                output_path=str(quantized_path),
                quantization_type=quant_type,
                calibration_data=calibration_data,
            )
            logger.info("Quantization successful", results=quant_results)

            # Validate quantized model
            if not args.no_validation:
                logger.info("Validating quantized model")
                test_data = np.random.randn(10, 3, args.image_size, args.image_size)
                validation_results = quantizer.validate_quantized_model(
                    original_model_path=str(output_path),
                    quantized_model_path=str(quantized_path),
                    test_data=test_data,
                )
                logger.info("Validation results", results=validation_results)

        except Exception as e:
            logger.error(f"Quantization failed: {e}", exc_info=True)

    # Step 6: Print summary
    print("\n" + "=" * 80)
    print("ONNX Export Summary")
    print("=" * 80)
    print(f"Output model: {output_path}")
    print(f"Model size: {output_path.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"Opset version: {args.opset}")
    print(f"Input shape: [1, 3, {args.image_size}, {args.image_size}]")
    print(f"Output classes: {args.num_classes}")

    if args.optimize != "none":
        print(f"Optimization: {args.optimize}")

    if args.quantize != "none":
        print(f"Quantization: {args.quantize}")
        print(f"Quantized model: {quantized_path}")
        print(f"Quantized size: {quantized_path.stat().st_size / (1024 * 1024):.2f} MB")

    print("\nDeployment paths:")
    print("  Windows: C:\\ProgramData\\Tamandua\\models\\malware_smell.onnx")
    print("  Linux:   /var/lib/tamandua/models/malware_smell.onnx")
    print("  macOS:   /Library/Application Support/Tamandua/models/malware_smell.onnx")
    print("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
