#!/usr/bin/env python3
"""
Export the trained Malware-SMELL PyTorch model to ONNX format.

This script:
1. Loads the trained VGG-19 encoder and marker weights.
2. Wraps them into a single forward-pass model suitable for ONNX export.
3. Exports full-precision (FP32) ONNX model.
4. Optionally applies INT8 dynamic quantization via ONNX Runtime.
5. Prints model size comparison.

Usage:
    python scripts/export_onnx.py \\
        --model-dir models/ \\
        --output models/malware_smell.onnx \\
        --quantize \\
        --image-size 64

The exported model expects input named "input" with shape [1, 3, H, W]
and produces output named "output" with shape [1, num_classes].
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Ensure project root is on sys.path so relative imports work.
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet


DEFAULT_CONTRACT_REF = "docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json"


class MalwareSMELLForExport(nn.Module):
    """
    Wrapper model that combines the VGG-19 encoder with marker-based
    classification into a single forward pass suitable for ONNX export.

    The forward method:
    1. Encodes the input image through VGG-19 to get a latent embedding.
    2. Computes Cauchy-kernel distances to similarity and dissimilarity markers.
    3. Returns a probability vector over classes:
       [benign_prob, malicious_prob, ...]

    For zero-shot mode (no KNN) the output is [benign_prob, malicious_prob]
    where benign_prob = sum(sim_distances) / total and malicious_prob = 1 - benign_prob.
    """

    def __init__(
        self,
        encoder: VGG19Encoder,
        similarity_markers: torch.Tensor,
        dissimilarity_markers: torch.Tensor,
        num_classes: int = 8,
    ):
        super().__init__()
        self.encoder = encoder
        # Register markers as buffers so they are included in the ONNX graph.
        self.register_buffer("sim_markers", similarity_markers)
        self.register_buffer("dissim_markers", dissimilarity_markers)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            Class probabilities [B, num_classes]
        """
        # Encode to latent space [B, latent_dim]
        embedding = self.encoder(x)

        # Cauchy kernel distances to similarity markers
        # sim_markers: [num_sim, latent_dim]
        # embedding:   [B, latent_dim]
        sim_diff = embedding.unsqueeze(1) - self.sim_markers.unsqueeze(0)  # [B, num_sim, D]
        sim_dist = 1.0 / (1.0 + (sim_diff ** 2).sum(dim=2))  # [B, num_sim]
        sim_score = sim_dist.sum(dim=1, keepdim=True)  # [B, 1]

        # Cauchy kernel distances to dissimilarity markers
        dissim_diff = embedding.unsqueeze(1) - self.dissim_markers.unsqueeze(0)
        dissim_dist = 1.0 / (1.0 + (dissim_diff ** 2).sum(dim=2))
        dissim_score = dissim_dist.sum(dim=1, keepdim=True)

        # Normalize to probabilities
        total = sim_score + dissim_score + 1e-8
        benign_prob = sim_score / total       # [B, 1]
        malicious_prob = dissim_score / total  # [B, 1]

        # Build output: [benign, malicious, zeros for other classes...]
        batch_size = x.size(0)
        if self.num_classes <= 2:
            output = torch.cat([benign_prob, malicious_prob], dim=1)
        else:
            # Distribute malicious probability across remaining classes evenly
            # (the real distribution would come from KNN, but we cannot export
            # KNN to ONNX, so we use a uniform split as a reasonable fallback).
            extra_classes = self.num_classes - 2
            per_class = malicious_prob / (extra_classes + 1)
            extra = per_class.expand(batch_size, extra_classes)
            output = torch.cat([benign_prob, per_class, extra], dim=1)

        return output


def load_model(
    model_dir: str,
    latent_dim: int = 256,
    image_size: int = 64,
    num_sim_markers: int = 3,
    num_dissim_markers: int = 2,
    num_classes: int = 8,
    pretrained: bool = True,
) -> MalwareSMELLForExport:
    """Load trained weights and build the exportable model."""

    model_path = Path(model_dir)

    # Load encoder
    encoder = VGG19Encoder(latent_dim=latent_dim, pretrained=pretrained)

    encoder_weights = model_path / "encoder.pt"
    if encoder_weights.exists():
        state_dict = torch.load(encoder_weights, map_location="cpu")
        encoder.load_state_dict(state_dict)
        print(f"Loaded encoder weights from {encoder_weights}")
    else:
        print(f"WARNING: No encoder weights at {encoder_weights}, using pretrained VGG-19")

    encoder.eval()

    # Load markers
    marker_set = MarkerSet(
        latent_dim=latent_dim,
        num_similarity=num_sim_markers,
        num_dissimilarity=num_dissim_markers,
    )

    markers_path = model_path / "markers.pkl"
    if markers_path.exists():
        marker_set.load(markers_path)
        print(f"Loaded markers from {markers_path}")
    else:
        print(f"WARNING: No markers at {markers_path}, using random initialization")
        marker_set.initialize_random()

    # Convert markers to tensors
    sim_markers = torch.from_numpy(
        np.array(marker_set.similarity_markers, dtype=np.float32)
    )
    dissim_markers = torch.from_numpy(
        np.array(marker_set.dissimilarity_markers, dtype=np.float32)
    )

    # Build exportable model
    model = MalwareSMELLForExport(
        encoder=encoder,
        similarity_markers=sim_markers,
        dissimilarity_markers=dissim_markers,
        num_classes=num_classes,
    )
    model.eval()

    return model


def export_onnx(
    model: nn.Module,
    output_path: str,
    image_size: int = 64,
    opset_version: int = 17,
) -> None:
    """Export the model to ONNX format."""

    dummy_input = torch.randn(1, 3, image_size, image_size)

    print(f"Exporting ONNX model to {output_path} ...")
    print(f"  Input shape:  [1, 3, {image_size}, {image_size}]")

    # Trace the output shape
    with torch.no_grad():
        dummy_output = model(dummy_input)
    print(f"  Output shape: {list(dummy_output.shape)}")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=opset_version,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        do_constant_folding=True,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Full-precision model: {size_mb:.1f} MB")


def quantize_model(input_path: str, output_path: str) -> None:
    """Apply dynamic INT8 quantization using ONNX Runtime."""

    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("WARNING: onnxruntime.quantization not available, skipping quantization.")
        print("  Install with: pip install onnxruntime")
        return

    print(f"Quantizing model to {output_path} ...")

    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
    )

    full_size = os.path.getsize(input_path) / (1024 * 1024)
    quant_size = os.path.getsize(output_path) / (1024 * 1024)
    reduction = (1 - quant_size / full_size) * 100

    print(f"  Full-precision: {full_size:.1f} MB")
    print(f"  Quantized:      {quant_size:.1f} MB")
    print(f"  Size reduction:  {reduction:.1f}%")


def verify_onnx(model_path: str, image_size: int = 64) -> None:
    """Quick sanity check: load the ONNX model and run a dummy inference."""

    try:
        import onnxruntime as ort
    except ImportError:
        print("WARNING: onnxruntime not available, skipping verification.")
        return

    print(f"Verifying {model_path} ...")

    sess = ort.InferenceSession(model_path)

    # Print input/output info
    for inp in sess.get_inputs():
        print(f"  Input:  name={inp.name}, shape={inp.shape}, type={inp.type}")
    for out in sess.get_outputs():
        print(f"  Output: name={out.name}, shape={out.shape}, type={out.type}")

    # Run dummy inference
    dummy = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    results = sess.run(None, {"input": dummy})
    output = results[0]
    print(f"  Dummy inference output shape: {output.shape}")
    print(f"  Dummy inference output:       {output[0][:5]}...")
    print("  Verification passed.")


def build_metadata(args: argparse.Namespace) -> dict:
    return {
        "api_version": "tamandua.io/ml-model-contract/v1",
        "contract_ref": args.contract_ref,
        "model_type": "malware_smell",
        "model_contract_type": "malware_smell_onnx",
        "image_size": args.image_size,
        "latent_dim": args.latent_dim,
        "num_classes": args.num_classes,
        "opset_version": args.opset,
        "pretrained": not args.no_pretrained,
        "input_name": "input",
        "output_name": "output",
        "input_shape": [1, 3, args.image_size, args.image_size],
        "input_format": "image_nchw",
        "input_dtype": "float32",
        "preprocessing_version": "binary_to_image_64_rgb_v1",
        "normalization": "byte_div_255",
        "channel_policy": "replicate_grayscale_to_rgb",
        "malicious_threshold": 0.7,
        "malicious_rule": "predicted_index_not_0_and_confidence_gte_threshold",
        "classes": [
            "benign", "trojan", "ransomware", "spyware",
            "adware", "worm", "backdoor", "unknown_malware",
        ][:args.num_classes],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Export Malware-SMELL model to ONNX format"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="models",
        help="Directory containing trained model weights (default: models/)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/malware_smell.onnx",
        help="Output ONNX file path (default: models/malware_smell.onnx)",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Apply INT8 dynamic quantization",
    )
    parser.add_argument(
        "--quantized-output",
        type=str,
        default=None,
        help="Output path for quantized model (default: <output>_int8.onnx)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=64,
        help="Input image size (must match training, default: 64)",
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
        "--no-pretrained",
        action="store_true",
        help="Do not download/use ImageNet VGG-19 weights before loading encoder.pt",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Verify the exported model with a dummy inference",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip verification",
    )
    parser.add_argument(
        "--contract-ref",
        default=DEFAULT_CONTRACT_REF,
        help="Model contract reference to write into ONNX metadata",
    )

    args = parser.parse_args()

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load and export
    model = load_model(
        model_dir=args.model_dir,
        latent_dim=args.latent_dim,
        image_size=args.image_size,
        num_classes=args.num_classes,
        pretrained=not args.no_pretrained,
    )

    export_onnx(
        model=model,
        output_path=str(output_path),
        image_size=args.image_size,
        opset_version=args.opset,
    )

    # Quantize
    if args.quantize:
        quant_path = args.quantized_output
        if quant_path is None:
            quant_path = str(output_path.with_suffix("")) + "_int8.onnx"
        quantize_model(str(output_path), quant_path)

        # Also verify quantized model
        if not args.no_verify:
            verify_onnx(quant_path, image_size=args.image_size)

    # Verify full-precision model
    if not args.no_verify:
        verify_onnx(str(output_path), image_size=args.image_size)

    # Save metadata alongside the model
    metadata = build_metadata(args)
    meta_path = output_path.with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nModel metadata saved to {meta_path}")

    print("\nDone. Deploy the .onnx file to the agent at:")
    print("  Windows: C:\\ProgramData\\Tamandua\\models\\malware_smell.onnx")
    print("  Linux:   /var/lib/tamandua/models/malware_smell.onnx")
    print("  macOS:   /Library/Application Support/Tamandua/models/malware_smell.onnx")


if __name__ == "__main__":
    main()
