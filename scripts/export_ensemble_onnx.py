#!/usr/bin/env python3
"""
Export the ensemble model (SMELL + ByteTransformer) as a single ONNX model.

This script wraps both the Malware-SMELL VGG-19 encoder and the ByteTransformer
into a single ONNX graph that can be loaded by the Rust agent for offline
ensemble inference.

The exported model:
- Input:  "raw_bytes" -- padded byte tensor [1, max_length] (uint8 values as float32)
- Output: "output"    -- class probabilities [1, num_classes] (combined ensemble)

The internal pipeline:
1. Reshape raw bytes into a grayscale image -> run SMELL encoder -> SMELL logits
2. Pass raw byte windows through transformer encoder -> transformer logits
3. Weighted-average combination of both logit vectors
4. Softmax output

Usage:
    python scripts/export_ensemble_onnx.py \
        --model-dir models/ \
        --transformer-path models/byte_transformer.pt \
        --output models/ensemble.onnx \
        --image-size 64 \
        --max-length 4096

The exported model is suitable for deployment to the Rust agent at:
  Windows: C:\\ProgramData\\Tamandua\\models\\ensemble.onnx
  Linux:   /var/lib/tamandua/models/ensemble.onnx
  macOS:   /Library/Application Support/Tamandua/models/ensemble.onnx
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Ensure project root is on sys.path.
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet


class SMELLBranch(nn.Module):
    """
    SMELL branch: takes a pre-processed image tensor and produces
    class probabilities via Cauchy-kernel marker distances.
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
        self.register_buffer("sim_markers", similarity_markers)
        self.register_buffer("dissim_markers", dissimilarity_markers)
        self.num_classes = num_classes

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        Args:
            image: [B, 3, H, W] preprocessed image tensor.

        Returns:
            [B, num_classes] logits (pre-softmax).
        """
        embedding = self.encoder(image)

        sim_diff = embedding.unsqueeze(1) - self.sim_markers.unsqueeze(0)
        sim_dist = 1.0 / (1.0 + (sim_diff ** 2).sum(dim=2))
        sim_score = sim_dist.sum(dim=1, keepdim=True)

        dissim_diff = embedding.unsqueeze(1) - self.dissim_markers.unsqueeze(0)
        dissim_dist = 1.0 / (1.0 + (dissim_diff ** 2).sum(dim=2))
        dissim_score = dissim_dist.sum(dim=1, keepdim=True)

        total = sim_score + dissim_score + 1e-8
        benign_prob = sim_score / total
        malicious_prob = dissim_score / total

        batch_size = image.size(0)
        if self.num_classes <= 2:
            output = torch.cat([benign_prob, malicious_prob], dim=1)
        else:
            extra_classes = self.num_classes - 2
            per_class = malicious_prob / (extra_classes + 1)
            extra = per_class.expand(batch_size, extra_classes)
            output = torch.cat([benign_prob, per_class, extra], dim=1)

        return output


class BinaryToImage(nn.Module):
    """
    Differentiable binary-to-image conversion for ONNX export.

    Takes a 1D float tensor of byte values [B, max_length] and reshapes into
    a grayscale image [B, 1, image_size, image_size].
    """

    def __init__(self, image_size: int = 64):
        super().__init__()
        self.image_size = image_size

    def forward(self, raw_bytes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            raw_bytes: [B, max_length] byte values as float32, range [0, 255].

        Returns:
            [B, 3, image_size, image_size] normalized image tensor.
        """
        batch_size = raw_bytes.size(0)
        total_pixels = self.image_size * self.image_size

        # Truncate or pad to exactly image_size^2 bytes.
        if raw_bytes.size(1) >= total_pixels:
            pixels = raw_bytes[:, :total_pixels]
        else:
            pad_size = total_pixels - raw_bytes.size(1)
            pixels = torch.nn.functional.pad(raw_bytes, (0, pad_size), value=0.0)

        # Normalize to [0, 1].
        pixels = pixels / 255.0

        # Reshape to image.
        grayscale = pixels.view(batch_size, 1, self.image_size, self.image_size)

        # Repeat to 3 channels (VGG expects RGB).
        return grayscale.repeat(1, 3, 1, 1)


class SimpleTransformerBranch(nn.Module):
    """
    Simplified transformer branch for ONNX export.

    This is a lightweight stand-in that can be replaced with the real
    ByteTransformer weights once they are available.  It processes raw byte
    windows through a small transformer encoder.
    """

    def __init__(
        self,
        max_length: int = 4096,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        num_classes: int = 8,
    ):
        super().__init__()
        self.max_length = max_length
        self.embedding = nn.Embedding(256, d_model)  # byte values 0-255
        self.pos_embedding = nn.Embedding(max_length, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, raw_bytes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            raw_bytes: [B, max_length] byte values as float32.

        Returns:
            [B, num_classes] logits.
        """
        # Clamp and convert to integer indices.
        byte_indices = raw_bytes.clamp(0, 255).long()
        batch_size, seq_len = byte_indices.shape

        # Truncate to max_length.
        if seq_len > self.max_length:
            byte_indices = byte_indices[:, :self.max_length]
            seq_len = self.max_length

        # Embeddings.
        pos_ids = torch.arange(seq_len, device=byte_indices.device).unsqueeze(0).expand(batch_size, -1)
        x = self.embedding(byte_indices) + self.pos_embedding(pos_ids)

        # Transformer encoding.
        encoded = self.transformer(x)

        # Global average pooling over sequence.
        pooled = encoded.mean(dim=1)

        # Classification logits.
        return self.classifier(pooled)


class EnsembleForExport(nn.Module):
    """
    Combined ensemble model for ONNX export.

    Takes raw byte input and runs both the SMELL and transformer branches,
    combining their outputs with a weighted average.
    """

    def __init__(
        self,
        smell_branch: SMELLBranch,
        transformer_branch: SimpleTransformerBranch,
        binary_to_image: BinaryToImage,
        smell_weight: float = 0.4,
        transformer_weight: float = 0.6,
    ):
        super().__init__()
        self.smell_branch = smell_branch
        self.transformer_branch = transformer_branch
        self.binary_to_image = binary_to_image
        self.smell_weight = smell_weight
        self.transformer_weight = transformer_weight

    def forward(self, raw_bytes: torch.Tensor) -> torch.Tensor:
        """
        Args:
            raw_bytes: [B, max_length] byte values as float32 (range [0, 255]).

        Returns:
            [B, num_classes] combined class probabilities.
        """
        # SMELL branch: bytes -> image -> VGG-19 -> probabilities.
        image = self.binary_to_image(raw_bytes)
        smell_output = self.smell_branch(image)

        # Transformer branch: bytes -> transformer -> logits.
        transformer_logits = self.transformer_branch(raw_bytes)
        transformer_output = torch.softmax(transformer_logits, dim=1)

        # Weighted combination.
        combined = (
            self.smell_weight * smell_output
            + self.transformer_weight * transformer_output
        )

        return combined


def build_ensemble(
    model_dir: str,
    latent_dim: int = 256,
    image_size: int = 64,
    max_length: int = 4096,
    num_classes: int = 8,
    smell_weight: float = 0.4,
    transformer_weight: float = 0.6,
) -> EnsembleForExport:
    """Build the ensemble model for export."""

    model_path = Path(model_dir)

    # ---- SMELL branch ----
    encoder = VGG19Encoder(latent_dim=latent_dim, pretrained=True)
    encoder_weights = model_path / "encoder.pt"
    if encoder_weights.exists():
        state_dict = torch.load(encoder_weights, map_location="cpu")
        encoder.load_state_dict(state_dict)
        print(f"Loaded SMELL encoder from {encoder_weights}")
    else:
        print(f"WARNING: No encoder weights at {encoder_weights}, using pretrained VGG-19")
    encoder.eval()

    marker_set = MarkerSet(
        latent_dim=latent_dim,
        num_similarity=3,
        num_dissimilarity=2,
    )
    markers_path = model_path / "markers.pkl"
    if markers_path.exists():
        marker_set.load(markers_path)
        print(f"Loaded markers from {markers_path}")
    else:
        print(f"WARNING: No markers at {markers_path}, using random init")
        marker_set.initialize_random()

    sim_markers = torch.from_numpy(
        np.array(marker_set.similarity_markers, dtype=np.float32)
    )
    dissim_markers = torch.from_numpy(
        np.array(marker_set.dissimilarity_markers, dtype=np.float32)
    )

    smell_branch = SMELLBranch(
        encoder=encoder,
        similarity_markers=sim_markers,
        dissimilarity_markers=dissim_markers,
        num_classes=num_classes,
    )

    # ---- Transformer branch ----
    transformer_branch = SimpleTransformerBranch(
        max_length=max_length,
        num_classes=num_classes,
    )

    # Try to load pre-trained transformer weights.
    transformer_weights_path = model_path / "byte_transformer.pt"
    if transformer_weights_path.exists():
        try:
            state = torch.load(transformer_weights_path, map_location="cpu")
            transformer_branch.load_state_dict(state, strict=False)
            print(f"Loaded transformer weights from {transformer_weights_path}")
        except Exception as e:
            print(f"WARNING: Could not load transformer weights: {e}")
    else:
        print(f"WARNING: No transformer weights at {transformer_weights_path}, using random init")

    # ---- Binary-to-image converter ----
    b2i = BinaryToImage(image_size=image_size)

    # ---- Ensemble ----
    ensemble = EnsembleForExport(
        smell_branch=smell_branch,
        transformer_branch=transformer_branch,
        binary_to_image=b2i,
        smell_weight=smell_weight,
        transformer_weight=transformer_weight,
    )
    ensemble.eval()
    return ensemble


def export_onnx(
    model: nn.Module,
    output_path: str,
    max_length: int = 4096,
    num_classes: int = 8,
    opset_version: int = 17,
) -> None:
    """Export the ensemble to ONNX."""
    dummy_input = torch.randint(0, 256, (1, max_length)).float()

    print(f"Exporting ensemble ONNX model to {output_path} ...")
    print(f"  Input shape:  [1, {max_length}] (raw bytes as float32)")

    with torch.no_grad():
        dummy_output = model(dummy_input)
    print(f"  Output shape: {list(dummy_output.shape)}")

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        opset_version=opset_version,
        input_names=["raw_bytes"],
        output_names=["output"],
        dynamic_axes={
            "raw_bytes": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
        do_constant_folding=True,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Model size: {size_mb:.1f} MB")


def verify_onnx(model_path: str, max_length: int = 4096) -> None:
    """Verify the exported ONNX model."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("WARNING: onnxruntime not available, skipping verification.")
        return

    print(f"Verifying {model_path} ...")
    sess = ort.InferenceSession(model_path)

    for inp in sess.get_inputs():
        print(f"  Input:  name={inp.name}, shape={inp.shape}, type={inp.type}")
    for out in sess.get_outputs():
        print(f"  Output: name={out.name}, shape={out.shape}, type={out.type}")

    dummy = np.random.randint(0, 256, (1, max_length)).astype(np.float32)
    results = sess.run(None, {"raw_bytes": dummy})
    output = results[0]
    print(f"  Output shape: {output.shape}")
    print(f"  Output values: {output[0][:5]}...")
    print(f"  Sum of probabilities: {output[0].sum():.4f}")
    print("  Verification passed.")


def main():
    parser = argparse.ArgumentParser(
        description="Export ensemble model (SMELL + ByteTransformer) to ONNX"
    )
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--output", type=str, default="models/ensemble.onnx")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--num-classes", type=int, default=8)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--smell-weight", type=float, default=0.4)
    parser.add_argument("--transformer-weight", type=float, default=0.6)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-verify", action="store_true")

    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_ensemble(
        model_dir=args.model_dir,
        latent_dim=args.latent_dim,
        image_size=args.image_size,
        max_length=args.max_length,
        num_classes=args.num_classes,
        smell_weight=args.smell_weight,
        transformer_weight=args.transformer_weight,
    )

    export_onnx(
        model=model,
        output_path=str(output_path),
        max_length=args.max_length,
        num_classes=args.num_classes,
        opset_version=args.opset,
    )

    if not args.no_verify:
        verify_onnx(str(output_path), max_length=args.max_length)

    # Save metadata.
    metadata = {
        "model_type": "ensemble",
        "components": ["malware_smell", "byte_transformer"],
        "image_size": args.image_size,
        "max_length": args.max_length,
        "latent_dim": args.latent_dim,
        "num_classes": args.num_classes,
        "opset_version": args.opset,
        "smell_weight": args.smell_weight,
        "transformer_weight": args.transformer_weight,
        "input_name": "raw_bytes",
        "output_name": "output",
        "input_shape": [1, args.max_length],
        "classes": [
            "benign", "trojan", "ransomware", "spyware",
            "adware", "worm", "backdoor", "unknown_malware",
        ][:args.num_classes],
    }
    meta_path = output_path.with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved to {meta_path}")

    print("\nDone. Deploy the ensemble .onnx file to the agent at:")
    print("  Windows: C:\\ProgramData\\Tamandua\\models\\ensemble.onnx")
    print("  Linux:   /var/lib/tamandua/models/ensemble.onnx")
    print("  macOS:   /Library/Application Support/Tamandua/models/ensemble.onnx")


if __name__ == "__main__":
    main()
