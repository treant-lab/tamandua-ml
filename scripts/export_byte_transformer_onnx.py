#!/usr/bin/env python3
"""
Export a fine-tuned ByteTransformer to ONNX format.

This script:
1. Loads the fine-tuned ByteTransformer weights and configuration.
2. Wraps the classification forward pass into a single exportable module.
3. Exports full-precision (FP32) ONNX model with dynamic batch + seq length.
4. Optionally applies INT8 dynamic quantization via ONNX Runtime.
5. Verifies the exported model matches PyTorch output.

Usage:
    python scripts/export_byte_transformer_onnx.py \
        --model-dir models/byte_transformer_finetuned \
        --output models/byte_transformer.onnx \
        --quantize \
        --verify

The exported model expects:
    input_ids      : int64  [batch_size, seq_len]
    attention_mask : int64  [batch_size, seq_len]

And produces:
    output         : float32 [batch_size, num_classes]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.model import ByteTransformerModel


# ---------------------------------------------------------------------------
# Wrapper for clean ONNX export
# ---------------------------------------------------------------------------

class ByteTransformerForExport(nn.Module):
    """Thin wrapper that calls the base model in 'classify' mode and
    applies softmax so the ONNX output is a probability distribution."""

    def __init__(self, base_model: ByteTransformerModel):
        super().__init__()
        self.model = base_model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.model(input_ids, attention_mask, task="classify")
        return torch.softmax(logits, dim=-1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_model(model_dir: str) -> tuple:
    """Load fine-tuned ByteTransformer and its config."""
    model_path = Path(model_dir)
    meta_path = model_path / "byte_transformer_meta.json"

    # Resolve config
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
            variant=meta.get("variant"),
        )
        print(f"Loaded config from {meta_path}")
    else:
        print("WARNING: No metadata found, using base config")
        config = ByteTransformerConfig.base()

    # Instantiate + load weights
    model = ByteTransformerModel(config)

    weights_path = model_path / "byte_transformer.pt"
    if weights_path.exists():
        state_dict = torch.load(weights_path, map_location="cpu")
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {weights_path}")
    else:
        print(f"WARNING: No weights at {weights_path}, exporting random model")

    model.eval()
    return model, config


def export_onnx(
    model: nn.Module,
    config: ByteTransformerConfig,
    output_path: str,
    opset_version: int = 17,
) -> None:
    """Export the wrapped model to ONNX."""
    seq_len = config.max_seq_len
    dummy_ids = torch.randint(0, 256, (1, seq_len), dtype=torch.long)
    dummy_mask = torch.ones(1, seq_len, dtype=torch.long)

    print(f"Exporting ONNX model to {output_path} ...")
    print(f"  Input shape:  input_ids=[1, {seq_len}], attention_mask=[1, {seq_len}]")

    with torch.no_grad():
        dummy_out = model(dummy_ids, dummy_mask)
    print(f"  Output shape: {list(dummy_out.shape)}")

    torch.onnx.export(
        model,
        (dummy_ids, dummy_mask),
        output_path,
        opset_version=opset_version,
        input_names=["input_ids", "attention_mask"],
        output_names=["output"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "output": {0: "batch_size"},
        },
        do_constant_folding=True,
    )

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Full-precision model: {size_mb:.1f} MB")


def quantize_model(input_path: str, output_path: str) -> None:
    """Apply dynamic INT8 quantization via ONNX Runtime."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        print("WARNING: onnxruntime.quantization not available, skipping.")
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


def verify_onnx(
    onnx_path: str,
    pytorch_model: nn.Module,
    config: ByteTransformerConfig,
) -> None:
    """Verify ONNX model output matches PyTorch output."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("WARNING: onnxruntime not available, skipping verification.")
        return

    print(f"Verifying {onnx_path} ...")

    sess = ort.InferenceSession(onnx_path)

    for inp in sess.get_inputs():
        print(f"  Input:  name={inp.name}, shape={inp.shape}, type={inp.type}")
    for out in sess.get_outputs():
        print(f"  Output: name={out.name}, shape={out.shape}, type={out.type}")

    # Generate a reproducible dummy input
    rng = np.random.RandomState(42)
    seq_len = config.max_seq_len
    dummy_ids = rng.randint(0, 256, size=(1, seq_len)).astype(np.int64)
    dummy_mask = np.ones((1, seq_len), dtype=np.int64)

    # ONNX inference
    ort_out = sess.run(None, {
        "input_ids": dummy_ids,
        "attention_mask": dummy_mask,
    })[0]

    # PyTorch inference
    pytorch_model.eval()
    with torch.no_grad():
        pt_out = pytorch_model(
            torch.tensor(dummy_ids, dtype=torch.long),
            torch.tensor(dummy_mask, dtype=torch.long),
        ).numpy()

    # Compare
    max_diff = np.max(np.abs(ort_out - pt_out))
    print(f"  Max absolute diff: {max_diff:.8f}")

    if max_diff < 1e-4:
        print("  Verification PASSED (diff < 1e-4)")
    elif max_diff < 1e-2:
        print("  Verification WARN (diff < 1e-2, likely quantization)")
    else:
        print("  Verification FAILED (diff >= 1e-2)")

    print(f"  ONNX output:    {ort_out[0][:5]}...")
    print(f"  PyTorch output: {pt_out[0][:5]}...")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Export ByteTransformer to ONNX format"
    )
    parser.add_argument("--model-dir", type=str, default="models/byte_transformer_finetuned")
    parser.add_argument("--output", type=str, default="models/byte_transformer.onnx")
    parser.add_argument("--quantize", action="store_true",
                        help="Apply INT8 dynamic quantization")
    parser.add_argument("--quantized-output", type=str, default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action="store_true", default=True)
    parser.add_argument("--no-verify", action="store_true")

    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load
    base_model, config = load_model(args.model_dir)
    export_model = ByteTransformerForExport(base_model)
    export_model.eval()

    # Export FP32
    export_onnx(export_model, config, str(output_path), opset_version=args.opset)

    # Verify FP32
    if not args.no_verify:
        verify_onnx(str(output_path), export_model, config)

    # Quantize
    if args.quantize:
        quant_path = args.quantized_output
        if quant_path is None:
            quant_path = str(output_path.with_suffix("")) + "_int8.onnx"
        quantize_model(str(output_path), quant_path)

        if not args.no_verify:
            # For quantized model we compare against ONNX FP32 rather than
            # PyTorch, since quantization introduces small diffs by design.
            verify_onnx(quant_path, export_model, config)

    # Save deployment metadata
    meta = {
        "model_type": "byte_transformer",
        "variant": config.name,
        "d_model": config.d_model,
        "n_heads": config.n_heads,
        "n_layers": config.n_layers,
        "num_classes": config.num_classes,
        "max_seq_len": config.max_seq_len,
        "opset_version": args.opset,
        "input_names": ["input_ids", "attention_mask"],
        "output_name": "output",
        "input_shapes": {
            "input_ids": ["batch_size", config.max_seq_len],
            "attention_mask": ["batch_size", config.max_seq_len],
        },
        "classes": ["benign", "malicious"],
    }
    meta_path = output_path.with_suffix(".json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nModel metadata saved to {meta_path}")

    print("\nDone. Deploy the .onnx file to the agent at:")
    print("  Windows: C:\\ProgramData\\Tamandua\\models\\byte_transformer.onnx")
    print("  Linux:   /var/lib/tamandua/models/byte_transformer.onnx")
    print("  macOS:   /Library/Application Support/Tamandua/models/byte_transformer.onnx")


if __name__ == "__main__":
    main()
