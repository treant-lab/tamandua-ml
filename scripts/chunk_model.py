#!/usr/bin/env python3
"""
Model Chunking Script for Incremental Loading

This script splits a PyTorch or ONNX model into layer-wise chunks that can be
loaded incrementally by the Rust agent. This enables:

1. Reduced memory footprint (load layers on-demand)
2. Faster startup time (don't load full model at once)
3. LRU caching of hot layers

Usage:
    python chunk_model.py \
        --input models/malware_smell.onnx \
        --output models/malware_smell_chunked/ \
        --format onnx \
        --compress

The output directory will contain:
    - manifest.json - Model metadata and chunk index
    - layer_*.chunk - Individual layer weight files
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, List, Any, Tuple

import numpy as np
import onnx
from onnx import numpy_helper
import torch


# Chunk file format constants
CHUNK_MAGIC = b"TAMC"  # Tamandua Model Chunk
CHUNK_VERSION = 1


def compute_sha256(data: bytes) -> str:
    """Compute SHA256 hash of data."""
    return hashlib.sha256(data).hexdigest()


def serialize_f32_weights(weights: np.ndarray) -> bytes:
    """Serialize f32 numpy array to little-endian bytes."""
    return weights.astype(np.float32).tobytes(order='C')


def write_chunk_file(
    output_path: Path,
    layer_id: str,
    layer_type: str,
    weight_shape: List[int],
    weights: np.ndarray,
    dependencies: List[str],
    compress: bool = False,
) -> Tuple[int, str]:
    """
    Write a model chunk to disk.

    Returns:
        Tuple of (file_size, checksum)
    """
    # Serialize weights
    weight_data = serialize_f32_weights(weights.flatten())

    # Optionally compress
    if compress:
        import zstandard as zstd
        compressor = zstd.ZstdCompressor(level=3)
        weight_data = compressor.compress(weight_data)

    # Compute checksum
    checksum_bytes = hashlib.sha256(weight_data).digest()

    # Build metadata
    metadata = {
        "layer_id": layer_id,
        "layer_type": layer_type,
        "weight_shape": weight_shape,
        "weight_count": int(np.prod(weight_shape)),
        "weight_bytes": int(np.prod(weight_shape) * 4),
        "compressed": compress,
        "dependencies": dependencies,
    }
    metadata_json = json.dumps(metadata).encode('utf-8')

    # Write chunk file
    with open(output_path, 'wb') as f:
        # Header
        f.write(CHUNK_MAGIC)
        f.write(struct.pack('<I', CHUNK_VERSION))

        # Metadata (length-prefixed JSON)
        f.write(struct.pack('<I', len(metadata_json)))
        f.write(metadata_json)

        # Weight data (length-prefixed)
        f.write(struct.pack('<Q', len(weight_data)))
        f.write(weight_data)

        # Checksum
        f.write(checksum_bytes)

    file_size = output_path.stat().st_size
    file_checksum = compute_sha256(output_path.read_bytes())

    return file_size, file_checksum


def chunk_onnx_model(
    model_path: Path,
    output_dir: Path,
    compress: bool = False,
) -> Dict[str, Any]:
    """
    Split an ONNX model into layer chunks.

    Returns:
        Manifest dictionary
    """
    print(f"Loading ONNX model: {model_path}")
    model = onnx.load(str(model_path))

    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract model metadata
    graph = model.graph
    input_shape = []
    output_shape = []

    if len(graph.input) > 0:
        input_tensor = graph.input[0]
        input_shape = [
            dim.dim_value if dim.HasField('dim_value') else -1
            for dim in input_tensor.type.tensor_type.shape.dim
        ]

    if len(graph.output) > 0:
        output_tensor = graph.output[0]
        output_shape = [
            dim.dim_value if dim.HasField('dim_value') else -1
            for dim in output_tensor.type.tensor_type.shape.dim
        ]

    # Extract initializers (weights and biases)
    initializers = {init.name: init for init in graph.initializer}

    # Build node dependencies
    node_dependencies: Dict[str, List[str]] = {}
    for i, node in enumerate(graph.node):
        deps = []
        for input_name in node.input:
            # Find which node produced this input
            for j, prev_node in enumerate(graph.node[:i]):
                if input_name in prev_node.output:
                    deps.append(f"node_{j}_{prev_node.op_type}")
                    break
        node_dependencies[f"node_{i}_{node.op_type}"] = deps

    chunks = []
    layer_idx = 0

    # Chunk each node with weights
    for node_idx, node in enumerate(graph.node):
        layer_id = f"node_{node_idx}_{node.op_type}"

        # Extract weights from this node
        node_weights = []
        for input_name in node.input:
            if input_name in initializers:
                tensor = initializers[input_name]
                weights = numpy_helper.to_array(tensor)
                node_weights.append((input_name, weights))

        if not node_weights:
            # No weights in this node, skip
            continue

        # For nodes with multiple weights (e.g., Conv: weight + bias), combine them
        if len(node_weights) == 1:
            weight_name, weights = node_weights[0]
            weight_shape = list(weights.shape)
        else:
            # Concatenate weights (simplified - may need custom logic per layer type)
            all_weights = [w for _, w in node_weights]
            weights = np.concatenate([w.flatten() for w in all_weights])
            weight_shape = [weights.size]

        # Write chunk
        chunk_filename = f"layer_{layer_idx:03d}_{node.op_type}.chunk"
        chunk_path = output_dir / chunk_filename

        dependencies = node_dependencies.get(layer_id, [])
        # Filter to only dependencies that have weights (exist in chunks)
        dependencies = [d for d in dependencies if any(c['layer_id'] == d for c in chunks)]

        file_size, file_checksum = write_chunk_file(
            chunk_path,
            layer_id=layer_id,
            layer_type=node.op_type,
            weight_shape=weight_shape,
            weights=weights,
            dependencies=dependencies,
            compress=compress,
        )

        chunks.append({
            "layer_id": layer_id,
            "file_name": chunk_filename,
            "file_size": file_size,
            "checksum": file_checksum,
        })

        print(f"  [{layer_idx}] {layer_id}: {weight_shape} ({file_size:,} bytes)")
        layer_idx += 1

    # Build manifest
    manifest = {
        "model_name": model_path.stem,
        "model_version": "1.0.0",
        "input_shape": input_shape,
        "output_shape": output_shape,
        "num_layers": len(chunks),
        "chunks": chunks,
    }

    # Write manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nChunked {len(chunks)} layers to {output_dir}")
    print(f"Total size: {sum(c['file_size'] for c in chunks):,} bytes")

    return manifest


def chunk_pytorch_model(
    model_path: Path,
    output_dir: Path,
    compress: bool = False,
) -> Dict[str, Any]:
    """
    Split a PyTorch model (.pt or .pth) into layer chunks.

    Returns:
        Manifest dictionary
    """
    print(f"Loading PyTorch model: {model_path}")

    # Load state dict
    state_dict = torch.load(model_path, map_location='cpu')

    # If the file contains the full model, extract state_dict
    if isinstance(state_dict, torch.nn.Module):
        state_dict = state_dict.state_dict()

    output_dir.mkdir(parents=True, exist_ok=True)

    chunks = []
    layer_idx = 0

    # Build dependency graph (heuristic: sequential layers depend on previous)
    layer_names = sorted(state_dict.keys())

    for layer_name in layer_names:
        weights = state_dict[layer_name]

        # Skip non-tensor entries
        if not isinstance(weights, torch.Tensor):
            continue

        # Convert to numpy
        weights_np = weights.cpu().numpy()
        weight_shape = list(weights_np.shape)

        # Determine layer type from name (heuristic)
        if 'conv' in layer_name.lower():
            layer_type = 'Conv'
        elif 'fc' in layer_name.lower() or 'linear' in layer_name.lower():
            layer_type = 'Linear'
        elif 'bn' in layer_name.lower() or 'batch' in layer_name.lower():
            layer_type = 'BatchNorm'
        else:
            layer_type = 'Unknown'

        layer_id = f"{layer_name}"

        # Dependency: previous layer (simple sequential assumption)
        dependencies = []
        if layer_idx > 0:
            prev_layer = layer_names[layer_idx - 1]
            dependencies = [prev_layer]

        # Write chunk
        chunk_filename = f"layer_{layer_idx:03d}.chunk"
        chunk_path = output_dir / chunk_filename

        file_size, file_checksum = write_chunk_file(
            chunk_path,
            layer_id=layer_id,
            layer_type=layer_type,
            weight_shape=weight_shape,
            weights=weights_np,
            dependencies=dependencies,
            compress=compress,
        )

        chunks.append({
            "layer_id": layer_id,
            "file_name": chunk_filename,
            "file_size": file_size,
            "checksum": file_checksum,
        })

        print(f"  [{layer_idx}] {layer_id}: {weight_shape} ({file_size:,} bytes)")
        layer_idx += 1

    # Build manifest (input/output shapes not available without model architecture)
    manifest = {
        "model_name": model_path.stem,
        "model_version": "1.0.0",
        "input_shape": [-1],  # Unknown
        "output_shape": [-1],  # Unknown
        "num_layers": len(chunks),
        "chunks": chunks,
    }

    # Write manifest
    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\nChunked {len(chunks)} layers to {output_dir}")
    print(f"Total size: {sum(c['file_size'] for c in chunks):,} bytes")

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Split ML model into chunks for incremental loading"
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input model file (.onnx, .pt, .pth)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for chunks",
    )
    parser.add_argument(
        "--format",
        choices=["onnx", "pytorch", "auto"],
        default="auto",
        help="Model format (auto-detect from extension)",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Compress chunks with zstd",
    )

    args = parser.parse_args()

    # Auto-detect format
    if args.format == "auto":
        suffix = args.input.suffix.lower()
        if suffix == ".onnx":
            args.format = "onnx"
        elif suffix in [".pt", ".pth"]:
            args.format = "pytorch"
        else:
            raise ValueError(f"Cannot auto-detect format from extension: {suffix}")

    # Chunk model
    if args.format == "onnx":
        manifest = chunk_onnx_model(args.input, args.output, args.compress)
    elif args.format == "pytorch":
        manifest = chunk_pytorch_model(args.input, args.output, args.compress)
    else:
        raise ValueError(f"Unsupported format: {args.format}")

    print("\n✓ Model chunking complete!")
    print(f"  Manifest: {args.output / 'manifest.json'}")
    print(f"  Chunks: {manifest['num_layers']}")


if __name__ == "__main__":
    main()
