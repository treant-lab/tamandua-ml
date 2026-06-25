#!/usr/bin/env python3
"""Build a synthetic ML-3 agent parity fixture for Malware-SMELL ONNX.

The fixture contains deterministic synthetic byte samples and expected Python
ONNX Runtime outputs. It is intended for the Rust agent parity test once the
agent can be built with the `onnx` feature. It does not include raw malware.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

LABELS = [
    "benign",
    "trojan",
    "ransomware",
    "spyware",
    "adware",
    "worm",
    "backdoor",
    "unknown_malware",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def make_samples() -> list[tuple[str, bytes, str]]:
    rng = random.Random(0x54414D4D4C33)  # "TAMML3"

    pe_like = bytearray()
    pe_like.extend(b"MZ")
    pe_like.extend(bytes([0] * 58))
    pe_like.extend(b"PE\x00\x00")
    pattern = b"\x55\x8B\xEC\x83\xEC\x10\x89\x4D\xFC"
    while len(pe_like) < 4096:
        pe_like.extend(pattern)
        pe_like.extend(b"TamanduaSyntheticGoodware\x00")

    high_entropy = bytes(rng.randrange(0, 256) for _ in range(4096))
    short_script = (
        b"powershell -NoProfile -ExecutionPolicy Bypass "
        b"Write-Output TamanduaSyntheticParity"
    )
    alternating = bytes((0x00 if i % 2 == 0 else 0xFF) for i in range(1024))
    structured = (b"SECTION.text\x00" * 200) + (b"IMPORT.KERNEL32.dll\x00" * 120)

    return [
        ("empty", b"", "empty synthetic input"),
        ("pe_like_4096", bytes(pe_like[:4096]), "PE-like synthetic structured bytes"),
        ("high_entropy_4096", high_entropy, "deterministic high-entropy synthetic bytes"),
        ("short_script", short_script, "short script-like synthetic text bytes"),
        ("alternating_1024", alternating, "alternating byte pattern synthetic bytes"),
        ("structured_4096", structured[:4096], "structured repeated-token synthetic bytes"),
    ]


def bytes_to_tensor(data: bytes, image_size: int) -> np.ndarray:
    total_pixels = image_size * image_size
    raw = np.frombuffer(data[:total_pixels], dtype=np.uint8)
    if raw.size < total_pixels:
        raw = np.pad(raw, (0, total_pixels - raw.size), mode="constant", constant_values=0)
    image = raw.reshape((image_size, image_size)).astype(np.float32) / 255.0
    chw = np.repeat(image[None, :, :], 3, axis=0)
    return chw[None, :, :, :].astype(np.float32)


def load_session(onnx_model: Path) -> tuple[Any, Any]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime is required to build the fixture") from exc

    session = ort.InferenceSession(str(onnx_model), providers=["CPUExecutionProvider"])
    return ort, session


def build_fixture(args: argparse.Namespace) -> dict[str, Any]:
    onnx_model = Path(args.onnx_model)
    onnx_metadata = onnx_model.with_suffix(".json")
    if not onnx_metadata.exists() or not onnx_metadata.is_file():
        raise FileNotFoundError(f"ONNX metadata sidecar is required for ML-3 fixture: {onnx_metadata}")
    ort, session = load_session(onnx_model)
    input_info = session.get_inputs()[0]
    output_info = session.get_outputs()[0]

    samples = []
    for sample_id, data, description in make_samples():
        tensor = bytes_to_tensor(data, args.image_size)
        output = session.run([output_info.name], {input_info.name: tensor})[0][0]
        predicted_index = int(np.argmax(output))
        confidence = float(output[predicted_index])
        samples.append(
            {
                "sample_id": sample_id,
                "description": description,
                "raw_sha256": sha256_bytes(data),
                "raw_size_bytes": len(data),
                "raw_base64": base64.b64encode(data).decode("ascii"),
                "expected": {
                    "predicted_index": predicted_index,
                    "predicted_class": LABELS[predicted_index],
                    "confidence": confidence,
                    "is_malicious": predicted_index != 0,
                    "probabilities": [float(value) for value in output.tolist()],
                },
            }
        )

    return {
        "api_version": "tamandua.io/ml-agent-parity-fixture/v1",
        "kind": "MLAgentParityFixture",
        "metadata": {
            "fixture_id": args.fixture_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml",
            "git_commit": args.git_commit,
            "claim_boundary": "Synthetic ML-3 fixture only; does not include raw malware and does not prove agent parity until run by the Rust agent.",
        },
        "model_contract_ref": args.model_contract_ref,
        "onnx_model": {
            "path": str(onnx_model),
            "sha256": sha256_file(onnx_model),
            "metadata_path": str(onnx_metadata),
            "metadata_sha256": sha256_file(onnx_metadata),
        },
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
        },
        "input": {
            "name": input_info.name,
            "shape": input_info.shape,
            "dtype": input_info.type,
            "image_size": args.image_size,
            "preprocessing": "binary_to_image_64_rgb_v1",
        },
        "output": {
            "name": output_info.name,
            "shape": output_info.shape,
            "dtype": output_info.type,
            "labels": LABELS,
        },
        "agent_tolerance": {
            "max_abs_probability_delta": args.max_delta,
            "verdict_agreement_required": 1.0,
        },
        "samples": samples,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fixture-id", required=True)
    parser.add_argument(
        "--model-contract-ref",
        default="docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json",
    )
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-delta", type=float, default=1e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fixture = build_fixture(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "fixture_id": fixture["metadata"]["fixture_id"],
                "samples": len(fixture["samples"]),
                "output": str(output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
