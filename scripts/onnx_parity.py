#!/usr/bin/env python3
"""Run PyTorch-vs-ONNX parity for a Malware-SMELL export.

This script is for ML-2 parity validation. It does not measure production
quality; it verifies that the exported ONNX graph returns the same practical
outputs as the PyTorch export wrapper on a frozen local sample set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_onnx import load_model  # noqa: E402
from src.preprocessing.binary_to_image import binary_to_image  # noqa: E402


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def collect_samples(data_dir: Path, samples_per_class: int) -> list[tuple[Path, str]]:
    samples: list[tuple[Path, str]] = []
    for label, subdir in (("goodware", "goodware"), ("malware", "malware")):
        root = data_dir / subdir
        if not root.is_dir():
            raise FileNotFoundError(f"missing sample directory: {root}")

        files = [
            path
            for path in sorted(root.iterdir())
            if path.is_file() and path.suffix.lower() in {".bin", ".exe", ".dll", ".bytes"}
        ]
        if len(files) < samples_per_class:
            raise ValueError(
                f"{root} has {len(files)} usable files; need {samples_per_class}"
            )
        samples.extend((path, label) for path in files[:samples_per_class])
    return samples


def bytes_to_tensor(data: bytes, image_size: int) -> np.ndarray:
    image = binary_to_image(data, size=image_size)
    chw = np.repeat(image[None, :, :], 3, axis=0)
    return chw[None, :, :, :].astype(np.float32)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float32), q))


def load_onnx_session(onnx_model: Path) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("onnxruntime is required for ONNX parity") from exc

    session = ort.InferenceSession(str(onnx_model), providers=["CPUExecutionProvider"])
    return ort, session


def run_parity(args: argparse.Namespace) -> dict[str, Any]:
    model_dir = Path(args.model_dir)
    onnx_model = Path(args.onnx_model)
    data_dir = Path(args.data_dir)

    samples = collect_samples(data_dir, args.samples_per_class)

    torch_model = load_model(
        model_dir=str(model_dir),
        latent_dim=args.latent_dim,
        image_size=args.image_size,
        num_classes=args.num_classes,
        pretrained=not args.no_pretrained,
    )
    torch_model.eval()

    ort, session = load_onnx_session(onnx_model)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    sample_results: list[dict[str, Any]] = []
    max_abs_deltas: list[float] = []
    mean_abs_deltas: list[float] = []
    confidence_deltas: list[float] = []
    verdict_matches = 0

    with torch.no_grad():
        for path, label in samples:
            data = path.read_bytes()
            tensor_np = bytes_to_tensor(data, args.image_size)
            tensor_torch = torch.from_numpy(tensor_np)

            torch_probs = torch_model(tensor_torch).cpu().numpy()[0]
            onnx_probs = session.run([output_name], {input_name: tensor_np})[0][0]

            delta = np.abs(torch_probs - onnx_probs)
            torch_index = int(np.argmax(torch_probs))
            onnx_index = int(np.argmax(onnx_probs))
            torch_confidence = float(torch_probs[torch_index])
            onnx_confidence = float(onnx_probs[onnx_index])
            verdict_match = torch_index == onnx_index

            if verdict_match:
                verdict_matches += 1
            max_abs_deltas.append(float(delta.max()))
            mean_abs_deltas.append(float(delta.mean()))
            confidence_deltas.append(abs(torch_confidence - onnx_confidence))

            sample_results.append(
                {
                    "path": str(path),
                    "sha256": sha256_bytes(data),
                    "label": label,
                    "torch_index": torch_index,
                    "torch_label": LABELS[torch_index] if torch_index < len(LABELS) else str(torch_index),
                    "torch_confidence": torch_confidence,
                    "onnx_index": onnx_index,
                    "onnx_label": LABELS[onnx_index] if onnx_index < len(LABELS) else str(onnx_index),
                    "onnx_confidence": onnx_confidence,
                    "verdict_match": verdict_match,
                    "max_abs_delta": float(delta.max()),
                    "mean_abs_delta": float(delta.mean()),
                }
            )

    total = len(sample_results)
    agreement = verdict_matches / total if total else 0.0
    parity_summary = {
        "samples": total,
        "verdict_matches": verdict_matches,
        "verdict_agreement": agreement,
        "max_abs_delta": max(max_abs_deltas, default=0.0),
        "mean_abs_delta": float(np.mean(mean_abs_deltas)) if mean_abs_deltas else None,
        "confidence_delta_p95": percentile(confidence_deltas, 95),
    }

    report = {
        "api_version": "tamandua.io/ml-benchmark-report/v1",
        "kind": "MLBenchmarkReport",
        "metadata": {
            "report_id": args.report_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-parity",
            "git_commit": args.git_commit,
            "command": " ".join(sys.argv),
        },
        "lane": "ML-2",
        "subject": {
            "type": "onnx_model",
            "name": "malware-smell-onnx-parity",
            "version": args.version,
            "artifact_hashes": {
                "onnx_model": sha256_file(onnx_model),
                "metadata": sha256_file(onnx_model.with_suffix(".json"))
                if onnx_model.with_suffix(".json").exists()
                else "",
            },
            "input_contract": {
                "name": "malware-smell-onnx-agent-v1",
                "input_name": "input",
                "shape": [1, 3, args.image_size, args.image_size],
                "preprocessing": "Binary bytes rendered to 64x64 grayscale and repeated to 3 channels.",
                "threshold": 0.7,
            },
        },
        "dataset": {
            "dataset_id": f"local-parity-{total}-samples",
            "manifest_ref": str(data_dir),
            "sample_counts": {
                "total": total,
                "malware": args.samples_per_class,
                "goodware": args.samples_per_class,
                "unknown": 0,
            },
        },
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "onnxruntime_version": ort.__version__,
            "rust_version": None,
            "agent_features": [],
        },
        "metrics": {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "false_positive_rate": None,
            "false_negative_rate": None,
            "roc_auc": None,
            "verdict_agreement": agreement,
            "confidence_delta_p95": percentile(confidence_deltas, 95),
            "latency_ms_p50": None,
            "latency_ms_p95": None,
            "latency_ms_p99": None,
            "throughput_per_second": None,
            "memory_mb_peak": None,
            "ml_contribution": {
                "ml_only": 0,
                "ml_assisted": 0,
                "deterministic_only": 0,
                "missed": 0,
            },
        },
        "quality_gate": {
            "status": "pass" if agreement >= args.min_agreement and max(max_abs_deltas, default=0) <= args.max_delta else "fail",
            "checks": [
                {
                    "name": "verdict_agreement",
                    "status": "pass" if agreement >= args.min_agreement else "fail",
                    "details": f"{verdict_matches}/{total} predictions matched; threshold {args.min_agreement}.",
                },
                {
                    "name": "max_abs_delta",
                    "status": "pass" if max(max_abs_deltas, default=0) <= args.max_delta else "fail",
                    "details": f"max={max(max_abs_deltas, default=0):.8f}; threshold {args.max_delta}.",
                },
                {
                    "name": "production_claim_boundary",
                    "status": "pass",
                    "details": "Parity report does not claim production detection quality.",
                },
            ],
        },
        "claim_boundary": "ML-2 parity smoke only. This compares PyTorch export wrapper and ONNX Runtime outputs on a small frozen local sample set. It does not prove model quality, agent Rust parity, or production detection impact.",
        "artifacts": [
            {
                "name": "onnx_model",
                "path": str(onnx_model),
                "sha256": sha256_file(onnx_model),
            },
            {
                "name": "details",
                "path": str(Path(args.details_output)),
                "sha256": None,
            },
        ],
    }

    details = {
        "summary": parity_summary,
        "samples": sample_results,
    }
    Path(args.details_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.details_output).write_text(json.dumps(details, indent=2), encoding="utf-8")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--onnx-model", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True, help="Benchmark report JSON path")
    parser.add_argument("--details-output", required=True, help="Per-sample parity JSON path")
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--version", default="smoke")
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--samples-per-class", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--num-classes", type=int, default=8)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--min-agreement", type=float, default=1.0)
    parser.add_argument("--max-delta", type=float, default=1e-4)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_parity(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    details = json.loads(Path(args.details_output).read_text(encoding="utf-8"))
    print(json.dumps(details["summary"], indent=2))
    return 0 if report["quality_gate"]["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
