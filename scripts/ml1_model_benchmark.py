#!/usr/bin/env python3
"""
Lane ML-1 standalone Malware-SMELL benchmark runner.

Evaluates a PyTorch Malware-SMELL checkpoint against a governed dataset
manifest and emits `tamandua.io/ml-benchmark-report/v1`.

The runner supports `--dry-run-contract` for contract validation without loading
PyTorch or reading raw samples. Dry-run reports are marked `not_run`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))


LABEL_TO_BINARY = {
    "goodware": 0,
    "malware": 1,
    "suspicious": 1,
}


PRODUCTION_CANDIDATE_DATASET_ID = "ml-prod-candidate-v1"
PRODUCTION_CANDIDATE_REPORT_ID = "ml_prod_candidate_v1_ml1"
PRODUCTION_CANDIDATE_MANIFEST_REF = "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    sha256: str
    label: str
    split: str
    storage_ref: str
    family: str | None
    raw_malware: bool


@dataclass(frozen=True)
class Prediction:
    sample_id: str
    expected: int
    predicted: int
    confidence: float
    latency_ms: float


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def select_samples(manifest: dict[str, Any], splits: set[str], max_samples: int | None) -> list[BenchmarkSample]:
    samples: list[BenchmarkSample] = []
    for item in manifest.get("samples", []):
        label = item.get("label")
        split = item.get("split")
        if split not in splits:
            continue
        if label not in LABEL_TO_BINARY:
            continue
        samples.append(
            BenchmarkSample(
                sample_id=item["sample_id"],
                sha256=item["sha256"].lower(),
                label=label,
                split=split,
                storage_ref=item["storage_ref"],
                family=item.get("family"),
                raw_malware=bool(item.get("raw_malware", False)),
            )
        )
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples


def is_production_candidate_run(args: argparse.Namespace, manifest: dict[str, Any]) -> bool:
    metadata = manifest.get("metadata", {})
    return any(
        [
            str(metadata.get("dataset_id")) == PRODUCTION_CANDIDATE_DATASET_ID,
            str(args.report_id) == PRODUCTION_CANDIDATE_REPORT_ID,
            str(args.model_version) == PRODUCTION_CANDIDATE_DATASET_ID,
        ]
    )


def validate_production_candidate_run(
    *,
    args: argparse.Namespace,
    manifest: dict[str, Any],
    manifest_path: Path,
    samples: list[BenchmarkSample],
) -> None:
    metadata = manifest.get("metadata", {})
    manifest_ref = manifest_path.as_posix()
    errors: list[str] = []

    if str(metadata.get("dataset_id")) != PRODUCTION_CANDIDATE_DATASET_ID:
        errors.append(f"dataset_id must be {PRODUCTION_CANDIDATE_DATASET_ID}")
    if str(metadata.get("purpose")) != "training":
        errors.append("dataset manifest purpose must be training")
    if not manifest_ref.endswith(PRODUCTION_CANDIDATE_MANIFEST_REF):
        errors.append(f"dataset manifest must be {PRODUCTION_CANDIDATE_MANIFEST_REF}")
    if args.dry_run_contract:
        errors.append("dry-run contract mode cannot emit the production candidate ML-1 report")
    if args.max_samples is not None:
        errors.append("--max-samples is not allowed for the production candidate ML-1 report")
    if args.allow_synthetic:
        errors.append("--allow-synthetic is not allowed for the production candidate ML-1 report")
    if any(threshold is None for threshold in (args.quality_gate_min_accuracy, args.quality_gate_max_fpr, args.quality_gate_max_fnr)):
        errors.append("production candidate ML-1 requires accuracy, FPR, and FNR quality thresholds")

    labels = {sample.label for sample in samples}
    splits = {sample.split for sample in samples}
    if not samples:
        errors.append("production candidate ML-1 must evaluate at least one sample")
    if "test" not in splits:
        errors.append("production candidate ML-1 must evaluate the test split")
    if not {"malware", "goodware"}.issubset(labels):
        errors.append("production candidate ML-1 must evaluate malware and goodware samples")
    if any(sample.storage_ref.startswith("synthetic://") for sample in samples):
        errors.append("production candidate ML-1 selected samples must not use synthetic storage refs")
    if any(sample.split in {"smoke", "parity"} for sample in samples):
        errors.append("production candidate ML-1 selected samples must not use smoke/parity splits")

    if errors:
        raise ValueError("invalid production candidate ML-1 run: " + "; ".join(errors))


def resolve_sample_bytes(sample: BenchmarkSample, manifest_path: Path, allow_synthetic: bool) -> bytes:
    storage_ref = sample.storage_ref
    if storage_ref.startswith("synthetic://"):
        if not allow_synthetic:
            raise ValueError(f"{sample.sample_id}: synthetic storage_ref is disabled")
        return synthetic_bytes(sample.sha256)

    if storage_ref.startswith("file://"):
        sample_path = Path(storage_ref.removeprefix("file://"))
    else:
        sample_path = Path(storage_ref)
        if not sample_path.is_absolute():
            sample_path = manifest_path.parent / sample_path

    data = sample_path.read_bytes()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != sample.sha256:
        raise ValueError(
            f"{sample.sample_id}: SHA256 mismatch, expected {sample.sha256}, got {actual_sha256}"
        )
    return data


def synthetic_bytes(seed_hex: str, size: int = 4096) -> bytes:
    seed = bytes.fromhex(seed_hex[:64])
    output = bytearray()
    counter = 0
    while len(output) < size:
        output.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(output[:size])


class MalwareSmellPredictor:
    def __init__(
        self,
        model_dir: Path,
        device: str,
        latent_dim: int,
        image_size: int,
        pretrained: bool,
    ) -> None:
        import torch
        from src.models.malware_smell.encoder import VGG19Encoder
        from src.models.malware_smell.markers import MarkerSet
        from src.preprocessing.binary_to_image import binary_to_image

        self.torch = torch
        self.binary_to_image = binary_to_image
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
        if device == "auto" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        self.image_size = image_size

        self.encoder = VGG19Encoder(latent_dim=latent_dim, pretrained=pretrained).to(self.device)
        encoder_path = model_dir / "encoder.pt"
        state = torch.load(encoder_path, map_location=self.device)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        self.encoder.load_state_dict(state)
        self.encoder.eval()

        self.markers = MarkerSet(latent_dim=latent_dim, num_similarity=3, num_dissimilarity=2)
        self.markers.load(model_dir / "markers.pkl")

    def predict(self, data: bytes) -> tuple[int, float]:
        image = self.binary_to_image(data, size=self.image_size)
        with self.torch.no_grad():
            tensor = self.torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0)
            tensor = tensor.repeat(1, 3, 1, 1).to(self.device)
            embedding = self.encoder(tensor).cpu().numpy().flatten()

        sim_scores = np.array([
            1.0 / (1.0 + np.sum((embedding - marker) ** 2))
            for marker in self.markers.similarity_markers
        ])
        dissim_scores = np.array([
            1.0 / (1.0 + np.sum((embedding - marker) ** 2))
            for marker in self.markers.dissimilarity_markers
        ])
        total = float(np.sum(sim_scores) + np.sum(dissim_scores))
        benign_score = float(np.sum(sim_scores) / total)
        malware_score = float(np.sum(dissim_scores) / total)
        predicted = 1 if malware_score > benign_score else 0
        return predicted, max(benign_score, malware_score)


def run_predictions(
    samples: list[BenchmarkSample],
    manifest_path: Path,
    predictor: MalwareSmellPredictor,
    allow_synthetic: bool,
) -> list[Prediction]:
    predictions: list[Prediction] = []
    for sample in samples:
        data = resolve_sample_bytes(sample, manifest_path, allow_synthetic)
        start = time.perf_counter()
        predicted, confidence = predictor.predict(data)
        latency_ms = (time.perf_counter() - start) * 1000
        predictions.append(
            Prediction(
                sample_id=sample.sample_id,
                expected=LABEL_TO_BINARY[sample.label],
                predicted=predicted,
                confidence=confidence,
                latency_ms=latency_ms,
            )
        )
    return predictions


def compute_metrics(predictions: list[Prediction]) -> dict[str, Any]:
    if not predictions:
        return empty_metrics()

    tp = sum(1 for item in predictions if item.expected == 1 and item.predicted == 1)
    tn = sum(1 for item in predictions if item.expected == 0 and item.predicted == 0)
    fp = sum(1 for item in predictions if item.expected == 0 and item.predicted == 1)
    fn = sum(1 for item in predictions if item.expected == 1 and item.predicted == 0)
    total = len(predictions)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    latencies = [item.latency_ms for item in predictions]

    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
        "roc_auc": None,
        "verdict_agreement": None,
        "confidence_delta_p95": None,
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "latency_ms_p99": percentile(latencies, 99),
        "throughput_per_second": 1000.0 / statistics.mean(latencies) if latencies else None,
        "memory_mb_peak": None,
        "ml_contribution": {
            "ml_only": 0,
            "ml_assisted": 0,
            "deterministic_only": 0,
            "missed": fn,
        },
    }


def empty_metrics() -> dict[str, Any]:
    return {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "false_positive_rate": None,
        "false_negative_rate": None,
        "roc_auc": None,
        "verdict_agreement": None,
        "confidence_delta_p95": None,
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
    }


def evaluate_quality_gates(
    metrics: dict[str, Any],
    *,
    predictions_count: int,
    min_accuracy: float | None,
    max_fpr: float | None,
    max_fnr: float | None,
) -> tuple[str, list[dict[str, str]]]:
    if predictions_count == 0:
        return "fail", [
            {
                "name": "quality_metrics",
                "status": "fail",
                "details": "No predictions were produced.",
            }
        ]

    checks: list[dict[str, str]] = []
    thresholds = [
        ("accuracy", min_accuracy, "min"),
        ("false_positive_rate", max_fpr, "max"),
        ("false_negative_rate", max_fnr, "max"),
    ]
    configured = False
    failed = False

    for metric_name, threshold, direction in thresholds:
        if threshold is None:
            continue
        configured = True
        value = metrics.get(metric_name)
        if value is None:
            passed = False
        elif direction == "min":
            passed = value >= threshold
        else:
            passed = value <= threshold
        failed = failed or not passed
        checks.append(
            {
                "name": f"quality_gate_{metric_name}",
                "status": "pass" if passed else "fail",
                "details": f"{metric_name}={value}; threshold {direction} {threshold}.",
            }
        )

    if not configured:
        return "partial", [
            {
                "name": "quality_thresholds",
                "status": "warning",
                "details": "No ML-1 quality thresholds were configured; execution metrics are evidence only.",
            }
        ]

    return ("fail" if failed else "pass"), checks


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.array(values, dtype=np.float64), q))


def build_report(
    *,
    report_id: str,
    git_commit: str,
    command: str,
    manifest: dict[str, Any],
    manifest_path: Path,
    model_dir: Path,
    model_version: str,
    samples: list[BenchmarkSample],
    metrics: dict[str, Any],
    status: str,
    checks: list[dict[str, str]],
    claim_boundary: str,
) -> dict[str, Any]:
    malware_count = sum(1 for sample in samples if sample.label in {"malware", "suspicious"})
    goodware_count = sum(1 for sample in samples if sample.label == "goodware")
    unknown_count = len(samples) - malware_count - goodware_count
    encoder_path = model_dir / "encoder.pt"
    markers_path = model_dir / "markers.pkl"

    return {
        "api_version": "tamandua.io/ml-benchmark-report/v1",
        "kind": "MLBenchmarkReport",
        "metadata": {
            "report_id": report_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-ml1-benchmark",
            "git_commit": git_commit,
            "command": command,
        },
        "lane": "ML-1",
        "subject": {
            "type": "pytorch_model",
            "name": "malware-smell-standalone",
            "version": model_version,
            "artifact_hashes": artifact_hashes([encoder_path, markers_path]),
            "input_contract": {
                "name": "malware-smell-pytorch-v1",
                "input_name": "binary_bytes",
                "shape": [1, 3, 64, 64],
                "preprocessing": "Binary bytes rendered to 64x64 grayscale and repeated to 3 channels.",
                "threshold": 0.5,
            },
        },
        "dataset": {
            "dataset_id": manifest["metadata"]["dataset_id"],
            "manifest_ref": str(manifest_path),
            "sample_counts": {
                "total": len(samples),
                "malware": malware_count,
                "goodware": goodware_count,
                "unknown": unknown_count,
            },
        },
        "environment": {
            "os": os.name,
            "python_version": sys.version.split()[0],
            "rust_version": None,
            "onnxruntime_version": None,
            "agent_features": [],
        },
        "metrics": metrics,
        "quality_gate": {
            "status": status,
            "checks": checks,
        },
        "claim_boundary": claim_boundary,
        "artifacts": [
            {"name": "dataset_manifest", "path": str(manifest_path), "sha256": file_sha256(manifest_path)},
            {"name": "encoder", "path": str(encoder_path), "sha256": file_sha256(encoder_path) if encoder_path.exists() else None},
            {"name": "markers", "path": str(markers_path), "sha256": file_sha256(markers_path) if markers_path.exists() else None},
        ],
    }


def artifact_hashes(paths: list[Path]) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in paths:
        if path.exists():
            result[path.stem] = file_sha256(path)
    return result


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def write_outputs(report: dict[str, Any], output: Path, markdown_output: Path | None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if markdown_output:
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        markdown_output.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    return "\n".join(
        [
            "# ML-1 Standalone Model Benchmark",
            "",
            f"Report: `{report['metadata']['report_id']}`",
            f"Status: `{report['quality_gate']['status']}`",
            f"Dataset: `{report['dataset']['dataset_id']}`",
            f"Samples: `{report['dataset']['sample_counts']['total']}`",
            "",
            "## Metrics",
            "",
            f"- Accuracy: `{metrics['accuracy']}`",
            f"- Precision: `{metrics['precision']}`",
            f"- Recall: `{metrics['recall']}`",
            f"- F1: `{metrics['f1']}`",
            f"- FPR: `{metrics['false_positive_rate']}`",
            f"- FNR: `{metrics['false_negative_rate']}`",
            f"- Latency p95 ms: `{metrics['latency_ms_p95']}`",
            "",
            "## Claim Boundary",
            "",
            report["claim_boundary"],
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Lane ML-1 standalone Malware-SMELL benchmark")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--model-version", default="workspace")
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--splits", default="test,holdout,smoke")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--dry-run-contract", action="store_true")
    parser.add_argument("--quality-gate-min-accuracy", type=float, default=None)
    parser.add_argument("--quality-gate-max-fpr", type=float, default=None)
    parser.add_argument("--quality-gate-max-fnr", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = Path(args.dataset_manifest)
    model_dir = Path(args.model_dir)
    manifest = load_manifest(manifest_path)
    splits = {split.strip() for split in args.splits.split(",") if split.strip()}
    samples = select_samples(manifest, splits, args.max_samples)
    if is_production_candidate_run(args, manifest):
        validate_production_candidate_run(
            args=args,
            manifest=manifest,
            manifest_path=manifest_path,
            samples=samples,
        )

    if args.dry_run_contract:
        metrics = empty_metrics()
        status = "not_run"
        checks = [
            {
                "name": "manifest_samples_selected",
                "status": "pass" if samples else "warning",
                "details": f"Selected {len(samples)} sample(s) for splits {sorted(splits)}.",
            },
            {
                "name": "model_execution",
                "status": "not_run",
                "details": "Dry-run contract mode does not load PyTorch or read raw samples.",
            },
        ]
        claim_boundary = "ML-1 contract dry run only. Does not evaluate model quality or production detection."
    else:
        predictor = MalwareSmellPredictor(
            model_dir=model_dir,
            device=args.device,
            latent_dim=args.latent_dim,
            image_size=args.image_size,
            pretrained=not args.no_pretrained,
        )
        predictions = run_predictions(samples, manifest_path, predictor, args.allow_synthetic)
        metrics = compute_metrics(predictions)
        status, quality_checks = evaluate_quality_gates(
            metrics,
            predictions_count=len(predictions),
            min_accuracy=args.quality_gate_min_accuracy,
            max_fpr=args.quality_gate_max_fpr,
            max_fnr=args.quality_gate_max_fnr,
        )
        checks = [
            {
                "name": "model_execution",
                "status": "pass" if predictions else "fail",
                "details": f"Evaluated {len(predictions)} sample(s).",
            },
            *quality_checks,
            {
                "name": "production_claim_boundary",
                "status": "pass",
                "details": "Report is scoped to standalone model quality only.",
            },
        ]
        claim_boundary = "ML-1 standalone model benchmark only. Does not prove ONNX parity, Rust agent parity, service behavior, or full Tamandua detection impact."

    report = build_report(
        report_id=args.report_id,
        git_commit=args.git_commit,
        command=" ".join(sys.argv),
        manifest=manifest,
        manifest_path=manifest_path,
        model_dir=model_dir,
        model_version=args.model_version,
        samples=samples,
        metrics=metrics,
        status=status,
        checks=checks,
        claim_boundary=claim_boundary,
    )
    write_outputs(report, Path(args.output), Path(args.markdown_output) if args.markdown_output else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
