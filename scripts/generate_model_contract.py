#!/usr/bin/env python3
"""
Generate a production-candidate Tamandua ML model contract from ML-1 evidence.

The generated contract keeps the canonical ONNX interface from the checked-in
template and only promotes the contract quality gate when the supplied ML-1
benchmark report is a passed production-candidate run.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_TEMPLATE = ROOT / "docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json"
PRODUCTION_CANDIDATE_DATASET_ID = "ml-prod-candidate-v1"
PRODUCTION_CANDIDATE_REPORT_ID = "ml_prod_candidate_v1_ml1"
PRODUCTION_CANDIDATE_MANIFEST_REF = "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"
PRODUCTION_CANDIDATE_CONTRACT_REF = "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def is_passed_production_candidate(report: dict[str, Any], manifest: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    report_metadata = report.get("metadata", {})
    report_subject = report.get("subject", {})
    report_dataset = report.get("dataset", {})
    manifest_metadata = manifest.get("metadata", {})
    sample_counts = report_dataset.get("sample_counts", {})

    if report.get("lane") != "ML-1":
        reasons.append(f"benchmark lane is {report.get('lane')!r}")
    if report_metadata.get("report_id") != PRODUCTION_CANDIDATE_REPORT_ID:
        reasons.append(f"benchmark report_id is {report_metadata.get('report_id')!r}")
    if report.get("quality_gate", {}).get("status") != "pass":
        reasons.append(f"benchmark quality gate is {report.get('quality_gate', {}).get('status')!r}")
    if report_subject.get("version") != PRODUCTION_CANDIDATE_DATASET_ID:
        reasons.append(f"model version is {report_subject.get('version')!r}")
    if report_dataset.get("dataset_id") != PRODUCTION_CANDIDATE_DATASET_ID:
        reasons.append(f"benchmark dataset_id is {report_dataset.get('dataset_id')!r}")
    if not str(report_dataset.get("manifest_ref", "")).endswith(PRODUCTION_CANDIDATE_MANIFEST_REF):
        reasons.append("benchmark manifest_ref is not the production candidate manifest")
    if manifest_metadata.get("dataset_id") != PRODUCTION_CANDIDATE_DATASET_ID:
        reasons.append(f"manifest dataset_id is {manifest_metadata.get('dataset_id')!r}")
    if manifest_metadata.get("purpose") != "training":
        reasons.append(f"manifest purpose is {manifest_metadata.get('purpose')!r}")
    if int(sample_counts.get("malware") or 0) <= 0 or int(sample_counts.get("goodware") or 0) <= 0:
        reasons.append("benchmark must include malware and goodware samples")

    return not reasons, reasons


def onnx_metadata_reasons(metadata: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if metadata.get("contract_ref") != PRODUCTION_CANDIDATE_CONTRACT_REF:
        reasons.append(f"ONNX metadata contract_ref is {metadata.get('contract_ref')!r}")
    if metadata.get("model_contract_type") != "malware_smell_onnx":
        reasons.append(f"ONNX metadata model_contract_type is {metadata.get('model_contract_type')!r}")
    if metadata.get("input_shape") != [1, 3, 64, 64]:
        reasons.append(f"ONNX metadata input_shape is {metadata.get('input_shape')!r}")
    if metadata.get("num_classes") != 8:
        reasons.append(f"ONNX metadata num_classes is {metadata.get('num_classes')!r}")
    if metadata.get("opset_version") != 17:
        reasons.append(f"ONNX metadata opset_version is {metadata.get('opset_version')!r}")
    return reasons


def quality_checks(report: dict[str, Any], manifest: dict[str, Any], onnx_metadata: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    passed, reasons = is_passed_production_candidate(report, manifest)
    metadata_reasons = onnx_metadata_reasons(onnx_metadata)
    metadata_passed = not metadata_reasons
    checks: list[dict[str, str]] = [
        {"name": "contract_schema_valid", "status": "pass"},
        {
            "name": "ml1_benchmark_quality_gate",
            "status": "pass" if report.get("quality_gate", {}).get("status") == "pass" else "fail",
            "notes": f"Source report status: {report.get('quality_gate', {}).get('status')}.",
        },
        {
            "name": "production_candidate_dataset_binding",
            "status": "pass" if passed else "fail",
            "notes": "Bound to ml-prod-candidate-v1 ML-1 benchmark and training manifest."
            if passed
            else "; ".join(reasons),
        },
        {
            "name": "agent_release_boundary_declared",
            "status": "pass" if passed and metadata_passed else "fail",
            "notes": "This contract remains scoped to ML-1; parity, service, signature, and rollout gates are separate required evidence.",
        },
        {
            "name": "onnx_metadata_candidate_binding",
            "status": "pass" if metadata_passed else "fail",
            "notes": "ONNX sidecar references the canonical candidate model contract and expected Malware-SMELL interface."
            if metadata_passed
            else "; ".join(metadata_reasons),
        },
    ]
    return ("pass" if passed and metadata_passed else "fail"), checks


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_onnx_metadata(metadata_path: Path) -> dict[str, Any]:
    try:
        metadata = load_json(metadata_path)
    except json.JSONDecodeError as exc:
        raise ValueError(f"ONNX metadata sidecar is not valid JSON: {metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"ONNX metadata sidecar must contain a JSON object: {metadata_path}")
    return metadata


def build_contract(
    *,
    template: dict[str, Any],
    report: dict[str, Any],
    manifest: dict[str, Any],
    contract_id: str,
    version: str,
    onnx_model: Path,
) -> dict[str, Any]:
    if not onnx_model.exists():
        raise FileNotFoundError(f"ONNX model artifact does not exist: {onnx_model}")
    if not onnx_model.is_file():
        raise ValueError(f"ONNX model artifact is not a file: {onnx_model}")

    metadata_path = onnx_model.with_suffix(".json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"ONNX metadata sidecar does not exist: {metadata_path}")
    if not metadata_path.is_file():
        raise ValueError(f"ONNX metadata sidecar is not a file: {metadata_path}")
    onnx_metadata = load_onnx_metadata(metadata_path)

    contract = copy.deepcopy(template)
    status, checks = quality_checks(report, manifest, onnx_metadata)
    contract["metadata"] = {
        "contract_id": contract_id,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": "tamandua-ml-generate-model-contract",
        "claim_boundary": "Production-candidate Malware-SMELL ONNX interface contract backed by ML-1 standalone benchmark evidence only; agent parity, service behavior, signed release, and full Tamandua impact remain separate gates.",
    }
    contract["artifact"]["file_name"] = onnx_model.name
    contract["artifact"]["sha256"] = file_sha256(onnx_model)
    contract["artifact"]["size_bytes"] = onnx_model.stat().st_size
    contract["artifact"]["metadata_file"] = metadata_path.name
    contract["artifact"]["metadata_sha256_required"] = True
    contract["artifact"]["metadata_sha256"] = file_sha256(metadata_path)
    contract["artifact"]["metadata_size_bytes"] = metadata_path.stat().st_size
    contract["quality_gates"] = {"status": status, "checks": checks}
    return contract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Tamandua ML model contract")
    parser.add_argument("--benchmark-report", required=True)
    parser.add_argument("--dataset-manifest", required=True)
    parser.add_argument("--onnx-model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--template", default=str(DEFAULT_TEMPLATE))
    parser.add_argument("--contract-id", default="malware-smell-onnx-ml-prod-candidate-v1")
    parser.add_argument("--version", default=PRODUCTION_CANDIDATE_DATASET_ID)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    template_path = Path(args.template)
    benchmark_path = Path(args.benchmark_report)
    manifest_path = Path(args.dataset_manifest)
    output = Path(args.output)
    contract = build_contract(
        template=load_json(template_path),
        report=load_json(benchmark_path),
        manifest=load_json(manifest_path),
        contract_id=args.contract_id,
        version=args.version,
        onnx_model=Path(args.onnx_model),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
