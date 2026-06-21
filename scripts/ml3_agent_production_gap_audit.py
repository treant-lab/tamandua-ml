#!/usr/bin/env python3
"""Audit the gap between ML-3 smoke parity and production-candidate parity."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected JSON object")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def rel(path: Path) -> str:
    return path.as_posix()


def quality_checks(
    *,
    smoke_report: dict[str, Any],
    canonical_report_path: Path,
    model_contract_path: Path,
    onnx_metadata_path: Path,
) -> list[dict[str, Any]]:
    smoke_gate = (smoke_report.get("quality_gate") or {}).get("status")
    smoke_boundary = str(smoke_report.get("claim_boundary") or "")
    subject = smoke_report.get("subject") if isinstance(smoke_report.get("subject"), dict) else {}
    version = str(subject.get("version") or "")
    artifacts = smoke_report.get("artifacts") if isinstance(smoke_report.get("artifacts"), list) else []
    artifact_names = {str(item.get("name") or "") for item in artifacts if isinstance(item, dict)}
    has_win_template = "win_template_ml_probe" in artifact_names
    boundary_blocks_production = (
        "does not satisfy the canonical ml-prod-candidate-v1 ML-3 gate" in smoke_boundary
        and "does not" in smoke_boundary
    )
    return [
        {
            "name": "smoke_agent_onnx_parity_present",
            "status": "pass" if smoke_gate == "pass" else "fail",
            "details": json.dumps({"smoke_quality_gate": smoke_gate, "model_version": version}, sort_keys=True),
        },
        {
            "name": "win_template_false_positive_context_attached",
            "status": "pass" if has_win_template else "fail",
            "details": json.dumps({"artifact_names": sorted(artifact_names)}, sort_keys=True),
        },
        {
            "name": "smoke_report_does_not_unblock_production",
            "status": "pass" if boundary_blocks_production else "fail",
            "details": smoke_boundary,
        },
        {
            "name": "canonical_ml3_agent_parity_report_missing",
            "status": "pass" if not canonical_report_path.exists() else "fail",
            "details": rel(canonical_report_path),
        },
        {
            "name": "candidate_model_contract_missing",
            "status": "pass" if not model_contract_path.exists() else "fail",
            "details": rel(model_contract_path),
        },
        {
            "name": "candidate_onnx_metadata_missing",
            "status": "pass" if not onnx_metadata_path.exists() else "fail",
            "details": rel(onnx_metadata_path),
        },
    ]


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    smoke_report_path = Path(args.smoke_report)
    canonical_report_path = Path(args.canonical_report)
    model_contract_path = Path(args.model_contract)
    onnx_metadata_path = Path(args.onnx_metadata)
    smoke_report = read_json(smoke_report_path)
    checks = quality_checks(
        smoke_report=smoke_report,
        canonical_report_path=canonical_report_path,
        model_contract_path=model_contract_path,
        onnx_metadata_path=onnx_metadata_path,
    )
    passed = all(check["status"] == "pass" for check in checks)
    blockers = [
        "missing_canonical_ml3_agent_parity_report",
        "missing_candidate_model_contract",
        "missing_candidate_onnx_metadata",
        "upstream_ml1_candidate_not_available",
    ]
    return {
        "api_version": "tamandua.io/ml3-agent-production-gap-audit/v1",
        "kind": "ML3AgentProductionGapAudit",
        "metadata": {
            "report_id": args.report_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml3-agent-production-gap-audit",
        },
        "claim_boundary": (
            "No-execution ML-3 production gap audit. It records existing smoke parity and missing "
            "production-candidate artifacts; it does not run inference, contact WIN-TEMPLATE, train, "
            "publish ML artifacts, or unblock ML-5."
        ),
        "summary": {
            "status": "blocked" if passed else "invalid",
            "smoke_agent_onnx_parity_available": checks[0]["status"] == "pass",
            "win_template_context_available": checks[1]["status"] == "pass",
            "canonical_ml3_agent_parity_ready": False,
            "unblocks_ml5_platform_replay": False,
            "blocker_count": len(blockers),
            "next_required_guard": "TAMANDUA_ALLOW_ML_PARITY",
        },
        "source": {
            "smoke_report": rel(smoke_report_path),
            "smoke_report_sha256": sha256_file(smoke_report_path),
            "canonical_report": rel(canonical_report_path),
            "model_contract": rel(model_contract_path),
            "onnx_metadata": rel(onnx_metadata_path),
        },
        "quality_gate": {"status": "pass" if passed else "fail", "checks": checks},
        "blockers": blockers,
        "next_actions": [
            {
                "id": "ml3-prod-001",
                "description": "Wait for ML-1 production candidate artifacts and model contract.",
                "required_artifacts": [rel(model_contract_path), rel(onnx_metadata_path)],
            },
            {
                "id": "ml3-prod-002",
                "description": "Run Wave 2 ML-2/ML-3 parity in the isolated lab after upstream artifacts exist.",
                "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml2_ml3_parity_launcher.ps1 -Execute",
                "guard": "TAMANDUA_ALLOW_ML_PARITY",
            },
            {
                "id": "ml3-prod-003",
                "description": "Produce canonical ml-prod-candidate-v1 ML-3 report without treating smoke parity as production evidence.",
                "required_artifacts": [rel(canonical_report_path)],
            },
        ],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# ML-3 Agent Production Gap Audit",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Status: `{report['summary']['status']}`",
        f"Quality gate: `{report['quality_gate']['status']}`",
        f"Unblocks ML-5: `{report['summary']['unblocks_ml5_platform_replay']}`",
        "",
        report["claim_boundary"],
        "",
        "## Checks",
    ]
    for check in report["quality_gate"]["checks"]:
        lines.append(f"- `{check['status']}` {check['name']}: {check['details']}")
    lines.extend(["", "## Blockers"])
    for blocker in report["blockers"]:
        lines.append(f"- `{blocker}`")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-report",
        default="docs/benchmarks/runs/20260621T-ml3-agent-parity-with-win-template-local-inference.json",
    )
    parser.add_argument(
        "--canonical-report",
        default="docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json",
    )
    parser.add_argument(
        "--model-contract",
        default="docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json",
    )
    parser.add_argument(
        "--onnx-metadata",
        default="docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output")
    parser.add_argument("--report-id", default="20260621T_ml3_agent_production_gap_audit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_output:
        write_markdown(report, Path(args.markdown_output))
    print(f"ml3_agent_production_gap_audit={report['summary']['status']} json={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
