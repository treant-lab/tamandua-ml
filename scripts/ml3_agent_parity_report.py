#!/usr/bin/env python3
"""Emit the canonical ML-3 agent parity benchmark report.

This report is intentionally separate from the fixture. A fixture proves that
the input contract is frozen; the ML-3 report records whether the Rust agent
actually proved parity against that fixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def command_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
    except OSError:
        return None
    output = (completed.stdout or completed.stderr or "").strip()
    return output or None


def python_onnxruntime_version() -> str | None:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except Exception:
        return None
    return str(getattr(ort, "__version__", "") or "") or None


def parse_cargo_output(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"present": False, "sample_count": None, "fixture_validated": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    sample_count = None
    for line in text.splitlines():
        if line.startswith("sample_count="):
            try:
                sample_count = int(line.split("=", 1)[1])
            except ValueError:
                sample_count = None
    return {
        "present": True,
        "sample_count": sample_count,
        "fixture_validated": "validated ML-3 agent parity fixture" in text,
    }


def parse_agent_results(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"present": False, "passed": False}
    data = read_json(path)
    if data.get("api_version") != "tamandua.io/ml-agent-onnx-parity-results/v1":
        raise ValueError(f"{path}: invalid agent parity results api_version")
    if data.get("kind") != "MLAgentOnnxParityResults":
        raise ValueError(f"{path}: invalid agent parity results kind")
    return {
        "present": True,
        "passed": bool(data.get("passed")),
        "sample_count": int(data.get("sample_count", 0)),
        "verdict_agreement": data.get("verdict_agreement"),
        "max_abs_probability_delta": data.get("max_abs_probability_delta"),
        "allowed_max_abs_probability_delta": data.get("allowed_max_abs_probability_delta"),
        "path": path.as_posix(),
    }


def parse_win_template_probe(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"present": False, "status": "not_run"}
    data = read_json(path)
    if data.get("api_version") != "tamandua.io/ml-win-template-probe/v1":
        raise ValueError(f"{path}: invalid WIN-TEMPLATE probe api_version")
    if data.get("kind") != "MLWinTemplateProbe":
        raise ValueError(f"{path}: invalid WIN-TEMPLATE probe kind")
    target = data.get("win_template_target") if isinstance(data.get("win_template_target"), dict) else {}
    inference = data.get("inference") if isinstance(data.get("inference"), dict) else {}
    behavior = data.get("safe_fixture_behavior_summary") if isinstance(data.get("safe_fixture_behavior_summary"), dict) else {}
    fixtures = data.get("fixtures") if isinstance(data.get("fixtures"), list) else []
    predictions = inference.get("predictions") if isinstance(inference.get("predictions"), list) else []
    status = str(inference.get("status") or "unknown")
    safe_status = status in {"not_run", "completed"}
    endpoint_contacted = bool(target.get("endpoint_contacted"))
    return {
        "present": True,
        "status": "pass" if safe_status and not endpoint_contacted and fixtures else "fail",
        "inference_status": status,
        "fixture_count": len(fixtures),
        "prediction_count": len(predictions),
        "endpoint_contacted": endpoint_contacted,
        "hostname": target.get("hostname"),
        "agent_id": target.get("agent_id"),
        "safe_fixture_behavior_summary_present": bool(behavior),
        "all_fixtures_declared_non_malware": behavior.get("all_fixtures_declared_non_malware"),
        "false_positive_candidate_sample_ids": behavior.get("false_positive_candidate_sample_ids", []),
        "malicious_prediction_count_on_safe_fixtures": behavior.get("malicious_prediction_count", 0),
        "production_gate_impact": behavior.get("production_gate_impact"),
        "path": path.as_posix(),
    }


def production_candidate_fixture_check(
    *,
    model_version: str,
    fixture: dict[str, Any],
    fixture_path: Path,
) -> dict[str, Any]:
    metadata = fixture.get("metadata") if isinstance(fixture.get("metadata"), dict) else {}
    onnx_model = fixture.get("onnx_model") if isinstance(fixture.get("onnx_model"), dict) else {}
    model_contract_ref = str(fixture.get("model_contract_ref") or "")
    fixture_id = str(metadata.get("fixture_id") or "")
    identity_values = [
        fixture_id,
        fixture_path.name,
        str(onnx_model.get("path") or ""),
        str(onnx_model.get("metadata_path") or ""),
        model_contract_ref,
    ]
    requires_candidate_identity = model_version == "ml-prod-candidate-v1"
    identity_matches = any(model_version in value for value in identity_values)
    passed = not requires_candidate_identity or identity_matches
    return {
        "name": "production_candidate_fixture_identity",
        "status": "pass" if passed else "fail",
        "details": json.dumps(
            {
                "model_version": model_version,
                "requires_candidate_identity": requires_candidate_identity,
                "fixture_id": fixture_id,
                "fixture_path": fixture_path.as_posix(),
                "onnx_model_path": str(onnx_model.get("path") or ""),
                "model_contract_ref": model_contract_ref,
                "identity_matches_model_version": identity_matches,
                "requirement": (
                    "Production candidate ML-3 reports must consume a fixture, model, metadata, or contract "
                    "whose identity includes ml-prod-candidate-v1. Smoke fixture parity cannot unblock ML-5."
                ),
            },
            sort_keys=True,
        ),
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    fixture_path = Path(args.fixture)
    fixture = read_json(fixture_path)
    samples = fixture.get("samples", [])
    if not isinstance(samples, list) or not samples:
        raise ValueError("fixture.samples must be a non-empty array")

    cargo_output = parse_cargo_output(Path(args.cargo_output) if args.cargo_output else None)
    agent_results = parse_agent_results(Path(args.agent_results) if args.agent_results else None)
    win_template_probe = parse_win_template_probe(Path(args.win_template_probe) if args.win_template_probe else None)
    onnx_model = fixture.get("onnx_model") if isinstance(fixture.get("onnx_model"), dict) else {}
    input_contract = fixture.get("input") if isinstance(fixture.get("input"), dict) else {}
    tolerance = fixture.get("agent_tolerance") if isinstance(fixture.get("agent_tolerance"), dict) else {}
    expected_sample_count = len(samples)
    tolerance_max_delta = tolerance.get("max_abs_probability_delta")
    tolerance_verdict_agreement = tolerance.get("verdict_agreement_required", 1.0)
    result_delta = agent_results.get("max_abs_probability_delta")
    result_verdict_agreement = agent_results.get("verdict_agreement")
    agent_sample_count_matches = (
        agent_results["present"]
        and agent_results.get("sample_count") == expected_sample_count
    )
    cargo_sample_count_matches = (
        cargo_output["sample_count"] is None
        or cargo_output["sample_count"] == expected_sample_count
    )
    agent_delta_within_tolerance = (
        agent_results["present"]
        and result_delta is not None
        and tolerance_max_delta is not None
        and float(result_delta) <= float(tolerance_max_delta)
    )
    agent_verdict_agreement_within_tolerance = (
        agent_results["present"]
        and result_verdict_agreement is not None
        and float(result_verdict_agreement) >= float(tolerance_verdict_agreement)
    )
    agent_results_pass = (
        agent_results["present"]
        and agent_results["passed"]
        and agent_sample_count_matches
        and agent_delta_within_tolerance
        and agent_verdict_agreement_within_tolerance
    )
    candidate_fixture_check = production_candidate_fixture_check(
        model_version=args.model_version,
        fixture=fixture,
        fixture_path=fixture_path,
    )

    status = "pass" if agent_results_pass else args.quality_status
    if agent_results["present"] and not agent_results_pass:
        status = "fail"
    if candidate_fixture_check["status"] != "pass":
        status = "fail"
    if args.require_cargo_fixture_validation and (not cargo_output["fixture_validated"] or not cargo_sample_count_matches):
        status = "fail"

    checks = [
        candidate_fixture_check,
        {
            "name": "fixture_schema_contract",
            "status": "pass",
            "details": f"Fixture loaded from {fixture_path.as_posix()} with {len(samples)} samples.",
        },
        {
            "name": "rust_fixture_cli",
            "status": "pass" if cargo_output["fixture_validated"] and cargo_sample_count_matches else "fail" if cargo_output["present"] else "not_run",
            "details": json.dumps(
                {
                    **cargo_output,
                    "expected_sample_count": expected_sample_count,
                    "sample_count_matches_fixture": cargo_sample_count_matches,
                },
                sort_keys=True,
            ),
        },
        {
            "name": "rust_agent_onnx_parity",
            "status": "pass" if agent_results_pass else "fail" if agent_results["present"] else "not_run",
            "details": json.dumps(
                {
                    **agent_results,
                    "expected_sample_count": expected_sample_count,
                    "sample_count_matches_fixture": agent_sample_count_matches,
                    "max_abs_probability_delta_within_tolerance": agent_delta_within_tolerance,
                    "verdict_agreement_within_tolerance": agent_verdict_agreement_within_tolerance,
                    "fixture_max_abs_probability_delta": tolerance_max_delta,
                    "fixture_verdict_agreement_required": tolerance_verdict_agreement,
                },
                sort_keys=True,
            )
            if agent_results["present"]
            else args.parity_details,
        },
        {
            "name": "win_template_ml_probe",
            "status": win_template_probe["status"] if win_template_probe["present"] else "not_run",
            "details": json.dumps(win_template_probe, sort_keys=True)
            if win_template_probe["present"]
            else "No WIN-TEMPLATE ML probe report was attached to this ML-3 report.",
        },
        {
            "name": "production_claim_boundary",
            "status": "pass",
            "details": args.claim_boundary,
        },
    ]

    return {
        "api_version": "tamandua.io/ml-benchmark-report/v1",
        "kind": "MLBenchmarkReport",
        "metadata": {
            "report_id": args.report_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml3-agent-parity-report",
            "git_commit": args.git_commit,
            "command": " ".join(args.command_ref) if args.command_ref else "",
        },
        "lane": "ML-3",
        "subject": {
            "type": "agent_local_ml",
            "name": "tamandua-agent-onnx-parity",
            "version": args.model_version,
            "artifact_hashes": {
                "agent_parity_fixture": sha256_file(fixture_path),
                "onnx_model": str(onnx_model.get("sha256") or ""),
                "onnx_metadata": str(onnx_model.get("metadata_sha256") or ""),
            },
            "input_contract": {
                "name": "malware-smell-onnx-agent-v1",
                "input_name": str(input_contract.get("name") or "input"),
                "shape": input_contract.get("shape") or ["batch_size", 3, 64, 64],
                "preprocessing": str(input_contract.get("preprocessing") or "binary_to_image_64_rgb_v1"),
                "threshold": 0.7,
            },
        },
        "dataset": {
            "dataset_id": f"{args.model_version}-ml3-agent-parity-fixture",
            "manifest_ref": fixture_path.as_posix(),
            "sample_counts": {
                "total": len(samples),
                "malware": 0,
                "goodware": 0,
                "unknown": len(samples),
            },
        },
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "rust_version": command_output(["rustc", "--version"]),
            "cargo_version": command_output(["cargo", "--version"]),
            "onnxruntime_version": fixture.get("environment", {}).get("onnxruntime_version"),
            "onnxruntime_version_source": "fixture",
            "runner_onnxruntime_python_version": python_onnxruntime_version(),
            "runner_ort_dylib_path": os.environ.get("ORT_DYLIB_PATH"),
            "agent_features": ["onnx", "ml-local"] if status == "pass" else ["fixture-contract"],
        },
        "metrics": {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "false_positive_rate": None,
            "false_negative_rate": None,
            "roc_auc": None,
            "verdict_agreement": agent_results.get("verdict_agreement") if agent_results["present"] else None,
            "confidence_delta_p95": agent_results.get("max_abs_probability_delta") if agent_results["present"] else None,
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
        "quality_gate": {"status": status, "checks": checks},
        "claim_boundary": args.claim_boundary,
        "artifacts": [
            {"name": "agent_parity_fixture", "path": fixture_path.as_posix(), "sha256": sha256_file(fixture_path)},
            {
                "name": "agent_parity_fixture_cli_log",
                "path": Path(args.cargo_output).as_posix() if args.cargo_output else "",
                "sha256": sha256_file(Path(args.cargo_output)) if args.cargo_output and Path(args.cargo_output).exists() else None,
            },
            {
                "name": "agent_onnx_parity_results",
                "path": Path(args.agent_results).as_posix() if args.agent_results else "",
                "sha256": sha256_file(Path(args.agent_results)) if args.agent_results and Path(args.agent_results).exists() else None,
            },
            {
                "name": "win_template_ml_probe",
                "path": Path(args.win_template_probe).as_posix() if args.win_template_probe else "",
                "sha256": sha256_file(Path(args.win_template_probe))
                if args.win_template_probe and Path(args.win_template_probe).exists()
                else None,
            },
        ],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# ML-3 Agent Parity Report",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Lane: `{report['lane']}`",
        f"Quality gate: `{report['quality_gate']['status']}`",
        f"Fixture: `{report['dataset']['manifest_ref']}`",
        f"Samples: `{report['dataset']['sample_counts']['total']}`",
        "",
        report["claim_boundary"],
        "",
        "## Checks",
    ]
    for check in report["quality_gate"]["checks"]:
        lines.append(f"- `{check['status']}` {check['name']}: {check.get('details', '')}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--cargo-output")
    parser.add_argument("--agent-results")
    parser.add_argument("--win-template-probe")
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output")
    parser.add_argument("--report-id", default="ml_prod_candidate_v1_ml3")
    parser.add_argument("--model-version", default="ml-smoke-fixture-v1")
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--quality-status", choices=["pass", "fail", "partial", "not_run"], default="partial")
    parser.add_argument("--require-cargo-fixture-validation", action="store_true")
    parser.add_argument(
        "--parity-details",
        default="Rust fixture contract ran, but Rust ONNX inference parity has not been proven by this report.",
    )
    parser.add_argument(
        "--claim-boundary",
        default=(
            "ML-3 agent parity report. A pass requires Rust agent ONNX inference parity against the frozen fixture; "
            "partial reports do not unblock ML-5 platform replay."
        ),
    )
    parser.add_argument("--command-ref", nargs="*")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown_output:
        write_markdown(report, Path(args.markdown_output))
    print(f"ml3_agent_parity_report={report['quality_gate']['status']} json={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
