#!/usr/bin/env python3
"""
Build a no-execution readiness probe for Wave 2 ML-4 service benchmarking.

The probe does not contact the FastAPI service or run benchmark requests. It
records whether candidate ML-1 evidence, API auth, launcher, and benchmark
script are present before allowing live ML-4 service evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    BENCHMARK_SCHEMA,
    EXECUTION_STATUS_SCHEMA,
    MODEL_CONTRACT_SCHEMA,
    WAVE2_ML1_READINESS_SCHEMA,
    ContractError,
    validate_benchmark_report,
    validate_contract,
    validate_execution_status,
    validate_model_contract,
    validate_wave2_ml1_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_ML1_READINESS = DEFAULT_RUNS / "20260621T-ml-wave2-ml1-readiness-post-win-template-gate-threading.json"
DEFAULT_ML1_REPORT = DEFAULT_RUNS / "ml-prod-candidate-v1-ml1.json"
DEFAULT_MODEL_CONTRACT = DEFAULT_RUNS / "ml-prod-candidate-v1-model-contract.json"
DEFAULT_MODEL_CARD = DEFAULT_RUNS / "ml-prod-candidate-v1-model-card.md"
DEFAULT_LAUNCHER = DEFAULT_HANDOFF / "wave_2_ml4_service_launcher.ps1"
DEFAULT_BASE_URL = os.environ.get("TAMANDUA_ML_BASE_URL", "http://127.0.0.1:8000")


REQUIRED_INPUTS = [
    ROOT / "apps/tamandua_ml/scripts/ml4_api_benchmark.py",
]

BENCHMARK_ENDPOINTS = [
    "GET /health",
    "GET /ready",
    "POST /predict",
    "POST /predict/batch",
]
GOAL_SNAPSHOT_FIELDS = [
    "goal_complete",
    "completion_state",
    "goal_missing_requirements",
    "goal_required_evidence_total",
    "goal_present_required_evidence",
    "goal_usable_required_evidence",
    "goal_missing_required_evidence",
    "goal_unusable_present_required_evidence",
    "next_unproven_requirement_id",
    "next_unproven_requirement_phase",
    "next_unproven_execute_guard_env",
    "missing_requirement_ids",
    "evidence_status_summary",
    "next_unproven_requirement",
]


def goal_snapshot_from_upstream(source_summary: dict[str, Any]) -> dict[str, Any]:
    return {field: source_summary.get(field, [] if field == "missing_requirement_ids" else {}) for field in GOAL_SNAPSHOT_FIELDS}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def validate_artifact(path: Path, schema: Path, validator: Any) -> tuple[bool, str, str]:
    try:
        mode = validate_contract(path, schema, validator)
    except ContractError as exc:
        return False, str(exc), "failed"
    return True, f"{path} ({mode})", mode


def env_present(name: str, environ: dict[str, str], placeholder: str | None = None) -> bool:
    value = environ.get(name, "")
    return bool(value.strip()) and value != placeholder


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def inspect_base_url(base_url: str) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    parsed = urlparse(base_url)
    valid_http = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
    no_credentials = parsed.username is None and parsed.password is None
    origin_only = parsed.path in {"", "/"} and not parsed.params and not parsed.query and not parsed.fragment
    not_placeholder = base_url.strip() not in {"", "<ml-service-base-url>", "http://<ml-service-host>"}

    summary = {
        "base_url": base_url,
        "base_url_valid_http": valid_http,
        "base_url_no_credentials": no_credentials,
        "base_url_origin_only": origin_only,
        "base_url_not_placeholder": not_placeholder,
        "benchmark_endpoint_count": len(BENCHMARK_ENDPOINTS),
        "benchmark_endpoints": BENCHMARK_ENDPOINTS,
    }
    for name, passed, blocker in (
        ("base_url_valid_http", valid_http, "invalid_base_url"),
        ("base_url_no_credentials", no_credentials, "base_url_contains_credentials"),
        ("base_url_origin_only", origin_only, "base_url_not_origin_only"),
        ("base_url_not_placeholder", not_placeholder, "base_url_placeholder"),
    ):
        add_check(checks, name, passed, base_url)
        if not passed:
            blockers.append(blocker)
    return checks, blockers, summary


def inspect_candidate_ml1_report(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    try:
        report = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        for name in (
            "ml1_report_lane_is_ml1",
            "ml1_report_dataset_candidate",
            "ml1_report_quality_gate_passed",
            "ml1_report_has_malware_goodware_samples",
        ):
            add_check(checks, name, False, detail)
        return checks, ["ml1_benchmark_report_invalid"]

    lane_ok = report.get("lane") == "ML-1"
    add_check(checks, "ml1_report_lane_is_ml1", lane_ok, str(report.get("lane")))
    if not lane_ok:
        blockers.append("ml1_benchmark_report_not_ml1")

    dataset = report.get("dataset") if isinstance(report.get("dataset"), dict) else {}
    dataset_ok = dataset.get("dataset_id") == "ml-prod-candidate-v1" and str(dataset.get("manifest_ref", "")).endswith(
        "ml-prod-candidate-v1-dataset-manifest.json"
    )
    add_check(checks, "ml1_report_dataset_candidate", dataset_ok, str(dataset))
    if not dataset_ok:
        blockers.append("ml1_benchmark_report_wrong_dataset")

    quality_gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    quality_ok = quality_gate.get("status") == "pass"
    add_check(checks, "ml1_report_quality_gate_passed", quality_ok, str(quality_gate.get("status")))
    if not quality_ok:
        blockers.append("ml1_benchmark_report_quality_gate_not_pass")

    sample_counts = dataset.get("sample_counts") if isinstance(dataset.get("sample_counts"), dict) else {}
    samples_ok = (
        isinstance(sample_counts.get("malware"), int)
        and isinstance(sample_counts.get("goodware"), int)
        and sample_counts["malware"] > 0
        and sample_counts["goodware"] > 0
    )
    add_check(checks, "ml1_report_has_malware_goodware_samples", samples_ok, str(sample_counts))
    if not samples_ok:
        blockers.append("ml1_benchmark_report_missing_class_coverage")

    return checks, blockers


def inspect_model_card(path: Path, model_contract: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    exists = path.exists() and path.is_file()
    nonempty = exists and path.stat().st_size > 0
    summary = {
        "present": exists,
        "nonempty": nonempty,
        "references_contract": False,
        "readiness": "",
        "readiness_production_candidate": False,
    }
    add_check(checks, "ml1_model_card_present", exists, str(path))
    if not exists:
        blockers.append("missing_ml1_model_card")
        add_check(checks, "ml1_model_card_nonempty", False, str(path))
        add_check(checks, "ml1_model_card_references_contract", False, str(model_contract))
        add_check(checks, "ml1_model_card_readiness_production_candidate", False, str(path))
        return checks, blockers, summary

    add_check(checks, "ml1_model_card_nonempty", nonempty, str(path.stat().st_size))
    if not nonempty:
        blockers.append("ml1_model_card_empty")

    content = path.read_text(encoding="utf-8", errors="replace")
    references_contract = model_contract.name in content and "Model contract:" in content
    summary["references_contract"] = references_contract
    add_check(checks, "ml1_model_card_references_contract", references_contract, model_contract.name)
    if not references_contract:
        blockers.append("ml1_model_card_missing_contract_reference")

    readiness = ""
    for line in content.splitlines():
        if line.strip().lower().startswith("readiness:"):
            readiness = line.split(":", 1)[1].strip().strip("`")
            break
    readiness_ok = readiness == "production_candidate"
    summary["readiness"] = readiness
    summary["readiness_production_candidate"] = readiness_ok
    add_check(checks, "ml1_model_card_readiness_production_candidate", readiness_ok, readiness or "missing")
    if not readiness_ok:
        blockers.append("ml1_model_card_not_production_candidate")

    return checks, blockers, summary


def inspect_model_contract_quality(path: Path, exists: bool) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary = {
        "quality_gate_status": "",
        "quality_gate_passed": False,
    }
    if not exists:
        add_check(checks, "ml1_model_contract_quality_gate_passed", False, str(path))
        return checks, blockers, summary

    try:
        contract = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        add_check(checks, "ml1_model_contract_quality_gate_passed", False, str(exc))
        blockers.append("ml1_model_contract_quality_gate_not_pass")
        return checks, blockers, summary

    quality_gates = contract.get("quality_gates") if isinstance(contract.get("quality_gates"), dict) else {}
    status = str(quality_gates.get("status", ""))
    passed = status == "pass"
    summary["quality_gate_status"] = status
    summary["quality_gate_passed"] = passed
    add_check(checks, "ml1_model_contract_quality_gate_passed", passed, status or "missing")
    if not passed:
        blockers.append("ml1_model_contract_quality_gate_not_pass")
    return checks, blockers, summary


def build_report(
    *,
    report_id: str,
    status_path: Path,
    ml1_readiness_path: Path,
    ml1_report: Path,
    model_contract: Path,
    model_card: Path,
    launcher: Path,
    base_url: str,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = environ if environ is not None else dict(os.environ)
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    source_validations: dict[str, str] = {}

    for name, source_key, path, schema, validator in [
        ("execution_status_valid", "execution_status_validation", status_path, EXECUTION_STATUS_SCHEMA, validate_execution_status),
        (
            "wave2_ml1_readiness_valid",
            "wave2_ml1_readiness_validation",
            ml1_readiness_path,
            WAVE2_ML1_READINESS_SCHEMA,
            validate_wave2_ml1_readiness,
        ),
    ]:
        passed, detail, mode = validate_artifact(path, schema, validator)
        source_validations[source_key] = mode
        add_check(checks, name, passed, detail)
        if not passed:
            blockers.append(name)

    ml1_ready = False
    ml1_guard_proof_mismatch_count = 0
    ml1_lab_guards_unset = False
    readiness_summary: dict[str, Any] = {}
    if ml1_readiness_path.exists():
        try:
            readiness = json.loads(ml1_readiness_path.read_text(encoding="utf-8"))
            ml1_ready = bool(readiness.get("ready_for_ml1_candidate"))
            readiness_summary = readiness.get("source", {}).get("source_status_summary", {})
            ml1_guard_proof_mismatch_count = int(
                readiness_summary.get("ml_execution_master_handoff_lab_guard_proof_mismatch_count", 0)
            )
            ml1_lab_guards_unset = bool(readiness_summary.get("ml_execution_master_handoff_ml_lab_standby_guards_unset"))
            detail = str(readiness.get("blockers", []))
        except (OSError, json.JSONDecodeError) as exc:
            detail = str(exc)
    else:
        detail = f"missing: {ml1_readiness_path}"
    goal_snapshot = goal_snapshot_from_upstream(readiness_summary)
    add_check(checks, "wave2_ml1_ready_for_candidate", ml1_ready, detail)
    if not ml1_ready:
        blockers.append("wave2_ml1_readiness_blocked")
    ml1_guard_proof_clean = ml1_guard_proof_mismatch_count == 0
    add_check(
        checks,
        "wave2_ml1_lab_guard_proof_clean",
        ml1_guard_proof_clean,
        f"ml_execution_master_handoff_lab_guard_proof_mismatch_count={ml1_guard_proof_mismatch_count}",
    )
    if not ml1_guard_proof_clean:
        blockers.append("wave2_ml1_lab_guard_proof_mismatch")
    add_check(
        checks,
        "wave2_ml1_ml_lab_standby_guards_unset",
        ml1_lab_guards_unset,
        f"ml_execution_master_handoff_ml_lab_standby_guards_unset={ml1_lab_guards_unset}",
    )
    if not ml1_lab_guards_unset:
        blockers.append("wave2_ml1_lab_execution_guards_set")

    ml1_exists = ml1_report.exists()
    add_check(checks, "ml1_benchmark_report_present", ml1_exists, str(ml1_report))
    ml1_report_validation = "missing"
    if ml1_exists:
        passed, detail, ml1_report_validation = validate_artifact(ml1_report, BENCHMARK_SCHEMA, validate_benchmark_report)
        add_check(checks, "ml1_benchmark_report_valid", passed, detail)
        if not passed:
            blockers.append("ml1_benchmark_report_invalid")
        ml1_content_checks, ml1_content_blockers = inspect_candidate_ml1_report(ml1_report)
        checks.extend(ml1_content_checks)
        blockers.extend(ml1_content_blockers)
    else:
        blockers.append("missing_ml1_benchmark_report")
        for name in (
            "ml1_report_lane_is_ml1",
            "ml1_report_dataset_candidate",
            "ml1_report_quality_gate_passed",
            "ml1_report_has_malware_goodware_samples",
        ):
            add_check(checks, name, False, str(ml1_report))

    model_contract_exists = model_contract.exists()
    model_contract_validation = "missing"
    add_check(checks, "ml1_model_contract_present", model_contract_exists, str(model_contract))
    if model_contract_exists:
        passed, detail, model_contract_validation = validate_artifact(model_contract, MODEL_CONTRACT_SCHEMA, validate_model_contract)
        add_check(checks, "ml1_model_contract_valid", passed, detail)
        if not passed:
            blockers.append("ml1_model_contract_invalid")
    else:
        blockers.append("missing_ml1_model_contract")
        add_check(checks, "ml1_model_contract_valid", False, str(model_contract))

    contract_quality_checks, contract_quality_blockers, contract_quality_summary = inspect_model_contract_quality(
        model_contract, model_contract_exists
    )
    checks.extend(contract_quality_checks)
    blockers.extend(contract_quality_blockers)

    model_card_checks, model_card_blockers, model_card_summary = inspect_model_card(model_card, model_contract)
    checks.extend(model_card_checks)
    blockers.extend(model_card_blockers)

    api_key_present = env_present("TAMANDUA_ML_API_KEY", env, "<ml-service-api-key>")
    add_check(checks, "api_key_present", api_key_present, "present" if api_key_present else "missing_or_placeholder")
    if not api_key_present:
        blockers.append("missing_env:TAMANDUA_ML_API_KEY")

    base_url_checks, base_url_blockers, base_url_summary = inspect_base_url(base_url)
    checks.extend(base_url_checks)
    blockers.extend(base_url_blockers)

    add_check(checks, "ml4_launcher_exists", launcher.exists(), str(launcher))
    if not launcher.exists():
        blockers.append("missing_ml4_launcher")

    for required in REQUIRED_INPUTS:
        exists = required.exists()
        required_display = display_path(required)
        add_check(checks, f"required_input_exists:{required_display}", exists, str(required))
        if not exists:
            blockers.append(f"missing_required_input:{required_display}")

    ready = not blockers
    validation_command = f"& '{launcher}'"
    execute_command = f"& '{launcher}' -Execute"
    return {
        "api_version": "tamandua.io/ml-wave2-ml4-readiness-probe/v1",
        "kind": "MLWave2ML4ReadinessProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave2-ml4-readiness-probe",
            "claim_boundary": (
                "No-execution ML-4 readiness probe only. Does not contact the FastAPI service, "
                "run benchmark requests, train models, run inference, or publish manifests."
            ),
        },
        "configuration": {
            "status_ref": str(status_path),
            "wave2_ml1_readiness_ref": str(ml1_readiness_path),
            "ml1_report": str(ml1_report),
            "model_contract": str(model_contract),
            "model_card": str(model_card),
            "launcher": str(launcher),
            "base_url": base_url,
        },
        "source": {
            "execution_status": str(status_path),
            "execution_status_validation": source_validations["execution_status_validation"],
            "wave2_ml1_readiness": str(ml1_readiness_path),
            "wave2_ml1_readiness_validation": source_validations["wave2_ml1_readiness_validation"],
            "ml1_report": str(ml1_report),
            "ml1_report_validation": ml1_report_validation,
            "model_contract": str(model_contract),
            "ml1_model_contract_validation": model_contract_validation,
            "model_card": str(model_card),
            "source_status_summary": {
                **goal_snapshot,
                "wave2_ml1_ready_for_candidate": ml1_ready,
                "wave2_ml1_lab_guard_proof_mismatch_count": ml1_guard_proof_mismatch_count,
                "wave2_ml1_ml_lab_standby_guards_unset": ml1_lab_guards_unset,
                "ml1_benchmark_report_present": ml1_exists,
                "ml1_model_contract_present": model_contract_exists,
                "ml1_model_contract_valid": model_contract_validation == "jsonschema+built-in",
                "ml1_model_contract_quality_gate_status": contract_quality_summary["quality_gate_status"],
                "ml1_model_contract_quality_gate_passed": contract_quality_summary["quality_gate_passed"],
                "ml1_model_card_present": model_card_summary["present"],
                "ml1_model_card_nonempty": model_card_summary["nonempty"],
                "ml1_model_card_references_contract": model_card_summary["references_contract"],
                "ml1_model_card_readiness": model_card_summary["readiness"],
                "ml1_model_card_readiness_production_candidate": model_card_summary["readiness_production_candidate"],
                "api_key_present": api_key_present,
                **base_url_summary,
                "ml4_launcher_exists": launcher.exists(),
                "required_input_count": len(REQUIRED_INPUTS),
                "required_inputs_present": sum(1 for required in REQUIRED_INPUTS if required.exists()),
                "blocker_count": len(blockers),
                "blockers": blockers,
            },
        },
        "ready_for_ml4_service_benchmark": ready,
        "blockers": blockers,
        "checks": checks,
        "operator_sequence": [
            {
                "step": 1,
                "mode": "validation_only",
                "command": validation_command,
                "claim_boundary": "Validates ML-4 prerequisites and prints service benchmark command without contacting the service.",
            },
            {
                "step": 2,
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_SERVICE_BENCH = '1'",
                "required_env": {
                    "TAMANDUA_ML_API_KEY": "<ml-service-api-key>",
                    "TAMANDUA_ALLOW_ML_SERVICE_BENCH": "1",
                },
                "optional_env": {"TAMANDUA_ML_BASE_URL": base_url},
                "command": execute_command,
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_SERVICE_BENCH -ErrorAction SilentlyContinue",
                "claim_boundary": "Runs live FastAPI ML service benchmark against the candidate model service.",
            },
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 2 ML-4 Readiness Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for ML-4 service benchmark: `{report['ready_for_ml4_service_benchmark']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Blockers",
        "",
    ]
    if report["blockers"]:
        lines.extend(f"- `{blocker}`" for blocker in report["blockers"])
    else:
        lines.append("- `none`")
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source"]["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    lines.extend(["", "## Operator Sequence", ""])
    for step in report["operator_sequence"]:
        lines.append(f"### Step {step['step']}: {step['mode']}")
        if step.get("guard_set_command"):
            lines.extend(["", "Guard set:", "", "```powershell", step["guard_set_command"], "```"])
        if step.get("required_env"):
            lines.append("")
            lines.append("Required env:")
            for name, value in step["required_env"].items():
                lines.append(f"- `{name}`: `{value}`")
        if step.get("optional_env"):
            lines.append("")
            lines.append("Optional env:")
            for name, value in step["optional_env"].items():
                lines.append(f"- `{name}`: `{value}`")
        lines.extend(["", "Command:", "", "```powershell", step["command"], "```", ""])
        if step.get("guard_cleanup_command"):
            lines.extend(["Guard cleanup:", "", "```powershell", step["guard_cleanup_command"], "```", ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--ml1-readiness", type=Path, default=DEFAULT_ML1_READINESS)
    parser.add_argument("--ml1-report", type=Path, default=DEFAULT_ML1_REPORT)
    parser.add_argument("--model-contract", type=Path, default=DEFAULT_MODEL_CONTRACT)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave2-ml4-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave2-ml4-readiness-post-win-template-gate-threading.md")
    parser.add_argument("--report-id", default="20260621T_ml_wave2_ml4_readiness_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        status_path=args.status,
        ml1_readiness_path=args.ml1_readiness,
        ml1_report=args.ml1_report,
        model_contract=args.model_contract,
        model_card=args.model_card,
        launcher=args.launcher,
        base_url=args.base_url,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    state = "ready" if report["ready_for_ml4_service_benchmark"] else "blocked"
    print(f"wave2_ml4_readiness={state} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
