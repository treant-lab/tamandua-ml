#!/usr/bin/env python3
"""Build the no-execution ML-4 service benchmark operator go/no-go summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
    WAVE2_ML4_READINESS_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_wave1_acceptance_checklist,
    validate_wave2_ml4_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_ACCEPTANCE = DEFAULT_RUNS / "20260604T-ml-wave1-acceptance-checklist.json"
DEFAULT_READINESS = DEFAULT_RUNS / "20260621T-ml-wave2-ml4-readiness-post-win-template-gate-threading.json"


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def _sequence_step(readiness: dict[str, Any], mode: str) -> dict[str, Any]:
    for step in readiness.get("operator_sequence", []):
        if isinstance(step, dict) and step.get("mode") == mode:
            return step
    return {}


def build_report(*, report_id: str, acceptance_checklist_path: Path, ml4_readiness_path: Path) -> dict[str, Any]:
    acceptance_mode = validate_contract(
        acceptance_checklist_path,
        WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
        validate_wave1_acceptance_checklist,
    )
    readiness_mode = validate_contract(ml4_readiness_path, WAVE2_ML4_READINESS_SCHEMA, validate_wave2_ml4_readiness)
    source_artifact_hashes = {
        "wave1_acceptance_checklist": {
            "path": str(acceptance_checklist_path),
            "sha256": file_sha256(acceptance_checklist_path),
        },
        "wave2_ml4_readiness": {
            "path": str(ml4_readiness_path),
            "sha256": file_sha256(ml4_readiness_path),
        },
    }
    acceptance = load_json(acceptance_checklist_path)
    readiness = load_json(ml4_readiness_path)
    acceptance_summary = acceptance["source"]["source_status_summary"]
    readiness_summary = readiness["source"]["source_status_summary"]
    execute_step = _sequence_step(readiness, "execute")
    validation_step = _sequence_step(readiness, "validation_only")
    execute_required_env = execute_step.get("required_env", {}) if isinstance(execute_step.get("required_env"), dict) else {}
    validation_command = str(validation_step.get("command", ""))
    execute_command = str(execute_step.get("command", ""))
    execute_guard_env = "TAMANDUA_ALLOW_ML_SERVICE_BENCH"
    required_secret_env = "TAMANDUA_ML_API_KEY"
    execute_guard_set_command = str(execute_step.get("guard_set_command") or f"$env:{execute_guard_env} = '1'")
    execute_guard_cleanup_command = str(
        execute_step.get("guard_cleanup_command")
        or f"Remove-Item Env:{execute_guard_env} -ErrorAction SilentlyContinue"
    )
    operator_sequence = [
        {
            "step": 1,
            "mode": "validation_only",
            "command": validation_command,
            "required_env": {},
            "claim_boundary": "Validation-only; does not set guards, contact services, or run live benchmark requests.",
        },
        {
            "step": 2,
            "mode": "guarded_execute",
            "guard_set_command": execute_guard_set_command,
            "command": execute_command,
            "required_env": dict(execute_required_env),
            "guard_cleanup_command": execute_guard_cleanup_command,
            "claim_boundary": "Guarded ML-4 live service benchmark in the isolated lab only; API key value is never written to artifacts.",
        },
    ]
    authorization_inputs = {
        "wave1_acceptance_checklist": str(acceptance_checklist_path),
        "wave2_ml4_readiness": str(ml4_readiness_path),
        "validation_command": validation_command,
        "execute_command": execute_command,
        "execute_guard_env": execute_guard_env,
        "guard_set_command": execute_guard_set_command,
        "required_env": execute_required_env,
        "guard_cleanup_command": execute_guard_cleanup_command,
        "required_secret_env": required_secret_env,
        "ml1_report": readiness["configuration"]["ml1_report"],
        "base_url": readiness["configuration"]["base_url"],
    }
    blockers = [str(item) for item in readiness.get("blockers", [])]

    checks: list[dict[str, Any]] = []
    add_check(checks, "wave1_acceptance_checklist_valid", True, f"{acceptance_checklist_path} ({acceptance_mode})")
    add_check(checks, "wave2_ml4_readiness_valid", True, f"{ml4_readiness_path} ({readiness_mode})")
    add_check(
        checks,
        "ml4_readiness_green",
        readiness["ready_for_ml4_service_benchmark"] is True,
        json.dumps({"ready_for_ml4_service_benchmark": readiness["ready_for_ml4_service_benchmark"], "blockers": blockers}, sort_keys=True),
    )
    add_check(
        checks,
        "ml1_candidate_report_ready",
        readiness_summary["ml1_benchmark_report_present"] is True and readiness_summary["wave2_ml1_ready_for_candidate"] is True,
        json.dumps(
            {
                "ml1_benchmark_report_present": readiness_summary["ml1_benchmark_report_present"],
                "wave2_ml1_ready_for_candidate": readiness_summary["wave2_ml1_ready_for_candidate"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "service_benchmark_inputs_ready",
        readiness_summary["required_inputs_present"] == readiness_summary["required_input_count"]
        and readiness_summary["ml4_launcher_exists"] is True,
        json.dumps(
            {
                "required_inputs_present": readiness_summary["required_inputs_present"],
                "required_input_count": readiness_summary["required_input_count"],
                "ml4_launcher_exists": readiness_summary["ml4_launcher_exists"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "service_auth_ready",
        readiness_summary["api_key_present"] is True,
        json.dumps({"api_key_present": readiness_summary["api_key_present"]}, sort_keys=True),
    )
    add_check(
        checks,
        "service_lab_environment_ready",
        readiness_summary["wave2_ml1_ml_lab_standby_guards_unset"] is True
        and readiness_summary["wave2_ml1_lab_guard_proof_mismatch_count"] == 0,
        json.dumps(
            {
                "wave2_ml1_ml_lab_standby_guards_unset": readiness_summary["wave2_ml1_ml_lab_standby_guards_unset"],
                "wave2_ml1_lab_guard_proof_mismatch_count": readiness_summary["wave2_ml1_lab_guard_proof_mismatch_count"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "execute_command_guarded",
        execute_required_env.get("TAMANDUA_ALLOW_ML_SERVICE_BENCH") == "1"
        and "TAMANDUA_ML_API_KEY" in execute_required_env
        and "-Execute" in execute_command,
        json.dumps({"required_env": execute_required_env, "command": execute_command}, sort_keys=True),
    )
    add_check(
        checks,
        "validation_command_no_execute",
        "-Execute" not in validation_command,
        validation_command,
    )
    add_check(
        checks,
        "operator_sequence_ready",
        len(operator_sequence) == 2
        and operator_sequence[0]["mode"] == "validation_only"
        and operator_sequence[1]["mode"] == "guarded_execute"
        and operator_sequence[1]["required_env"].get("TAMANDUA_ALLOW_ML_SERVICE_BENCH") == "1"
        and "TAMANDUA_ML_API_KEY" in operator_sequence[1]["required_env"],
        json.dumps(operator_sequence, sort_keys=True),
    )
    add_check(
        checks,
        "operator_guard_commands_preserved",
        operator_sequence[1]["guard_set_command"] == execute_guard_set_command
        and operator_sequence[1]["guard_cleanup_command"] == execute_guard_cleanup_command
        and operator_sequence[1]["required_env"] == execute_required_env,
        json.dumps(
            {
                "readiness_execute_guard_set_command": execute_guard_set_command,
                "operator_guard_set_command": operator_sequence[1]["guard_set_command"],
                "readiness_execute_required_env": execute_required_env,
                "operator_required_env": operator_sequence[1]["required_env"],
                "readiness_execute_guard_cleanup_command": execute_guard_cleanup_command,
                "operator_guard_cleanup_command": operator_sequence[1]["guard_cleanup_command"],
            },
            sort_keys=True,
        ),
    )

    ready = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave2-ml4-operator-go-no-go-summary/v1",
        "kind": "MLWave2ML4OperatorGoNoGoSummary",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave2-ml4-operator-go-no-go-summary",
            "claim_boundary": (
                "No-execution ML-4 operator go/no-go summary only. It consolidates existing service benchmark "
                "readiness evidence and does not set guards, contact services, run benchmark requests, run inference, "
                "train models, or publish manifests."
            ),
        },
        "source": {
            "wave1_acceptance_checklist": str(acceptance_checklist_path),
            "wave1_acceptance_checklist_validation": acceptance_mode,
            "wave2_ml4_readiness": str(ml4_readiness_path),
            "wave2_ml4_readiness_validation": readiness_mode,
        },
        "source_artifact_hashes": source_artifact_hashes,
        "operator_decision": {
            "ready_for_ml4_service_benchmark_go_no_go": ready,
            "decision": "go_for_guarded_ml4_service_benchmark" if ready else "no_go",
            "validation_command": validation_command,
            "execute_command": execute_command,
            "execute_guard_env": execute_guard_env,
            "required_secret_env": required_secret_env,
            "ml1_report": readiness["configuration"]["ml1_report"],
            "base_url": readiness["configuration"]["base_url"],
            "authorization_inputs_sha256": stable_sha256(authorization_inputs),
            "no_execution_claim_boundary": (
                "This summary is not ML-4 execution evidence. Live service benchmarking starts only after the lab sets "
                "TAMANDUA_ML_API_KEY, TAMANDUA_ALLOW_ML_SERVICE_BENCH=1, and runs the guarded ML-4 launcher with -Execute."
            ),
        },
        "source_status_summary": {
            "ready_for_ml4_service_benchmark_go_no_go": ready,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "ready_for_ml4_service_benchmark": bool(readiness["ready_for_ml4_service_benchmark"]),
            "wave2_ml1_ready_for_candidate": bool(readiness_summary["wave2_ml1_ready_for_candidate"]),
            "ml1_benchmark_report_present": bool(readiness_summary["ml1_benchmark_report_present"]),
            "api_key_present": bool(readiness_summary["api_key_present"]),
            "ml4_launcher_exists": bool(readiness_summary["ml4_launcher_exists"]),
            "required_inputs_present": int(readiness_summary["required_inputs_present"]),
            "required_input_count": int(readiness_summary["required_input_count"]),
            "validation_command_no_execute": "-Execute" not in validation_command,
            "execute_command_has_execute": "-Execute" in execute_command,
            "execute_guard_env": execute_guard_env,
            "required_secret_env": required_secret_env,
            "guard_set_command": execute_guard_set_command,
            "guard_cleanup_command": execute_guard_cleanup_command,
            "operator_guard_commands_preserved": True,
            "operator_sequence_steps": len(operator_sequence),
            "blocker_count": len(blockers),
            "blockers": blockers,
            "goal_complete": bool(acceptance_summary["goal_complete"]),
            "completion_state": str(acceptance_summary["completion_state"]),
            "goal_missing_requirements": int(acceptance_summary["goal_missing_requirements"]),
            "goal_required_evidence_total": int(acceptance_summary["goal_required_evidence_total"]),
            "goal_present_required_evidence": int(acceptance_summary["goal_present_required_evidence"]),
            "goal_usable_required_evidence": int(acceptance_summary["goal_usable_required_evidence"]),
            "goal_missing_required_evidence": int(acceptance_summary["goal_missing_required_evidence"]),
            "goal_unusable_present_required_evidence": int(acceptance_summary["goal_unusable_present_required_evidence"]),
            "next_unproven_requirement_id": str(acceptance_summary["next_unproven_requirement_id"]),
            "next_unproven_requirement_phase": str(acceptance_summary["next_unproven_requirement_phase"]),
            "next_unproven_execute_guard_env": str(acceptance_summary["next_unproven_execute_guard_env"]),
            "evidence_status_summary": acceptance_summary["evidence_status_summary"],
            "next_unproven_requirement": acceptance_summary["next_unproven_requirement"],
        },
        "operator_sequence": operator_sequence,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["operator_decision"]
    summary = report["source_status_summary"]
    lines = [
        "# ML Wave 2 ML-4 Operator Go/No-Go Summary",
        "",
        f"Decision: `{decision['decision']}`",
        f"Ready: `{decision['ready_for_ml4_service_benchmark_go_no_go']}`",
        f"Execute guard: `{decision['execute_guard_env']}`",
        f"Required secret env: `{decision['required_secret_env']}`",
        f"Validation command: `{decision['validation_command']}`",
        f"Execute command: `{decision['execute_command']}`",
        f"Blockers: `{summary['blocker_count']}`",
        f"Goal complete: `{summary['goal_complete']}`",
        f"Usable required evidence: `{summary['goal_usable_required_evidence']}` / `{summary['goal_required_evidence_total']}`",
        f"Next unproven requirement: `{summary['next_unproven_requirement_id']}`",
        "",
        "## Boundary",
        "",
        decision["no_execution_claim_boundary"],
        "",
        "## Operator Sequence",
        "",
        "```powershell",
        str(report["operator_sequence"][0]["command"]),
        str(report["operator_sequence"][1]["guard_set_command"]),
        "$env:TAMANDUA_ML_API_KEY = '<ml-service-api-key>'",
        str(report["operator_sequence"][1]["command"]),
        str(report["operator_sequence"][1]["guard_cleanup_command"]),
        "```",
        "",
        "## Source Fingerprints",
        "",
    ]
    for name, source_hash in report["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: `{source_hash['sha256']}` (`{source_hash['path']}`)")
    lines.extend(
        [
            "",
            "## Checks",
            "",
        ]
    )
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}`")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave1-acceptance-checklist", type=Path, default=DEFAULT_ACCEPTANCE)
    parser.add_argument("--wave2-ml4-readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-wave2-ml4-readiness-post-win-template-gate-threading-go-no-go.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_RUNS / "20260621T-ml-wave2-ml4-readiness-post-win-template-gate-threading-go-no-go.md",
    )
    parser.add_argument("--report-id", default="20260621T_ml_wave2_ml4_readiness_post_win_template_gate_threading_go_no_go")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            acceptance_checklist_path=args.wave1_acceptance_checklist,
            ml4_readiness_path=args.wave2_ml4_readiness,
        )
    except ContractError as exc:
        print(f"ml_wave2_ml4_operator_go_no_go_summary=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "go" if report["operator_decision"]["ready_for_ml4_service_benchmark_go_no_go"] else "no_go"
    print(f"ml_wave2_ml4_operator_go_no_go_summary={status} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
