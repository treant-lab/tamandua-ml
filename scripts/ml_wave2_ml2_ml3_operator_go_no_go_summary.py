#!/usr/bin/env python3
"""Build the no-execution ML-2/ML-3 parity operator go/no-go summary."""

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
    BENCHMARK_SCHEMA,
    WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
    WAVE2_ML2_ML3_READINESS_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_benchmark_report,
    validate_wave1_acceptance_checklist,
    validate_wave2_ml2_ml3_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_ACCEPTANCE = DEFAULT_RUNS / "20260604T-ml-wave1-acceptance-checklist.json"
DEFAULT_READINESS = DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading.json"
DEFAULT_AGENT_SMOKE_REPORT = DEFAULT_RUNS / "20260621T-ml3-agent-parity-with-win-template-local-inference.json"
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading-go-no-go.json"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading-go-no-go.md"


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def _sequence_step(readiness: dict[str, Any], mode: str) -> dict[str, Any]:
    for step in readiness.get("operator_sequence", []):
        if isinstance(step, dict) and step.get("mode") == mode:
            return step
    return {}


def _agent_smoke_context(path: Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    if not path.exists():
        return (
            {
                "present": False,
                "validation": "missing",
                "path": repo_display_path(path),
                "smoke_agent_side_evidence_present": False,
                "smoke_agent_side_evidence_valid": False,
                "smoke_agent_side_evidence_quality_gate_passed": False,
                "smoke_agent_side_evidence_win_template_attached": False,
                "smoke_agent_side_evidence_unblocks_production": False,
                "claim_boundary": "No ML-3 smoke agent-side evidence report was provided.",
            },
            "missing",
            {},
        )
    mode = validate_contract(path, BENCHMARK_SCHEMA, validate_benchmark_report)
    report = load_json(path)
    quality_gate = report.get("quality_gate", {})
    checks = quality_gate.get("checks") if isinstance(quality_gate.get("checks"), list) else []
    artifacts = report.get("artifacts", [])
    artifact_names = {
        str(item.get("name", ""))
        for item in artifacts
        if isinstance(item, dict)
    }
    model_version = str(report.get("subject", {}).get("version", ""))
    dataset_id = str(report.get("dataset", {}).get("dataset_id", ""))
    claim_boundary = str(report.get("claim_boundary", ""))
    is_smoke = "smoke" in model_version or "smoke" in dataset_id or "smoke" in claim_boundary.lower()
    quality_gate_passed = quality_gate.get("status") == "pass"
    win_template_attached = "win_template_ml_probe" in artifact_names or "WIN-TEMPLATE" in json.dumps(report, sort_keys=True)
    win_template_check = next(
        (
            item
            for item in checks
            if isinstance(item, dict) and item.get("name") == "win_template_ml_probe"
        ),
        {},
    )
    win_template_details: dict[str, Any] = {}
    if isinstance(win_template_check, dict):
        try:
            parsed_details = json.loads(str(win_template_check.get("details", "{}")))
            if isinstance(parsed_details, dict):
                win_template_details = parsed_details
        except json.JSONDecodeError:
            win_template_details = {}
    context = {
        "present": True,
        "validation": mode,
        "path": repo_display_path(path),
        "lane": str(report.get("lane", "")),
        "model_version": model_version,
        "dataset_id": dataset_id,
        "sample_count": int(report.get("dataset", {}).get("sample_counts", {}).get("total", 0)),
        "verdict_agreement": report.get("metrics", {}).get("verdict_agreement"),
        "confidence_delta_p95": report.get("metrics", {}).get("confidence_delta_p95"),
        "quality_gate_status": str(quality_gate.get("status", "")),
        "smoke_agent_side_evidence_present": True,
        "smoke_agent_side_evidence_valid": mode in {"jsonschema+built-in", "built-in"},
        "smoke_agent_side_evidence_quality_gate_passed": quality_gate_passed,
        "smoke_agent_side_evidence_win_template_attached": win_template_attached,
        "smoke_agent_side_evidence_unblocks_production": False,
        "win_template_local_inference_status": str(win_template_details.get("inference_status", "")),
        "win_template_false_positive_candidate_count": int(
            win_template_details.get("malicious_prediction_count_on_safe_fixtures", 0) or 0
        ),
        "win_template_false_positive_candidate_sample_ids": list(
            win_template_details.get("false_positive_candidate_sample_ids", [])
            if isinstance(win_template_details.get("false_positive_candidate_sample_ids", []), list)
            else []
        ),
        "win_template_production_gate_impact": str(win_template_details.get("production_gate_impact", "")),
        "claim_boundary": claim_boundary,
        "production_boundary_reason": (
            "Smoke/WIN-TEMPLATE ML-3 evidence proves the agent ONNX path only on a frozen synthetic fixture; "
            "it cannot satisfy the canonical ml-prod-candidate-v1 ML-3 gate."
        )
        if is_smoke
        else "Report was attached as context only; production unblock still follows ML-1 candidate artifacts.",
    }
    return context, mode, report


def build_report(
    *,
    report_id: str,
    acceptance_checklist_path: Path,
    ml2_ml3_readiness_path: Path,
    agent_smoke_report_path: Path = DEFAULT_AGENT_SMOKE_REPORT,
) -> dict[str, Any]:
    acceptance_mode = validate_contract(
        acceptance_checklist_path,
        WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
        validate_wave1_acceptance_checklist,
    )
    readiness_mode = validate_contract(
        ml2_ml3_readiness_path,
        WAVE2_ML2_ML3_READINESS_SCHEMA,
        validate_wave2_ml2_ml3_readiness,
    )
    source_artifact_hashes = {
        "wave1_acceptance_checklist": {
            "path": repo_display_path(acceptance_checklist_path),
            "sha256": file_sha256(acceptance_checklist_path),
        },
        "wave2_ml2_ml3_readiness": {
            "path": repo_display_path(ml2_ml3_readiness_path),
            "sha256": file_sha256(ml2_ml3_readiness_path),
        },
    }
    agent_smoke_context, agent_smoke_mode, _agent_smoke_report = _agent_smoke_context(agent_smoke_report_path)
    if agent_smoke_report_path.exists():
        source_artifact_hashes["ml3_agent_smoke_report"] = {
            "path": repo_display_path(agent_smoke_report_path),
            "sha256": file_sha256(agent_smoke_report_path),
        }
    acceptance = load_json(acceptance_checklist_path)
    readiness = load_json(ml2_ml3_readiness_path)
    acceptance_summary = acceptance["source"]["source_status_summary"]
    readiness_summary = readiness["source"]["source_status_summary"]
    execute_step = _sequence_step(readiness, "execute")
    validation_step = _sequence_step(readiness, "validation_only")
    execute_required_env = execute_step.get("required_env", {}) if isinstance(execute_step.get("required_env"), dict) else {}
    validation_command = str(validation_step.get("command", ""))
    execute_command = str(execute_step.get("command", ""))
    execute_guard_env = "TAMANDUA_ALLOW_ML_PARITY"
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
            "claim_boundary": "Validation-only; does not set guards or run ONNX/agent parity checks.",
        },
        {
            "step": 2,
            "mode": "guarded_execute",
            "guard_set_command": execute_guard_set_command,
            "command": execute_command,
            "required_env": dict(execute_required_env),
            "guard_cleanup_command": execute_guard_cleanup_command,
            "claim_boundary": "Guarded ML-2/ML-3 ONNX parity and agent fixture checks in the isolated lab only.",
        },
    ]
    authorization_inputs = {
        "wave1_acceptance_checklist": repo_display_path(acceptance_checklist_path),
        "wave2_ml2_ml3_readiness": repo_display_path(ml2_ml3_readiness_path),
        "validation_command": validation_command,
        "execute_command": execute_command,
        "execute_guard_env": execute_guard_env,
        "guard_set_command": execute_guard_set_command,
        "required_env": execute_required_env,
        "guard_cleanup_command": execute_guard_cleanup_command,
        "ml1_report": readiness["configuration"]["ml1_report"],
        "onnx_model": readiness["configuration"]["onnx_model"],
        "data_root": readiness["configuration"]["data_root"],
    }
    blockers = [str(item) for item in readiness.get("blockers", [])]

    checks: list[dict[str, Any]] = []
    add_check(checks, "wave1_acceptance_checklist_valid", True, f"{acceptance_checklist_path} ({acceptance_mode})")
    add_check(checks, "wave2_ml2_ml3_readiness_valid", True, f"{ml2_ml3_readiness_path} ({readiness_mode})")
    add_check(
        checks,
        "ml2_ml3_readiness_green",
        readiness["ready_for_ml2_ml3_parity"] is True,
        json.dumps({"ready_for_ml2_ml3_parity": readiness["ready_for_ml2_ml3_parity"], "blockers": blockers}, sort_keys=True),
    )
    add_check(
        checks,
        "ml1_candidate_artifacts_ready",
        readiness_summary["ml1_benchmark_report_present"] is True
        and readiness_summary["candidate_onnx_model_present"] is True
        and readiness_summary["candidate_onnx_model_nonempty"] is True,
        json.dumps(
            {
                "ml1_benchmark_report_present": readiness_summary["ml1_benchmark_report_present"],
                "candidate_onnx_model_present": readiness_summary["candidate_onnx_model_present"],
                "candidate_onnx_model_nonempty": readiness_summary["candidate_onnx_model_nonempty"],
                "rustc_version": readiness_summary["rustc_version"],
                "rustc_minimum_version": readiness_summary["rustc_minimum_version"],
                "rustc_present_for_agent_onnx_parity": readiness_summary["rustc_present_for_agent_onnx_parity"],
                "rustc_meets_minimum_for_agent_onnx_parity": readiness_summary["rustc_meets_minimum_for_agent_onnx_parity"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "agent_onnx_toolchain_ready",
        readiness_summary["rustc_present_for_agent_onnx_parity"] is True
        and readiness_summary["rustc_meets_minimum_for_agent_onnx_parity"] is True,
        json.dumps(
            {
                "rustc_version": readiness_summary["rustc_version"],
                "rustc_minimum_version": readiness_summary["rustc_minimum_version"],
                "rustc_present_for_agent_onnx_parity": readiness_summary["rustc_present_for_agent_onnx_parity"],
                "rustc_meets_minimum_for_agent_onnx_parity": readiness_summary["rustc_meets_minimum_for_agent_onnx_parity"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "agent_parity_inputs_ready",
        readiness_summary["required_inputs_present"] == readiness_summary["required_input_count"]
        and readiness_summary["ml2_ml3_launcher_exists"] is True,
        json.dumps(
            {
                "required_inputs_present": readiness_summary["required_inputs_present"],
                "required_input_count": readiness_summary["required_input_count"],
                "ml2_ml3_launcher_exists": readiness_summary["ml2_ml3_launcher_exists"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "parity_lab_environment_ready",
        readiness_summary["data_root_outside_repo"] is True
        and readiness_summary["wave2_ml1_ml_lab_standby_guards_unset"] is True
        and readiness_summary["wave2_ml1_lab_guard_proof_mismatch_count"] == 0,
        json.dumps(
            {
                "data_root_outside_repo": readiness_summary["data_root_outside_repo"],
                "wave2_ml1_ml_lab_standby_guards_unset": readiness_summary["wave2_ml1_ml_lab_standby_guards_unset"],
                "wave2_ml1_lab_guard_proof_mismatch_count": readiness_summary["wave2_ml1_lab_guard_proof_mismatch_count"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "execute_command_guarded",
        execute_required_env.get("TAMANDUA_ALLOW_ML_PARITY") == "1" and "-Execute" in execute_command,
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
        and operator_sequence[1]["required_env"].get("TAMANDUA_ALLOW_ML_PARITY") == "1",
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
    add_check(
        checks,
        "agent_smoke_evidence_context_valid",
        agent_smoke_context["present"] is False
        or (
            agent_smoke_context["lane"] == "ML-3"
            and agent_smoke_context["smoke_agent_side_evidence_valid"] is True
            and agent_smoke_context["smoke_agent_side_evidence_quality_gate_passed"] is True
            and agent_smoke_context["smoke_agent_side_evidence_win_template_attached"] is True
            and agent_smoke_context["smoke_agent_side_evidence_unblocks_production"] is False
        ),
        json.dumps(agent_smoke_context, sort_keys=True),
    )

    ready = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave2-ml2-ml3-operator-go-no-go-summary/v1",
        "kind": "MLWave2ML2ML3OperatorGoNoGoSummary",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave2-ml2-ml3-operator-go-no-go-summary",
            "claim_boundary": (
                "No-execution ML-2/ML-3 operator go/no-go summary only. It consolidates existing parity "
                "readiness evidence and does not set guards, train models, export ONNX, run parity, run cargo, "
                "run inference, or contact live services."
            ),
        },
        "source": {
            "wave1_acceptance_checklist": repo_display_path(acceptance_checklist_path),
            "wave1_acceptance_checklist_validation": acceptance_mode,
            "wave2_ml2_ml3_readiness": repo_display_path(ml2_ml3_readiness_path),
            "wave2_ml2_ml3_readiness_validation": readiness_mode,
            "ml3_agent_smoke_report": repo_display_path(agent_smoke_report_path),
            "ml3_agent_smoke_report_validation": agent_smoke_mode,
        },
        "source_artifact_hashes": source_artifact_hashes,
        "operator_decision": {
            "ready_for_ml2_ml3_parity_go_no_go": ready,
            "decision": "go_for_guarded_ml2_ml3_parity" if ready else "no_go",
            "validation_command": validation_command,
            "execute_command": execute_command,
            "execute_guard_env": execute_guard_env,
            "ml1_report": readiness["configuration"]["ml1_report"],
            "onnx_model": readiness["configuration"]["onnx_model"],
            "data_root": readiness["configuration"]["data_root"],
            "authorization_inputs_sha256": stable_sha256(authorization_inputs),
            "no_execution_claim_boundary": (
                "This summary is not ML-2/ML-3 execution evidence. ONNX parity and agent fixture checks start only "
                "after the isolated lab sets TAMANDUA_ALLOW_ML_PARITY=1 and runs the guarded parity launcher with -Execute."
            ),
        },
        "agent_smoke_context": agent_smoke_context,
        "source_status_summary": {
            "ready_for_ml2_ml3_parity_go_no_go": ready,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "ready_for_ml2_ml3_parity": bool(readiness["ready_for_ml2_ml3_parity"]),
            "wave2_ml1_ready_for_candidate": bool(readiness_summary["wave2_ml1_ready_for_candidate"]),
            "ml1_benchmark_report_present": bool(readiness_summary["ml1_benchmark_report_present"]),
            "candidate_onnx_model_present": bool(readiness_summary["candidate_onnx_model_present"]),
            "candidate_onnx_model_nonempty": bool(readiness_summary["candidate_onnx_model_nonempty"]),
            "rustc_version": readiness_summary["rustc_version"],
            "rustc_minimum_version": readiness_summary["rustc_minimum_version"],
            "rustc_present_for_agent_onnx_parity": bool(readiness_summary["rustc_present_for_agent_onnx_parity"]),
            "rustc_meets_minimum_for_agent_onnx_parity": bool(readiness_summary["rustc_meets_minimum_for_agent_onnx_parity"]),
            "ml2_ml3_launcher_exists": bool(readiness_summary["ml2_ml3_launcher_exists"]),
            "required_inputs_present": int(readiness_summary["required_inputs_present"]),
            "required_input_count": int(readiness_summary["required_input_count"]),
            "data_root_outside_repo": bool(readiness_summary["data_root_outside_repo"]),
            "validation_command_no_execute": "-Execute" not in validation_command,
            "execute_command_has_execute": "-Execute" in execute_command,
            "execute_guard_env": execute_guard_env,
            "guard_set_command": execute_guard_set_command,
            "guard_cleanup_command": execute_guard_cleanup_command,
            "operator_guard_commands_preserved": True,
            "operator_sequence_steps": len(operator_sequence),
            "blocker_count": len(blockers),
            "blockers": blockers,
            "agent_smoke_evidence_present": bool(agent_smoke_context["smoke_agent_side_evidence_present"]),
            "agent_smoke_evidence_valid": bool(agent_smoke_context["smoke_agent_side_evidence_valid"]),
            "agent_smoke_evidence_quality_gate_passed": bool(
                agent_smoke_context["smoke_agent_side_evidence_quality_gate_passed"]
            ),
            "agent_smoke_evidence_win_template_attached": bool(
                agent_smoke_context["smoke_agent_side_evidence_win_template_attached"]
            ),
            "agent_smoke_evidence_unblocks_production": bool(
                agent_smoke_context["smoke_agent_side_evidence_unblocks_production"]
            ),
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
    agent_smoke = report["agent_smoke_context"]
    lines = [
        "# ML Wave 2 ML-2/ML-3 Operator Go/No-Go Summary",
        "",
        f"Decision: `{decision['decision']}`",
        f"Ready: `{decision['ready_for_ml2_ml3_parity_go_no_go']}`",
        f"Execute guard: `{decision['execute_guard_env']}`",
        f"Validation command: `{decision['validation_command']}`",
        f"Execute command: `{decision['execute_command']}`",
        f"Blockers: `{summary['blocker_count']}`",
        f"Goal complete: `{summary['goal_complete']}`",
        f"Usable required evidence: `{summary['goal_usable_required_evidence']}` / `{summary['goal_required_evidence_total']}`",
        f"Next unproven requirement: `{summary['next_unproven_requirement_id']}`",
        f"Agent smoke evidence present: `{summary['agent_smoke_evidence_present']}`",
        f"Agent smoke evidence unblocks production: `{summary['agent_smoke_evidence_unblocks_production']}`",
        "",
        "## Boundary",
        "",
        decision["no_execution_claim_boundary"],
        "",
        "## Agent Smoke Context",
        "",
        f"Report: `{agent_smoke['path']}`",
        f"Validation: `{agent_smoke['validation']}`",
        f"Model version: `{agent_smoke.get('model_version', '')}`",
        f"Dataset: `{agent_smoke.get('dataset_id', '')}`",
        f"WIN-TEMPLATE attached: `{agent_smoke['smoke_agent_side_evidence_win_template_attached']}`",
        f"Quality gate passed: `{agent_smoke['smoke_agent_side_evidence_quality_gate_passed']}`",
        f"Production unblock: `{agent_smoke['smoke_agent_side_evidence_unblocks_production']}`",
        "",
        agent_smoke["production_boundary_reason"],
        "",
        "## Operator Sequence",
        "",
        "```powershell",
        str(report["operator_sequence"][0]["command"]),
        str(report["operator_sequence"][1]["guard_set_command"]),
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
    parser.add_argument("--wave2-ml2-ml3-readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--agent-smoke-report", type=Path, default=DEFAULT_AGENT_SMOKE_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--report-id", default="20260621T_ml_wave2_ml2_ml3_readiness_post_win_template_gate_threading_go_no_go")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            acceptance_checklist_path=args.wave1_acceptance_checklist,
            ml2_ml3_readiness_path=args.wave2_ml2_ml3_readiness,
            agent_smoke_report_path=args.agent_smoke_report,
        )
    except ContractError as exc:
        print(f"ml_wave2_ml2_ml3_operator_go_no_go_summary=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "go" if report["operator_decision"]["ready_for_ml2_ml3_parity_go_no_go"] else "no_go"
    print(f"ml_wave2_ml2_ml3_operator_go_no_go_summary={status} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
