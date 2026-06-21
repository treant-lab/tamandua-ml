#!/usr/bin/env python3
"""Build the no-execution checklist immediately before guarded Wave 1 acquisition."""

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
    ML_NEXT_GATE_AUTHORIZATION_PACKET_SCHEMA,
    WAVE1_LAB_RUN_INTAKE_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_ml_next_gate_authorization_packet,
    validate_wave1_lab_run_intake,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_AUTHORIZATION_PACKET = DEFAULT_RUNS / "20260604T-ml-next-gate-authorization-packet.json"
DEFAULT_LAB_RUN_INTAKE = DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _authorization_guard_state(authorization: dict[str, Any]) -> dict[str, list[str]]:
    checks = authorization.get("checks", [])
    for check in checks:
        if check.get("name") != "lab_guards_unset_before_authorization":
            continue
        detail = json.loads(str(check["detail"]))
        return {
            "required_unset_guard_env": [str(item) for item in detail.get("required_unset", [])],
            "enabled_guard_env": [str(item) for item in detail.get("enabled", [])],
        }
    return {"required_unset_guard_env": [], "enabled_guard_env": []}


def _authorization_check_passed(authorization: dict[str, Any], name: str) -> bool:
    for check in authorization.get("checks", []):
        if check.get("name") == name:
            return check.get("passed") is True
    return False


def _operator_sequence_ready(operator_sequence: list[dict[str, Any]], auth_command: dict[str, Any]) -> bool:
    if len(operator_sequence) != 2:
        return False
    validation_step = operator_sequence[0]
    execute_step = operator_sequence[1]
    execute_required_env = execute_step.get("required_env", {})
    return (
        validation_step.get("step") == 1
        and validation_step.get("mode") == "validation_only"
        and validation_step.get("command") == auth_command["validation_command"]
        and validation_step.get("required_env") == {}
        and execute_step.get("step") == 2
        and execute_step.get("mode") == "guarded_execute"
        and execute_step.get("guard_set_command") == "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'"
        and execute_step.get("command") == auth_command["execute_command"]
        and execute_required_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1"
        and bool(str(execute_required_env.get("TAMANDUA_ML_DATA_ROOT", "")).strip())
        and execute_step.get("guard_cleanup_command")
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue"
    )


def build_report(
    *,
    report_id: str,
    authorization_packet_path: Path,
    lab_run_intake_path: Path,
) -> dict[str, Any]:
    authorization_mode = validate_contract(
        authorization_packet_path,
        ML_NEXT_GATE_AUTHORIZATION_PACKET_SCHEMA,
        validate_ml_next_gate_authorization_packet,
    )
    intake_mode = validate_contract(
        lab_run_intake_path,
        WAVE1_LAB_RUN_INTAKE_SCHEMA,
        validate_wave1_lab_run_intake,
    )
    authorization = load_json(authorization_packet_path)
    intake = load_json(lab_run_intake_path)
    source_artifacts = {
        "authorization_packet": authorization_packet_path,
        "lab_run_intake": lab_run_intake_path,
    }
    source_artifact_hashes = {
        name: {"path": str(source_path), "sha256": file_sha256(source_path)}
        for name, source_path in source_artifacts.items()
    }
    auth_summary = authorization["source_status_summary"]
    intake_summary = intake["source"]["source_status_summary"]
    auth_command = authorization["authorization"]
    vx_policy = dict(authorization["vx_policy"])
    transcript_capture_contract = dict(authorization["transcript_capture_contract"])
    transcript_present_before_run = bool(intake_summary["transcript_present"])
    transcript_contract_valid_before_run = bool(intake_summary["transcript_contract_valid"])
    transcript_stale_or_invalid_before_run = transcript_present_before_run and not transcript_contract_valid_before_run
    transcript_pre_run_state = {
        "present": transcript_present_before_run,
        "contract_validation": str(intake_summary["transcript_contract_validation"]),
        "contract_valid": transcript_contract_valid_before_run,
        "stale_or_invalid": transcript_stale_or_invalid_before_run,
        "usable_for_manifest_publish": False,
        "expected_transcript_output": str(transcript_capture_contract["transcript_output"]),
        "operator_note": (
            "A pre-existing transcript is stale or invalid and must not be used for manifest publication; "
            "the guarded run must overwrite or replace it with a fresh validated transcript."
        )
        if transcript_stale_or_invalid_before_run
        else "No usable pre-run acquisition transcript is available before guarded execution.",
    }
    operator_sequence = [dict(step) for step in authorization["operator_sequence"]]
    operator_sequence_ready = _operator_sequence_ready(operator_sequence, auth_command)
    guard_state = _authorization_guard_state(authorization)
    required_unset_guard_env = guard_state["required_unset_guard_env"]
    enabled_guard_env = guard_state["enabled_guard_env"]
    guard_to_set = str(auth_command["execute_guard_env"] or "TAMANDUA_ALLOW_ML_REAL_ACQUISITION")
    goal_snapshot_anchor_check_passed = _authorization_check_passed(authorization, "goal_snapshot_anchors_authorization")

    checks = [
        {
            "name": "authorization_packet_valid",
            "passed": True,
            "detail": f"{authorization_packet_path} ({authorization_mode})",
        },
        {
            "name": "authorization_ready",
            "passed": bool(authorization["authorized_for_guarded_execution"]),
            "detail": f"authorized_for_guarded_execution={authorization['authorized_for_guarded_execution']}",
        },
        {
            "name": "lab_run_intake_valid",
            "passed": True,
            "detail": f"{lab_run_intake_path} ({intake_mode})",
        },
        {
            "name": "operator_sequence_ready",
            "passed": operator_sequence_ready,
            "detail": json.dumps(
                {
                    "operator_sequence_steps": len(operator_sequence),
                    "validation_command": operator_sequence[0].get("command") if operator_sequence else None,
                    "execute_command": operator_sequence[1].get("command") if len(operator_sequence) > 1 else None,
                },
                sort_keys=True,
            ),
        },
        {
            "name": "goal_snapshot_anchor_preserved_before_guard",
            "passed": goal_snapshot_anchor_check_passed,
            "detail": f"authorization.goal_snapshot_anchors_authorization={goal_snapshot_anchor_check_passed}",
        },
        {
            "name": "transcript_absent_before_run",
            "passed": intake_summary["transcript_present"] is False,
            "detail": f"transcript_present={intake_summary['transcript_present']}",
        },
        {
            "name": "transcript_contract_missing_before_run",
            "passed": intake_summary["transcript_contract_validation"] == "missing"
            and intake_summary["transcript_contract_valid"] is False,
            "detail": json.dumps(
                {
                    "transcript_contract_validation": intake_summary["transcript_contract_validation"],
                    "transcript_contract_valid": intake_summary["transcript_contract_valid"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence",
            "passed": auth_summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
            and auth_summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
            and auth_summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
            and auth_summary["goal_complete"] is False
            and auth_summary["next_unproven_requirement_id"] == "wave1_governed_acquisition",
            "detail": json.dumps(
                {
                    "wave1_pre_execution_transcript_contract_validation_before_run": auth_summary[
                        "wave1_pre_execution_transcript_contract_validation_before_run"
                    ],
                    "wave1_pre_execution_transcript_contract_valid_before_run": auth_summary[
                        "wave1_pre_execution_transcript_contract_valid_before_run"
                    ],
                    "wave1_pre_execution_transcript_contract_missing_before_run": auth_summary[
                        "wave1_pre_execution_transcript_contract_missing_before_run"
                    ],
                    "wave1_acceptance_intake_transcript_contract_validation": auth_summary[
                        "wave1_acceptance_intake_transcript_contract_validation"
                    ],
                    "wave1_acceptance_intake_transcript_contract_valid": auth_summary[
                        "wave1_acceptance_intake_transcript_contract_valid"
                    ],
                    "wave1_transcript_contract_valid_for_manifest_publish": auth_summary[
                        "wave1_transcript_contract_valid_for_manifest_publish"
                    ],
                    "goal_complete": auth_summary["goal_complete"],
                    "next_unproven_requirement": auth_summary["next_unproven_requirement_id"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "production_manifest_absent_before_run",
            "passed": intake_summary["production_manifest_present"] is False,
            "detail": f"production_manifest_present={intake_summary['production_manifest_present']}",
        },
        {
            "name": "post_acquisition_not_started",
            "passed": intake["ready_for_post_acquisition_refresh"] is False,
            "detail": f"ready_for_post_acquisition_refresh={intake['ready_for_post_acquisition_refresh']}",
        },
        {
            "name": "lab_guards_unset_before_run",
            "passed": auth_summary["lab_guards_unset"] is True and guard_to_set in required_unset_guard_env and not enabled_guard_env,
            "detail": json.dumps(
                {
                    "lab_guards_unset": auth_summary["lab_guards_unset"],
                    "guard_to_set": guard_to_set,
                    "required_unset_guard_env": required_unset_guard_env,
                    "enabled_guard_env": enabled_guard_env,
                },
                sort_keys=True,
            ),
        },
        {
            "name": "vx_guard_unset_before_real_acquisition",
            "passed": vx_policy["vx_archive_download_guard_env"] in required_unset_guard_env
            and vx_policy["vx_archive_download_guard_present"] is False
            and vx_policy["vx_download_authorized_by_this_packet"] is False
            and vx_policy["vx_inventory_metadata_only"] is True
            and vx_policy["vx_samples_allowed_in_training_splits"] is False
            and vx_policy["vx_archive_download_guard_env"] not in operator_sequence[1].get("required_env", {}),
            "detail": json.dumps(vx_policy, sort_keys=True),
        },
        {
            "name": "transcript_capture_contract_ready_before_run",
            "passed": transcript_capture_contract["capture_helper_shell"] == "powershell"
            and transcript_capture_contract["capture_helper_mode"] == "operator_copy_paste"
            and int(transcript_capture_contract["capture_helper_command_count"]) >= 16
            and transcript_capture_contract["capture_helper_requires_guard_env"] == guard_to_set
            and transcript_capture_contract["capture_helper_requires_vx_download_guard_unset"]
            == vx_policy["vx_archive_download_guard_env"]
            and str(transcript_capture_contract["transcript_output"]).endswith(
                "20260604T-ml-wave1-real-acquisition-transcript.json"
            ),
            "detail": json.dumps(transcript_capture_contract, sort_keys=True),
        },
        {
            "name": "goal_not_claimed_complete_before_run",
            "passed": auth_summary["goal_complete"] is False
            and auth_summary["completion_state"] in {"not_executed", "partial_evidence"},
            "detail": json.dumps(
                {
                    "goal_complete": auth_summary["goal_complete"],
                    "completion_state": auth_summary["completion_state"],
                    "missing_requirements": auth_summary["goal_missing_requirements"],
                    "next_unproven_requirement": auth_summary["next_unproven_requirement_id"],
                },
                sort_keys=True,
            ),
        },
    ]
    ready = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave1-pre-execution-checklist/v1",
        "kind": "MLWave1PreExecutionChecklist",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-pre-execution-checklist",
            "claim_boundary": (
                "No-execution Wave 1 pre-execution checklist only. It does not set guards, acquire samples, "
                "publish manifests, train models, run inference, run benchmarks, or contact live services."
            ),
        },
        "source": {
            "authorization_packet": str(authorization_packet_path),
            "authorization_packet_validation": authorization_mode,
            "lab_run_intake": str(lab_run_intake_path),
            "lab_run_intake_validation": intake_mode,
        },
        "source_artifact_hashes": source_artifact_hashes,
        "ready_to_set_real_acquisition_guard": ready,
        "authorization": {
            "validation_command": auth_command["validation_command"],
            "execute_command": auth_command["execute_command"],
            "execute_guard_env": auth_command["execute_guard_env"],
            "authorization_inputs_sha256": auth_command["authorization_inputs_sha256"],
        },
        "vx_policy": vx_policy,
        "transcript_capture_contract": transcript_capture_contract,
        "transcript_pre_run_state": transcript_pre_run_state,
        "operator_sequence": operator_sequence,
        "guard_preconditions": {
            "guard_to_set": guard_to_set,
            "required_unset_guard_env": required_unset_guard_env,
            "enabled_guard_env": enabled_guard_env,
            "all_required_guards_unset_before_run": not enabled_guard_env and guard_to_set in required_unset_guard_env,
        },
        "source_status_summary": {
            "ready_to_set_real_acquisition_guard": ready,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "authorization_ready": bool(authorization["authorized_for_guarded_execution"]),
            "benchmark_standalone_detection_surface_covered": bool(
                auth_summary["benchmark_standalone_detection_surface_covered"]
            ),
            "benchmark_agent_onnx_detection_surface_covered": bool(
                auth_summary["benchmark_agent_onnx_detection_surface_covered"]
            ),
            "benchmark_tamandua_detection_surface_covered": bool(
                auth_summary["benchmark_tamandua_detection_surface_covered"]
            ),
            "benchmark_detection_surface_contract_ready": bool(auth_summary["benchmark_detection_surface_contract_ready"]),
            "operator_sequence_steps": len(operator_sequence),
            "operator_sequence_ready": operator_sequence_ready,
            "goal_snapshot_anchor_check_passed": goal_snapshot_anchor_check_passed,
            "transcript_absent_before_run": intake_summary["transcript_present"] is False,
            "transcript_contract_validation_before_run": intake_summary["transcript_contract_validation"],
            "transcript_contract_valid_before_run": bool(intake_summary["transcript_contract_valid"]),
            "transcript_contract_missing_before_run": intake_summary["transcript_contract_validation"] == "missing"
            and intake_summary["transcript_contract_valid"] is False,
            "transcript_stale_or_invalid_before_run": transcript_stale_or_invalid_before_run,
            "transcript_usable_for_manifest_publish_before_run": False,
            "wave1_pre_execution_transcript_contract_validation_before_run": auth_summary[
                "wave1_pre_execution_transcript_contract_validation_before_run"
            ],
            "wave1_pre_execution_transcript_contract_valid_before_run": bool(
                auth_summary["wave1_pre_execution_transcript_contract_valid_before_run"]
            ),
            "wave1_pre_execution_transcript_contract_missing_before_run": bool(
                auth_summary["wave1_pre_execution_transcript_contract_missing_before_run"]
            ),
            "wave1_acceptance_intake_transcript_contract_validation": auth_summary[
                "wave1_acceptance_intake_transcript_contract_validation"
            ],
            "wave1_acceptance_intake_transcript_contract_valid": bool(
                auth_summary["wave1_acceptance_intake_transcript_contract_valid"]
            ),
            "wave1_transcript_contract_valid_for_manifest_publish": bool(
                auth_summary["wave1_transcript_contract_valid_for_manifest_publish"]
            ),
            "production_manifest_absent_before_run": intake_summary["production_manifest_present"] is False,
            "post_acquisition_not_started": intake["ready_for_post_acquisition_refresh"] is False,
            "lab_guards_unset_before_run": auth_summary["lab_guards_unset"] is True,
            "guard_preconditions_ready": not enabled_guard_env and guard_to_set in required_unset_guard_env,
            "vx_guard_unset_before_real_acquisition": vx_policy["vx_archive_download_guard_env"] in required_unset_guard_env
            and vx_policy["vx_archive_download_guard_present"] is False,
            "vx_download_authorized_by_this_checklist": False,
            "vx_inventory_metadata_only": vx_policy["vx_inventory_metadata_only"],
            "vx_samples_allowed_in_training_splits": vx_policy["vx_samples_allowed_in_training_splits"],
            "transcript_capture_contract_ready_before_run": next(
                check["passed"] for check in checks if check["name"] == "transcript_capture_contract_ready_before_run"
            ),
            "transcript_capture_helper_command_count": int(transcript_capture_contract["capture_helper_command_count"]),
            "transcript_capture_requires_guard_env": transcript_capture_contract["capture_helper_requires_guard_env"],
            "transcript_capture_requires_vx_download_guard_unset": transcript_capture_contract[
                "capture_helper_requires_vx_download_guard_unset"
            ],
            "goal_complete": bool(auth_summary["goal_complete"]),
            "completion_state": auth_summary["completion_state"],
            "goal_missing_requirements": int(auth_summary["goal_missing_requirements"]),
            "goal_required_evidence_total": int(auth_summary["goal_required_evidence_total"]),
            "goal_present_required_evidence": int(auth_summary["goal_present_required_evidence"]),
            "goal_usable_required_evidence": int(auth_summary["goal_usable_required_evidence"]),
            "goal_missing_required_evidence": int(auth_summary["goal_missing_required_evidence"]),
            "goal_unusable_present_required_evidence": int(auth_summary["goal_unusable_present_required_evidence"]),
            "next_unproven_requirement_id": str(auth_summary["next_unproven_requirement_id"]),
            "next_unproven_requirement_phase": str(auth_summary["next_unproven_requirement_phase"]),
            "next_unproven_execute_guard_env": str(auth_summary["next_unproven_execute_guard_env"]),
            "missing_requirement_ids": auth_summary["missing_requirement_ids"],
            "evidence_status_summary": auth_summary["evidence_status_summary"],
            "next_unproven_requirement": auth_summary["next_unproven_requirement"],
            "next_required_action": (
                "Set $env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1' in the isolated lab shell "
                "and run the guarded Wave 1 acquisition launcher."
            ),
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Pre-Execution Checklist",
        "",
        f"Ready to set real acquisition guard: `{report['ready_to_set_real_acquisition_guard']}`",
        f"Guard: `{report['authorization']['execute_guard_env']}`",
        f"VX guard: `{report['vx_policy']['vx_archive_download_guard_env']}`",
        f"VX download authorized by this checklist: `{report['source_status_summary']['vx_download_authorized_by_this_checklist']}`",
        f"Transcript capture commands: `{report['transcript_capture_contract']['capture_helper_command_count']}`",
        f"Required unset guards: `{len(report['guard_preconditions']['required_unset_guard_env'])}`",
        f"Execute command: `{report['authorization']['execute_command']}`",
        "",
        "## Source Fingerprints",
        "",
    ]
    for name, source_hash in report["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: `{source_hash['sha256']}` (`{source_hash['path']}`)")
    lines.extend(
        [
            "",
        "## Operator Sequence",
        "",
        ]
    )
    for step in report["operator_sequence"]:
        lines.append(f"- Step `{step['step']}` `{step['mode']}`: `{step['command']}`")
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
    parser.add_argument("--authorization-packet", type=Path, default=DEFAULT_AUTHORIZATION_PACKET)
    parser.add_argument("--lab-run-intake", type=Path, default=DEFAULT_LAB_RUN_INTAKE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-pre-execution-checklist.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-pre-execution-checklist.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_pre_execution_checklist")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            authorization_packet_path=args.authorization_packet,
            lab_run_intake_path=args.lab_run_intake,
        )
    except ContractError as exc:
        print(f"ml_wave1_pre_execution_checklist=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "ready" if report["ready_to_set_real_acquisition_guard"] else "blocked"
    print(f"ml_wave1_pre_execution_checklist={status} json={args.output}")
    return 0 if report["ready_to_set_real_acquisition_guard"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
