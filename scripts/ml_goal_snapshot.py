#!/usr/bin/env python3
"""Build a no-execution snapshot of the active ML execution goal."""

from __future__ import annotations

import argparse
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
    ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_ml_execution_master_handoff,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MASTER_HANDOFF = DEFAULT_RUNS / "20260621T-ml-execution-master-handoff-post-win-template-gate-threading.json"
DEFAULT_HANDOFF_DIR = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"

GOAL_SNAPSHOT: dict[str, Any] = {
    "goal_complete": False,
    "completion_state": "partial_evidence",
    "goal_missing_requirements": 9,
    "goal_required_evidence_total": 16,
    "goal_present_required_evidence": 4,
    "goal_usable_required_evidence": 1,
    "goal_missing_required_evidence": 12,
    "goal_unusable_present_required_evidence": 3,
    "next_unproven_requirement_id": "wave1_governed_acquisition",
    "next_unproven_requirement_phase": "01-wave1-manifest-publication",
    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "missing_requirement_ids": [
        "wave1_governed_acquisition",
        "wave1_sanitized_manifest",
        "ml1_model_quality",
        "ml1_model_contract_and_card",
        "ml2_pytorch_onnx_parity",
        "ml3_agent_onnx_parity",
        "ml4_service_benchmark",
        "ml5_tamandua_replay",
        "ml6_cross_time_holdout",
    ],
    "evidence_status_summary": {
        "total_required_evidence": 16,
        "present_required_evidence": 4,
        "usable_required_evidence": 1,
        "missing_required_evidence": 12,
        "unusable_present_required_evidence": 3,
        "by_status": {"blocked_artifact": 3, "missing": 12, "usable": 1},
    },
    "next_unproven_requirement": {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "phase_state": "ready_validation_only",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "pending_targets": [
            "manifest_publish_receipt_incomplete",
            "missing_canonical_dataset_manifest",
        ],
        "required_evidence": [
            str((DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.json").resolve()),
            str((DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json").resolve()),
        ],
        "missing_or_unusable_evidence": [
            str((DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.json").resolve()),
            str((DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json").resolve()),
        ],
    },
}


def goal_snapshot() -> dict[str, Any]:
    return dict(GOAL_SNAPSHOT)


def _goal_fields_from_summary(summary: dict[str, Any]) -> dict[str, Any]:
    fields = [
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
    ]
    return {field: summary[field] for field in fields}


def phase_command_map(execution_sequence: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    command_by_phase: dict[str, dict[str, Any]] = {}
    for phase in execution_sequence:
        validation_launcher = str(phase["validation_launcher"])
        execute_launcher = str(phase["execute_launcher"])
        command_by_phase[str(phase["phase"])] = {
            "command_available": True,
            "validation_command": f".\\{(DEFAULT_HANDOFF_DIR / validation_launcher).relative_to(ROOT)}",
            "execute_command": f".\\{(DEFAULT_HANDOFF_DIR / execute_launcher).relative_to(ROOT)}",
            "execute_guard_env": str(phase["execute_guard_env"]),
            "claim_boundary": str(phase["claim_boundary"]),
        }
    return command_by_phase


def requirement_evidence_matrix(audit: dict[str, Any], execution_sequence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    commands_by_phase = phase_command_map(execution_sequence)
    matrix: list[dict[str, Any]] = []
    for requirement in audit["requirements"]:
        command = commands_by_phase.get(
            str(requirement["phase"]),
            {
                "command_available": False,
                "validation_command": "",
                "execute_command": "",
                "execute_guard_env": str(requirement["execute_guard_env"]),
                "claim_boundary": "No guarded command is required for already-proven coordination boundary evidence.",
            },
        )
        evidence = [
            {
                "ref": str(item["ref"]),
                "type": str(item["type"]),
                "present": bool(item["present"]),
                "usable": bool(item["usable"]),
                "status": str(item["status"]),
            }
            for item in requirement["evidence"]
        ]
        missing_or_unusable = [item["ref"] for item in evidence if not item["usable"]]
        matrix.append(
            {
                "id": str(requirement["id"]),
                "phase": str(requirement["phase"]),
                "status": str(requirement["status"]),
                "phase_state": str(requirement["phase_state"]),
                "execute_guard_env": str(requirement["execute_guard_env"]),
                "command_available": bool(command["command_available"]),
                "validation_command": str(command["validation_command"]),
                "execute_command": str(command["execute_command"]),
                "command_claim_boundary": str(command["claim_boundary"]),
                "pending_targets": [str(item) for item in requirement.get("pending_targets", [])],
                "required_evidence": [str(item) for item in requirement["required_evidence"]],
                "missing_or_unusable_evidence": missing_or_unusable,
                "platform_status": str(requirement["platform_status"]),
                "platform_blockers": [str(item) for item in requirement.get("platform_blockers", [])],
                "evidence_state": str(requirement["evidence_state"]),
                "evidence": evidence,
            }
        )
    return matrix


def build_report(*, report_id: str, master_handoff_path: Path) -> dict[str, Any]:
    master_mode = validate_contract(
        master_handoff_path,
        ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
        validate_ml_execution_master_handoff,
    )
    master = load_json(master_handoff_path)
    summary = master["summary"]
    audit = master["goal_completion_audit"]
    goal_fields = _goal_fields_from_summary(summary)
    goal_fields["evidence_status_summary"] = audit["evidence_status_summary"]
    goal_fields["next_unproven_requirement"] = audit["next_unproven_requirement"]
    goal_fields["requirement_evidence_matrix"] = requirement_evidence_matrix(audit, master["execution_sequence"])

    expected = goal_snapshot()
    mismatches = [
        field
        for field, expected_value in expected.items()
        if goal_fields.get(field) != expected_value
    ]
    checks = [
        {
            "name": "master_handoff_valid",
            "passed": master_mode in {"jsonschema+built-in", "built-in"},
            "detail": f"{master_handoff_path} ({master_mode})",
        },
        {
            "name": "goal_not_complete",
            "passed": goal_fields["goal_complete"] is False and goal_fields["completion_state"] == "partial_evidence",
            "detail": json.dumps(
                {
                    "goal_complete": goal_fields["goal_complete"],
                    "completion_state": goal_fields["completion_state"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "next_unproven_requirement_is_wave1",
            "passed": goal_fields["next_unproven_requirement_id"] == "wave1_governed_acquisition",
            "detail": str(goal_fields["next_unproven_requirement_id"]),
        },
        {
            "name": "shared_snapshot_matches_master",
            "passed": not mismatches,
            "detail": json.dumps({"mismatched_fields": mismatches}, sort_keys=True),
        },
        {
            "name": "goal_snapshot_anchor_check_passed",
            "passed": summary["wave1_goal_snapshot_anchor_check_passed"] is True,
            "detail": json.dumps(
                {
                    "master_summary_wave1_goal_snapshot_anchor_check_passed": summary[
                        "wave1_goal_snapshot_anchor_check_passed"
                    ],
                },
                sort_keys=True,
            ),
        },
    ]
    passed_checks = sum(1 for check in checks if check["passed"])
    failed_checks = len(checks) - passed_checks
    return {
        "api_version": "tamandua.io/ml-goal-snapshot/v1",
        "kind": "MLGoalSnapshot",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-goal-snapshot",
            "claim_boundary": (
                "No-execution goal audit only. It does not set guards, acquire samples, publish manifests, "
                "train models, run inference, run benchmarks, or contact live services."
            ),
        },
        "source": {
            "master_handoff": str(master_handoff_path),
            "master_handoff_validation": master_mode,
        },
        "goal": goal_fields,
        "source_status_summary": {
            "goal_complete": goal_fields["goal_complete"],
            "completion_state": goal_fields["completion_state"],
            "goal_missing_requirements": goal_fields["goal_missing_requirements"],
            "goal_required_evidence_total": goal_fields["goal_required_evidence_total"],
            "goal_present_required_evidence": goal_fields["goal_present_required_evidence"],
            "goal_usable_required_evidence": goal_fields["goal_usable_required_evidence"],
            "goal_missing_required_evidence": goal_fields["goal_missing_required_evidence"],
            "goal_unusable_present_required_evidence": goal_fields["goal_unusable_present_required_evidence"],
            "next_unproven_requirement_id": goal_fields["next_unproven_requirement_id"],
            "next_unproven_requirement_phase": goal_fields["next_unproven_requirement_phase"],
            "next_unproven_execute_guard_env": goal_fields["next_unproven_execute_guard_env"],
            "missing_requirement_ids": goal_fields["missing_requirement_ids"],
            "wave1_pre_execution_transcript_contract_validation_before_run": summary[
                "wave1_pre_execution_transcript_contract_validation_before_run"
            ],
            "wave1_pre_execution_transcript_contract_valid_before_run": summary[
                "wave1_pre_execution_transcript_contract_valid_before_run"
            ],
            "wave1_pre_execution_transcript_contract_missing_before_run": summary[
                "wave1_pre_execution_transcript_contract_missing_before_run"
            ],
            "wave1_acceptance_intake_transcript_contract_validation": summary[
                "wave1_acceptance_intake_transcript_contract_validation"
            ],
            "wave1_acceptance_intake_transcript_contract_valid": summary[
                "wave1_acceptance_intake_transcript_contract_valid"
            ],
            "wave1_transcript_contract_valid_for_manifest_publish": summary[
                "wave1_transcript_contract_valid_for_manifest_publish"
            ],
            "wave1_acquisition_transcript_guarded_run_command_packet_sha256": summary[
                "wave1_acquisition_transcript_guarded_run_command_packet_sha256"
            ],
            "wave1_acquisition_transcript_stdout_sha256": summary["wave1_acquisition_transcript_stdout_sha256"],
            "wave1_acquisition_transcript_stderr_sha256": summary["wave1_acquisition_transcript_stderr_sha256"],
            "wave1_manifest_transcript_guarded_run_command_packet_sha256": summary[
                "wave1_manifest_transcript_guarded_run_command_packet_sha256"
            ],
            "wave1_manifest_transcript_stdout_sha256": summary["wave1_manifest_transcript_stdout_sha256"],
            "wave1_manifest_transcript_stderr_sha256": summary["wave1_manifest_transcript_stderr_sha256"],
            "wave1_transcript_hashes_match_between_receipts": summary["wave1_transcript_hashes_match_between_receipts"],
            "goal_snapshot_anchor_check_passed": summary["wave1_goal_snapshot_anchor_check_passed"],
            "mismatched_snapshot_fields": mismatches,
            "requirement_matrix_items": len(goal_fields["requirement_evidence_matrix"]),
            "requirement_matrix_not_proven": sum(
                1 for item in goal_fields["requirement_evidence_matrix"] if item["status"] != "proven"
            ),
            "requirement_matrix_proven": sum(
                1 for item in goal_fields["requirement_evidence_matrix"] if item["status"] == "proven"
            ),
            "check_count": len(checks),
            "passed_checks": passed_checks,
            "failed_checks": failed_checks,
        },
        "ready_for_completion_claim": False,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    goal = report["goal"]
    lines = [
        "# ML Goal Snapshot",
        "",
        f"- `report_id`: `{report['metadata']['report_id']}`",
        f"- `goal_complete`: `{goal['goal_complete']}`",
        f"- `completion_state`: `{goal['completion_state']}`",
        f"- `ready_for_completion_claim`: `{report['ready_for_completion_claim']}`",
        f"- `missing_requirements`: `{goal['goal_missing_requirements']}`",
        f"- `usable_required_evidence`: `{goal['goal_usable_required_evidence']}/{goal['goal_required_evidence_total']}`",
        f"- `next_unproven_requirement`: `{goal['next_unproven_requirement_id']}`",
        f"- `next_unproven_execute_guard_env`: `{goal['next_unproven_execute_guard_env']}`",
        f"- `wave1_transcript_hashes_match_between_receipts`: "
        f"`{report['source_status_summary']['wave1_transcript_hashes_match_between_receipts']}`",
        f"- `goal_snapshot_anchor_check_passed`: "
        f"`{report['source_status_summary']['goal_snapshot_anchor_check_passed']}`",
        "",
        "## Missing Requirements",
    ]
    for requirement_id in goal["missing_requirement_ids"]:
        lines.append(f"- `{requirement_id}`")
    lines.extend(["", "## Next Evidence"])
    next_requirement = goal["next_unproven_requirement"]
    for evidence in next_requirement["missing_or_unusable_evidence"]:
        lines.append(f"- `{evidence}`")
    lines.extend(["", "## Requirement Evidence Matrix"])
    for requirement in goal["requirement_evidence_matrix"]:
        lines.append(
            f"- `{requirement['id']}` phase=`{requirement['phase']}` "
            f"status=`{requirement['status']}` evidence=`{len(requirement['evidence'])}` "
            f"missing_or_unusable=`{len(requirement['missing_or_unusable_evidence'])}` "
            f"validation_command=`{requirement['validation_command']}`"
        )
    lines.extend(["", "## Checks"])
    for check in report["checks"]:
        status = "pass" if check["passed"] else "fail"
        lines.append(f"- `{status}` `{check['name']}`: {check['detail']}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a no-execution ML goal snapshot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--report-id", default="20260621T_ml_goal_snapshot_post_win_template_gate_threading")
    parser.add_argument("--master-handoff", type=Path, default=DEFAULT_MASTER_HANDOFF)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(report_id=args.report_id, master_handoff_path=args.master_handoff)
    except ContractError as exc:
        print(f"ml_goal_snapshot=blocked error={exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(report), encoding="utf-8")

    print(
        "ml_goal_snapshot="
        f"ready_for_completion_claim:{report['ready_for_completion_claim']} "
        f"missing:{report['goal']['goal_missing_requirements']} "
        f"json={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
