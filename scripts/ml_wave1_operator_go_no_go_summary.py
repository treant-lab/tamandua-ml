#!/usr/bin/env python3
"""Build the single no-execution operator go/no-go summary for Wave 1."""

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
    ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
    ML_NEXT_GATE_AUTHORIZATION_PACKET_SCHEMA,
    WAVE1_EXECUTE_GUARD_SCHEMA,
    WAVE1_EXECUTION_ENVIRONMENT_PREFLIGHT_SCHEMA,
    WAVE1_GUARDED_EXTRA_GUARD_DRIFT_PROBE_SCHEMA,
    WAVE1_PRE_EXECUTION_CHECKLIST_SCHEMA,
    WAVE1_VALIDATION_ONLY_GUARD_DRIFT_PROBE_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_ml_execution_master_handoff,
    validate_ml_next_gate_authorization_packet,
    validate_wave1_execute_guard,
    validate_wave1_execution_environment_preflight,
    validate_wave1_guarded_extra_guard_drift_probe,
    validate_wave1_pre_execution_checklist,
    validate_wave1_validation_only_guard_drift_probe,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MASTER_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-master-handoff.json"
DEFAULT_AUTHORIZATION_PACKET = DEFAULT_RUNS / "20260604T-ml-next-gate-authorization-packet.json"
DEFAULT_CHECKLIST = DEFAULT_RUNS / "20260604T-ml-wave1-pre-execution-checklist.json"
DEFAULT_PREFLIGHT = DEFAULT_RUNS / "20260604T-ml-wave1-execution-environment-preflight.json"
DEFAULT_EXECUTE_GUARD = DEFAULT_RUNS / "20260604T-ml-wave1-execute-guard-probe.json"
DEFAULT_VALIDATION_DRIFT = DEFAULT_RUNS / "20260604T-ml-wave1-validation-only-guard-drift-probe.json"
DEFAULT_EXTRA_GUARD_DRIFT = DEFAULT_RUNS / "20260604T-ml-wave1-guarded-extra-guard-drift-probe.json"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def build_report(
    *,
    report_id: str,
    master_handoff_path: Path,
    authorization_packet_path: Path,
    pre_execution_checklist_path: Path,
    execution_environment_preflight_path: Path,
    execute_guard_probe_path: Path,
    validation_only_guard_drift_probe_path: Path,
    guarded_extra_guard_drift_probe_path: Path,
) -> dict[str, Any]:
    master_mode = validate_contract(
        master_handoff_path,
        ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
        validate_ml_execution_master_handoff,
    )
    authorization_mode = validate_contract(
        authorization_packet_path,
        ML_NEXT_GATE_AUTHORIZATION_PACKET_SCHEMA,
        validate_ml_next_gate_authorization_packet,
    )
    checklist_mode = validate_contract(
        pre_execution_checklist_path,
        WAVE1_PRE_EXECUTION_CHECKLIST_SCHEMA,
        validate_wave1_pre_execution_checklist,
    )
    preflight_mode = validate_contract(
        execution_environment_preflight_path,
        WAVE1_EXECUTION_ENVIRONMENT_PREFLIGHT_SCHEMA,
        validate_wave1_execution_environment_preflight,
    )
    execute_guard_mode = validate_contract(
        execute_guard_probe_path,
        WAVE1_EXECUTE_GUARD_SCHEMA,
        validate_wave1_execute_guard,
    )
    validation_drift_mode = validate_contract(
        validation_only_guard_drift_probe_path,
        WAVE1_VALIDATION_ONLY_GUARD_DRIFT_PROBE_SCHEMA,
        validate_wave1_validation_only_guard_drift_probe,
    )
    extra_guard_drift_mode = validate_contract(
        guarded_extra_guard_drift_probe_path,
        WAVE1_GUARDED_EXTRA_GUARD_DRIFT_PROBE_SCHEMA,
        validate_wave1_guarded_extra_guard_drift_probe,
    )

    master = load_json(master_handoff_path)
    authorization = load_json(authorization_packet_path)
    checklist = load_json(pre_execution_checklist_path)
    preflight = load_json(execution_environment_preflight_path)
    execute_guard = load_json(execute_guard_probe_path)
    validation_drift = load_json(validation_only_guard_drift_probe_path)
    extra_guard_drift = load_json(guarded_extra_guard_drift_probe_path)
    source_artifacts = {
        "master_handoff": master_handoff_path,
        "authorization_packet": authorization_packet_path,
        "pre_execution_checklist": pre_execution_checklist_path,
        "execution_environment_preflight": execution_environment_preflight_path,
        "execute_guard_probe": execute_guard_probe_path,
        "validation_only_guard_drift_probe": validation_only_guard_drift_probe_path,
        "guarded_extra_guard_drift_probe": guarded_extra_guard_drift_probe_path,
    }
    source_artifact_hashes = {
        name: {"path": str(source_path), "sha256": file_sha256(source_path)}
        for name, source_path in source_artifacts.items()
    }

    next_gate = master["next_gate"]
    master_summary = master["summary"]
    auth_summary = authorization["source_status_summary"]
    checklist_summary = checklist["source_status_summary"]
    preflight_summary = preflight["source_status_summary"]
    execute_guard_summary = execute_guard["source_status_summary"]
    vx_policy = dict(preflight["vx_policy"])
    validation_drift_summary = validation_drift["source_status_summary"]
    extra_guard_drift_summary = extra_guard_drift["source_status_summary"]
    guard_preconditions = checklist["guard_preconditions"]
    operator_sequence = [dict(step) for step in checklist["operator_sequence"]]
    preflight_sequence = [dict(step) for step in preflight["operator_sequence"]]
    enabled_guards = [str(item) for item in guard_preconditions["enabled_guard_env"]]
    missing_requirement_ids = [str(item) for item in master_summary["missing_requirement_ids"]]

    checks: list[dict[str, Any]] = []
    add_check(checks, "master_handoff_valid", True, f"{master_handoff_path} ({master_mode})")
    add_check(checks, "authorization_packet_valid", True, f"{authorization_packet_path} ({authorization_mode})")
    add_check(checks, "pre_execution_checklist_valid", True, f"{pre_execution_checklist_path} ({checklist_mode})")
    add_check(checks, "execution_environment_preflight_valid", True, f"{execution_environment_preflight_path} ({preflight_mode})")
    add_check(checks, "execute_guard_probe_valid", True, f"{execute_guard_probe_path} ({execute_guard_mode})")
    add_check(checks, "validation_only_guard_drift_probe_valid", True, f"{validation_only_guard_drift_probe_path} ({validation_drift_mode})")
    add_check(checks, "guarded_extra_guard_drift_probe_valid", True, f"{guarded_extra_guard_drift_probe_path} ({extra_guard_drift_mode})")
    add_check(
        checks,
        "next_gate_is_wave1_governed_acquisition",
        next_gate["package_id"] == "ml_data_governed_acquisition"
        and next_gate["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        json.dumps(next_gate, sort_keys=True),
    )
    add_check(
        checks,
        "commands_match_authorization",
        next_gate["validation_command"] == authorization["authorization"]["validation_command"]
        and next_gate["execute_command"] == authorization["authorization"]["execute_command"]
        and next_gate["execute_guard_env"] == authorization["authorization"]["execute_guard_env"],
        json.dumps(authorization["authorization"], sort_keys=True),
    )
    add_check(
        checks,
        "operator_sequence_chain_preserved",
        operator_sequence == authorization["operator_sequence"]
        and operator_sequence == preflight_sequence
        and checklist_summary["operator_sequence_ready"] is True
        and preflight_summary["operator_sequence_ready"] is True,
        json.dumps(
            {
                "operator_sequence_steps": len(operator_sequence),
                "authorization_steps": len(authorization["operator_sequence"]),
                "preflight_steps": len(preflight_sequence),
            },
            sort_keys=True,
        ),
    )
    goal_snapshot_anchor_check_passed = (
        checklist_summary["goal_snapshot_anchor_check_passed"] is True
        and preflight_summary["goal_snapshot_anchor_check_passed"] is True
    )
    add_check(
        checks,
        "goal_snapshot_anchor_preserved_before_guard",
        goal_snapshot_anchor_check_passed,
        json.dumps(
            {
                "checklist_goal_snapshot_anchor_check_passed": checklist_summary[
                    "goal_snapshot_anchor_check_passed"
                ],
                "preflight_goal_snapshot_anchor_check_passed": preflight_summary[
                    "goal_snapshot_anchor_check_passed"
                ],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "transcript_contract_missing_before_run",
        checklist_summary["transcript_contract_missing_before_run"] is True
        and preflight_summary["transcript_contract_missing_before_run"] is True
        and checklist_summary["transcript_contract_validation_before_run"] == "missing"
        and preflight_summary["transcript_contract_validation_before_run"] == "missing"
        and checklist_summary["transcript_contract_valid_before_run"] is False
        and preflight_summary["transcript_contract_valid_before_run"] is False,
        json.dumps(
            {
                "checklist_validation": checklist_summary["transcript_contract_validation_before_run"],
                "checklist_valid": checklist_summary["transcript_contract_valid_before_run"],
                "checklist_missing": checklist_summary["transcript_contract_missing_before_run"],
                "preflight_validation": preflight_summary["transcript_contract_validation_before_run"],
                "preflight_valid": preflight_summary["transcript_contract_valid_before_run"],
                "preflight_missing": preflight_summary["transcript_contract_missing_before_run"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence",
        checklist_summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
        and preflight_summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
        and checklist_summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
        and preflight_summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
        and checklist_summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
        and preflight_summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
        and checklist_summary["goal_complete"] is False
        and preflight_summary["goal_complete"] is False
        and checklist_summary["next_unproven_requirement_id"] == "wave1_governed_acquisition"
        and preflight_summary["next_unproven_requirement_id"] == "wave1_governed_acquisition",
        json.dumps(
            {
                "checklist_publish_valid": checklist_summary["wave1_transcript_contract_valid_for_manifest_publish"],
                "preflight_publish_valid": preflight_summary["wave1_transcript_contract_valid_for_manifest_publish"],
                "checklist_acceptance_validation": checklist_summary[
                    "wave1_acceptance_intake_transcript_contract_validation"
                ],
                "preflight_acceptance_validation": preflight_summary[
                    "wave1_acceptance_intake_transcript_contract_validation"
                ],
                "checklist_goal_complete": checklist_summary["goal_complete"],
                "preflight_goal_complete": preflight_summary["goal_complete"],
                "checklist_next_unproven_requirement": checklist_summary["next_unproven_requirement_id"],
                "preflight_next_unproven_requirement": preflight_summary["next_unproven_requirement_id"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "ready_chain_green",
        master["ready_for_lab_operator"] is True
        and authorization["authorized_for_guarded_execution"] is True
        and checklist["ready_to_set_real_acquisition_guard"] is True
        and preflight["ready"] is True,
        json.dumps(
            {
                "master_ready_for_lab_operator": master["ready_for_lab_operator"],
                "authorized_for_guarded_execution": authorization["authorized_for_guarded_execution"],
                "ready_to_set_real_acquisition_guard": checklist["ready_to_set_real_acquisition_guard"],
                "preflight_ready": preflight["ready"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "guard_preconditions_clean",
        guard_preconditions["guard_to_set"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
        and not enabled_guards
        and preflight["guard_policy"]["enabled_guard_env"] == [],
        json.dumps(
            {
                "guard_to_set": guard_preconditions["guard_to_set"],
                "enabled_guard_env": enabled_guards,
                "preflight_enabled_guard_env": preflight["guard_policy"]["enabled_guard_env"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "malware_bazaar_auth_key_present",
        preflight_summary["malware_bazaar_auth_key_present"] is True,
        json.dumps(
            {
                "env": preflight_summary["malware_bazaar_auth_key_env"],
                "present": preflight_summary["malware_bazaar_auth_key_present"],
                "value_redacted": True,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "vx_policy_metadata_only_boundary",
        vx_policy.get("vx_archive_download_guard_env") == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and vx_policy.get("vx_archive_download_guard_present") is False
        and vx_policy.get("vx_download_authorized_by_this_packet") is False
        and vx_policy.get("vx_inventory_metadata_only") is True
        and vx_policy.get("vx_samples_allowed_in_training_splits") is False
        and vx_policy.get("vx_guard_must_remain_unset_for_wave1_acquisition") is True,
        json.dumps(vx_policy, sort_keys=True),
    )
    add_check(
        checks,
        "environment_ready_outside_repo",
        preflight_summary["data_root_configured"] is True
        and preflight_summary["data_root_outside_repo"] is True
        and preflight_summary["guard_state_matches_mode"] is True,
        json.dumps(preflight["data_root"], sort_keys=True),
    )
    add_check(
        checks,
        "execute_guard_probe_rejects_launcher_and_direct_cli",
        execute_guard["passed"] is True
        and execute_guard_summary["execute_rejected_without_guard"] is True
        and execute_guard_summary["direct_cli_rejected_without_guard"] is True
        and execute_guard_summary["production_manifest_absent_after_rejection"] is True
        and execute_guard_summary["canonical_dataset_manifest_absent_after_rejection"] is True,
        json.dumps(
            {
                "execute_guard_passed": execute_guard["passed"],
                "execute_rejected_without_guard": execute_guard_summary["execute_rejected_without_guard"],
                "direct_cli_rejected_without_guard": execute_guard_summary["direct_cli_rejected_without_guard"],
                "production_manifest_absent_after_rejection": execute_guard_summary[
                    "production_manifest_absent_after_rejection"
                ],
                "canonical_dataset_manifest_absent_after_rejection": execute_guard_summary[
                    "canonical_dataset_manifest_absent_after_rejection"
                ],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "guard_drift_probes_passed",
        validation_drift["passed"] is True
        and validation_drift_summary["guard_drift_rejected"] is True
        and extra_guard_drift["passed"] is True
        and extra_guard_drift_summary["extra_guard_drift_rejected"] is True,
        json.dumps(
            {
                "validation_only_guard_drift_passed": validation_drift["passed"],
                "guard_drift_rejected": validation_drift_summary["guard_drift_rejected"],
                "guarded_extra_guard_drift_passed": extra_guard_drift["passed"],
                "extra_guard_drift_rejected": extra_guard_drift_summary["extra_guard_drift_rejected"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "goal_not_claimed_complete",
        master_summary["goal_complete"] is False
        and master_summary["completion_state"] in {"not_executed", "partial_evidence"}
        and len(missing_requirement_ids) == 9,
        json.dumps(
            {
                "goal_complete": master_summary["goal_complete"],
                "completion_state": master_summary["completion_state"],
                "missing_requirement_ids": missing_requirement_ids,
            },
            sort_keys=True,
        ),
    )

    ready = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave1-operator-go-no-go-summary/v1",
        "kind": "MLWave1OperatorGoNoGoSummary",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-operator-go-no-go-summary",
            "claim_boundary": (
                "No-execution operator go/no-go summary only. It consolidates existing pre-lab evidence and does not "
                "set guards, acquire samples, publish manifests, train models, run inference, run benchmarks, or "
                "contact live services."
            ),
        },
        "source": {
            "master_handoff": str(master_handoff_path),
            "master_handoff_validation": master_mode,
            "authorization_packet": str(authorization_packet_path),
            "authorization_packet_validation": authorization_mode,
            "pre_execution_checklist": str(pre_execution_checklist_path),
            "pre_execution_checklist_validation": checklist_mode,
            "execution_environment_preflight": str(execution_environment_preflight_path),
            "execution_environment_preflight_validation": preflight_mode,
            "execute_guard_probe": str(execute_guard_probe_path),
            "execute_guard_probe_validation": execute_guard_mode,
            "validation_only_guard_drift_probe": str(validation_only_guard_drift_probe_path),
            "validation_only_guard_drift_probe_validation": validation_drift_mode,
            "guarded_extra_guard_drift_probe": str(guarded_extra_guard_drift_probe_path),
            "guarded_extra_guard_drift_probe_validation": extra_guard_drift_mode,
        },
        "source_artifact_hashes": source_artifact_hashes,
        "vx_policy": vx_policy,
        "operator_decision": {
            "ready_for_operator_go_no_go": ready,
            "decision": "go_for_guarded_wave1_acquisition" if ready else "no_go",
            "next_gate_package_id": next_gate["package_id"],
            "validation_command": next_gate["validation_command"],
            "execute_command": next_gate["execute_command"],
            "execute_guard_env": next_gate["execute_guard_env"],
            "operator_sequence_steps": len(operator_sequence),
            "no_execution_claim_boundary": (
                "This summary is not execution evidence. Real Wave 1 evidence starts only after the isolated lab sets "
                "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1' and runs the guarded launcher with -Execute."
            ),
        },
        "operator_sequence": operator_sequence,
        "source_status_summary": {
            "ready_for_operator_go_no_go": ready,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "next_gate_package_id": next_gate["package_id"],
            "validation_command": next_gate["validation_command"],
            "execute_command": next_gate["execute_command"],
            "execute_guard_env": next_gate["execute_guard_env"],
            "operator_sequence_steps": len(operator_sequence),
            "operator_sequence_ready": checklist_summary["operator_sequence_ready"] is True
            and preflight_summary["operator_sequence_ready"] is True
            and operator_sequence == preflight_sequence,
            "authorization_ready": bool(auth_summary["authorized_for_guarded_execution"]),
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
            "ready_to_set_real_acquisition_guard": bool(checklist_summary["ready_to_set_real_acquisition_guard"]),
            "goal_snapshot_anchor_check_passed": goal_snapshot_anchor_check_passed,
            "transcript_contract_validation_before_run": preflight_summary["transcript_contract_validation_before_run"],
            "transcript_contract_valid_before_run": bool(preflight_summary["transcript_contract_valid_before_run"]),
            "transcript_contract_missing_before_run": preflight_summary["transcript_contract_missing_before_run"] is True,
            "wave1_pre_execution_transcript_contract_validation_before_run": preflight_summary[
                "wave1_pre_execution_transcript_contract_validation_before_run"
            ],
            "wave1_pre_execution_transcript_contract_valid_before_run": bool(
                preflight_summary["wave1_pre_execution_transcript_contract_valid_before_run"]
            ),
            "wave1_pre_execution_transcript_contract_missing_before_run": bool(
                preflight_summary["wave1_pre_execution_transcript_contract_missing_before_run"]
            ),
            "wave1_acceptance_intake_transcript_contract_validation": preflight_summary[
                "wave1_acceptance_intake_transcript_contract_validation"
            ],
            "wave1_acceptance_intake_transcript_contract_valid": bool(
                preflight_summary["wave1_acceptance_intake_transcript_contract_valid"]
            ),
            "wave1_transcript_contract_valid_for_manifest_publish": bool(
                preflight_summary["wave1_transcript_contract_valid_for_manifest_publish"]
            ),
            "data_root_configured": bool(preflight_summary["data_root_configured"]),
            "data_root_outside_repo": bool(preflight_summary["data_root_outside_repo"]),
            "malware_bazaar_auth_key_env": str(preflight_summary["malware_bazaar_auth_key_env"]),
            "malware_bazaar_auth_key_present": bool(preflight_summary["malware_bazaar_auth_key_present"]),
            "enabled_guards_before_authorization": len(enabled_guards),
            "vx_archive_download_guard_env": vx_policy["vx_archive_download_guard_env"],
            "vx_archive_download_guard_present": vx_policy["vx_archive_download_guard_present"],
            "vx_download_authorized_by_operator_go_no_go": vx_policy["vx_download_authorized_by_this_packet"],
            "vx_inventory_metadata_only": vx_policy["vx_inventory_metadata_only"],
            "vx_samples_allowed_in_training_splits": vx_policy["vx_samples_allowed_in_training_splits"],
            "vx_guard_must_remain_unset_for_wave1_acquisition": vx_policy[
                "vx_guard_must_remain_unset_for_wave1_acquisition"
            ],
            "guard_drift_rejected": bool(validation_drift_summary["guard_drift_rejected"]),
            "extra_guard_drift_rejected": bool(extra_guard_drift_summary["extra_guard_drift_rejected"]),
            "execute_guard_launcher_rejected_without_guard": bool(execute_guard_summary["execute_rejected_without_guard"]),
            "execute_guard_direct_cli_rejected_without_guard": bool(
                execute_guard_summary["direct_cli_rejected_without_guard"]
            ),
            "execute_guard_production_manifest_absent_after_rejection": bool(
                execute_guard_summary["production_manifest_absent_after_rejection"]
            ),
            "execute_guard_canonical_manifest_absent_after_rejection": bool(
                execute_guard_summary["canonical_dataset_manifest_absent_after_rejection"]
            ),
            "real_acquisition_not_started": bool(validation_drift_summary["real_acquisition_not_started"])
            and bool(extra_guard_drift_summary["real_acquisition_not_started"]),
            "goal_complete": bool(master_summary["goal_complete"]),
            "completion_state": str(master_summary["completion_state"]),
            "goal_missing_requirements": int(preflight_summary["goal_missing_requirements"]),
            "goal_required_evidence_total": int(preflight_summary["goal_required_evidence_total"]),
            "goal_present_required_evidence": int(preflight_summary["goal_present_required_evidence"]),
            "goal_usable_required_evidence": int(preflight_summary["goal_usable_required_evidence"]),
            "goal_missing_required_evidence": int(preflight_summary["goal_missing_required_evidence"]),
            "goal_unusable_present_required_evidence": int(preflight_summary["goal_unusable_present_required_evidence"]),
            "next_unproven_requirement_id": str(preflight_summary["next_unproven_requirement_id"]),
            "next_unproven_requirement_phase": str(preflight_summary["next_unproven_requirement_phase"]),
            "next_unproven_execute_guard_env": str(preflight_summary["next_unproven_execute_guard_env"]),
            "missing_requirement_count": len(missing_requirement_ids),
            "missing_requirement_ids": missing_requirement_ids,
            "evidence_status_summary": preflight_summary["evidence_status_summary"],
            "next_unproven_requirement": preflight_summary["next_unproven_requirement"],
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["operator_decision"]
    summary = report["source_status_summary"]
    lines = [
        "# ML Wave 1 Operator Go/No-Go Summary",
        "",
        f"Decision: `{decision['decision']}`",
        f"Ready: `{decision['ready_for_operator_go_no_go']}`",
        f"Next gate: `{decision['next_gate_package_id']}`",
        f"Validation command: `{decision['validation_command']}`",
        f"Execute command: `{decision['execute_command']}`",
        f"Guard: `{decision['execute_guard_env']}`",
        f"Operator sequence steps: `{decision['operator_sequence_steps']}`",
        f"Missing goal requirements: `{summary['missing_requirement_count']}`",
        f"MalwareBazaar Auth-Key present: `{summary['malware_bazaar_auth_key_present']}`",
        f"Usable required evidence: `{summary['goal_usable_required_evidence']}` / `{summary['goal_required_evidence_total']}`",
        f"Next unproven requirement: `{summary['next_unproven_requirement_id']}`",
        "",
        "## Boundary",
        "",
        decision["no_execution_claim_boundary"],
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
            "## VX Policy",
            "",
        ]
    )
    for key, value in report["vx_policy"].items():
        lines.append(f"- `{key}`: `{value}`")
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
    parser.add_argument("--master-handoff", type=Path, default=DEFAULT_MASTER_HANDOFF)
    parser.add_argument("--authorization-packet", type=Path, default=DEFAULT_AUTHORIZATION_PACKET)
    parser.add_argument("--pre-execution-checklist", type=Path, default=DEFAULT_CHECKLIST)
    parser.add_argument("--execution-environment-preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--execute-guard-probe", type=Path, default=DEFAULT_EXECUTE_GUARD)
    parser.add_argument("--validation-only-guard-drift-probe", type=Path, default=DEFAULT_VALIDATION_DRIFT)
    parser.add_argument("--guarded-extra-guard-drift-probe", type=Path, default=DEFAULT_EXTRA_GUARD_DRIFT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-operator-go-no-go-summary.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-operator-go-no-go-summary.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_operator_go_no_go_summary")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            master_handoff_path=args.master_handoff,
            authorization_packet_path=args.authorization_packet,
            pre_execution_checklist_path=args.pre_execution_checklist,
            execution_environment_preflight_path=args.execution_environment_preflight,
            execute_guard_probe_path=args.execute_guard_probe,
            validation_only_guard_drift_probe_path=args.validation_only_guard_drift_probe,
            guarded_extra_guard_drift_probe_path=args.guarded_extra_guard_drift_probe,
        )
    except ContractError as exc:
        print(f"ml_wave1_operator_go_no_go_summary=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "go" if report["operator_decision"]["ready_for_operator_go_no_go"] else "no_go"
    print(f"ml_wave1_operator_go_no_go_summary={status} json={args.output}")
    return 0 if report["operator_decision"]["ready_for_operator_go_no_go"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
