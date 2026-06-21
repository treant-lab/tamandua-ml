#!/usr/bin/env python3
"""Build the no-execution guarded-run command packet for Wave 1."""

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
    ACQUISITION_READINESS_SCHEMA,
    ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
    ML_NEXT_GATE_AUTHORIZATION_PACKET_SCHEMA,
    NEXT_ACTION_RUN_SCHEMA,
    WAVE1_EXECUTE_GUARD_SCHEMA,
    WAVE1_EXECUTION_ENVIRONMENT_PREFLIGHT_SCHEMA,
    WAVE1_OPERATOR_GO_NO_GO_SUMMARY_SCHEMA,
    WAVE1_PRE_EXECUTION_CHECKLIST_SCHEMA,
    ContractError,
    load_json,
    validate_acquisition_readiness,
    validate_contract,
    validate_ml_execution_master_handoff,
    validate_ml_next_gate_authorization_packet,
    validate_next_action_run,
    validate_wave1_execute_guard,
    validate_wave1_execution_environment_preflight,
    validate_wave1_operator_go_no_go_summary,
    validate_wave1_pre_execution_checklist,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MASTER_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-master-handoff.json"
DEFAULT_AUTHORIZATION_PACKET = DEFAULT_RUNS / "20260604T-ml-next-gate-authorization-packet.json"
DEFAULT_CHECKLIST = DEFAULT_RUNS / "20260604T-ml-wave1-pre-execution-checklist.json"
DEFAULT_PREFLIGHT = DEFAULT_RUNS / "20260604T-ml-wave1-execution-environment-preflight.json"
DEFAULT_OPERATOR_GO_NO_GO = DEFAULT_RUNS / "20260604T-ml-wave1-operator-go-no-go-summary.json"
DEFAULT_NEXT_ACTION_RUN = DEFAULT_RUNS / "20260604T-ml-prelab-next-action-validation.run.json"
DEFAULT_ACQUISITION_READINESS = DEFAULT_RUNS / "20260604T-ml-acquisition-readiness.json"
DEFAULT_EXECUTE_GUARD = DEFAULT_RUNS / "20260604T-ml-wave1-execute-guard-probe.json"
DEFAULT_REPO_MANIFEST = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
DEFAULT_LAUNCHER = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff" / "wave_1_real_acquisition_launcher.ps1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _command_sha256(command: str) -> str:
    return hashlib.sha256(command.encode("utf-8")).hexdigest()


def _safe_resolve(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path.absolute())


def _is_outside_repo(path: Path) -> bool:
    try:
        resolved = path.resolve()
        root = ROOT.resolve()
        return resolved != root and root not in resolved.parents
    except OSError:
        return False


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def blocker_action(check_name: str) -> str:
    actions = {
        "authorizations_green": (
            "Regenerate and validate the authorization packet, pre-execution checklist, preflight, and operator "
            "go/no-go summary until all pre-run authorization checks are green."
        ),
        "transcript_contract_missing_before_run": (
            "Keep the real acquisition transcript absent before execution; if a stale transcript exists, move it "
            "out of docs/benchmarks/runs before requesting a guarded run packet."
        ),
        "malware_bazaar_auth_key_present": (
            "Set the selected source credential in the isolated lab secret store, then rerun readiness and "
            "preflight without exposing the secret value."
        ),
    }
    return actions.get(check_name, "Resolve the failed check, regenerate this command packet, and revalidate contracts.")


def build_report(
    *,
    report_id: str,
    master_handoff_path: Path,
    authorization_packet_path: Path,
    pre_execution_checklist_path: Path,
    execution_environment_preflight_path: Path,
    operator_go_no_go_summary_path: Path,
    next_action_run_path: Path,
    acquisition_readiness_path: Path,
    execute_guard_path: Path,
    repo_manifest_path: Path,
    launcher_path: Path,
) -> dict[str, Any]:
    master_mode = validate_contract(master_handoff_path, ML_EXECUTION_MASTER_HANDOFF_SCHEMA, validate_ml_execution_master_handoff)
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
    operator_mode = validate_contract(
        operator_go_no_go_summary_path,
        WAVE1_OPERATOR_GO_NO_GO_SUMMARY_SCHEMA,
        validate_wave1_operator_go_no_go_summary,
    )
    next_action_mode = validate_contract(next_action_run_path, NEXT_ACTION_RUN_SCHEMA, validate_next_action_run)
    acquisition_readiness_mode = validate_contract(
        acquisition_readiness_path,
        ACQUISITION_READINESS_SCHEMA,
        validate_acquisition_readiness,
    )
    execute_guard_mode = validate_contract(execute_guard_path, WAVE1_EXECUTE_GUARD_SCHEMA, validate_wave1_execute_guard)

    master = load_json(master_handoff_path)
    authorization = load_json(authorization_packet_path)
    checklist = load_json(pre_execution_checklist_path)
    preflight = load_json(execution_environment_preflight_path)
    operator = load_json(operator_go_no_go_summary_path)
    next_action = load_json(next_action_run_path)
    acquisition_readiness = load_json(acquisition_readiness_path)
    execute_guard = load_json(execute_guard_path)
    next_action_safety = next_action["safety_assertions"]
    next_action_ready = (
        next_action["mode"] == "validation_only"
        and next_action["returncode"] == 0
        and next_action_safety["command_validation_only"] is True
        and next_action_safety["execute_guard_absent"] is True
        and next_action_safety["guarded_would_run_command_printed"] is True
        and next_action_safety["no_real_acquisition_evidence"] is True
        and next_action_safety["data_root_outside_repo"] is True
    )

    operator_decision = operator["operator_decision"]
    operator_summary = operator["source_status_summary"]
    operator_sequence = operator["operator_sequence"]
    validation_step = operator_sequence[0]
    execute_step = operator_sequence[1]
    preflight_summary = preflight["source_status_summary"]
    vx_policy = dict(preflight["vx_policy"])
    transcript_capture_contract = dict(authorization["transcript_capture_contract"])
    checklist_transcript_capture_contract = dict(checklist["transcript_capture_contract"])
    data_root = preflight["data_root"]
    data_root_resolved = Path(str(data_root["resolved"]))
    production_manifest_path = data_root_resolved / "production" / "manifest.json"
    repo_manifest_present = repo_manifest_path.exists()
    production_manifest_present = production_manifest_path.exists()
    acquisition_command = (
        "python apps\\tamandua_ml\\scripts\\download_production_dataset.py --output "
        "$env:TAMANDUA_ML_DATA_ROOT\\production --samples-per-class 10000 --skip-vt-validation "
        "--vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json --resume --yes"
    )
    data_root_set_command = f"$env:TAMANDUA_ML_DATA_ROOT = '{data_root['raw']}'"
    post_execution_sequence = authorization.get("post_execution_sequence", [])
    post_execution_commands: dict[str, Any] = {}
    if isinstance(post_execution_sequence, list) and len(post_execution_sequence) >= 3:
        post_refresh_step = post_execution_sequence[0]
        manifest_publish_step = post_execution_sequence[1]
        post_manifest_refresh_step = post_execution_sequence[2]
        post_execution_commands = {
            "post_acquisition_refresh_command": str(post_refresh_step["command"]),
            "manifest_publish_guard_set_command": str(manifest_publish_step["guard_set_command"]),
            "manifest_publish_command": str(manifest_publish_step["command"]),
            "manifest_publish_guard_cleanup_command": str(manifest_publish_step["guard_cleanup_command"]),
            "post_manifest_refresh_command": str(post_manifest_refresh_step["command"]),
            "manifest_publish_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
            "manifest_publish_command_has_execute": "-Execute" in str(manifest_publish_step["command"]),
            "refresh_commands_have_execute": "-Execute" in str(post_refresh_step["command"])
            or "-Execute" in str(post_manifest_refresh_step["command"]),
            "manifest_publish_guard_set_separate": True,
            "manifest_publish_command_inlines_guard": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH=1" in str(manifest_publish_step["command"]),
        }

    source_artifacts = {
        "master_handoff": master_handoff_path,
        "authorization_packet": authorization_packet_path,
        "pre_execution_checklist": pre_execution_checklist_path,
        "execution_environment_preflight": execution_environment_preflight_path,
        "operator_go_no_go_summary": operator_go_no_go_summary_path,
        "next_action_run": next_action_run_path,
        "acquisition_readiness": acquisition_readiness_path,
        "execute_guard_probe": execute_guard_path,
        "launcher": launcher_path,
    }
    source_artifact_hashes = {
        name: {"path": str(path), "sha256": _sha256(path)} for name, path in source_artifacts.items() if path.exists()
    }

    checks: list[dict[str, Any]] = []
    add_check(checks, "master_handoff_valid", True, f"{master_handoff_path} ({master_mode})")
    add_check(checks, "authorization_packet_valid", True, f"{authorization_packet_path} ({authorization_mode})")
    add_check(checks, "pre_execution_checklist_valid", True, f"{pre_execution_checklist_path} ({checklist_mode})")
    add_check(checks, "execution_environment_preflight_valid", True, f"{execution_environment_preflight_path} ({preflight_mode})")
    add_check(checks, "operator_go_no_go_summary_valid", True, f"{operator_go_no_go_summary_path} ({operator_mode})")
    add_check(checks, "next_action_run_valid", True, f"{next_action_run_path} ({next_action_mode})")
    add_check(checks, "acquisition_readiness_valid", True, f"{acquisition_readiness_path} ({acquisition_readiness_mode})")
    add_check(checks, "execute_guard_probe_valid", True, f"{execute_guard_path} ({execute_guard_mode})")
    add_check(checks, "launcher_present", launcher_path.exists(), str(launcher_path))
    add_check(
        checks,
        "guard_commands_are_explicit_and_separate",
        execute_step.get("guard_set_command") == "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'"
        and execute_step.get("guard_cleanup_command") == "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue"
        and "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" not in str(execute_step["command"]).split()[0],
        json.dumps(execute_step, sort_keys=True),
    )
    add_check(
        checks,
        "execute_command_requires_execute_flag",
        "-Execute" not in str(validation_step["command"]) and "-Execute" in str(execute_step["command"]),
        json.dumps({"validation_command": validation_step["command"], "execute_command": execute_step["command"]}, sort_keys=True),
    )
    add_check(
        checks,
        "authorizations_green",
        master["ready_for_lab_operator"] is True
        and authorization["authorized_for_guarded_execution"] is True
        and checklist["ready_to_set_real_acquisition_guard"] is True
        and preflight["ready"] is True
        and operator_decision["decision"] == "go_for_guarded_wave1_acquisition"
        and next_action_ready is True
        and acquisition_readiness["passed"] is True
        and execute_guard["passed"] is True,
        json.dumps(
            {
                "master_ready_for_lab_operator": master["ready_for_lab_operator"],
                "authorized_for_guarded_execution": authorization["authorized_for_guarded_execution"],
                "ready_to_set_real_acquisition_guard": checklist["ready_to_set_real_acquisition_guard"],
                "preflight_ready": preflight["ready"],
                "operator_decision": operator_decision["decision"],
                "next_action_ready_validation_only_evidence": next_action_ready,
                "acquisition_readiness_passed": acquisition_readiness["passed"],
                "execute_guard_passed": execute_guard["passed"],
            },
            sort_keys=True,
        ),
    )
    goal_snapshot_anchor_check_passed = (
        checklist["source_status_summary"]["goal_snapshot_anchor_check_passed"] is True
        and preflight_summary["goal_snapshot_anchor_check_passed"] is True
        and operator_summary["goal_snapshot_anchor_check_passed"] is True
    )
    add_check(
        checks,
        "goal_snapshot_anchor_preserved_before_guard",
        goal_snapshot_anchor_check_passed,
        json.dumps(
            {
                "checklist_goal_snapshot_anchor_check_passed": checklist["source_status_summary"][
                    "goal_snapshot_anchor_check_passed"
                ],
                "preflight_goal_snapshot_anchor_check_passed": preflight_summary[
                    "goal_snapshot_anchor_check_passed"
                ],
                "operator_goal_snapshot_anchor_check_passed": operator_summary[
                    "goal_snapshot_anchor_check_passed"
                ],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "data_root_external_and_ready",
        data_root["configured"] is True
        and data_root["outside_repo"] is True
        and preflight_summary["data_root_outside_repo"] is True
        and _is_outside_repo(data_root_resolved),
        json.dumps(data_root, sort_keys=True),
    )
    add_check(
        checks,
        "real_manifests_absent_before_run",
        production_manifest_present is False and repo_manifest_present is False,
        json.dumps(
            {
                "production_manifest": str(production_manifest_path),
                "production_manifest_present": production_manifest_present,
                "repo_manifest": str(repo_manifest_path),
                "repo_manifest_present": repo_manifest_present,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "post_execution_commands_declared",
        bool(post_execution_commands)
        and post_execution_commands.get("post_acquisition_refresh_command", "").endswith("wave_1_post_acquisition_refresh_launcher.ps1")
        and post_execution_commands.get("post_manifest_refresh_command", "").endswith("wave_1_post_acquisition_refresh_launcher.ps1"),
        json.dumps(post_execution_commands, sort_keys=True),
    )
    add_check(
        checks,
        "manifest_publish_command_guarded",
        post_execution_commands.get("manifest_publish_guard_set_command") == "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'"
        and post_execution_commands.get("manifest_publish_command_has_execute") is True
        and post_execution_commands.get("refresh_commands_have_execute") is False
        and post_execution_commands.get("manifest_publish_command_inlines_guard") is False,
        json.dumps(post_execution_commands, sort_keys=True),
    )
    launcher_text = launcher_path.read_text(encoding="utf-8") if launcher_path.exists() else ""
    vx_metadata_only = (
        "--vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json" in acquisition_command
        and "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in launcher_text
        and "Wave 1 acquisition keeps VX metadata-only" in launcher_text
        and vx_policy["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and preflight_summary["vx_archive_download_guard_absent"] is True
        and preflight_summary["vx_download_authorized_by_preflight"] is False
        and vx_policy["vx_inventory_metadata_only"] is True
        and vx_policy["vx_samples_allowed_in_training_splits"] is False
    )
    add_check(
        checks,
        "vx_archive_download_guard_unset",
        vx_metadata_only,
        "Wave 1 references VX inventory metadata only and rejects TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD.",
    )
    transcript_capture_ready = (
        transcript_capture_contract == checklist_transcript_capture_contract
        and transcript_capture_contract["capture_helper_shell"] == "powershell"
        and transcript_capture_contract["capture_helper_mode"] == "operator_copy_paste"
        and int(transcript_capture_contract["capture_helper_command_count"]) >= 16
        and transcript_capture_contract["capture_helper_requires_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
        and transcript_capture_contract["capture_helper_requires_vx_download_guard_unset"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and str(transcript_capture_contract["transcript_output"]).endswith(
            "20260604T-ml-wave1-real-acquisition-transcript.json"
        )
    )
    add_check(
        checks,
        "malware_bazaar_auth_key_present",
        operator_summary["malware_bazaar_auth_key_present"] is True
        and acquisition_readiness["source_status_summary"]["malware_bazaar_auth_key_present"] is True,
        json.dumps(
            {
                "operator_env": operator_summary["malware_bazaar_auth_key_env"],
                "operator_present": operator_summary["malware_bazaar_auth_key_present"],
                "acquisition_readiness_env": acquisition_readiness["source_status_summary"]["malware_bazaar_auth_key_env"],
                "acquisition_readiness_present": acquisition_readiness["source_status_summary"][
                    "malware_bazaar_auth_key_present"
                ],
                "value_redacted": True,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "transcript_capture_contract_ready",
        transcript_capture_ready,
        json.dumps(transcript_capture_contract, sort_keys=True),
    )
    add_check(
        checks,
        "transcript_contract_missing_before_run",
        operator_summary["transcript_contract_missing_before_run"] is True
        and preflight_summary["transcript_contract_missing_before_run"] is True
        and operator_summary["transcript_contract_validation_before_run"] == "missing"
        and preflight_summary["transcript_contract_validation_before_run"] == "missing"
        and operator_summary["transcript_contract_valid_before_run"] is False
        and preflight_summary["transcript_contract_valid_before_run"] is False,
        json.dumps(
            {
                "operator_validation": operator_summary["transcript_contract_validation_before_run"],
                "operator_valid": operator_summary["transcript_contract_valid_before_run"],
                "operator_missing": operator_summary["transcript_contract_missing_before_run"],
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
        preflight_summary["wave1_transcript_contract_valid_for_manifest_publish"] is False
        and operator_summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
        and preflight_summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
        and operator_summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
        and preflight_summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
        and operator_summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
        and preflight_summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
        and preflight_summary["wave1_transcript_contract_valid_for_manifest_publish"] is False,
        json.dumps(
            {
                "operator_publish_valid": operator_summary["wave1_transcript_contract_valid_for_manifest_publish"],
                "preflight_publish_valid": preflight_summary["wave1_transcript_contract_valid_for_manifest_publish"],
                "operator_acceptance_validation": operator_summary[
                    "wave1_acceptance_intake_transcript_contract_validation"
                ],
                "preflight_acceptance_validation": preflight_summary[
                    "wave1_acceptance_intake_transcript_contract_validation"
                ],
            },
            sort_keys=True,
        ),
    )

    passed_checks = sum(1 for check in checks if check["passed"])
    failed_checks = len(checks) - passed_checks
    ready = failed_checks == 0
    execution_blockers = [
        {
            "check": str(check["name"]),
            "detail": str(check["detail"]),
            "operator_action": blocker_action(str(check["name"])),
        }
        for check in checks
        if check["passed"] is not True
    ]
    next_unblock_actions = [
        {
            "order": index + 1,
            "check": blocker["check"],
            "action": blocker["operator_action"],
        }
        for index, blocker in enumerate(execution_blockers)
    ]
    source_status_summary = {
        "ready_for_guarded_wave1_acquisition": ready,
        "check_count": len(checks),
        "passed_checks": passed_checks,
        "failed_checks": failed_checks,
        "master_ready": bool(master["ready_for_lab_operator"]),
        "authorized_for_guarded_execution": bool(authorization["authorized_for_guarded_execution"]),
        "benchmark_standalone_detection_surface_covered": bool(
            operator_summary["benchmark_standalone_detection_surface_covered"]
        ),
        "benchmark_agent_onnx_detection_surface_covered": bool(
            operator_summary["benchmark_agent_onnx_detection_surface_covered"]
        ),
        "benchmark_tamandua_detection_surface_covered": bool(operator_summary["benchmark_tamandua_detection_surface_covered"]),
        "benchmark_detection_surface_contract_ready": bool(operator_summary["benchmark_detection_surface_contract_ready"]),
        "ready_to_set_real_acquisition_guard": bool(checklist["ready_to_set_real_acquisition_guard"]),
        "goal_snapshot_anchor_check_passed": goal_snapshot_anchor_check_passed,
        "preflight_ready": bool(preflight["ready"]),
        "operator_decision": str(operator_decision["decision"]),
        "next_action_run_ready": bool(next_action_ready),
        "acquisition_readiness_passed": bool(acquisition_readiness["passed"]),
        "execute_guard_probe_passed": bool(execute_guard["passed"]),
        "data_root_configured": bool(data_root["configured"]),
        "data_root_outside_repo": bool(data_root["outside_repo"]),
        "malware_bazaar_auth_key_env": str(operator_summary["malware_bazaar_auth_key_env"]),
        "malware_bazaar_auth_key_present": bool(operator_summary["malware_bazaar_auth_key_present"])
        and bool(acquisition_readiness["source_status_summary"]["malware_bazaar_auth_key_present"]),
        "production_manifest_present": production_manifest_present,
        "repo_manifest_present": repo_manifest_present,
        "post_execution_sequence_steps": len(post_execution_sequence) if isinstance(post_execution_sequence, list) else 0,
        "manifest_publish_guard_env": str(post_execution_commands.get("manifest_publish_guard_env", "")),
        "vx_inventory_metadata_only": bool(vx_metadata_only),
        "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
        "vx_archive_download_guard_must_be_unset": bool(vx_metadata_only),
        "vx_download_authorized_by_command_packet": False,
        "vx_samples_allowed_in_training_splits": vx_policy["vx_samples_allowed_in_training_splits"],
        "transcript_capture_contract_ready": transcript_capture_ready,
        "transcript_capture_helper_command_count": int(transcript_capture_contract["capture_helper_command_count"]),
        "transcript_capture_requires_guard_env": transcript_capture_contract["capture_helper_requires_guard_env"],
        "transcript_capture_requires_vx_download_guard_unset": transcript_capture_contract[
            "capture_helper_requires_vx_download_guard_unset"
        ],
        "transcript_contract_validation_before_run": str(
            preflight_summary["wave1_pre_execution_transcript_contract_validation_before_run"]
        ),
        "transcript_contract_valid_before_run": bool(
            preflight_summary["wave1_pre_execution_transcript_contract_valid_before_run"]
        ),
        "transcript_contract_missing_before_run": (
            preflight_summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
        ),
        "wave1_pre_execution_transcript_contract_validation_before_run": preflight_summary[
            "wave1_pre_execution_transcript_contract_validation_before_run"
        ],
        "wave1_pre_execution_transcript_contract_valid_before_run": bool(
            preflight_summary["wave1_pre_execution_transcript_contract_valid_before_run"]
        ),
        "wave1_pre_execution_transcript_contract_missing_before_run": bool(
            preflight_summary["wave1_pre_execution_transcript_contract_missing_before_run"]
        ),
        "wave1_acceptance_intake_transcript_contract_validation": "missing",
        "wave1_acceptance_intake_transcript_contract_valid": False,
        "wave1_transcript_contract_valid_for_manifest_publish": bool(
            preflight_summary["wave1_transcript_contract_valid_for_manifest_publish"]
        ),
        "goal_complete": bool(operator_summary["goal_complete"]),
        "completion_state": str(operator_summary["completion_state"]),
        "goal_missing_requirements": int(operator_summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(operator_summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(operator_summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(operator_summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(operator_summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(operator_summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(operator_summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(operator_summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(operator_summary["next_unproven_execute_guard_env"]),
        "evidence_status_summary": operator_summary["evidence_status_summary"],
        "next_unproven_requirement": operator_summary["next_unproven_requirement"],
    }

    return {
        "api_version": "tamandua.io/ml-wave1-guarded-run-command-packet/v1",
        "kind": "MLWave1GuardedRunCommandPacket",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-guarded-run-command-packet",
            "claim_boundary": (
                "No-execution guarded-run command packet only. It does not set guards, acquire samples, publish "
                "manifests, train models, run inference, run benchmarks, or contact live services."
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
            "operator_go_no_go_summary": str(operator_go_no_go_summary_path),
            "operator_go_no_go_summary_validation": operator_mode,
            "next_action_run": str(next_action_run_path),
            "next_action_run_validation": next_action_mode,
            "acquisition_readiness": str(acquisition_readiness_path),
            "acquisition_readiness_validation": acquisition_readiness_mode,
            "execute_guard_probe": str(execute_guard_path),
            "execute_guard_probe_validation": execute_guard_mode,
            "launcher": str(launcher_path),
        },
        "operator_commands": {
            "data_root_set_command": data_root_set_command,
            "guard_set_command": str(execute_step["guard_set_command"]),
            "validation_command": str(validation_step["command"]),
            "execute_command": str(execute_step["command"]),
            "guard_cleanup_command": str(execute_step["guard_cleanup_command"]),
            "acquisition_command": acquisition_command,
            "execute_command_has_execute": "-Execute" in str(execute_step["command"]),
            "validation_command_has_execute": "-Execute" in str(validation_step["command"]),
            "guard_set_separate": True,
            "execute_command_inlines_guard": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1" in str(execute_step["command"]),
            "command_sha256": {
                "data_root_set_command": _command_sha256(data_root_set_command),
                "guard_set_command": _command_sha256(str(execute_step["guard_set_command"])),
                "validation_command": _command_sha256(str(validation_step["command"])),
                "execute_command": _command_sha256(str(execute_step["command"])),
                "guard_cleanup_command": _command_sha256(str(execute_step["guard_cleanup_command"])),
                "acquisition_command": _command_sha256(acquisition_command),
            },
        },
        "post_execution_commands": {
            **post_execution_commands,
            "command_sha256": {
                key: _command_sha256(str(value))
                for key, value in post_execution_commands.items()
                if key.endswith("_command")
            },
        },
        "data_root": {
            "env": "TAMANDUA_ML_DATA_ROOT",
            "raw": str(data_root["raw"]),
            "resolved": _safe_resolve(data_root_resolved),
            "outside_repo": bool(data_root["outside_repo"]),
            "production_manifest": str(production_manifest_path),
            "production_manifest_present": production_manifest_present,
        },
        "repo_manifest": {
            "path": str(repo_manifest_path),
            "present": repo_manifest_present,
        },
        "vx_policy": vx_policy,
        "transcript_capture_contract": transcript_capture_contract,
        "source_artifact_hashes": source_artifact_hashes,
        "source_status_summary": source_status_summary,
        "ready_for_guarded_wave1_acquisition": ready,
        "execution_blockers": execution_blockers,
        "next_unblock_actions": next_unblock_actions,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    commands = report["operator_commands"]
    summary = report["source_status_summary"]
    lines = [
        "# ML Wave 1 Guarded Run Command Packet",
        "",
        f"Ready: `{report['ready_for_guarded_wave1_acquisition']}`",
        f"Decision: `{summary['operator_decision']}`",
        f"Data root: `{report['data_root']['resolved']}`",
        f"Production manifest present: `{report['data_root']['production_manifest_present']}`",
        f"Repo manifest present: `{report['repo_manifest']['present']}`",
        f"MalwareBazaar Auth-Key present: `{summary['malware_bazaar_auth_key_present']}`",
        f"Goal complete: `{summary['goal_complete']}`",
        f"Usable required evidence: `{summary['goal_usable_required_evidence']}` / `{summary['goal_required_evidence_total']}`",
        f"Next unproven requirement: `{summary['next_unproven_requirement_id']}`",
        f"Transcript capture commands: `{report['transcript_capture_contract']['capture_helper_command_count']}`",
        "",
        "## Execution Blockers",
        "",
    ]
    if report["execution_blockers"]:
        for blocker in report["execution_blockers"]:
            lines.append(f"- `{blocker['check']}`: {blocker['operator_action']}")
    else:
        lines.append("- `none`")
    lines.extend(
        [
            "",
            "## Next Unblock Actions",
            "",
        ]
    )
    if report["next_unblock_actions"]:
        for action in report["next_unblock_actions"]:
            lines.append(f"- `{action['order']}` `{action['check']}`: {action['action']}")
    else:
        lines.append("- `none`")
    lines.extend(
        [
            "",
            "## Commands",
            "",
            f"- Data root set: `{commands['data_root_set_command']}`",
            f"- Guard set: `{commands['guard_set_command']}`",
            f"- Validation: `{commands['validation_command']}`",
            f"- Execute: `{commands['execute_command']}`",
            f"- Guard cleanup: `{commands['guard_cleanup_command']}`",
            "",
            "## Post-Execution Commands",
            "",
            f"- Post-acquisition refresh: `{report['post_execution_commands']['post_acquisition_refresh_command']}`",
            f"- Manifest publish guard set: `{report['post_execution_commands']['manifest_publish_guard_set_command']}`",
            f"- Manifest publish: `{report['post_execution_commands']['manifest_publish_command']}`",
            f"- Manifest publish guard cleanup: `{report['post_execution_commands']['manifest_publish_guard_cleanup_command']}`",
            f"- Post-manifest refresh: `{report['post_execution_commands']['post_manifest_refresh_command']}`",
            "",
            "## Source Fingerprints",
            "",
        ]
    )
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
    parser.add_argument("--master-handoff", type=Path, default=DEFAULT_MASTER_HANDOFF)
    parser.add_argument("--authorization-packet", type=Path, default=DEFAULT_AUTHORIZATION_PACKET)
    parser.add_argument("--pre-execution-checklist", type=Path, default=DEFAULT_CHECKLIST)
    parser.add_argument("--execution-environment-preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--operator-go-no-go-summary", type=Path, default=DEFAULT_OPERATOR_GO_NO_GO)
    parser.add_argument("--next-action-run", type=Path, default=DEFAULT_NEXT_ACTION_RUN)
    parser.add_argument("--acquisition-readiness", type=Path, default=DEFAULT_ACQUISITION_READINESS)
    parser.add_argument("--execute-guard", type=Path, default=DEFAULT_EXECUTE_GUARD)
    parser.add_argument("--repo-manifest", type=Path, default=DEFAULT_REPO_MANIFEST)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-guarded-run-command-packet.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-guarded-run-command-packet.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_guarded_run_command_packet")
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
            operator_go_no_go_summary_path=args.operator_go_no_go_summary,
            next_action_run_path=args.next_action_run,
            acquisition_readiness_path=args.acquisition_readiness,
            execute_guard_path=args.execute_guard,
            repo_manifest_path=args.repo_manifest,
            launcher_path=args.launcher,
        )
    except ContractError as exc:
        print(f"ml_wave1_guarded_run_command_packet=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "ready" if report["ready_for_guarded_wave1_acquisition"] else "blocked"
    print(f"ml_wave1_guarded_run_command_packet={status} json={args.output}")
    return 0 if report["ready_for_guarded_wave1_acquisition"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
