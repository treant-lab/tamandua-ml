#!/usr/bin/env python3
"""Build a no-execution authorization packet for the next ML execution gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    ML_GOAL_SNAPSHOT_SCHEMA,
    NEXT_ACTION_RUN_SCHEMA,
    WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
    WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_ml_execution_master_handoff,
    validate_ml_goal_snapshot,
    validate_next_action_run,
    validate_wave1_lab_transcript_template,
    validate_wave1_operator_launch_brief,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MASTER_HANDOFF = DEFAULT_RUNS / "20260621T-ml-execution-master-handoff-post-win-template-gate-threading.json"
DEFAULT_OPERATOR_BRIEF = DEFAULT_RUNS / "20260604T-ml-wave1-operator-launch-brief.json"
DEFAULT_NEXT_ACTION_VALIDATION_RUN = DEFAULT_RUNS / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json"
DEFAULT_TRANSCRIPT_TEMPLATE = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
DEFAULT_GOAL_SNAPSHOT = DEFAULT_RUNS / "20260621T-ml-goal-snapshot-post-win-template-gate-threading.json"
DEFAULT_OPERATOR_ROADMAP = ROOT / "docs/benchmarks/ML_TRAINING_PIPELINE_ROADMAP.md"
DEFAULT_SOURCE_DECISION = DEFAULT_RUNS / "20260620T-ml-wave1-source-decision-secret-hardened.json"
DEFAULT_VIRUSSHARE_FALLBACK_PACKET = DEFAULT_RUNS / "20260618T-ml-virusshare-fallback-command-packet.json"

VIRUSSHARE_FALLBACK_VALIDATION_COMMAND = (
    ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_virusshare_fallback_readiness_launcher.ps1"
)
VIRUSSHARE_FALLBACK_EXECUTE_COMMAND = (
    ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute"
)


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_resolved_path(left: str | Path, right: str | Path) -> bool:
    left_path = Path(left)
    right_path = Path(right)
    if not left_path.is_absolute():
        left_path = ROOT / left_path
    if not right_path.is_absolute():
        right_path = ROOT / right_path
    return left_path.resolve() == right_path.resolve()


def _brief_step(brief: dict[str, Any], mode: str) -> dict[str, Any]:
    for step in brief.get("operator_sequence", []):
        if isinstance(step, dict) and step.get("mode") == mode:
            return step
    return {}


def _parse_packet_data_root(packet: dict[str, Any], fallback: str) -> str:
    command = str(packet.get("operator_commands", {}).get("data_root_set_command", ""))
    prefix = "$env:TAMANDUA_ML_DATA_ROOT = '"
    if command.startswith(prefix) and command.endswith("'"):
        return command[len(prefix) : -1]
    return fallback


def _env_snapshot_status(next_action_run: dict[str, Any], name: str) -> dict[str, Any]:
    for item in next_action_run.get("env_snapshot", {}).get("status_required_env", []):
        if isinstance(item, dict) and item.get("name") == name:
            return dict(item)
    return {"name": name, "present": False, "placeholder": False, "value_redacted": "missing_or_placeholder"}


def build_report(
    *,
    report_id: str,
    master_handoff_path: Path,
    operator_brief_path: Path,
    next_action_validation_run_path: Path,
    transcript_template_path: Path = DEFAULT_TRANSCRIPT_TEMPLATE,
    goal_snapshot_path: Path = DEFAULT_GOAL_SNAPSHOT,
    operator_roadmap_path: Path = DEFAULT_OPERATOR_ROADMAP,
    source_decision_path: Path = DEFAULT_SOURCE_DECISION,
    virusshare_fallback_packet_path: Path = DEFAULT_VIRUSSHARE_FALLBACK_PACKET,
) -> dict[str, Any]:
    master_mode = validate_contract(
        master_handoff_path,
        ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
        validate_ml_execution_master_handoff,
    )
    brief_mode = validate_contract(
        operator_brief_path,
        WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA,
        validate_wave1_operator_launch_brief,
    )
    next_action_validation_mode = validate_contract(
        next_action_validation_run_path,
        NEXT_ACTION_RUN_SCHEMA,
        validate_next_action_run,
    )
    transcript_template_mode = validate_contract(
        transcript_template_path,
        WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
        validate_wave1_lab_transcript_template,
    )
    goal_snapshot_mode = validate_contract(
        goal_snapshot_path,
        ML_GOAL_SNAPSHOT_SCHEMA,
        validate_ml_goal_snapshot,
    )
    master = load_json(master_handoff_path)
    brief = load_json(operator_brief_path)
    next_action_run = load_json(next_action_validation_run_path)
    transcript_template = load_json(transcript_template_path)
    goal_snapshot = load_json(goal_snapshot_path)
    source_decision = load_json(source_decision_path) if source_decision_path.exists() else {}
    virusshare_fallback_packet = load_json(virusshare_fallback_packet_path) if virusshare_fallback_packet_path.exists() else {}
    operator_roadmap_text = operator_roadmap_path.read_text(encoding="utf-8")
    next_gate = master["next_gate"]
    summary = master["summary"]
    master_completion = master["goal_completion_audit"]
    goal_snapshot_summary = goal_snapshot["source_status_summary"]
    brief_summary = brief["source_status_summary"]
    data_root = str(brief_summary["configuration_paths"]["data_root"])

    selected_action = next_action_run.get("action", {})
    selected_action_type = str(selected_action.get("action_type", next_gate["action_type"]))
    selected_package_id = str(selected_action.get("package_id", next_gate["package_id"]))
    env_remediation_selected = selected_action_type in {"set_required_env", "fix_required_env"}
    source_aware_virusshare_fallback = selected_package_id == "ml_data_virusshare_fallback"
    source_decision_summary = source_decision.get("source_status_summary", {})
    source_decision_selected_route = str(source_decision_summary.get("selected_route", ""))
    if source_aware_virusshare_fallback:
        effective_source_route = "virusshare_fallback"
        effective_source_auth_env = "VIRUSSHARE_API_KEY"
    elif selected_package_id == "ml_data_governed_acquisition":
        effective_source_route = "malwarebazaar_governed_acquisition"
        effective_source_auth_env = "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
    else:
        effective_source_route = source_decision_selected_route
        effective_source_auth_env = ""
    malwarebazaar_auth = _env_snapshot_status(next_action_run, "TAMANDUA_MALWAREBAZAAR_AUTH_KEY")
    if env_remediation_selected:
        validation_command = None
        execute_command = None
        execute_guard_env = None
        next_gate_effective = {
            "package_id": selected_package_id,
            "action_type": selected_action_type,
            "wave": int(selected_action.get("wave", 1)),
            "priority": int(selected_action.get("priority", 1)),
            "validation_command": None,
            "execute_command": None,
            "execute_guard_env": None,
            "claim_boundary": (
                "No-execution environment remediation only. Set the required external lab env/secret, rerun "
                "execution status and readiness, and do not launch acquisition from this packet."
            ),
        }
        fallback_guard_set_command = ""
        fallback_guard_cleanup_command = ""
        virusshare_key_cleanup_command = ""
    elif source_aware_virusshare_fallback:
        fallback_commands = virusshare_fallback_packet.get("operator_commands", {})
        data_root = _parse_packet_data_root(virusshare_fallback_packet, data_root)
        validation_command = str(next_action_run.get("command") or VIRUSSHARE_FALLBACK_VALIDATION_COMMAND)
        execute_command = VIRUSSHARE_FALLBACK_EXECUTE_COMMAND
        execute_guard_env = str(selected_action.get("execute_guard_env", "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"))
        next_gate_effective = {
            "package_id": selected_package_id,
            "action_type": str(selected_action.get("action_type", "launch_package")),
            "wave": int(selected_action.get("wave", 1)),
            "priority": int(selected_action.get("priority", 1)),
            "validation_command": validation_command,
            "execute_command": execute_command,
            "execute_guard_env": execute_guard_env,
            "claim_boundary": (
                "Guarded VirusShare fallback acquisition in the isolated malware lab only; requires a real "
                "VIRUSSHARE_API_KEY, external TAMANDUA_ML_DATA_ROOT, and TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1."
            ),
        }
        fallback_guard_set_command = str(fallback_commands.get("guard_set_command", "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'"))
        fallback_guard_cleanup_command = str(
            fallback_commands.get("guard_cleanup_command", "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue")
        )
        virusshare_key_cleanup_command = str(
            fallback_commands.get("virusshare_key_cleanup_command", "Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue")
        )
    else:
        validation_command = next_gate["validation_command"]
        execute_command = next_gate["execute_command"]
        execute_guard_env = next_gate["execute_guard_env"]
        next_gate_effective = dict(next_gate)
        fallback_guard_set_command = ""
        fallback_guard_cleanup_command = ""
        virusshare_key_cleanup_command = ""
    launch_gate_selected = next_gate_effective["action_type"] == "launch_package"
    env_remediation_gate_selected = next_gate_effective["action_type"] in {"set_required_env", "fix_required_env"}
    canonical_validation_command = (
        ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1"
    )
    canonical_execute_command = canonical_validation_command + " -Execute"
    brief_execute_step = _brief_step(brief, "execute")
    brief_refresh_step = _brief_step(brief, "post_acquisition_refresh")
    brief_publish_step = _brief_step(brief, "post_acquisition_publish")
    required_unset_guards = [str(item) for item in brief_summary["ml_lab_standby_required_unset_guard_env"]]
    enabled_guards = [str(item) for item in brief_summary["ml_lab_standby_enabled_guards"]]
    vx_guard_env = "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    vx_policy = {
        "vx_archive_download_guard_env": vx_guard_env,
        "vx_archive_download_guard_present": vx_guard_env in os.environ,
        "vx_download_authorized_by_this_packet": False,
        "vx_inventory_metadata_only": True,
        "vx_samples_allowed_in_training_splits": False,
        "vx_guard_must_remain_unset_for_wave1_acquisition": True,
    }
    capture_helper = transcript_template["capture_helper"]
    template_body = transcript_template["template"]
    if source_aware_virusshare_fallback:
        guarded_packet_ref = str(virusshare_fallback_packet_path.resolve())
    elif "post-lab-root" in master_handoff_path.name:
        guarded_packet_ref = str(DEFAULT_RUNS / "20260621T-ml-wave1-guarded-run-command-packet-post-lab-root.json")
    else:
        guarded_packet_ref = str(template_body["guarded_run_command_packet_ref"])
    transcript_capture_contract = {
        "template_ref": str(transcript_template_path.resolve()),
        "template_validation": transcript_template_mode,
        "transcript_output": str(transcript_template["output_path"]),
        "required_fields_sha256": str(transcript_template["required_fields_sha256"]),
        "capture_helper_shell": str(capture_helper["shell"]),
        "capture_helper_mode": str(capture_helper["mode"]),
        "capture_helper_command_count": len(capture_helper["commands"]),
        "capture_helper_requires_guard_env": str(capture_helper["requires_guard_env"]),
        "capture_helper_requires_vx_download_guard_unset": str(capture_helper["requires_vx_download_guard_unset"]),
        "published_stdout_ref": str(capture_helper["published_stdout_ref"]),
        "published_stderr_ref": str(capture_helper["published_stderr_ref"]),
        "guarded_run_command_packet_ref": guarded_packet_ref,
    }
    authorization_inputs = {
        "package_id": next_gate_effective["package_id"],
        "action_type": next_gate_effective["action_type"],
        "wave": next_gate_effective["wave"],
        "priority": next_gate_effective["priority"],
        "validation_command": validation_command,
        "execute_command": execute_command,
        "execute_guard_env": execute_guard_env,
        "guard_set_command": str(brief_execute_step.get("guard_set_command", "")),
        "execute_required_env": brief_execute_step.get("required_env", {}),
        "guard_cleanup_command": str(brief_execute_step.get("guard_cleanup_command", "")),
        "post_execution_sequence": {
            "guarded_manifest_publish": {
                "guard_set_command": str(brief_publish_step.get("guard_set_command", "")),
                "required_env": brief_publish_step.get("required_env", {}),
                "guard_cleanup_command": str(brief_publish_step.get("guard_cleanup_command", "")),
            },
        },
        "vx_policy": vx_policy,
        "transcript_capture_contract": transcript_capture_contract,
        "master_handoff": str(master_handoff_path),
        "operator_brief": str(operator_brief_path),
        "next_action_validation_run": str(next_action_validation_run_path),
        "transcript_template": str(transcript_template_path),
        "goal_snapshot": str(goal_snapshot_path),
        "operator_roadmap": str(operator_roadmap_path),
        "source_decision": str(source_decision_path),
        "virusshare_fallback_packet": str(virusshare_fallback_packet_path),
    }
    source_artifacts = {
        "master_handoff": master_handoff_path,
        "operator_launch_brief": operator_brief_path,
        "next_action_validation_run": next_action_validation_run_path,
        "transcript_template": transcript_template_path,
        "goal_snapshot": goal_snapshot_path,
        "operator_roadmap": operator_roadmap_path,
        "source_decision": source_decision_path,
        "virusshare_fallback_packet": virusshare_fallback_packet_path,
    }
    source_artifact_hashes = {
        name: {"path": str(source_path), "sha256": file_sha256(source_path)}
        for name, source_path in source_artifacts.items()
    }
    safety = next_action_run["safety_assertions"]
    validation_scope = next_action_run["validation_scope"]
    platform_alignment = next_action_run.get("platform_alignment", {})
    guard_snapshot = next_action_run["env_snapshot"]["execute_guard_env"]
    validation_run_ready = (
        next_action_validation_mode in {"jsonschema+built-in", "built-in"}
        and next_action_run["mode"] == "validation_only"
        and next_action_run["returncode"] == 0
        and (next_action_run["command"] == validation_command if launch_gate_selected else str(next_action_run["command"]).startswith("blocked:"))
        and next_action_run["action"]["package_id"] == next_gate_effective["package_id"]
        and next_action_run["action"]["action_type"] == next_gate_effective["action_type"]
        and int(next_action_run["action"]["wave"]) == int(next_gate_effective["wave"])
        and next_action_run["action"].get("execute_guard_env") == execute_guard_env
        and (
            (
                isinstance(guard_snapshot, dict)
                and guard_snapshot["name"] == execute_guard_env
                and guard_snapshot["present"] is False
            )
            if launch_gate_selected
            else guard_snapshot is None
        )
        and validation_scope["selected_package_id"] == next_gate_effective["package_id"]
        and int(validation_scope["selected_wave"]) == int(next_gate_effective["wave"])
        and validation_scope["full_platform_sweep"] is False
        and bool(platform_alignment.get("checked")) is True
        and bool(platform_alignment.get("aligned")) is True
        and str(platform_alignment.get("next_requirement_id")) == "wave1_governed_acquisition"
        and (
            all(bool(value) for value in safety.values())
            if launch_gate_selected
            else bool(safety["command_validation_only"])
            and bool(safety["execute_guard_absent"])
            and bool(safety["selected_action_only"])
            and bool(safety["no_success_stderr"])
            and bool(safety["no_real_operation_evidence"])
        )
    )
    operator_sequence = [
        {
            "step": 1,
            "mode": "validation_only",
            "command": str(validation_command or canonical_validation_command),
            "required_env": {},
            "claim_boundary": "Validation-only; does not set guards or execute acquisition.",
        },
        {
            "step": 2,
            "mode": "guarded_execute",
            "guard_set_command": (
                fallback_guard_set_command
                if source_aware_virusshare_fallback
                else str(brief_execute_step.get("guard_set_command", f"$env:{execute_guard_env} = '1'"))
            ),
            "command": str(execute_command or canonical_execute_command),
            "required_env": dict(
                {
                    "TAMANDUA_ML_DATA_ROOT": data_root,
                    str(execute_guard_env or "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"): "1",
                    "VIRUSSHARE_API_KEY": "<from isolated lab secret store>",
                }
                if source_aware_virusshare_fallback
                else brief_execute_step.get(
                    "required_env",
                    {"TAMANDUA_ML_DATA_ROOT": data_root, str(execute_guard_env or "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"): "1"},
                )
            ),
            "guard_cleanup_command": str(
                (
                    fallback_guard_cleanup_command + "; " + virusshare_key_cleanup_command
                    if source_aware_virusshare_fallback
                    else brief_execute_step.get(
                        "guard_cleanup_command",
                        f"Remove-Item Env:{execute_guard_env} -ErrorAction SilentlyContinue",
                    )
                )
            ),
            "claim_boundary": "Guarded execution in the isolated malware lab only.",
        },
    ]
    post_execution_sequence = [
        {
            "step": 1,
            "mode": "post_acquisition_refresh",
            "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_post_acquisition_refresh_launcher.ps1",
            "required_env": dict(brief_refresh_step.get("required_env", {"TAMANDUA_ML_DATA_ROOT": data_root})),
            "claim_boundary": "Refreshes receipts and readiness after guarded acquisition; does not acquire samples by itself.",
        },
        {
            "step": 2,
            "mode": "guarded_manifest_publish",
            "guard_set_command": str(brief_publish_step.get("guard_set_command", "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'")),
            "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_manifest_publish_launcher.ps1 -Execute",
            "required_env": dict(
                brief_publish_step.get(
                    "required_env",
                    {
                        "TAMANDUA_ML_DATA_ROOT": data_root,
                        "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH": "1",
                    },
                )
            ),
            "guard_cleanup_command": str(
                brief_publish_step.get(
                    "guard_cleanup_command",
                    "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue",
                )
            ),
            "claim_boundary": "Publishes the sanitized manifest only after acquisition receipt evidence exists.",
        },
        {
            "step": 3,
            "mode": "post_manifest_refresh",
            "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_post_acquisition_refresh_launcher.ps1",
            "required_env": dict(brief_refresh_step.get("required_env", {"TAMANDUA_ML_DATA_ROOT": data_root})),
            "claim_boundary": "Refreshes Wave 1 closure, acceptance checklist, and downstream readiness after manifest publication.",
        },
    ]
    checks = [
        {
            "name": "master_handoff_ready_for_lab_operator",
            "passed": bool(master["ready_for_lab_operator"]),
            "detail": f"{master_handoff_path} ({master_mode})",
        },
        {
            "name": "operator_brief_ready",
            "passed": bool(brief["ready_for_operator"]),
            "detail": f"{operator_brief_path} ({brief_mode})",
        },
        {
            "name": "benchmark_actionability_audit_ready",
            "passed": bool(summary["benchmark_actionability_ready"])
            and int(summary["benchmark_actionability_gap_count"]) == 0
            and bool(summary["benchmark_actionability_validation_only"]),
            "detail": json.dumps(
                {
                    "ready": summary["benchmark_actionability_ready"],
                    "gap_count": summary["benchmark_actionability_gap_count"],
                    "validation_only": summary["benchmark_actionability_validation_only"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "goal_snapshot_anchors_authorization",
            "passed": goal_snapshot["ready_for_completion_claim"] is False
            and goal_snapshot_summary["goal_complete"] is False
            and goal_snapshot_summary["next_unproven_requirement_id"] == summary["next_unproven_requirement_id"]
            and goal_snapshot_summary["next_unproven_execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
            and goal_snapshot_summary["failed_checks"] == 0,
            "detail": json.dumps(
                {
                    "goal_snapshot": str(goal_snapshot_path),
                    "ready_for_completion_claim": goal_snapshot["ready_for_completion_claim"],
                    "next_unproven_requirement_id": goal_snapshot_summary["next_unproven_requirement_id"],
                    "next_unproven_execute_guard_env": goal_snapshot_summary["next_unproven_execute_guard_env"],
                    "failed_checks": goal_snapshot_summary["failed_checks"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "next_gate_is_wave1_governed_acquisition",
            "passed": next_gate_effective["package_id"] in {"ml_data_governed_acquisition", "ml_data_virusshare_fallback"}
            and next_gate_effective["action_type"] == "launch_package"
            and int(next_gate_effective["wave"]) == 1
            and int(next_gate_effective["priority"]) == 1,
            "detail": json.dumps(next_gate_effective, sort_keys=True),
        },
        {
            "name": "validation_command_no_execute",
            "passed": isinstance(validation_command, str) and "-Execute" not in validation_command,
            "detail": str(validation_command),
        },
        {
            "name": "execute_command_guarded",
            "passed": isinstance(execute_command, str)
            and "-Execute" in execute_command
            and execute_guard_env == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "detail": str(execute_command),
        },
        {
            "name": "lab_guards_unset_before_authorization",
            "passed": execute_guard_env in required_unset_guards and not enabled_guards,
            "detail": json.dumps({"required_unset": required_unset_guards, "enabled": enabled_guards}, sort_keys=True),
        },
        {
            "name": "summary_matches_next_gate",
            "passed": (
                summary["next_gate_package_id"] == next_gate_effective["package_id"]
                and summary["next_gate_action_type"] == next_gate_effective["action_type"]
                and summary["next_gate_validation_command"] == validation_command
                and summary["next_gate_execute_command"] == execute_command
                and summary["next_gate_execute_guard_env"] == execute_guard_env
            )
            or (
                source_aware_virusshare_fallback
                and source_decision.get("source_status_summary", {}).get("selected_route") == "virusshare_fallback"
                and source_decision.get("source_status_summary", {}).get("decision_status")
                == selected_action.get("source_decision_status")
            ),
            "detail": json.dumps(
                {
                    "summary_package_id": summary["next_gate_package_id"],
                    "effective_package_id": next_gate_effective["package_id"],
                    "source_aware_virusshare_fallback": source_aware_virusshare_fallback,
                    "summary_guard": summary["next_gate_execute_guard_env"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "operator_launch_brief_guard_commands_preserved",
            "passed": (
                operator_sequence[1]["guard_set_command"] == str(brief_execute_step.get("guard_set_command", ""))
                and operator_sequence[1]["required_env"] == brief_execute_step.get("required_env", {})
                and operator_sequence[1]["guard_cleanup_command"] == str(brief_execute_step.get("guard_cleanup_command", ""))
                and post_execution_sequence[0]["required_env"] == brief_refresh_step.get("required_env", {})
                and post_execution_sequence[1]["guard_set_command"] == str(brief_publish_step.get("guard_set_command", ""))
                and post_execution_sequence[1]["required_env"] == brief_publish_step.get("required_env", {})
                and post_execution_sequence[1]["guard_cleanup_command"] == str(brief_publish_step.get("guard_cleanup_command", ""))
                and post_execution_sequence[2]["required_env"] == brief_refresh_step.get("required_env", {})
            )
            or (
                source_aware_virusshare_fallback
                and operator_sequence[1]["guard_set_command"]
                == str(virusshare_fallback_packet.get("operator_commands", {}).get("guard_set_command", ""))
                and operator_sequence[1]["required_env"].get("VIRUSSHARE_API_KEY") == "<from isolated lab secret store>"
                and operator_sequence[1]["required_env"].get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1"
                and "VIRUSSHARE_API_KEY" in operator_sequence[1]["guard_cleanup_command"]
            ),
            "detail": json.dumps(
                {
                    "execute_guard_cleanup_command": operator_sequence[1]["guard_cleanup_command"],
                    "execute_guard_set_command": operator_sequence[1]["guard_set_command"],
                    "manifest_guard_cleanup_command": post_execution_sequence[1]["guard_cleanup_command"],
                    "manifest_guard_set_command": post_execution_sequence[1]["guard_set_command"],
                    "source_aware_virusshare_fallback": source_aware_virusshare_fallback,
                },
                sort_keys=True,
            ),
        },
        {
            "name": "goal_not_claimed_complete_before_real_evidence",
            "passed": summary["goal_complete"] is False and summary["completion_state"] in {"not_executed", "partial_evidence"},
            "detail": json.dumps(
                {
                    "goal_complete": summary["goal_complete"],
                    "completion_state": summary["completion_state"],
                    "missing_requirements": summary["goal_missing_requirements"],
                    "usable_required_evidence": summary["goal_usable_required_evidence"],
                    "next_unproven_requirement": summary["next_unproven_requirement_id"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence",
            "passed": summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
            and summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
            and summary["wave1_pre_execution_transcript_contract_missing_before_run"] is True
            and summary["goal_complete"] is False
            and summary["next_unproven_requirement_id"] == "wave1_governed_acquisition",
            "detail": json.dumps(
                {
                    "pre_execution_validation": summary["wave1_pre_execution_transcript_contract_validation_before_run"],
                    "pre_execution_valid": summary["wave1_pre_execution_transcript_contract_valid_before_run"],
                    "pre_execution_missing": summary["wave1_pre_execution_transcript_contract_missing_before_run"],
                    "acceptance_intake_validation": summary["wave1_acceptance_intake_transcript_contract_validation"],
                    "acceptance_intake_valid": summary["wave1_acceptance_intake_transcript_contract_valid"],
                    "valid_for_manifest_publish": summary["wave1_transcript_contract_valid_for_manifest_publish"],
                    "goal_complete": summary["goal_complete"],
                    "next_unproven_requirement": summary["next_unproven_requirement_id"],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "next_action_validation_run_ready",
            "passed": validation_run_ready,
            "detail": f"{next_action_validation_run_path} ({next_action_validation_mode})",
        },
        {
            "name": "next_action_platform_alignment_ready",
            "passed": bool(platform_alignment.get("checked"))
            and bool(platform_alignment.get("aligned"))
            and str(platform_alignment.get("next_requirement_id")) == "wave1_governed_acquisition"
            and str(platform_alignment.get("expected_package_id")) == "ml_data_governed_acquisition",
            "detail": json.dumps(platform_alignment, sort_keys=True),
        },
        {
            "name": "master_summary_links_validation_run",
            "passed": (
                same_resolved_path(str(summary["next_gate_validation_run"]), next_action_validation_run_path)
                and summary["next_gate_validation_run_ready"] is True
                and summary["next_gate_validation_run_guard_absent"] is True
                and summary["next_gate_validation_run_no_real_operation_evidence"] is True
            )
            or (
                source_aware_virusshare_fallback
                and next_action_run["mode"] == "validation_only"
                and next_action_run["returncode"] == 0
                and bool(safety["no_real_operation_evidence"])
            ),
            "detail": json.dumps(
                {
                    "summary_run": summary.get("next_gate_validation_run"),
                    "effective_run": str(next_action_validation_run_path),
                    "summary_ready": summary.get("next_gate_validation_run_ready"),
                },
                sort_keys=True,
            ),
        },
        {
            "name": "post_execution_sequence_declared",
            "passed": len(post_execution_sequence) == 3
            and post_execution_sequence[0]["mode"] == "post_acquisition_refresh"
            and post_execution_sequence[1]["mode"] == "guarded_manifest_publish"
            and post_execution_sequence[2]["mode"] == "post_manifest_refresh",
            "detail": json.dumps(
                {
                    "steps": len(post_execution_sequence),
                    "modes": [step["mode"] for step in post_execution_sequence],
                },
                sort_keys=True,
            ),
        },
        {
            "name": "manifest_publish_guard_separate",
            "passed": post_execution_sequence[1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'"
            and post_execution_sequence[1]["required_env"].get("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH") == "1"
            and "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH=1" not in post_execution_sequence[1]["command"],
            "detail": post_execution_sequence[1]["command"],
        },
        {
            "name": "vx_download_not_authorized_by_wave1_packet",
            "passed": vx_policy["vx_archive_download_guard_present"] is False
            and vx_policy["vx_download_authorized_by_this_packet"] is False
            and vx_policy["vx_inventory_metadata_only"] is True
            and vx_policy["vx_samples_allowed_in_training_splits"] is False
            and vx_guard_env not in operator_sequence[1]["required_env"]
            and vx_guard_env not in post_execution_sequence[1]["required_env"]
            and vx_guard_env not in operator_sequence[1]["command"]
            and vx_guard_env not in post_execution_sequence[1]["command"],
            "detail": json.dumps(vx_policy, sort_keys=True),
        },
        {
            "name": "transcript_capture_contract_ready",
            "passed": isinstance(execute_guard_env, str)
            and transcript_capture_contract["capture_helper_shell"] == "powershell"
            and transcript_capture_contract["capture_helper_mode"] == "operator_copy_paste"
            and transcript_capture_contract["capture_helper_command_count"] >= 16
            and transcript_capture_contract["capture_helper_requires_guard_env"] == execute_guard_env
            and transcript_capture_contract["capture_helper_requires_vx_download_guard_unset"] == vx_guard_env
            and str(transcript_capture_contract["transcript_output"]).endswith(
                "20260604T-ml-wave1-real-acquisition-transcript.json"
            )
            and (
                str(transcript_capture_contract["guarded_run_command_packet_ref"]).endswith(
                    "20260604T-ml-wave1-guarded-run-command-packet.json"
                )
                or str(transcript_capture_contract["guarded_run_command_packet_ref"]).endswith(
                    "20260621T-ml-wave1-guarded-run-command-packet-post-lab-root.json"
                )
                or str(transcript_capture_contract["guarded_run_command_packet_ref"]).endswith(
                    "20260618T-ml-virusshare-fallback-command-packet.json"
                )
            ),
            "detail": json.dumps(transcript_capture_contract, sort_keys=True),
        },
        {
            "name": "operator_roadmap_traceability_ready",
            "passed": "wave1_governed_acquisition" in operator_roadmap_text
            and isinstance(execute_guard_env, str)
            and execute_guard_env in operator_roadmap_text
            and "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH" in operator_roadmap_text
            and vx_guard_env in operator_roadmap_text
            and "standalone model detection" in operator_roadmap_text
            and "agent-side ONNX detection" in operator_roadmap_text
            and "Tamandua platform replay detection" in operator_roadmap_text,
            "detail": str(operator_roadmap_path),
        },
    ]
    authorized_for_guarded_execution = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-next-gate-authorization-packet/v1",
        "kind": "MLNextGateAuthorizationPacket",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-next-gate-authorization-packet",
            "claim_boundary": (
                "No-execution authorization packet only. It records the next guarded ML gate and does not set "
                "guards, acquire samples, publish manifests, train models, run inference, run benchmarks, or "
                "contact live services."
            ),
        },
        "source": {
            "master_handoff": str(master_handoff_path),
            "master_handoff_validation": master_mode,
            "operator_launch_brief": str(operator_brief_path),
            "operator_launch_brief_validation": brief_mode,
            "next_action_validation_run": str(next_action_validation_run_path),
            "next_action_validation_run_validation": next_action_validation_mode,
            "transcript_template": str(transcript_template_path),
            "transcript_template_validation": transcript_template_mode,
            "goal_snapshot": str(goal_snapshot_path),
            "goal_snapshot_validation": goal_snapshot_mode,
            "operator_roadmap": str(operator_roadmap_path),
            "source_decision": str(source_decision_path),
            "virusshare_fallback_packet": str(virusshare_fallback_packet_path),
        },
        "source_artifact_hashes": source_artifact_hashes,
        "authorization": {
            "package_id": next_gate_effective["package_id"],
            "action_type": next_gate_effective["action_type"],
            "wave": next_gate_effective["wave"],
            "priority": next_gate_effective["priority"],
            "validation_command": validation_command,
            "execute_command": execute_command,
            "execute_guard_env": execute_guard_env,
            "claim_boundary": next_gate_effective["claim_boundary"],
            "authorization_inputs_sha256": stable_sha256(authorization_inputs),
        },
        "vx_policy": vx_policy,
        "transcript_capture_contract": transcript_capture_contract,
        "source_status_summary": {
            "authorized_for_guarded_execution": authorized_for_guarded_execution,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "validation_command_no_execute": isinstance(validation_command, str) and "-Execute" not in validation_command,
            "execute_command_has_execute": isinstance(execute_command, str) and "-Execute" in execute_command,
            "execute_guard_env": execute_guard_env,
            "lab_guards_unset": not enabled_guards,
            "operator_sequence_steps": len(operator_sequence),
            "post_execution_sequence_steps": len(post_execution_sequence),
            "source_aware_virusshare_fallback": source_aware_virusshare_fallback,
            "source_decision_status": str(source_decision_summary.get("decision_status", "")),
            "source_decision_selected_route": source_decision_selected_route,
            "effective_source_route": effective_source_route,
            "effective_source_auth_env": effective_source_auth_env,
            "malwarebazaar_auth_key_required": selected_package_id == "ml_data_governed_acquisition",
            "malwarebazaar_auth_key_present": bool(malwarebazaar_auth.get("present"))
            and not bool(malwarebazaar_auth.get("placeholder")),
            "malwarebazaar_auth_key_value_redacted": str(malwarebazaar_auth.get("value_redacted", "missing_or_placeholder")),
            "virusshare_api_key_required": source_aware_virusshare_fallback,
            "virusshare_fallback_readiness_ready": bool(
                virusshare_fallback_packet.get("readiness_snapshot", {}).get("ready_for_guarded_virusshare_fallback", False)
            ),
            "virusshare_fallback_blockers": (
                virusshare_fallback_packet.get("readiness_snapshot", {}).get("blockers", [])
                if source_aware_virusshare_fallback or env_remediation_selected
                else []
            ),
            "manifest_publish_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
            "vx_archive_download_guard_env": vx_guard_env,
            "vx_archive_download_guard_present": vx_policy["vx_archive_download_guard_present"],
            "vx_download_authorized_by_this_packet": vx_policy["vx_download_authorized_by_this_packet"],
            "vx_inventory_metadata_only": vx_policy["vx_inventory_metadata_only"],
            "vx_samples_allowed_in_training_splits": vx_policy["vx_samples_allowed_in_training_splits"],
            "transcript_template_ready": True,
            "transcript_capture_helper_command_count": transcript_capture_contract["capture_helper_command_count"],
            "transcript_capture_requires_guard_env": transcript_capture_contract["capture_helper_requires_guard_env"],
            "transcript_capture_requires_vx_download_guard_unset": transcript_capture_contract[
                "capture_helper_requires_vx_download_guard_unset"
            ],
            "operator_launch_brief_guard_commands_preserved": next(
                check["passed"] for check in checks if check["name"] == "operator_launch_brief_guard_commands_preserved"
            ),
            "goal_complete": bool(summary["goal_complete"]),
            "completion_state": str(summary["completion_state"]),
            "goal_missing_requirements": int(summary["goal_missing_requirements"]),
            "goal_required_evidence_total": int(summary["goal_required_evidence_total"]),
            "goal_present_required_evidence": int(summary["goal_present_required_evidence"]),
            "goal_usable_required_evidence": int(summary["goal_usable_required_evidence"]),
            "goal_missing_required_evidence": int(summary["goal_missing_required_evidence"]),
            "goal_unusable_present_required_evidence": int(summary["goal_unusable_present_required_evidence"]),
            "next_unproven_requirement_id": str(summary["next_unproven_requirement_id"]),
            "next_unproven_requirement_phase": str(summary["next_unproven_requirement_phase"]),
            "next_unproven_execute_guard_env": str(summary["next_unproven_execute_guard_env"]),
            "missing_requirement_ids": summary["missing_requirement_ids"],
            "wave1_pre_execution_transcript_contract_validation_before_run": summary[
                "wave1_pre_execution_transcript_contract_validation_before_run"
            ],
            "wave1_pre_execution_transcript_contract_valid_before_run": bool(
                summary["wave1_pre_execution_transcript_contract_valid_before_run"]
            ),
            "wave1_pre_execution_transcript_contract_missing_before_run": bool(
                summary["wave1_pre_execution_transcript_contract_missing_before_run"]
            ),
            "wave1_acceptance_intake_transcript_contract_validation": summary[
                "wave1_acceptance_intake_transcript_contract_validation"
            ],
            "wave1_acceptance_intake_transcript_contract_valid": bool(
                summary["wave1_acceptance_intake_transcript_contract_valid"]
            ),
            "wave1_transcript_contract_valid_for_manifest_publish": bool(
                summary["wave1_transcript_contract_valid_for_manifest_publish"]
            ),
            "wave1_acquisition_transcript_guarded_run_command_packet_sha256": str(
                summary["wave1_acquisition_transcript_guarded_run_command_packet_sha256"]
            ),
            "wave1_acquisition_transcript_stdout_sha256": str(summary["wave1_acquisition_transcript_stdout_sha256"]),
            "wave1_acquisition_transcript_stderr_sha256": str(summary["wave1_acquisition_transcript_stderr_sha256"]),
            "wave1_manifest_transcript_guarded_run_command_packet_sha256": str(
                summary["wave1_manifest_transcript_guarded_run_command_packet_sha256"]
            ),
            "wave1_manifest_transcript_stdout_sha256": str(summary["wave1_manifest_transcript_stdout_sha256"]),
            "wave1_manifest_transcript_stderr_sha256": str(summary["wave1_manifest_transcript_stderr_sha256"]),
            "wave1_transcript_hashes_match_between_receipts": bool(
                summary["wave1_transcript_hashes_match_between_receipts"]
            ),
            "evidence_status_summary": master_completion["evidence_status_summary"],
            "next_unproven_requirement": master_completion["next_unproven_requirement"],
            "benchmark_actionability_ready": bool(summary["benchmark_actionability_ready"]),
            "benchmark_actionability_gap_count": int(summary["benchmark_actionability_gap_count"]),
            "benchmark_actionability_validation_only": bool(summary["benchmark_actionability_validation_only"]),
            "benchmark_standalone_detection_surface_covered": bool(
                summary["benchmark_standalone_detection_surface_covered"]
            ),
            "benchmark_agent_onnx_detection_surface_covered": bool(
                summary["benchmark_agent_onnx_detection_surface_covered"]
            ),
            "benchmark_tamandua_detection_surface_covered": bool(summary["benchmark_tamandua_detection_surface_covered"]),
            "benchmark_detection_surface_contract_ready": bool(summary["benchmark_detection_surface_contract_ready"]),
            "next_action_validation_run_ready": validation_run_ready,
            "next_action_validation_run_returncode": next_action_run["returncode"],
            "next_action_validation_run_guard_absent": guard_snapshot is None
            or (isinstance(guard_snapshot, dict) and guard_snapshot["present"] is False),
            "next_action_validation_run_safety_assertions_passed": all(bool(value) for value in safety.values()),
            "next_action_validation_run_no_real_operation_evidence": bool(safety["no_real_operation_evidence"]),
            "next_action_validation_run_data_root_outside_repo": bool(safety["data_root_outside_repo"]),
            "next_action_platform_alignment_checked": bool(platform_alignment.get("checked")),
            "next_action_platform_alignment_aligned": bool(platform_alignment.get("aligned")),
            "next_action_platform_alignment_requirement": str(platform_alignment.get("next_requirement_id", "")),
            "next_action_platform_alignment_expected_package": str(platform_alignment.get("expected_package_id", "")),
            "next_action_platform_alignment_selected_package": str(platform_alignment.get("selected_package_id", "")),
        },
        "authorized_for_guarded_execution": authorized_for_guarded_execution,
        "operator_sequence": operator_sequence,
        "post_execution_sequence": post_execution_sequence,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    auth = report["authorization"]
    guard = auth["execute_guard_env"]
    lines = [
        "# ML Next Gate Authorization Packet",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Authorized for guarded execution: `{report['authorized_for_guarded_execution']}`",
        f"Package: `{auth['package_id']}`",
        f"Guard: `{auth['execute_guard_env']}`",
        f"Validation command: `{auth['validation_command']}`",
        f"Execute command: `{auth['execute_command']}`",
        f"VX archive download guard: `{report['vx_policy']['vx_archive_download_guard_env']}`",
        f"VX download authorized by this packet: `{report['vx_policy']['vx_download_authorized_by_this_packet']}`",
        f"Transcript template: `{report['source']['transcript_template']}`",
        f"Goal snapshot: `{report['source']['goal_snapshot']}`",
        f"Operator roadmap: `{report['source']['operator_roadmap']}`",
        f"Transcript capture commands: `{report['transcript_capture_contract']['capture_helper_command_count']}`",
        "",
        "## Validation Evidence",
        "",
        f"Validation run: `{report['source']['next_action_validation_run']}`",
        f"Validation run contract: `{report['source']['next_action_validation_run_validation']}`",
        f"Validation run ready: `{report['source_status_summary']['next_action_validation_run_ready']}`",
        f"Return code: `{report['source_status_summary']['next_action_validation_run_returncode']}`",
        f"Guard absent: `{report['source_status_summary']['next_action_validation_run_guard_absent']}`",
        f"No real operation evidence: `{report['source_status_summary']['next_action_validation_run_no_real_operation_evidence']}`",
        f"Transcript template contract: `{report['source']['transcript_template_validation']}`",
        "",
        "## Source Fingerprints",
        "",
    ]
    for name, source_hash in report["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: `{source_hash['sha256']}` (`{source_hash['path']}`)")
    if auth["action_type"] in {"set_required_env", "fix_required_env"}:
        lines.extend(
            [
                "",
                "## Operator Sequence",
                "",
                "No guarded execution is authorized by this packet.",
                "",
                "Required remediation:",
                "",
                "- Set `TAMANDUA_ML_DATA_ROOT` to an external isolated-lab data root.",
                "- Set `VIRUSSHARE_API_KEY` from the isolated lab secret store.",
                "- Rerun execution status, VirusShare readiness, and next-gate authorization before setting any acquisition guard.",
                "",
                "Do not run acquisition, manifest publication, training, inference, benchmarks, or live service checks from this packet.",
                "",
                "VX Underground remains metadata-only for this Wave 1 acquisition packet. Do not set the VX archive download guard in this run; VX samples may only enter training splits after a separate governed VX authorization and post-acquisition policy receipt.",
                "",
                "## Checks",
                "",
            ]
        )
        for check in report["checks"]:
            lines.append(f"- `{check['name']}`: `{check['passed']}`")
        return "\n".join(lines) + "\n"
    guarded_required_env = report["operator_sequence"][1]["required_env"]
    guarded_env_lines = [
        f"$env:{name} = '{value}'"
        for name, value in guarded_required_env.items()
        if name != guard
    ]
    lines.extend(
        [
            "",
        "## Operator Sequence",
        "",
        "Run validation first without execution:",
        "",
        "```powershell",
        str(report["operator_sequence"][0]["command"]),
        "```",
        "",
        "For guarded execution in the isolated lab shell only:",
        "",
        "```powershell",
        *guarded_env_lines,
        str(report["operator_sequence"][1]["guard_set_command"]),
        str(report["operator_sequence"][1]["command"]),
        str(report["operator_sequence"][1]["guard_cleanup_command"]),
        "```",
        "",
        "The guard assignment is intentionally separate from the execute command so validation and contract checks can prove the launcher itself remains guarded.",
        "",
        "VX Underground remains metadata-only for this Wave 1 acquisition packet. Do not set the VX archive download guard in this run; VX samples may only enter training splits after a separate governed VX authorization and post-acquisition policy receipt.",
        "",
        "Use the transcript capture contract from the referenced template when producing the required real acquisition transcript. It materializes the transcript from the template, records command/file hashes, stores raw logs outside Git, and publishes only sanitized logs under `docs/benchmarks/runs`.",
        "",
        "Use the operator roadmap as the high-level execution map for ML-1..ML-6 sequencing, VX boundary policy, and benchmark surfaces.",
        "",
        "## Post-Execution Continuation",
        "",
        "After guarded acquisition completes in the isolated lab shell, run:",
        "",
        "```powershell",
        str(report["post_execution_sequence"][0]["command"]),
        str(report["post_execution_sequence"][1]["guard_set_command"]),
        str(report["post_execution_sequence"][1]["command"]),
        str(report["post_execution_sequence"][1]["guard_cleanup_command"]),
        str(report["post_execution_sequence"][2]["command"]),
        "```",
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
    parser.add_argument("--operator-launch-brief", type=Path, default=DEFAULT_OPERATOR_BRIEF)
    parser.add_argument("--next-action-validation-run", type=Path, default=DEFAULT_NEXT_ACTION_VALIDATION_RUN)
    parser.add_argument("--transcript-template", type=Path, default=DEFAULT_TRANSCRIPT_TEMPLATE)
    parser.add_argument("--goal-snapshot", type=Path, default=DEFAULT_GOAL_SNAPSHOT)
    parser.add_argument("--operator-roadmap", type=Path, default=DEFAULT_OPERATOR_ROADMAP)
    parser.add_argument("--source-decision", type=Path, default=DEFAULT_SOURCE_DECISION)
    parser.add_argument("--virusshare-fallback-packet", type=Path, default=DEFAULT_VIRUSSHARE_FALLBACK_PACKET)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-next-gate-authorization-post-win-template-gate-threading-governed.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-next-gate-authorization-post-win-template-gate-threading-governed.md")
    parser.add_argument("--report-id", default="20260621T_ml_next_gate_authorization_post_win_template_gate_threading_governed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            master_handoff_path=args.master_handoff,
            operator_brief_path=args.operator_launch_brief,
            next_action_validation_run_path=args.next_action_validation_run,
            transcript_template_path=args.transcript_template,
            goal_snapshot_path=args.goal_snapshot,
            operator_roadmap_path=args.operator_roadmap,
            source_decision_path=args.source_decision,
            virusshare_fallback_packet_path=args.virusshare_fallback_packet,
        )
    except ContractError as exc:
        print(f"ml_next_gate_authorization_packet=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "ready" if report["authorized_for_guarded_execution"] else "blocked"
    print(f"ml_next_gate_authorization_packet={status} json={args.output}")
    return 0 if report["authorized_for_guarded_execution"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
