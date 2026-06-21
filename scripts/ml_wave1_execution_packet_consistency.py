#!/usr/bin/env python3
"""
Check consistency of the no-execution Wave 1 execution packet.

This probe reads existing Wave 1 contracts and verifies that the final operator
packet still matches the operator brief, go/no-go, execute guard, and
acquisition readiness artifacts. It does not run launchers, acquisition,
publication, training, inference, benchmarks, or live services.
"""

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
    WAVE1_EXECUTE_GUARD_SCHEMA,
    WAVE1_EXECUTION_PACKET_SCHEMA,
    WAVE1_GO_NO_GO_SCHEMA,
    WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
    WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA,
    ContractError,
    validate_acquisition_readiness,
    validate_contract,
    validate_wave1_execute_guard,
    validate_wave1_execution_packet,
    validate_wave1_go_no_go,
    validate_wave1_lab_transcript_template,
    validate_wave1_operator_launch_brief,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.json"
DEFAULT_BRIEF = DEFAULT_RUNS / "20260604T-ml-wave1-operator-launch-brief.json"
DEFAULT_GO_NO_GO = DEFAULT_RUNS / "20260604T-ml-wave1-go-no-go.json"
DEFAULT_EXECUTE_GUARD = DEFAULT_RUNS / "20260604T-ml-wave1-execute-guard-probe.json"
DEFAULT_READINESS = DEFAULT_RUNS / "20260604T-ml-acquisition-readiness.json"
DEFAULT_TRANSCRIPT_TEMPLATE = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.template.json"


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def command_by_mode(brief: dict[str, Any], mode: str) -> dict[str, Any]:
    for step in brief.get("operator_sequence", []):
        if step.get("mode") == mode:
            return step
    return {}


def normalized_operator_sequence(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    sequence: list[dict[str, Any]] = []
    for step in value:
        if isinstance(step, dict):
            sequence.append(
                {
                    "step": step.get("step"),
                    "mode": step.get("mode"),
                    "required_env": dict(step.get("required_env", {}) if isinstance(step.get("required_env", {}), dict) else {}),
                    "command": step.get("command"),
                    "claim_boundary": step.get("claim_boundary"),
                }
            )
    return sequence


EXPECTED_OPERATOR_SEQUENCE_MODES = [
    "prelab_validation",
    "validation_only",
    "execute",
    "post_acquisition_refresh",
    "post_acquisition_publish",
]


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def command_guard_boundary_summary(commands: dict[str, Any]) -> dict[str, Any]:
    validation_modes = ["prelab_validation", "validation_only", "post_acquisition_refresh"]
    guarded_modes = ["execute", "post_acquisition_publish"]
    validation_only_commands = [
        mode
        for mode in validation_modes
        if "-Execute" not in str(commands.get(mode, {}).get("command", ""))
    ]
    guarded_execute_commands = [
        mode
        for mode in guarded_modes
        if "-Execute" in str(commands.get(mode, {}).get("command", ""))
    ]
    execute_env = commands.get("execute", {}).get("required_env", {})
    publish_env = commands.get("post_acquisition_publish", {}).get("required_env", {})
    guarded_env_modes = []
    if isinstance(execute_env, dict) and execute_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1":
        guarded_env_modes.append("execute")
    if isinstance(publish_env, dict) and publish_env.get("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH") == "1":
        guarded_env_modes.append("post_acquisition_publish")
    return {
        "validation_only_command_count": len(validation_only_commands),
        "guarded_execute_command_count": len(guarded_execute_commands),
        "guarded_required_env_count": len(guarded_env_modes),
        "command_guard_boundary_preserved": (
            len(validation_only_commands) == 3
            and len(guarded_execute_commands) == 2
            and len(guarded_env_modes) == 2
        ),
    }


def build_report(
    *,
    report_id: str,
    packet_path: Path,
    brief_path: Path,
    go_no_go_path: Path,
    execute_guard_path: Path,
    readiness_path: Path,
    transcript_template_path: Path = DEFAULT_TRANSCRIPT_TEMPLATE,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    resolved_transcript_template_path = transcript_template_path.resolve()
    source_validations = {
        "wave1_execution_packet_validation": "failed",
        "wave1_operator_launch_brief_validation": "failed",
        "wave1_go_no_go_validation": "failed",
        "wave1_execute_guard_validation": "failed",
        "acquisition_readiness_validation": "failed",
        "lab_transcript_template_validation": "failed",
    }

    try:
        packet_mode = validate_contract(packet_path, WAVE1_EXECUTION_PACKET_SCHEMA, validate_wave1_execution_packet)
        packet = load_json(packet_path)
        source_validations["wave1_execution_packet_validation"] = packet_mode
        add_check(checks, "wave1_execution_packet_valid", True, f"{packet_path} ({packet_mode})")
    except (ContractError, OSError, ValueError) as exc:
        packet = {"configuration": {}, "commands": {}, "source": {}, "safe_to_hand_to_operator": False}
        blockers.append("wave1_execution_packet_invalid")
        add_check(checks, "wave1_execution_packet_valid", False, str(exc))

    try:
        brief_mode = validate_contract(brief_path, WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA, validate_wave1_operator_launch_brief)
        brief = load_json(brief_path)
        source_validations["wave1_operator_launch_brief_validation"] = brief_mode
        add_check(checks, "wave1_operator_launch_brief_valid", True, f"{brief_path} ({brief_mode})")
    except (ContractError, OSError, ValueError) as exc:
        brief = {"configuration": {}, "operator_sequence": [], "ready_for_operator": False}
        blockers.append("wave1_operator_launch_brief_invalid")
        add_check(checks, "wave1_operator_launch_brief_valid", False, str(exc))

    try:
        go_no_go_mode = validate_contract(go_no_go_path, WAVE1_GO_NO_GO_SCHEMA, validate_wave1_go_no_go)
        go_no_go = load_json(go_no_go_path)
        source_validations["wave1_go_no_go_validation"] = go_no_go_mode
        add_check(checks, "wave1_go_no_go_valid", True, f"{go_no_go_path} ({go_no_go_mode})")
    except (ContractError, OSError, ValueError) as exc:
        go_no_go = {"configuration": {}, "go_for_guarded_real_acquisition": False}
        blockers.append("wave1_go_no_go_invalid")
        add_check(checks, "wave1_go_no_go_valid", False, str(exc))

    try:
        guard_mode = validate_contract(execute_guard_path, WAVE1_EXECUTE_GUARD_SCHEMA, validate_wave1_execute_guard)
        guard = load_json(execute_guard_path)
        source_validations["wave1_execute_guard_validation"] = guard_mode
        add_check(checks, "wave1_execute_guard_valid", True, f"{execute_guard_path} ({guard_mode})")
    except (ContractError, OSError, ValueError) as exc:
        guard = {"configuration": {}, "passed": False}
        blockers.append("wave1_execute_guard_invalid")
        add_check(checks, "wave1_execute_guard_valid", False, str(exc))

    try:
        readiness_mode = validate_contract(readiness_path, ACQUISITION_READINESS_SCHEMA, validate_acquisition_readiness)
        readiness = load_json(readiness_path)
        source_validations["acquisition_readiness_validation"] = readiness_mode
        add_check(checks, "acquisition_readiness_valid", True, f"{readiness_path} ({readiness_mode})")
    except (ContractError, OSError, ValueError) as exc:
        readiness = {"configuration": {}, "passed": False}
        blockers.append("acquisition_readiness_invalid")
        add_check(checks, "acquisition_readiness_valid", False, str(exc))

    try:
        template_mode = validate_contract(
            transcript_template_path,
            WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
            validate_wave1_lab_transcript_template,
        )
        transcript_template = load_json(transcript_template_path)
        source_validations["lab_transcript_template_validation"] = template_mode
        add_check(checks, "lab_transcript_template_valid", True, f"{transcript_template_path} ({template_mode})")
    except (ContractError, OSError, ValueError) as exc:
        transcript_template = {"template": {}}
        blockers.append("lab_transcript_template_invalid")
        add_check(checks, "lab_transcript_template_valid", False, str(exc))

    command_mismatches: list[str] = []
    for mode in ["prelab_validation", "validation_only", "execute", "post_acquisition_refresh", "post_acquisition_publish"]:
        packet_command = packet.get("commands", {}).get(mode, {})
        brief_command = command_by_mode(brief, mode)
        for field in ["command", "claim_boundary"]:
            if packet_command.get(field) != brief_command.get(field):
                command_mismatches.append(f"{mode}:{field}")
        if mode != "validation_only" and packet_command.get("required_env") != brief_command.get("required_env"):
            command_mismatches.append(f"{mode}:required_env")
    add_check(checks, "packet_commands_match_operator_brief", not command_mismatches, ", ".join(command_mismatches))
    if command_mismatches:
        blockers.append("packet_command_mismatch")

    packet_source_summary = packet.get("source", {}).get("source_operator_launch_brief_summary", {})
    inherited_goal_snapshot = {
        "goal_complete": bool(packet_source_summary.get("goal_complete", False)),
        "next_unproven_requirement_id": str(packet_source_summary.get("next_unproven_requirement_id", "")),
    }
    brief_source_summary = brief.get("source_status_summary", {})
    packet_modes = [
        str(mode)
        for mode in packet_source_summary.get("operator_sequence_modes", [])
        if mode is not None
    ]
    packet_command_hash_payload = {
        str(mode): str(packet.get("commands", {}).get(str(mode), {}).get("command", ""))
        for mode in packet_modes
    }
    hash_mismatches: list[str] = []
    if packet_source_summary.get("operator_sequence_modes_sha256") != brief_source_summary.get("operator_sequence_modes_sha256"):
        hash_mismatches.append("operator_sequence_modes_sha256:packet_vs_brief")
    if packet_source_summary.get("operator_sequence_modes_sha256") != stable_sha256(packet_modes):
        hash_mismatches.append("operator_sequence_modes_sha256:packet_vs_recomputed")
    if packet_source_summary.get("operator_commands_by_mode_sha256") != brief_source_summary.get("operator_commands_by_mode_sha256"):
        hash_mismatches.append("operator_commands_by_mode_sha256:packet_vs_brief")
    if packet_source_summary.get("operator_commands_by_mode_sha256") != stable_sha256(packet_command_hash_payload):
        hash_mismatches.append("operator_commands_by_mode_sha256:packet_vs_recomputed")
    add_check(checks, "packet_operator_hashes_match_sources", not hash_mismatches, ", ".join(hash_mismatches))
    if hash_mismatches:
        blockers.append("packet_operator_hash_mismatch")

    brief_operator_sequence = normalized_operator_sequence(brief.get("operator_sequence", []))
    packet_operator_sequence = normalized_operator_sequence(packet.get("operator_sequence", []))
    packet_top_level_operator_modes = [
        str(step.get("mode"))
        for step in packet_operator_sequence
        if step.get("mode") is not None
    ]
    execution_packet_operator_sequence_preserved = packet_operator_sequence == brief_operator_sequence
    add_check(
        checks,
        "execution_packet_operator_sequence_preserved",
        execution_packet_operator_sequence_preserved,
        (
            f"packet_modes={packet_top_level_operator_modes} "
            f"brief_modes={[str(step.get('mode')) for step in brief_operator_sequence if step.get('mode') is not None]}"
        ),
    )
    if not execution_packet_operator_sequence_preserved:
        blockers.append("execution_packet_operator_sequence_mismatch")

    authorized_mismatches: list[str] = []
    packet_authorized = packet.get("authorized_acquisition", {})
    if not isinstance(packet_authorized, dict):
        packet_authorized = {}
    template_body = transcript_template.get("template", {})
    if not isinstance(template_body, dict):
        template_body = {}
    authorized_command = str(packet_authorized.get("acquisition_command", ""))
    template_command = str(template_body.get("acquisition_command", ""))
    expected_authorized_sha256 = hashlib.sha256(authorized_command.encode("utf-8")).hexdigest()
    if str(packet_authorized.get("transcript_template", "")) != str(resolved_transcript_template_path):
        authorized_mismatches.append("transcript_template")
    if authorized_command != template_command:
        authorized_mismatches.append("acquisition_command")
    if str(packet_authorized.get("acquisition_command_sha256", "")) != expected_authorized_sha256:
        authorized_mismatches.append("acquisition_command_sha256:packet_vs_recomputed")
    if template_command and str(packet_authorized.get("acquisition_command_sha256", "")) != hashlib.sha256(
        template_command.encode("utf-8")
    ).hexdigest():
        authorized_mismatches.append("acquisition_command_sha256:packet_vs_template")
    add_check(
        checks,
        "packet_authorized_acquisition_matches_transcript_template",
        not authorized_mismatches,
        ", ".join(authorized_mismatches),
    )
    if authorized_mismatches:
        blockers.append("packet_authorized_acquisition_mismatch")

    next_action_mismatches: list[str] = []
    next_action_fields = [
        "next_action_run_validated",
        "next_action_run_mode",
        "next_action_run_returncode",
        "next_action_run_package_id",
        "next_action_run_wave",
        "next_action_validation_scope_selected",
        "next_action_safety_assertions",
        "next_action_safety_assertions_passed",
    ]
    for field in next_action_fields:
        if packet_source_summary.get(field) != brief_source_summary.get(field):
            next_action_mismatches.append(field)
    expected_safety = {
        "command_validation_only",
        "execute_guard_absent",
        "selected_action_only",
        "no_success_stderr",
        "no_real_operation_evidence",
        "guarded_command_printed",
        "no_real_acquisition_evidence",
        "guarded_would_run_command_printed",
        "data_root_outside_repo",
    }
    packet_safety = packet_source_summary.get("next_action_safety_assertions", {})
    brief_safety = brief_source_summary.get("next_action_safety_assertions", {})
    if not isinstance(packet_safety, dict) or set(packet_safety) != expected_safety:
        next_action_mismatches.append("next_action_safety_assertions:packet_keys")
    if not isinstance(brief_safety, dict) or set(brief_safety) != expected_safety:
        next_action_mismatches.append("next_action_safety_assertions:brief_keys")
    if packet_source_summary.get("next_action_safety_assertions_passed") is not True:
        next_action_mismatches.append("next_action_safety_assertions_passed:packet_not_true")
    if brief_source_summary.get("next_action_safety_assertions_passed") is not True:
        next_action_mismatches.append("next_action_safety_assertions_passed:brief_not_true")
    add_check(checks, "packet_next_action_safety_matches_operator_brief", not next_action_mismatches, ", ".join(next_action_mismatches))
    if next_action_mismatches:
        blockers.append("packet_next_action_safety_mismatch")

    lab_guard_mismatches: list[str] = []
    lab_guard_fields = [
        "ml_lab_standby_guards_unset",
        "ml_lab_standby_required_unset_guard_env",
        "ml_lab_standby_enabled_guards",
    ]
    for field in lab_guard_fields:
        if packet_source_summary.get(field) != brief_source_summary.get(field):
            lab_guard_mismatches.append(field)
    if packet_source_summary.get("ml_lab_standby_guards_unset") is not True:
        lab_guard_mismatches.append("ml_lab_standby_guards_unset:not_true")
    if packet_source_summary.get("ml_lab_standby_enabled_guards"):
        lab_guard_mismatches.append("ml_lab_standby_enabled_guards:not_empty")
    add_check(
        checks,
        "packet_lab_standby_guard_proof_matches_operator_brief",
        not lab_guard_mismatches,
        ", ".join(lab_guard_mismatches),
    )
    if lab_guard_mismatches:
        blockers.append("packet_lab_standby_guard_proof_mismatch")

    packet_config = packet.get("configuration", {})
    brief_config = brief.get("configuration", {})
    readiness_config = readiness.get("configuration", {})
    guard_config = guard.get("configuration", {})
    go_no_go_config = go_no_go.get("configuration", {})

    path_mismatches: list[str] = []
    for key in ["data_root", "production_manifest", "canonical_dataset_manifest", "launcher"]:
        if packet_config.get(key) != brief_config.get(key):
            path_mismatches.append(f"brief:{key}")
    if packet_config.get("data_root") != readiness_config.get("data_root"):
        path_mismatches.append("readiness:data_root")
    if packet_config.get("production_manifest") != guard_config.get("production_manifest"):
        path_mismatches.append("guard:production_manifest")
    canonical_from_guard = str(guard_config.get("canonical_dataset_manifest", ""))
    if not str(packet_config.get("canonical_dataset_manifest", "")).endswith(canonical_from_guard.replace("\\", "/").split("/")[-1]):
        path_mismatches.append("guard:canonical_dataset_manifest")
    if packet_config.get("canonical_dataset_manifest") != go_no_go_config.get("canonical_dataset_manifest"):
        path_mismatches.append("go_no_go:canonical_dataset_manifest")
    add_check(checks, "packet_paths_match_upstream_artifacts", not path_mismatches, ", ".join(path_mismatches))
    if path_mismatches:
        blockers.append("packet_path_mismatch")

    guard_mismatches: list[str] = []
    execute_env = packet.get("commands", {}).get("execute", {}).get("required_env", {})
    publish_env = packet.get("commands", {}).get("post_acquisition_publish", {}).get("required_env", {})
    if execute_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") != "1":
        guard_mismatches.append("execute:TAMANDUA_ALLOW_ML_REAL_ACQUISITION")
    if execute_env.get("TAMANDUA_ML_DATA_ROOT") != packet_config.get("data_root"):
        guard_mismatches.append("execute:TAMANDUA_ML_DATA_ROOT")
    if publish_env.get("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH") != "1":
        guard_mismatches.append("publish:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH")
    if publish_env.get("TAMANDUA_ML_DATA_ROOT") != packet_config.get("data_root"):
        guard_mismatches.append("publish:TAMANDUA_ML_DATA_ROOT")
    if guard_config.get("guard_env_removed") != "TAMANDUA_ALLOW_ML_REAL_ACQUISITION":
        guard_mismatches.append("guard_probe:guard_env_removed")
    add_check(checks, "packet_guard_env_matches_guard_contracts", not guard_mismatches, ", ".join(guard_mismatches))
    if guard_mismatches:
        blockers.append("packet_guard_mismatch")

    artifact_state_mismatches: list[str] = []
    production_manifest = Path(str(packet_config.get("production_manifest", "")))
    canonical_manifest = Path(str(packet_config.get("canonical_dataset_manifest", "")))
    if production_manifest.exists():
        artifact_state_mismatches.append("production_manifest_exists")
    if canonical_manifest.exists():
        artifact_state_mismatches.append("canonical_dataset_manifest_exists")
    if bool(packet.get("safe_to_hand_to_operator")) != bool(brief.get("ready_for_operator")):
        artifact_state_mismatches.append("packet_safe_vs_operator_ready")
    if packet.get("safe_to_hand_to_operator") and not go_no_go.get("go_for_guarded_real_acquisition"):
        artifact_state_mismatches.append("go_no_go_not_green")
    if packet.get("safe_to_hand_to_operator") and not guard.get("passed"):
        artifact_state_mismatches.append("execute_guard_not_green")
    if packet.get("safe_to_hand_to_operator") and not readiness.get("passed"):
        artifact_state_mismatches.append("acquisition_readiness_not_green")
    add_check(checks, "packet_safe_state_matches_artifact_state", not artifact_state_mismatches, ", ".join(artifact_state_mismatches))
    if artifact_state_mismatches:
        blockers.append("packet_artifact_state_mismatch")

    operator_sequence_modes = [
        str(step.get("mode"))
        for step in brief.get("operator_sequence", [])
        if isinstance(step, dict) and step.get("mode") is not None
    ]
    operator_sequence_exact = operator_sequence_modes == EXPECTED_OPERATOR_SEQUENCE_MODES
    add_check(
        checks,
        "operator_sequence_modes_exact",
        operator_sequence_exact,
        f"actual={operator_sequence_modes} expected={EXPECTED_OPERATOR_SEQUENCE_MODES}",
    )
    if not operator_sequence_exact:
        blockers.append("operator_sequence_modes_mismatch")

    guard_boundary = command_guard_boundary_summary(packet.get("commands", {}))
    command_guard_boundary_preserved = (
        guard_boundary["command_guard_boundary_preserved"] is True
        and packet_source_summary.get("validation_only_command_count")
        == guard_boundary["validation_only_command_count"]
        and packet_source_summary.get("guarded_execute_command_count")
        == guard_boundary["guarded_execute_command_count"]
        and packet_source_summary.get("guarded_required_env_count")
        == guard_boundary["guarded_required_env_count"]
        and packet_source_summary.get("command_guard_boundary_preserved") is True
    )
    add_check(
        checks,
        "packet_command_guard_boundaries_preserved",
        command_guard_boundary_preserved,
        json.dumps(guard_boundary, sort_keys=True),
    )
    if not command_guard_boundary_preserved:
        blockers.append("packet_command_guard_boundary_mismatch")

    consistent = not blockers
    return {
        "api_version": "tamandua.io/ml-wave1-execution-packet-consistency/v1",
        "kind": "MLWave1ExecutionPacketConsistency",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-execution-packet-consistency",
            "claim_boundary": (
                "No-execution Wave 1 execution packet consistency probe only. Does not run launchers, "
                "acquisition, publication, training, inference, benchmarks, or live services."
            ),
        },
        "consistent": consistent,
        "blockers": blockers,
        "source": {
            "wave1_execution_packet": str(packet_path),
            "wave1_execution_packet_validation": source_validations["wave1_execution_packet_validation"],
            "wave1_operator_launch_brief": str(brief_path),
            "wave1_operator_launch_brief_validation": source_validations["wave1_operator_launch_brief_validation"],
            "wave1_go_no_go": str(go_no_go_path),
            "wave1_go_no_go_validation": source_validations["wave1_go_no_go_validation"],
            "wave1_execute_guard": str(execute_guard_path),
            "wave1_execute_guard_validation": source_validations["wave1_execute_guard_validation"],
            "acquisition_readiness": str(readiness_path),
            "acquisition_readiness_validation": source_validations["acquisition_readiness_validation"],
            "lab_transcript_template": str(resolved_transcript_template_path),
            "lab_transcript_template_validation": source_validations["lab_transcript_template_validation"],
            "source_status_summary": {
                "packet_safe_to_operator": bool(packet.get("safe_to_hand_to_operator")),
                "operator_ready": bool(brief.get("ready_for_operator")),
                "go_for_guarded_real_acquisition": bool(go_no_go.get("go_for_guarded_real_acquisition")),
                "execute_guard_passed": bool(guard.get("passed")),
                "acquisition_readiness_passed": bool(readiness.get("passed")),
                "check_count": len(checks),
                "passed_checks": sum(1 for check in checks if check["passed"] is True),
                "failed_checks": sum(1 for check in checks if check["passed"] is not True),
                "blocker_count": len(blockers),
                "blockers": list(blockers),
                "command_mismatch_count": len(command_mismatches),
                "command_mismatch_fields": list(command_mismatches),
                "hash_mismatch_count": len(hash_mismatches),
                "hash_mismatch_fields": list(hash_mismatches),
                "authorized_acquisition_mismatch_count": len(authorized_mismatches),
                "authorized_acquisition_mismatch_fields": list(authorized_mismatches),
                "authorized_acquisition_command_sha256": str(packet_authorized.get("acquisition_command_sha256", "")),
                "next_action_safety_mismatch_count": len(next_action_mismatches),
                "next_action_safety_mismatch_fields": list(next_action_mismatches),
                "next_action_safety_assertions_passed": bool(
                    packet_source_summary.get("next_action_safety_assertions_passed")
                ),
                "next_action_safety_assertions": dict(
                    packet_source_summary.get("next_action_safety_assertions", {})
                    if isinstance(packet_source_summary.get("next_action_safety_assertions", {}), dict)
                    else {}
                ),
                "lab_standby_guard_proof_mismatch_count": len(lab_guard_mismatches),
                "lab_standby_guard_proof_mismatch_fields": list(lab_guard_mismatches),
                "ml_lab_standby_guards_unset": bool(packet_source_summary.get("ml_lab_standby_guards_unset")),
                "ml_lab_standby_enabled_guards": list(packet_source_summary.get("ml_lab_standby_enabled_guards", [])),
                "operator_sequence_modes_sha256": str(packet_source_summary.get("operator_sequence_modes_sha256", "")),
                "operator_commands_by_mode_sha256": str(packet_source_summary.get("operator_commands_by_mode_sha256", "")),
                "execution_packet_operator_sequence_modes": packet_top_level_operator_modes,
                "execution_packet_operator_sequence_step_count": len(packet_top_level_operator_modes),
                "execution_packet_operator_sequence_modes_sha256": stable_sha256(packet_top_level_operator_modes),
                "execution_packet_operator_sequence_preserved": execution_packet_operator_sequence_preserved,
                "path_mismatch_count": len(path_mismatches),
                "path_mismatch_fields": list(path_mismatches),
                "guard_mismatch_count": len(guard_mismatches),
                "guard_mismatch_fields": list(guard_mismatches),
                "artifact_state_mismatch_count": len(artifact_state_mismatches),
                "artifact_state_mismatch_fields": list(artifact_state_mismatches),
                "operator_sequence_modes": operator_sequence_modes,
                "operator_sequence_step_count": len(operator_sequence_modes),
                "operator_sequence_expected_modes": list(EXPECTED_OPERATOR_SEQUENCE_MODES),
                "operator_sequence_exact": operator_sequence_exact,
                **guard_boundary,
                "command_guard_boundary_preserved": command_guard_boundary_preserved,
                **inherited_goal_snapshot,
            },
        },
        "configuration": {
            "wave1_execution_packet": str(packet_path),
            "wave1_operator_launch_brief": str(brief_path),
            "wave1_go_no_go": str(go_no_go_path),
            "wave1_execute_guard": str(execute_guard_path),
            "acquisition_readiness": str(readiness_path),
            "lab_transcript_template": str(resolved_transcript_template_path),
        },
        "summary": {
            "packet_safe_to_operator": bool(packet.get("safe_to_hand_to_operator")),
            "operator_ready": bool(brief.get("ready_for_operator")),
            "go_for_guarded_real_acquisition": bool(go_no_go.get("go_for_guarded_real_acquisition")),
            "execute_guard_passed": bool(guard.get("passed")),
            "acquisition_readiness_passed": bool(readiness.get("passed")),
            "command_mismatches": len(command_mismatches),
            "hash_mismatches": len(hash_mismatches),
            "authorized_acquisition_mismatches": len(authorized_mismatches),
            "next_action_safety_mismatches": len(next_action_mismatches),
            "next_action_safety_assertions_passed": bool(packet_source_summary.get("next_action_safety_assertions_passed")),
            "lab_standby_guard_proof_mismatches": len(lab_guard_mismatches),
            "ml_lab_standby_guards_unset": bool(packet_source_summary.get("ml_lab_standby_guards_unset")),
            "path_mismatches": len(path_mismatches),
            "guard_mismatches": len(guard_mismatches),
            "artifact_state_mismatches": len(artifact_state_mismatches),
            "operator_sequence_steps": len(operator_sequence_modes),
            "validation_only_command_count": guard_boundary["validation_only_command_count"],
            "guarded_execute_command_count": guard_boundary["guarded_execute_command_count"],
            "guarded_required_env_count": guard_boundary["guarded_required_env_count"],
            "command_guard_boundary_preserved": command_guard_boundary_preserved,
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Execution Packet Consistency",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Consistent: `{report['consistent']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Blockers", ""])
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        detail = str(check["detail"])
        suffix = f" - {detail}" if detail else ""
        lines.append(f"- `{check['name']}`: `{check['passed']}`{suffix}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--operator-launch-brief", type=Path, default=DEFAULT_BRIEF)
    parser.add_argument("--go-no-go", type=Path, default=DEFAULT_GO_NO_GO)
    parser.add_argument("--execute-guard", type=Path, default=DEFAULT_EXECUTE_GUARD)
    parser.add_argument("--acquisition-readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--lab-transcript-template", type=Path, default=DEFAULT_TRANSCRIPT_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet-consistency.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet-consistency.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_execution_packet_consistency")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        packet_path=args.packet,
        brief_path=args.operator_launch_brief,
        go_no_go_path=args.go_no_go,
        execute_guard_path=args.execute_guard,
        readiness_path=args.acquisition_readiness,
        transcript_template_path=args.lab_transcript_template,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_wave1_execution_packet_consistency={'pass' if report['consistent'] else 'fail'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
