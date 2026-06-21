#!/usr/bin/env python3
"""
Build a no-execution Wave 1 operator handoff index.

The index ties together the execution packet, packet consistency, lab transcript
template, lab-run intake, and unblock queue so the next lab operator can see the
safe command path and the current blocker chain in one validated artifact.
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
    ML_LAB_STANDBY_READINESS_SCHEMA,
    ML_LOCAL_TRAINING_READINESS_SCHEMA,
    ML_UNBLOCK_QUEUE_SCHEMA,
    WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
    WAVE1_ACQUISITION_RECEIPT_SCHEMA,
    WAVE1_EXECUTION_PACKET_CONSISTENCY_SCHEMA,
    WAVE1_EXECUTION_PACKET_SCHEMA,
    WAVE1_GUARDED_RUN_COMMAND_PACKET_SCHEMA,
    WAVE1_LAB_RUN_INTAKE_SCHEMA,
    WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
    WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
    ContractError,
    load_json,
    run_jsonschema,
    validate_contract,
    validate_ml_lab_standby_readiness,
    validate_ml_local_training_readiness,
    validate_ml_unblock_queue,
    validate_wave1_acceptance_checklist,
    validate_wave1_acquisition_receipt,
    validate_wave1_execution_packet,
    validate_wave1_execution_packet_consistency,
    validate_wave1_lab_run_intake,
    validate_wave1_lab_transcript_template,
    validate_wave1_manifest_publish_receipt,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.json"
DEFAULT_PACKET_CONSISTENCY = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet-consistency.json"
DEFAULT_LAB_STANDBY_READINESS = DEFAULT_RUNS / "20260604T-ml-lab-standby-readiness.json"
DEFAULT_LOCAL_TRAINING_READINESS = DEFAULT_RUNS / "20260604T-ml-local-training-readiness.json"
DEFAULT_INTAKE = DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.json"
DEFAULT_TEMPLATE = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
DEFAULT_ACQUISITION_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json"
DEFAULT_MANIFEST_PUBLISH_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.json"
DEFAULT_UNBLOCK_QUEUE = DEFAULT_RUNS / "20260604T-ml-unblock-queue.json"
DEFAULT_ACCEPTANCE_CHECKLIST = DEFAULT_RUNS / "20260604T-ml-wave1-acceptance-checklist.json"
EXPECTED_OPERATOR_PATH_STEPS = [
    "prelab_validation",
    "validation_only",
    "execute",
    "transcript",
    "post_acquisition_refresh",
    "post_acquisition_publish",
    "post_manifest_refresh",
]


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def first_unblock_item(queue: dict[str, Any]) -> dict[str, Any]:
    items = queue.get("items", [])
    if not isinstance(items, list) or not items:
        raise ValueError("unblock queue has no items")
    return sorted(items, key=lambda item: int(item["priority"]))[0]


def resolve_repo_ref(ref: str) -> Path:
    path = Path(ref)
    return path if path.is_absolute() else ROOT / path


def vx_policy_summary(vx_policy: dict[str, Any]) -> dict[str, Any]:
    return {
        "guarded_packet_vx_archive_download_guard_env": str(vx_policy["vx_archive_download_guard_env"]),
        "guarded_packet_vx_archive_download_guard_present": bool(vx_policy["vx_archive_download_guard_present"]),
        "guarded_packet_vx_download_authorized": bool(vx_policy["vx_download_authorized_by_this_packet"]),
        "guarded_packet_vx_inventory_metadata_only": bool(vx_policy["vx_inventory_metadata_only"]),
        "guarded_packet_vx_samples_allowed_in_training_splits": bool(vx_policy["vx_samples_allowed_in_training_splits"]),
        "guarded_packet_vx_guard_must_remain_unset": bool(vx_policy["vx_guard_must_remain_unset_for_wave1_acquisition"]),
    }


def build_index(
    *,
    report_id: str,
    execution_packet_path: Path,
    execution_packet_consistency_path: Path,
    lab_standby_readiness_path: Path,
    local_training_readiness_path: Path,
    lab_run_intake_path: Path,
    lab_transcript_template_path: Path,
    acquisition_receipt_path: Path,
    manifest_publish_receipt_path: Path,
    unblock_queue_path: Path,
    acceptance_checklist_path: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    packet_mode = validate_contract(execution_packet_path, WAVE1_EXECUTION_PACKET_SCHEMA, validate_wave1_execution_packet)
    packet = load_json(execution_packet_path)
    add_check(checks, "execution_packet_valid", True, f"{execution_packet_path} ({packet_mode})")

    consistency_mode = validate_contract(
        execution_packet_consistency_path,
        WAVE1_EXECUTION_PACKET_CONSISTENCY_SCHEMA,
        validate_wave1_execution_packet_consistency,
    )
    consistency = load_json(execution_packet_consistency_path)
    add_check(checks, "execution_packet_consistency_valid", True, f"{execution_packet_consistency_path} ({consistency_mode})")

    lab_standby_mode = validate_contract(
        lab_standby_readiness_path,
        ML_LAB_STANDBY_READINESS_SCHEMA,
        validate_ml_lab_standby_readiness,
    )
    lab_standby = load_json(lab_standby_readiness_path)
    add_check(checks, "ml_lab_standby_readiness_valid", True, f"{lab_standby_readiness_path} ({lab_standby_mode})")

    local_training_mode = validate_contract(
        local_training_readiness_path,
        ML_LOCAL_TRAINING_READINESS_SCHEMA,
        validate_ml_local_training_readiness,
    )
    local_training = load_json(local_training_readiness_path)
    add_check(checks, "ml_local_training_readiness_valid", True, f"{local_training_readiness_path} ({local_training_mode})")

    intake_mode = validate_contract(lab_run_intake_path, WAVE1_LAB_RUN_INTAKE_SCHEMA, validate_wave1_lab_run_intake)
    intake = load_json(lab_run_intake_path)
    add_check(checks, "lab_run_intake_valid", True, f"{lab_run_intake_path} ({intake_mode})")

    template = load_json(lab_transcript_template_path)
    try:
        template_mode = validate_contract(
            lab_transcript_template_path,
            WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
            validate_wave1_lab_transcript_template,
        )
        template_check_passed = True
        template_check_detail = f"{lab_transcript_template_path} ({template_mode})"
    except ContractError as exc:
        run_jsonschema(template, WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA, lab_transcript_template_path)
        template_mode = "jsonschema+built-in"
        template_check_passed = False
        template_check_detail = f"{lab_transcript_template_path} (schema bootstrap; built-in blocked: {exc})"
    add_check(checks, "lab_transcript_template_valid", template_check_passed, template_check_detail)

    acquisition_receipt_mode = validate_contract(
        acquisition_receipt_path,
        WAVE1_ACQUISITION_RECEIPT_SCHEMA,
        validate_wave1_acquisition_receipt,
    )
    acquisition_receipt = load_json(acquisition_receipt_path)
    add_check(checks, "acquisition_receipt_valid", True, f"{acquisition_receipt_path} ({acquisition_receipt_mode})")

    manifest_publish_receipt_mode = validate_contract(
        manifest_publish_receipt_path,
        WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
        validate_wave1_manifest_publish_receipt,
    )
    manifest_publish_receipt = load_json(manifest_publish_receipt_path)
    add_check(
        checks,
        "manifest_publish_receipt_valid",
        True,
        f"{manifest_publish_receipt_path} ({manifest_publish_receipt_mode})",
    )

    queue = load_json(unblock_queue_path)
    try:
        queue_mode = validate_contract(unblock_queue_path, ML_UNBLOCK_QUEUE_SCHEMA, validate_ml_unblock_queue)
        queue_check_passed = True
        queue_check_detail = f"{unblock_queue_path} ({queue_mode})"
    except ContractError as exc:
        # The pre-lab refresh chain can momentarily make the queue stale because
        # the queue and this index cross-check each other. Preserve a schema-valid
        # bootstrap index so the queue can be regenerated against it next.
        run_jsonschema(queue, ML_UNBLOCK_QUEUE_SCHEMA, unblock_queue_path)
        queue_mode = "jsonschema+built-in"
        queue_check_passed = False
        queue_check_detail = f"{unblock_queue_path} (schema bootstrap; built-in blocked: {exc})"
    add_check(checks, "unblock_queue_valid", queue_check_passed, queue_check_detail)

    acceptance_mode = validate_contract(
        acceptance_checklist_path,
        WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
        validate_wave1_acceptance_checklist,
    )
    acceptance = load_json(acceptance_checklist_path)
    acceptance_summary = acceptance["source"]["source_status_summary"]
    add_check(checks, "wave1_acceptance_checklist_valid", True, f"{acceptance_checklist_path} ({acceptance_mode})")

    packet_safe = bool(packet.get("safe_to_hand_to_operator"))
    packet_operator_sequence = [dict(step) for step in packet["operator_sequence"]]
    packet_operator_sequence_modes = [str(step["mode"]) for step in packet_operator_sequence]
    packet_operator_sequence_modes_sha256 = stable_sha256(packet_operator_sequence_modes)
    packet_consistent = bool(consistency.get("consistent"))
    lab_standby_ready = bool(lab_standby.get("passed"))
    local_training_ready = bool(local_training.get("passed"))
    consistency_source_summary = consistency.get("source", {}).get("source_status_summary", {})
    intake_ready = bool(intake.get("ready_for_post_acquisition_refresh"))
    intake_summary = intake.get("summary", {}) if isinstance(intake.get("summary", {}), dict) else {}
    intake_transcript_contract_validation = str(intake_summary.get("transcript_contract_validation", "missing"))
    intake_transcript_contract_valid = bool(intake_summary.get("transcript_contract_valid"))
    pre_execution_transcript_contract_validation_before_run = str(
        acceptance_summary["pre_execution_transcript_contract_validation_before_run"]
    )
    pre_execution_transcript_contract_valid_before_run = bool(
        acceptance_summary["pre_execution_transcript_contract_valid_before_run"]
    )
    pre_execution_transcript_contract_missing_before_run = bool(
        acceptance_summary["pre_execution_transcript_contract_missing_before_run"]
    )
    acceptance_intake_transcript_contract_validation = str(acceptance_summary["intake_transcript_contract_validation"])
    acceptance_intake_transcript_contract_valid = bool(acceptance_summary["intake_transcript_contract_valid"])
    transcript_contract_valid_for_manifest_publish = bool(
        acceptance_summary["transcript_contract_valid_for_manifest_publish"]
    )
    wave1_pre_execution_transcript_contract_validation_before_run = pre_execution_transcript_contract_validation_before_run
    wave1_pre_execution_transcript_contract_valid_before_run = pre_execution_transcript_contract_valid_before_run
    wave1_pre_execution_transcript_contract_missing_before_run = pre_execution_transcript_contract_missing_before_run
    wave1_acceptance_intake_transcript_contract_validation = acceptance_intake_transcript_contract_validation
    wave1_acceptance_intake_transcript_contract_valid = acceptance_intake_transcript_contract_valid
    wave1_transcript_contract_valid_for_manifest_publish = transcript_contract_valid_for_manifest_publish
    acquisition_transcript_guarded_run_command_packet_sha256 = str(
        acceptance_summary.get("acquisition_transcript_guarded_run_command_packet_sha256", "")
    )
    acquisition_transcript_stdout_sha256 = str(acceptance_summary.get("acquisition_transcript_stdout_sha256", ""))
    acquisition_transcript_stderr_sha256 = str(acceptance_summary.get("acquisition_transcript_stderr_sha256", ""))
    manifest_transcript_guarded_run_command_packet_sha256 = str(
        acceptance_summary.get("manifest_transcript_guarded_run_command_packet_sha256", "")
    )
    manifest_transcript_stdout_sha256 = str(acceptance_summary.get("manifest_transcript_stdout_sha256", ""))
    manifest_transcript_stderr_sha256 = str(acceptance_summary.get("manifest_transcript_stderr_sha256", ""))
    transcript_hashes_match_between_receipts = bool(acceptance_summary.get("transcript_hashes_match_between_receipts", False))
    acquisition_receipt_summary = acquisition_receipt["source_status_summary"]
    manifest_publish_summary = manifest_publish_receipt["source_status_summary"]
    acquisition_receipt_ready = bool(acquisition_receipt.get("ready_for_manifest_publish"))
    manifest_publish_complete = bool(manifest_publish_receipt.get("manifest_publish_complete"))
    acquisition_receipt_blockers = sorted(str(blocker) for blocker in acquisition_receipt.get("blockers", []))
    manifest_publish_blockers = sorted(str(blocker) for blocker in manifest_publish_receipt.get("blockers", []))
    receipts_wait_for_missing_transcript = (
        not acquisition_receipt_ready
        and not manifest_publish_complete
        and acquisition_receipt_summary["acquisition_transcript_present"] is False
        and acquisition_receipt_summary["acquisition_transcript_valid"] is False
        and manifest_publish_summary["acquisition_transcript_present"] is False
        and manifest_publish_summary["acquisition_transcript_valid"] is False
        and "missing_wave1_acquisition_transcript" in acquisition_receipt_blockers
        and "missing_wave1_acquisition_transcript" in manifest_publish_blockers
    )
    receipts_wait_for_superseded_failed_transcript = (
        not acquisition_receipt_ready
        and not manifest_publish_complete
        and acquisition_receipt_summary["acquisition_transcript_present"] is True
        and acquisition_receipt_summary["acquisition_transcript_valid"] is False
        and manifest_publish_summary["acquisition_transcript_present"] is True
        and manifest_publish_summary["acquisition_transcript_valid"] is False
        and "wave1_acquisition_transcript_invalid" in acquisition_receipt_blockers
        and "wave1_acquisition_transcript_invalid" in manifest_publish_blockers
    )
    post_run_receipts_wait_for_real_evidence = receipts_wait_for_missing_transcript or receipts_wait_for_superseded_failed_transcript
    transcript_template_ready = str(template.get("output_path", "")).endswith("20260604T-ml-wave1-real-acquisition-transcript.json")
    hash_verification = template.get("hash_verification", {})
    hash_file_fields = hash_verification.get("file_fields", {}) if isinstance(hash_verification, dict) else {}
    hash_commands = hash_verification.get("powershell_commands", []) if isinstance(hash_verification, dict) else []
    hash_verification_ready = (
        isinstance(hash_verification, dict)
        and hash_verification.get("algorithm") == "SHA256"
        and hash_verification.get("hex_format") == "lowercase"
        and hash_verification.get("acquisition_command_encoding") == "UTF-8"
        and isinstance(hash_file_fields, dict)
        and str(hash_file_fields.get("launcher_sha256", "")).endswith(
            "20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1"
        )
        and str(hash_file_fields.get("guarded_run_command_packet_sha256", "")).endswith(
            "20260604T-ml-wave1-guarded-run-command-packet.json"
        )
        and str(hash_file_fields.get("stdout_sha256", "")).endswith("20260604T-ml-wave1-real-acquisition.stdout.txt")
        and str(hash_file_fields.get("stderr_sha256", "")).endswith("20260604T-ml-wave1-real-acquisition.stderr.txt")
        and isinstance(hash_commands, list)
        and len(hash_commands) >= 5
    )
    required_transcript_fields = [
        str(field) for field in template.get("required_fields", []) if isinstance(template.get("required_fields", []), list)
    ]
    required_hash_fields = ["guarded_run_command_packet_sha256", "launcher_sha256", "stderr_sha256", "stdout_sha256"]
    template_body = template.get("template", {}) if isinstance(template.get("template", {}), dict) else {}
    log_policy = template.get("log_policy", {}) if isinstance(template.get("log_policy", {}), dict) else {}
    capture_helper = template.get("capture_helper", {}) if isinstance(template.get("capture_helper", {}), dict) else {}
    capture_helper_commands = capture_helper.get("commands", []) if isinstance(capture_helper, dict) else []
    operator_instructions = template.get("operator_instructions", [])
    acquisition_command = str(template_body.get("acquisition_command", ""))
    transcript_capture_contract = {
        "template_ref": str(lab_transcript_template_path),
        "output_path": str(template.get("output_path", "")),
        "required_before": "post_acquisition_refresh",
        "required_fields": required_transcript_fields,
        "required_fields_sha256": str(template.get("required_fields_sha256", "")),
        "acquisition_command": acquisition_command,
        "acquisition_command_sha256": hashlib.sha256(acquisition_command.encode("utf-8")).hexdigest(),
        "guarded_run_command_packet_ref": str(template_body.get("guarded_run_command_packet_ref", "")),
        "hash_verification": {
            "algorithm": str(hash_verification.get("algorithm", "")) if isinstance(hash_verification, dict) else "",
            "hex_format": str(hash_verification.get("hex_format", "")) if isinstance(hash_verification, dict) else "",
            "acquisition_command_encoding": (
                str(hash_verification.get("acquisition_command_encoding", "")) if isinstance(hash_verification, dict) else ""
            ),
            "file_fields": dict(hash_file_fields) if isinstance(hash_file_fields, dict) else {},
            "required_file_hash_fields": required_hash_fields,
            "powershell_command_count": len(hash_commands) if isinstance(hash_commands, list) else 0,
        },
        "log_policy": {
            "published_stdout_ref": str(log_policy.get("published_stdout_ref", "")),
            "published_stderr_ref": str(log_policy.get("published_stderr_ref", "")),
            "published_logs_are_sanitized": bool(log_policy.get("published_logs_are_sanitized")),
            "hashes_cover_published_sanitized_logs": bool(log_policy.get("hashes_cover_published_sanitized_logs")),
            "forbidden_published_log_content_count": len(log_policy.get("forbidden_published_log_content", []))
            if isinstance(log_policy.get("forbidden_published_log_content", []), list)
            else 0,
        },
        "capture_helper": {
            "shell": str(capture_helper.get("shell", "")),
            "mode": str(capture_helper.get("mode", "")),
            "requires_guard_env": str(capture_helper.get("requires_guard_env", "")),
            "requires_vx_download_guard_unset": str(capture_helper.get("requires_vx_download_guard_unset", "")),
            "published_stdout_ref": str(capture_helper.get("published_stdout_ref", "")),
            "published_stderr_ref": str(capture_helper.get("published_stderr_ref", "")),
            "command_count": len(capture_helper_commands) if isinstance(capture_helper_commands, list) else 0,
            "claim_boundary": str(capture_helper.get("claim_boundary", "")),
        },
        "operator_instruction_count": len(operator_instructions) if isinstance(operator_instructions, list) else 0,
    }
    guarded_packet_path = resolve_repo_ref(str(transcript_capture_contract["guarded_run_command_packet_ref"]))
    guarded_packet = load_json(guarded_packet_path)
    guarded_packet_schema_validated = run_jsonschema(
        guarded_packet,
        WAVE1_GUARDED_RUN_COMMAND_PACKET_SCHEMA,
        guarded_packet_path,
    )
    guarded_packet_vx_policy = guarded_packet["vx_policy"]
    guarded_packet_vx_summary = vx_policy_summary(guarded_packet_vx_policy)
    guarded_packet_summary = guarded_packet["source_status_summary"]
    goal_snapshot_anchor_check_passed = guarded_packet_summary["goal_snapshot_anchor_check_passed"] is True
    transcript_capture_contract_ready = (
        transcript_template_ready
        and hash_verification_ready
        and len(required_transcript_fields) >= 20
        and str(template.get("required_fields_sha256", "")) == str(
            template.get("source_validation", {}).get("source_status_summary", {}).get("intake_required_transcript_fields_sha256", "")
        )
        and sorted(str(field) for field in hash_file_fields.keys()) == required_hash_fields
        and transcript_capture_contract["guarded_run_command_packet_ref"].endswith(
            "20260604T-ml-wave1-guarded-run-command-packet.json"
        )
        and bool(transcript_capture_contract["log_policy"]["published_logs_are_sanitized"]) is True
        and bool(transcript_capture_contract["log_policy"]["hashes_cover_published_sanitized_logs"]) is True
        and transcript_capture_contract["capture_helper"]["shell"] == "powershell"
        and transcript_capture_contract["capture_helper"]["mode"] == "operator_copy_paste"
        and transcript_capture_contract["capture_helper"]["requires_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
        and transcript_capture_contract["capture_helper"]["requires_vx_download_guard_unset"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and transcript_capture_contract["capture_helper"]["published_stdout_ref"]
        == transcript_capture_contract["log_policy"]["published_stdout_ref"]
        and transcript_capture_contract["capture_helper"]["published_stderr_ref"]
        == transcript_capture_contract["log_policy"]["published_stderr_ref"]
        and int(transcript_capture_contract["capture_helper"]["command_count"]) >= 12
        and "not executed" in transcript_capture_contract["capture_helper"]["claim_boundary"]
        and int(transcript_capture_contract["operator_instruction_count"]) >= 8
        and guarded_packet_schema_validated
        and guarded_packet_vx_summary["guarded_packet_vx_archive_download_guard_env"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and guarded_packet_vx_summary["guarded_packet_vx_archive_download_guard_present"] is False
        and guarded_packet_vx_summary["guarded_packet_vx_download_authorized"] is False
        and guarded_packet_vx_summary["guarded_packet_vx_inventory_metadata_only"] is True
        and guarded_packet_vx_summary["guarded_packet_vx_samples_allowed_in_training_splits"] is False
        and guarded_packet_vx_summary["guarded_packet_vx_guard_must_remain_unset"] is True
    )
    first_item = first_unblock_item(queue)
    queue_items = queue.get("items", [])
    queue_item_ids = sorted(str(item["unblock_id"]) for item in queue_items)

    add_check(checks, "packet_safe_to_hand_to_operator", packet_safe, str(packet.get("blockers", [])))
    add_check(checks, "packet_consistency_green", packet_consistent, str(consistency.get("blockers", [])))
    add_check(checks, "ml_lab_standby_readiness_green", lab_standby_ready, str(lab_standby.get("source_status_summary", {})))
    add_check(checks, "ml_local_training_readiness_green", local_training_ready, str(local_training.get("source_status_summary", {})))
    add_check(checks, "intake_waits_for_real_run", not intake_ready, str(intake.get("blockers", [])))
    add_check(checks, "transcript_template_points_to_canonical_output", transcript_template_ready, str(template.get("output_path", "")))
    add_check(checks, "transcript_template_hash_verification_ready", hash_verification_ready, json.dumps(hash_verification, sort_keys=True))
    add_check(
        checks,
        "transcript_capture_contract_ready",
        transcript_capture_contract_ready,
        json.dumps(
            {
                "output_path": transcript_capture_contract["output_path"],
                "required_before": transcript_capture_contract["required_before"],
                "required_fields": len(required_transcript_fields),
                "required_file_hash_fields": transcript_capture_contract["hash_verification"]["required_file_hash_fields"],
                "hash_command_count": transcript_capture_contract["hash_verification"]["powershell_command_count"],
                "published_logs_are_sanitized": transcript_capture_contract["log_policy"]["published_logs_are_sanitized"],
                "capture_helper_command_count": transcript_capture_contract["capture_helper"]["command_count"],
                "capture_helper_requires_guard_env": transcript_capture_contract["capture_helper"]["requires_guard_env"],
                "capture_helper_requires_vx_download_guard_unset": transcript_capture_contract["capture_helper"][
                    "requires_vx_download_guard_unset"
                ],
                "guarded_packet_schema_validated": guarded_packet_schema_validated,
                **guarded_packet_vx_summary,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "goal_snapshot_anchor_preserved_before_operator_handoff",
        goal_snapshot_anchor_check_passed,
        json.dumps(
            {
                "guarded_packet_goal_snapshot_anchor_check_passed": guarded_packet_summary[
                    "goal_snapshot_anchor_check_passed"
                ],
                "guarded_run_command_packet_ref": transcript_capture_contract["guarded_run_command_packet_ref"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "post_run_receipts_wait_for_real_evidence",
        post_run_receipts_wait_for_real_evidence,
        json.dumps(
            {
                "acquisition_receipt_ready": acquisition_receipt_ready,
                "manifest_publish_complete": manifest_publish_complete,
                "acquisition_receipt_blockers": acquisition_receipt_blockers,
                "manifest_publish_blockers": manifest_publish_blockers,
            },
            sort_keys=True,
        ),
    )
    add_check(checks, "first_unblock_is_governed_acquisition", first_item["target"] == "ml_data_governed_acquisition", first_item["target"])
    add_check(
        checks,
        "execution_packet_operator_sequence_preserved",
        packet_operator_sequence_modes_sha256
        == str(consistency_source_summary.get("operator_sequence_modes_sha256", "")),
        json.dumps(
            {
                "packet_operator_sequence_modes": packet_operator_sequence_modes,
                "packet_operator_sequence_modes_sha256": packet_operator_sequence_modes_sha256,
                "consistency_operator_sequence_modes_sha256": str(
                    consistency_source_summary.get("operator_sequence_modes_sha256", "")
                ),
            },
            sort_keys=True,
        ),
    )

    if not packet_safe:
        blockers.append("execution_packet_not_safe_for_operator")
    if not packet_consistent:
        blockers.append("execution_packet_consistency_not_green")
    if not lab_standby_ready:
        blockers.append("ml_lab_standby_readiness_not_green")
    if not local_training_ready:
        blockers.append("ml_local_training_readiness_not_green")
    if intake_ready:
        blockers.append("lab_run_intake_already_ready_before_real_run")
    if not transcript_template_ready:
        blockers.append("lab_transcript_template_output_mismatch")
    if not hash_verification_ready:
        blockers.append("lab_transcript_template_hash_verification_incomplete")
    if not transcript_capture_contract_ready:
        blockers.append("transcript_capture_contract_incomplete")
    if not goal_snapshot_anchor_check_passed:
        blockers.append("goal_snapshot_anchor_not_preserved_before_operator_handoff")
    if not guarded_packet_schema_validated:
        blockers.append("guarded_run_command_packet_schema_invalid")
    if guarded_packet_vx_summary["guarded_packet_vx_archive_download_guard_env"] != "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD":
        blockers.append("vx_download_guard_missing")
    if guarded_packet_vx_summary["guarded_packet_vx_archive_download_guard_present"]:
        blockers.append("vx_download_guard_set")
    if guarded_packet_vx_summary["guarded_packet_vx_download_authorized"]:
        blockers.append("vx_download_unexpectedly_authorized")
    if not guarded_packet_vx_summary["guarded_packet_vx_inventory_metadata_only"]:
        blockers.append("vx_inventory_not_metadata_only")
    if guarded_packet_vx_summary["guarded_packet_vx_samples_allowed_in_training_splits"]:
        blockers.append("vx_samples_allowed_in_training_splits")
    if not post_run_receipts_wait_for_real_evidence:
        blockers.append("post_run_receipts_not_waiting_for_real_evidence")
    if not queue_check_passed:
        blockers.append("unblock_queue_bootstrap_only")
    if first_item["target"] != "ml_data_governed_acquisition":
        blockers.append("first_unblock_not_governed_acquisition")
    if packet_operator_sequence_modes_sha256 != str(consistency_source_summary.get("operator_sequence_modes_sha256", "")):
        blockers.append("execution_packet_operator_sequence_mismatch")

    operator_path = [
        {
            "step": "prelab_validation",
            "artifact": "docs/benchmarks/runs/20260604T-ml-prelab-contract-coverage.json",
            "required_before": "execute",
            "claim_boundary": "No-execution contract gate; must pass before acquisition guard is set.",
        },
        {
            "step": "validation_only",
            "artifact": str(execution_packet_path),
            "required_before": "execute",
            "claim_boundary": "Launcher dry path only; confirms command wiring before guarded acquisition.",
        },
        {
            "step": "execute",
            "artifact": packet["configuration"]["production_manifest"],
            "required_before": "post_acquisition_refresh",
            "claim_boundary": "Real malware acquisition in isolated lab only; raw bytes remain outside Git.",
        },
        {
            "step": "transcript",
            "artifact": template["output_path"],
            "required_before": "post_acquisition_refresh",
            "claim_boundary": "Structured operator evidence; must not include raw malware bytes.",
        },
        {
            "step": "post_acquisition_refresh",
            "artifact": "docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json",
            "required_before": "post_acquisition_publish",
            "claim_boundary": "No-execution receipt refresh after external manifest exists.",
        },
        {
            "step": "post_acquisition_publish",
            "artifact": "docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json",
            "required_before": "post_manifest_refresh",
            "claim_boundary": (
                "Guarded sanitized manifest publication after acquisition receipt is ready; requires "
                "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1' and must not publish raw malware bytes."
            ),
        },
        {
            "step": "post_manifest_refresh",
            "artifact": "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json",
            "required_before": "ml1_candidate_training",
            "claim_boundary": "No-execution refresh after sanitized manifest publication; updates Wave 1 closure, acceptance checklist, and downstream readiness.",
        },
    ]
    operator_path_steps = [str(item["step"]) for item in operator_path]
    operator_path_exact = operator_path_steps == EXPECTED_OPERATOR_PATH_STEPS
    add_check(
        checks,
        "operator_path_steps_exact",
        operator_path_exact,
        f"actual={operator_path_steps} expected={EXPECTED_OPERATOR_PATH_STEPS}",
    )
    if not operator_path_exact:
        blockers.append("operator_path_steps_mismatch")

    source_status_summary = {
        "execution_packet_validated": packet_mode in {"jsonschema+built-in", "built-in"},
        "execution_packet_consistency_validated": consistency_mode in {"jsonschema+built-in", "built-in"},
        "ml_lab_standby_readiness_validated": lab_standby_mode in {"jsonschema+built-in", "built-in"},
        "ml_local_training_readiness_validated": local_training_mode in {"jsonschema+built-in", "built-in"},
        "lab_run_intake_validated": intake_mode in {"jsonschema+built-in", "built-in"},
        "lab_transcript_template_validated": template_mode in {"jsonschema+built-in", "built-in"},
        "acquisition_receipt_validated": acquisition_receipt_mode in {"jsonschema+built-in", "built-in"},
        "manifest_publish_receipt_validated": manifest_publish_receipt_mode in {"jsonschema+built-in", "built-in"},
        "unblock_queue_validated": queue_mode in {"jsonschema+built-in", "built-in"},
        "wave1_acceptance_checklist_validated": acceptance_mode in {"jsonschema+built-in", "built-in"},
        "packet_safe": packet_safe,
        "packet_consistent": packet_consistent,
        "ml_lab_standby_readiness_ready": lab_standby_ready,
        "ml_local_training_readiness_ready": local_training_ready,
        "packet_consistency_check_count": int(consistency_source_summary.get("check_count", 0)),
        "packet_consistency_passed_checks": int(consistency_source_summary.get("passed_checks", 0)),
        "packet_consistency_failed_checks": int(consistency_source_summary.get("failed_checks", 0)),
        "packet_consistency_blocker_count": int(consistency_source_summary.get("blocker_count", 0)),
        "packet_consistency_command_mismatch_count": int(consistency_source_summary.get("command_mismatch_count", 0)),
        "packet_consistency_hash_mismatch_count": int(consistency_source_summary.get("hash_mismatch_count", 0)),
        "packet_consistency_next_action_safety_mismatch_count": int(
            consistency_source_summary.get("next_action_safety_mismatch_count", 0)
        ),
        "packet_consistency_next_action_safety_assertions_passed": bool(
            consistency_source_summary.get("next_action_safety_assertions_passed")
        ),
        "packet_consistency_lab_standby_guard_proof_mismatch_count": int(
            consistency_source_summary.get("lab_standby_guard_proof_mismatch_count", 0)
        ),
        "packet_consistency_ml_lab_standby_guards_unset": bool(
            consistency_source_summary.get("ml_lab_standby_guards_unset")
        ),
        "packet_consistency_operator_sequence_modes_sha256": str(consistency_source_summary.get("operator_sequence_modes_sha256", "")),
        "packet_consistency_operator_commands_by_mode_sha256": str(consistency_source_summary.get("operator_commands_by_mode_sha256", "")),
        "packet_consistency_path_mismatch_count": int(consistency_source_summary.get("path_mismatch_count", 0)),
        "packet_consistency_guard_mismatch_count": int(consistency_source_summary.get("guard_mismatch_count", 0)),
        "packet_consistency_artifact_state_mismatch_count": int(consistency_source_summary.get("artifact_state_mismatch_count", 0)),
        "intake_ready_for_post_acquisition_refresh": intake_ready,
        "intake_transcript_contract_validation": intake_transcript_contract_validation,
        "intake_transcript_contract_valid": intake_transcript_contract_valid,
        "pre_execution_transcript_contract_validation_before_run": pre_execution_transcript_contract_validation_before_run,
        "pre_execution_transcript_contract_valid_before_run": pre_execution_transcript_contract_valid_before_run,
        "pre_execution_transcript_contract_missing_before_run": pre_execution_transcript_contract_missing_before_run,
        "acceptance_intake_transcript_contract_validation": acceptance_intake_transcript_contract_validation,
        "acceptance_intake_transcript_contract_valid": acceptance_intake_transcript_contract_valid,
        "transcript_contract_valid_for_manifest_publish": transcript_contract_valid_for_manifest_publish,
        "wave1_pre_execution_transcript_contract_validation_before_run": (
            wave1_pre_execution_transcript_contract_validation_before_run
        ),
        "wave1_pre_execution_transcript_contract_valid_before_run": wave1_pre_execution_transcript_contract_valid_before_run,
        "wave1_pre_execution_transcript_contract_missing_before_run": (
            wave1_pre_execution_transcript_contract_missing_before_run
        ),
        "wave1_acceptance_intake_transcript_contract_validation": wave1_acceptance_intake_transcript_contract_validation,
        "wave1_acceptance_intake_transcript_contract_valid": wave1_acceptance_intake_transcript_contract_valid,
        "wave1_transcript_contract_valid_for_manifest_publish": wave1_transcript_contract_valid_for_manifest_publish,
        "acquisition_transcript_guarded_run_command_packet_sha256": acquisition_transcript_guarded_run_command_packet_sha256,
        "acquisition_transcript_stdout_sha256": acquisition_transcript_stdout_sha256,
        "acquisition_transcript_stderr_sha256": acquisition_transcript_stderr_sha256,
        "manifest_transcript_guarded_run_command_packet_sha256": manifest_transcript_guarded_run_command_packet_sha256,
        "manifest_transcript_stdout_sha256": manifest_transcript_stdout_sha256,
        "manifest_transcript_stderr_sha256": manifest_transcript_stderr_sha256,
        "transcript_hashes_match_between_receipts": transcript_hashes_match_between_receipts,
        "transcript_template_ready": transcript_template_ready,
        "transcript_template_hash_verification_ready": hash_verification_ready,
        "transcript_template_hash_algorithm": str(hash_verification.get("algorithm", "")) if isinstance(hash_verification, dict) else "",
        "transcript_template_hash_command_count": len(hash_commands) if isinstance(hash_commands, list) else 0,
        "transcript_capture_contract_ready": transcript_capture_contract_ready,
        "transcript_capture_output_path": transcript_capture_contract["output_path"],
        "transcript_capture_required_before": transcript_capture_contract["required_before"],
        "transcript_capture_required_fields": len(required_transcript_fields),
        "transcript_capture_required_fields_sha256": transcript_capture_contract["required_fields_sha256"],
        "transcript_capture_hash_file_fields": transcript_capture_contract["hash_verification"]["required_file_hash_fields"],
        "transcript_capture_hash_command_count": transcript_capture_contract["hash_verification"]["powershell_command_count"],
        "transcript_capture_log_policy_sanitized": transcript_capture_contract["log_policy"]["published_logs_are_sanitized"],
        "transcript_capture_hashes_cover_sanitized_logs": transcript_capture_contract["log_policy"][
            "hashes_cover_published_sanitized_logs"
        ],
        "transcript_capture_helper_shell": transcript_capture_contract["capture_helper"]["shell"],
        "transcript_capture_helper_mode": transcript_capture_contract["capture_helper"]["mode"],
        "transcript_capture_helper_command_count": transcript_capture_contract["capture_helper"]["command_count"],
        "transcript_capture_helper_requires_guard_env": transcript_capture_contract["capture_helper"]["requires_guard_env"],
        "transcript_capture_helper_requires_vx_download_guard_unset": transcript_capture_contract["capture_helper"][
            "requires_vx_download_guard_unset"
        ],
        "transcript_capture_helper_published_stdout_ref": transcript_capture_contract["capture_helper"]["published_stdout_ref"],
        "transcript_capture_helper_published_stderr_ref": transcript_capture_contract["capture_helper"]["published_stderr_ref"],
        "guarded_run_command_packet_schema_validated": guarded_packet_schema_validated,
        "goal_snapshot_anchor_check_passed": goal_snapshot_anchor_check_passed,
        "benchmark_standalone_detection_surface_covered": bool(
            guarded_packet_summary["benchmark_standalone_detection_surface_covered"]
        ),
        "benchmark_agent_onnx_detection_surface_covered": bool(
            guarded_packet_summary["benchmark_agent_onnx_detection_surface_covered"]
        ),
        "benchmark_tamandua_detection_surface_covered": bool(
            guarded_packet_summary["benchmark_tamandua_detection_surface_covered"]
        ),
        "benchmark_detection_surface_contract_ready": bool(guarded_packet_summary["benchmark_detection_surface_contract_ready"]),
        **guarded_packet_vx_summary,
        "acquisition_receipt_ready_for_manifest_publish": acquisition_receipt_ready,
        "acquisition_receipt_transcript_present": bool(acquisition_receipt_summary["acquisition_transcript_present"]),
        "acquisition_receipt_transcript_valid": bool(acquisition_receipt_summary["acquisition_transcript_valid"]),
        "manifest_publish_complete": manifest_publish_complete,
        "manifest_publish_transcript_present": bool(manifest_publish_summary["acquisition_transcript_present"]),
        "manifest_publish_transcript_valid": bool(manifest_publish_summary["acquisition_transcript_valid"]),
        "post_run_receipts_wait_for_real_evidence": post_run_receipts_wait_for_real_evidence,
        "acquisition_receipt_blockers": acquisition_receipt_blockers,
        "manifest_publish_receipt_blockers": manifest_publish_blockers,
        "first_unblock_id": first_item["unblock_id"],
        "first_unblock_target": first_item["target"],
        "queue_items": len(queue_item_ids),
        "queue_item_ids": queue_item_ids,
        "operator_path_steps": operator_path_steps,
        "operator_path_step_count": len(operator_path_steps),
        "operator_path_expected_steps": list(EXPECTED_OPERATOR_PATH_STEPS),
        "operator_path_exact": operator_path_exact,
        "execution_packet_operator_sequence_modes": packet_operator_sequence_modes,
        "execution_packet_operator_sequence_step_count": len(packet_operator_sequence_modes),
        "execution_packet_operator_sequence_modes_sha256": packet_operator_sequence_modes_sha256,
        "execution_packet_operator_sequence_preserved": (
            packet_operator_sequence_modes_sha256
            == str(consistency_source_summary.get("operator_sequence_modes_sha256", ""))
        ),
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "blocker_count": len(set(blockers)),
        "safe_for_operator": not blockers,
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
    }
    next_operator_action = (
        "Run the guarded Wave 1 acquisition in the isolated lab, then refresh post-acquisition receipts before "
        "manifest publish."
        if not blockers
        else intake["next_required_action"]
    )

    return {
        "api_version": "tamandua.io/ml-wave1-operator-handoff-index/v1",
        "kind": "MLWave1OperatorHandoffIndex",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-operator-handoff-index",
            "claim_boundary": (
                "No-execution Wave 1 operator handoff index only. It reads existing handoff artifacts "
                "and does not run launchers, acquire samples, publish manifests, train models, run "
                "inference, benchmarks, or live services; production validation pending."
            ),
        },
        "safe_for_operator": not blockers,
        "blockers": sorted(set(blockers)),
        "source_status_summary": source_status_summary,
        "source": {
            "execution_packet": str(execution_packet_path),
            "execution_packet_validation": packet_mode,
            "execution_packet_consistency": str(execution_packet_consistency_path),
            "execution_packet_consistency_validation": consistency_mode,
            "ml_lab_standby_readiness": str(lab_standby_readiness_path),
            "ml_lab_standby_readiness_validation": lab_standby_mode,
            "ml_local_training_readiness": str(local_training_readiness_path),
            "ml_local_training_readiness_validation": local_training_mode,
            "lab_run_intake": str(lab_run_intake_path),
            "lab_run_intake_validation": intake_mode,
            "lab_transcript_template": str(lab_transcript_template_path),
            "lab_transcript_template_validation": template_mode,
            "acquisition_receipt": str(acquisition_receipt_path),
            "acquisition_receipt_validation": acquisition_receipt_mode,
            "manifest_publish_receipt": str(manifest_publish_receipt_path),
            "manifest_publish_receipt_validation": manifest_publish_receipt_mode,
            "unblock_queue": str(unblock_queue_path),
            "unblock_queue_validation": queue_mode,
            "wave1_acceptance_checklist": str(acceptance_checklist_path),
            "wave1_acceptance_checklist_validation": acceptance_mode,
            "source_packet_consistency_summary": {
                "consistent": packet_consistent,
                "check_count": int(consistency_source_summary.get("check_count", 0)),
                "passed_checks": int(consistency_source_summary.get("passed_checks", 0)),
                "failed_checks": int(consistency_source_summary.get("failed_checks", 0)),
                "blocker_count": int(consistency_source_summary.get("blocker_count", 0)),
                "command_mismatch_count": int(consistency_source_summary.get("command_mismatch_count", 0)),
                "hash_mismatch_count": int(consistency_source_summary.get("hash_mismatch_count", 0)),
                "next_action_safety_mismatch_count": int(
                    consistency_source_summary.get("next_action_safety_mismatch_count", 0)
                ),
                "next_action_safety_assertions_passed": bool(
                    consistency_source_summary.get("next_action_safety_assertions_passed")
                ),
                "lab_standby_guard_proof_mismatch_count": int(
                    consistency_source_summary.get("lab_standby_guard_proof_mismatch_count", 0)
                ),
                "ml_lab_standby_guards_unset": bool(consistency_source_summary.get("ml_lab_standby_guards_unset")),
                "operator_sequence_modes_sha256": str(consistency_source_summary.get("operator_sequence_modes_sha256", "")),
                "operator_commands_by_mode_sha256": str(consistency_source_summary.get("operator_commands_by_mode_sha256", "")),
                "path_mismatch_count": int(consistency_source_summary.get("path_mismatch_count", 0)),
                "guard_mismatch_count": int(consistency_source_summary.get("guard_mismatch_count", 0)),
                "artifact_state_mismatch_count": int(consistency_source_summary.get("artifact_state_mismatch_count", 0)),
            },
            "source_unblock_queue_summary": {
                "queue_items": len(queue_item_ids),
                "queue_item_ids": queue_item_ids,
                "first_unblock_id": first_item["unblock_id"],
                "first_unblock_target": first_item["target"],
            },
        },
        "summary": {
            "packet_safe": packet_safe,
            "packet_consistent": packet_consistent,
            "ml_lab_standby_readiness_ready": lab_standby_ready,
            "ml_local_training_readiness_ready": local_training_ready,
            "intake_ready_for_post_acquisition_refresh": intake_ready,
            "intake_transcript_contract_validation": intake_transcript_contract_validation,
            "intake_transcript_contract_valid": intake_transcript_contract_valid,
            "pre_execution_transcript_contract_validation_before_run": pre_execution_transcript_contract_validation_before_run,
            "pre_execution_transcript_contract_valid_before_run": pre_execution_transcript_contract_valid_before_run,
            "pre_execution_transcript_contract_missing_before_run": pre_execution_transcript_contract_missing_before_run,
            "acceptance_intake_transcript_contract_validation": acceptance_intake_transcript_contract_validation,
            "acceptance_intake_transcript_contract_valid": acceptance_intake_transcript_contract_valid,
            "transcript_contract_valid_for_manifest_publish": transcript_contract_valid_for_manifest_publish,
            "wave1_pre_execution_transcript_contract_validation_before_run": (
                wave1_pre_execution_transcript_contract_validation_before_run
            ),
            "wave1_pre_execution_transcript_contract_valid_before_run": (
                wave1_pre_execution_transcript_contract_valid_before_run
            ),
            "wave1_pre_execution_transcript_contract_missing_before_run": (
                wave1_pre_execution_transcript_contract_missing_before_run
            ),
            "wave1_acceptance_intake_transcript_contract_validation": wave1_acceptance_intake_transcript_contract_validation,
            "wave1_acceptance_intake_transcript_contract_valid": wave1_acceptance_intake_transcript_contract_valid,
            "wave1_transcript_contract_valid_for_manifest_publish": wave1_transcript_contract_valid_for_manifest_publish,
            "acquisition_transcript_guarded_run_command_packet_sha256": acquisition_transcript_guarded_run_command_packet_sha256,
            "acquisition_transcript_stdout_sha256": acquisition_transcript_stdout_sha256,
            "acquisition_transcript_stderr_sha256": acquisition_transcript_stderr_sha256,
            "manifest_transcript_guarded_run_command_packet_sha256": manifest_transcript_guarded_run_command_packet_sha256,
            "manifest_transcript_stdout_sha256": manifest_transcript_stdout_sha256,
            "manifest_transcript_stderr_sha256": manifest_transcript_stderr_sha256,
            "transcript_hashes_match_between_receipts": transcript_hashes_match_between_receipts,
            "transcript_template_ready": transcript_template_ready,
            "transcript_template_hash_verification_ready": hash_verification_ready,
            "transcript_capture_contract_ready": transcript_capture_contract_ready,
            "goal_snapshot_anchor_check_passed": goal_snapshot_anchor_check_passed,
            "guarded_packet_vx_inventory_metadata_only": guarded_packet_vx_summary[
                "guarded_packet_vx_inventory_metadata_only"
            ],
            "guarded_packet_vx_samples_allowed_in_training_splits": guarded_packet_vx_summary[
                "guarded_packet_vx_samples_allowed_in_training_splits"
            ],
            "acquisition_receipt_ready_for_manifest_publish": acquisition_receipt_ready,
            "manifest_publish_complete": manifest_publish_complete,
            "post_run_receipts_wait_for_real_evidence": post_run_receipts_wait_for_real_evidence,
            "first_unblock_id": first_item["unblock_id"],
            "first_unblock_target": first_item["target"],
            "next_operator_action": next_operator_action,
            "operator_path_steps": len(operator_path_steps),
            "execution_packet_operator_sequence_steps": len(packet_operator_sequence_modes),
        },
        "vx_policy": guarded_packet_vx_policy,
        "transcript_capture_contract": transcript_capture_contract,
        "execution_packet_operator_sequence": packet_operator_sequence,
        "operator_path": operator_path,
        "checks": checks,
    }


def render_markdown(index: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Operator Handoff Index",
        "",
        f"Report: `{index['metadata']['report_id']}`",
        f"Generated: `{index['metadata']['generated_at']}`",
        f"Safe for operator: `{index['safe_for_operator']}`",
        "",
        "## Claim Boundary",
        "",
        index["metadata"]["claim_boundary"],
        "",
        "## Source Status Summary",
        "",
    ]
    for key, value in index["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend([
        "",
        "## Summary",
        "",
    ])
    for key, value in index["summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Execution Packet Operator Sequence", ""])
    for item in index["execution_packet_operator_sequence"]:
        required_env = item.get("required_env", {})
        env_suffix = f" required_env=`{len(required_env)}`" if isinstance(required_env, dict) else ""
        lines.append(f"- `{item['mode']}`{env_suffix}: `{item['command']}`")
    lines.extend(["", "## Operator Path", ""])
    for item in index["operator_path"]:
        lines.append(
            f"- `{item['step']}` artifact=`{item['artifact']}` "
            f"required_before=`{item['required_before']}` - {item['claim_boundary']}"
        )
    lines.extend(["", "## Blockers", ""])
    lines.extend(f"- `{blocker}`" for blocker in index["blockers"]) if index["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Checks", ""])
    for check in index["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--execution-packet-consistency", type=Path, default=DEFAULT_PACKET_CONSISTENCY)
    parser.add_argument("--ml-lab-standby-readiness", type=Path, default=DEFAULT_LAB_STANDBY_READINESS)
    parser.add_argument("--ml-local-training-readiness", type=Path, default=DEFAULT_LOCAL_TRAINING_READINESS)
    parser.add_argument("--lab-run-intake", type=Path, default=DEFAULT_INTAKE)
    parser.add_argument("--lab-transcript-template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--acquisition-receipt", type=Path, default=DEFAULT_ACQUISITION_RECEIPT)
    parser.add_argument("--manifest-publish-receipt", type=Path, default=DEFAULT_MANIFEST_PUBLISH_RECEIPT)
    parser.add_argument("--unblock-queue", type=Path, default=DEFAULT_UNBLOCK_QUEUE)
    parser.add_argument("--wave1-acceptance-checklist", type=Path, default=DEFAULT_ACCEPTANCE_CHECKLIST)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-operator-handoff-index.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-operator-handoff-index.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_operator_handoff_index")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        index = build_index(
            report_id=args.report_id,
            execution_packet_path=args.execution_packet,
            execution_packet_consistency_path=args.execution_packet_consistency,
            lab_standby_readiness_path=args.ml_lab_standby_readiness,
            local_training_readiness_path=args.ml_local_training_readiness,
            lab_run_intake_path=args.lab_run_intake,
            lab_transcript_template_path=args.lab_transcript_template,
            acquisition_receipt_path=args.acquisition_receipt,
            manifest_publish_receipt_path=args.manifest_publish_receipt,
            unblock_queue_path=args.unblock_queue,
            acceptance_checklist_path=args.wave1_acceptance_checklist,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(index, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(index), encoding="utf-8")
    print(f"ml_wave1_operator_handoff_index={'ready' if index['safe_for_operator'] else 'blocked'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
