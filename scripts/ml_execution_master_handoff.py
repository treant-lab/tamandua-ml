#!/usr/bin/env python3
"""
Build a no-execution master handoff for the ML execution plan.

The handoff ties together Wave 1 operator readiness, platform readiness,
parallel work packages, benchmark critical path, and pre-lab contract coverage.
It does not set guards, run launchers, acquire samples, publish manifests,
train models, run inference, run benchmarks, or contact live services.
"""

from __future__ import annotations

import argparse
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
    EXECUTION_STATUS_SCHEMA,
    ML_BENCHMARK_ACTIONABILITY_AUDIT_SCHEMA,
    ML_BENCHMARK_CRITICAL_PATH_SCHEMA,
    ML_PARALLEL_WORK_PACKAGES_SCHEMA,
    ML_PLATFORM_READINESS_AUDIT_SCHEMA,
    ML_PRELAB_CONTRACT_COVERAGE_SCHEMA,
    ML_UNBLOCK_VALIDATION_STATUS_SCHEMA,
    MODEL_CONTRACT_SCHEMA,
    NEXT_ACTION_RUN_SCHEMA,
    WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
    WAVE1_ACQUISITION_RECEIPT_SCHEMA,
    WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA,
    WAVE1_GUARDED_RUN_COMMAND_PACKET_SCHEMA,
    WAVE1_OPERATOR_HANDOFF_INDEX_SCHEMA,
    ContractError,
    load_json,
    run_jsonschema,
    validate_contract,
    validate_execution_status,
    validate_ml_benchmark_actionability_audit,
    validate_ml_benchmark_critical_path,
    validate_ml_unblock_validation_status,
    validate_ml_parallel_work_packages,
    validate_ml_platform_readiness_audit,
    validate_ml_prelab_contract_coverage,
    validate_next_action_run,
    validate_model_contract,
    validate_wave1_acceptance_checklist,
    validate_wave1_acquisition_receipt,
    validate_wave1_acquisition_transcript,
    validate_wave1_operator_handoff_index,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_PARALLEL = DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.json"
DEFAULT_PLATFORM = DEFAULT_RUNS / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json"
DEFAULT_WAVE1_HANDOFF = DEFAULT_RUNS / "20260604T-ml-wave1-operator-handoff-index.json"
DEFAULT_CRITICAL_PATH = DEFAULT_RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json"
DEFAULT_ACTIONABILITY_AUDIT = DEFAULT_RUNS / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json"
DEFAULT_UNBLOCK_VALIDATION_STATUS = DEFAULT_RUNS / "20260604T-ml-unblock-validation-status.json"
DEFAULT_PRELAB_COVERAGE = DEFAULT_RUNS / "20260604T-ml-prelab-contract-coverage.json"
DEFAULT_NEXT_ACTION_VALIDATION_RUN = DEFAULT_RUNS / "20260621T-ml-next-action-post-win-template-gate-threading-governed.run.json"
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260621T-ml-execution-master-handoff-post-win-template-gate-threading.json"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RUNS / "20260621T-ml-execution-master-handoff-post-win-template-gate-threading.md"

EXPECTED_WAVE1_OPERATOR_PATH_STEPS = [
    "prelab_validation",
    "validation_only",
    "execute",
    "transcript",
    "post_acquisition_refresh",
    "post_acquisition_publish",
    "post_manifest_refresh",
]

EXECUTION_PHASES = [
    {
        "phase": "01-wave1-manifest-publication",
        "title": "Governed acquisition and sanitized manifest publication",
        "validation_launcher": "wave_1_real_acquisition_launcher.ps1",
        "execute_launcher": "wave_1_real_acquisition_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "claim_boundary": "Runs governed MalwareBazaar + goodware acquisition only in the isolated lab.",
    },
    {
        "phase": "02-ml1-candidate-quality",
        "title": "ML-1 isolated model quality and model card",
        "validation_launcher": "wave_2_ml1_candidate_launcher.ps1",
        "execute_launcher": "wave_2_ml1_candidate_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
        "claim_boundary": "Runs candidate training/export/ML-1 benchmark only after Wave 1 acceptance.",
    },
    {
        "phase": "03-onnx-agent-parity",
        "title": "ML-2 ONNX parity and ML-3 agent fixture/parity",
        "validation_launcher": "wave_2_ml2_ml3_parity_launcher.ps1",
        "execute_launcher": "wave_2_ml2_ml3_parity_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_PARITY",
        "claim_boundary": "Runs parity checks only after candidate ML-1 and ONNX evidence exist.",
    },
    {
        "phase": "04-service-benchmark",
        "title": "ML-4 live service benchmark",
        "validation_launcher": "wave_2_ml4_service_launcher.ps1",
        "execute_launcher": "wave_2_ml4_service_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
        "claim_boundary": "Runs live FastAPI/service checks only after ML-1 evidence and API auth exist.",
    },
    {
        "phase": "05-platform-replay",
        "title": "ML-5 full Tamandua pipeline replay",
        "validation_launcher": "wave_3_ml5_pipeline_launcher.ps1",
        "execute_launcher": "wave_3_ml5_pipeline_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
        "claim_boundary": "Runs full platform replay only after parity, service, and replay outcome inputs exist.",
    },
    {
        "phase": "06-cross-time-holdout",
        "title": "ML-6 cross-time holdout robustness",
        "validation_launcher": "wave_3_ml6_holdout_launcher.ps1",
        "execute_launcher": "wave_3_ml6_holdout_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_HOLDOUT",
        "claim_boundary": "Runs holdout robustness only after ML-1 evidence, cutoff, and holdout outcomes exist.",
    },
]


def wave1_operator_subsequence(wave1: dict[str, Any]) -> list[dict[str, Any]]:
    guard_by_step = {
        "execute": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "post_acquisition_publish": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
    }
    subsequence = []
    for order, item in enumerate(wave1.get("operator_path", []), start=1):
        step = str(item["step"])
        subsequence.append(
            {
                "order": order,
                "step": step,
                "artifact": str(item["artifact"]),
                "required_before": str(item["required_before"]),
                "guard_env": guard_by_step.get(step, ""),
                "claim_boundary": str(item["claim_boundary"]),
            }
        )
    return subsequence


def first_next_action(status: dict[str, Any]) -> dict[str, Any]:
    actions = status.get("next_actions", [])
    if not isinstance(actions, list) or not actions:
        raise ValueError("execution status has no next actions")
    return sorted(actions, key=lambda item: int(item["priority"]))[0]


def sorted_claim_ids(claims: list[dict[str, Any]], status: str) -> list[str]:
    return sorted(str(claim["claim_id"]) for claim in claims if claim.get("claim_status") == status)


def resolve_repo_ref(ref: str) -> Path:
    path = Path(ref)
    return path if path.is_absolute() else ROOT / path


def repo_ref(path: Path) -> str:
    resolved = path.expanduser().resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def vx_policy_summary(vx_policy: dict[str, Any]) -> dict[str, Any]:
    return {
        "wave1_guarded_packet_vx_archive_download_guard_env": str(vx_policy["vx_archive_download_guard_env"]),
        "wave1_guarded_packet_vx_archive_download_guard_present": bool(
            vx_policy["vx_archive_download_guard_present"]
        ),
        "wave1_guarded_packet_vx_download_authorized": bool(vx_policy["vx_download_authorized_by_this_packet"]),
        "wave1_guarded_packet_vx_inventory_metadata_only": bool(vx_policy["vx_inventory_metadata_only"]),
        "wave1_guarded_packet_vx_samples_allowed_in_training_splits": bool(
            vx_policy["vx_samples_allowed_in_training_splits"]
        ),
        "wave1_guarded_packet_vx_guard_must_remain_unset": bool(
            vx_policy["vx_guard_must_remain_unset_for_wave1_acquisition"]
        ),
    }


def next_action_validation_evidence(
    *,
    next_action_validation_run_path: Path,
    validation_mode: str,
    run: dict[str, Any],
    action: dict[str, Any],
) -> dict[str, Any]:
    if action.get("validation_command") is None:
        return {
            "artifact": repo_ref(next_action_validation_run_path),
            "artifact_validation": validation_mode,
            "mode": "validation_only",
            "returncode": None,
            "package_id": action["package_id"],
            "action_type": action["action_type"],
            "wave": int(action["wave"]),
            "execute_guard_env": None,
            "command": "no_validation_command_for_env_remediation",
            "execute_guard_absent": True,
            "command_validation_only": True,
            "selected_action_only": True,
            "full_platform_sweep": False,
            "no_real_operation_evidence": True,
            "no_real_acquisition_evidence": True,
            "guarded_would_run_command_printed": False,
            "data_root_outside_repo": False,
            "safety_assertions_passed": False,
            "matches_next_gate": False,
            "ready_validation_only_evidence": False,
        }

    safety = run["safety_assertions"]
    validation_scope = run["validation_scope"]
    platform_alignment = run.get("platform_alignment", {})
    guard_snapshot = run["env_snapshot"]["execute_guard_env"]
    safety_assertions_passed = all(bool(value) for value in safety.values())
    returncode = run.get("returncode")
    returncode_is_zero = returncode == 0
    selected_action_is_executable = action.get("validation_command") is not None
    source_aware_virusshare_fallback = (
        run["action"]["package_id"] == "ml_data_virusshare_fallback"
        and action["package_id"] == "ml_data_governed_acquisition"
        and str(platform_alignment.get("expected_package_id")) == "ml_data_governed_acquisition"
        and str(platform_alignment.get("selected_base_package_id")) == "ml_data_governed_acquisition"
        and str(platform_alignment.get("selected_package_id")) == "ml_data_virusshare_fallback"
        and bool(platform_alignment.get("checked")) is True
        and bool(platform_alignment.get("aligned")) is True
    )
    package_id_matches = run["action"]["package_id"] == action["package_id"] or source_aware_virusshare_fallback
    validation_scope_matches = validation_scope["selected_package_id"] == action["package_id"] or source_aware_virusshare_fallback
    command_matches = run["command"] == action.get("validation_command") or source_aware_virusshare_fallback
    package_matches = (
        run["mode"] == "validation_only"
        and returncode_is_zero
        and selected_action_is_executable
        and package_id_matches
        and run["action"]["action_type"] == action["action_type"]
        and int(run["action"]["wave"]) == int(action["wave"])
        and run["action"]["execute_guard_env"] == action.get("execute_guard_env")
        and command_matches
        and validation_scope_matches
        and int(validation_scope["selected_wave"]) == int(action["wave"])
    )
    return {
        "artifact": repo_ref(next_action_validation_run_path),
        "artifact_validation": validation_mode,
        "mode": run["mode"],
        "returncode": returncode,
        "package_id": run["action"]["package_id"],
        "action_type": run["action"]["action_type"],
        "wave": int(run["action"]["wave"]),
        "execute_guard_env": run["action"]["execute_guard_env"],
        "command": run["command"],
        "execute_guard_absent": bool(safety["execute_guard_absent"])
        and (
            guard_snapshot is None
            if action.get("execute_guard_env") is None
            else guard_snapshot["name"] == action.get("execute_guard_env") and guard_snapshot["present"] is False
        ),
        "command_validation_only": bool(safety["command_validation_only"]),
        "selected_action_only": bool(safety["selected_action_only"]),
        "full_platform_sweep": bool(validation_scope["full_platform_sweep"]),
        "no_real_operation_evidence": bool(safety["no_real_operation_evidence"]),
        "no_real_acquisition_evidence": bool(safety["no_real_acquisition_evidence"]),
        "guarded_would_run_command_printed": bool(safety["guarded_would_run_command_printed"]),
        "data_root_outside_repo": bool(safety["data_root_outside_repo"]),
        "safety_assertions_passed": safety_assertions_passed,
        "matches_next_gate": package_matches,
        "ready_validation_only_evidence": bool(
            validation_mode in {"jsonschema+built-in", "built-in"}
            and safety_assertions_passed
            and package_matches
            and safety["execute_guard_absent"] is True
            and validation_scope["full_platform_sweep"] is False
        ),
    }


def build_execution_sequence(
    critical_steps: list[dict[str, Any]],
    *,
    wave1_subsequence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    steps_by_phase = {phase["phase"]: [] for phase in EXECUTION_PHASES}
    for step in critical_steps:
        steps_by_phase.setdefault(str(step["phase"]), []).append(step)

    sequence: list[dict[str, Any]] = []
    for order, phase in enumerate(EXECUTION_PHASES, start=1):
        phase_steps = steps_by_phase.get(phase["phase"], [])
        pending_targets = [str(step["target"]) for step in phase_steps]
        impacted_lanes = sorted({str(lane) for step in phase_steps for lane in step.get("impacted_lanes", [])})
        evidence_paths = sorted({str(path) for step in phase_steps for path in step.get("evidence_paths", [])})
        sequence.append(
            {
                "order": order,
                "phase": phase["phase"],
                "title": phase["title"],
                "validation_launcher": phase["validation_launcher"],
                "execute_launcher": phase["execute_launcher"],
                "execute_guard_env": phase["execute_guard_env"],
                "claim_boundary": phase["claim_boundary"],
                "pending_step_count": len(phase_steps),
                "pending_targets": pending_targets,
                "pending_item_ids": [
                    str(item_id)
                    for step in phase_steps
                    for item_id in step.get("pending_item_ids", [])
                ],
                "impacted_lanes": impacted_lanes,
                "required_evidence_paths": evidence_paths,
                "operator_subsequence": wave1_subsequence if order == 1 else [],
                "current_state": "ready_validation_only" if order == 1 else "blocked_upstream_evidence",
            }
        )
    return sequence


def build_goal_completion_audit(
    *,
    source_summary: dict[str, Any],
    execution_sequence: list[dict[str, Any]],
    platform: dict[str, Any],
) -> dict[str, Any]:
    phase_evidence = {
        str(item["phase"]): {
            "title": str(item["title"]),
            "current_state": str(item["current_state"]),
            "execute_guard_env": str(item["execute_guard_env"]),
            "validation_launcher": str(item.get("validation_launcher", "")),
            "execute_launcher": str(item.get("execute_launcher", "")),
            "claim_boundary": str(item.get("claim_boundary", "")),
            "required_evidence_paths": item.get("required_evidence_paths", []),
            "pending_targets": item.get("pending_targets", []),
        }
        for item in execution_sequence
    }
    phase_by_lane = {
        "Wave 1": "01-wave1-manifest-publication",
        "ML-1": "02-ml1-candidate-quality",
        "ML-2": "03-onnx-agent-parity",
        "ML-3": "03-onnx-agent-parity",
        "ML-4": "04-service-benchmark",
        "ML-5": "05-platform-replay",
        "ML-6": "06-cross-time-holdout",
        "ML-0": "00-public-claim-boundary",
    }
    completion_requirements = [
        {
            "id": str(requirement["requirement_id"]),
            "phase": phase_by_lane[str(requirement["lane"])],
            "required_evidence": [str(ref["path"]) for ref in requirement["evidence_refs"]],
            "platform_status": str(requirement["status"]),
            "platform_blockers": [str(item) for item in requirement.get("blockers", [])],
        }
        for requirement in platform["completion_requirements"]
    ]

    def evidence_probe(ref: str) -> dict[str, Any]:
        def json_payload_status(path: Path) -> tuple[dict[str, Any] | None, str | None]:
            try:
                return json.loads(path.read_text(encoding="utf-8")), None
            except (OSError, json.JSONDecodeError):
                return None, "invalid_json"

        def benchmark_lane(ref_value: str) -> str | None:
            if "-ml1" in ref_value:
                return "ML-1"
            if "-ml2" in ref_value:
                return "ML-2"
            if "-ml3" in ref_value:
                return "ML-3"
            if "-ml4" in ref_value:
                return "ML-4"
            if "-ml5" in ref_value:
                return "ML-5"
            if "-ml6" in ref_value:
                return "ML-6"
            return None

        is_env = ref.startswith("TAMANDUA_") and "/" not in ref and "\\" not in ref and "." not in ref
        if is_env:
            value = os.environ.get(ref, "")
            placeholder = value.startswith("<") and value.endswith(">")
            present = bool(value.strip()) and not placeholder
            return {
                "ref": ref,
                "type": "env",
                "present": present,
                "usable": present,
                "status": "usable" if present else "missing_or_placeholder",
                "value_redacted": "present" if present else "missing_or_placeholder",
            }
        path = ROOT / ref
        present = path.exists()
        usable = present
        status = "usable" if present else "missing"
        if present and path.is_file() and path.stat().st_size == 0:
            usable = False
            status = "empty_file"
        if ref.endswith("20260604T-ml-wave1-real-acquisition-transcript.json") and present:
            try:
                validate_contract(path, WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA, validate_wave1_acquisition_transcript)
                transcript = load_json(path)
            except (ContractError, OSError, json.JSONDecodeError):
                usable = False
                status = "invalid_content"
            else:
                guard_env = transcript.get("guard_env", {})
                usable = (
                    int(transcript.get("returncode", -1)) == 0
                    and bool(transcript.get("data_root_outside_repo")) is True
                    and guard_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1"
                )
                status = "usable" if usable else "blocked_artifact"
        elif ref.endswith("20260604T-ml-wave1-acquisition-receipt.json") and present:
            try:
                validate_contract(path, WAVE1_ACQUISITION_RECEIPT_SCHEMA, validate_wave1_acquisition_receipt)
                receipt = load_json(path)
            except (ContractError, OSError, json.JSONDecodeError):
                usable = False
                status = "invalid_content"
            else:
                usable = bool(receipt.get("ready_for_manifest_publish")) and not receipt.get("blockers")
                status = "usable" if usable else "blocked_artifact"
        elif ref.endswith("20260604T-ml-wave1-manifest-publish-receipt.json") and present:
            receipt, json_error = json_payload_status(path)
            if json_error:
                usable = False
                status = json_error
            else:
                usable = bool(receipt.get("manifest_publish_complete")) and not receipt.get("blockers")
                status = "usable" if usable else "blocked_artifact"
        elif ref.endswith("20260604T-ml-wave1-acceptance-checklist.json") and present:
            try:
                validate_contract(path, WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA, validate_wave1_acceptance_checklist)
                checklist = load_json(path)
            except (ContractError, OSError, json.JSONDecodeError):
                usable = False
                status = "invalid_content"
            else:
                usable = bool(checklist.get("accepted_for_ml1")) and not checklist.get("blockers")
                status = "usable" if usable else "blocked_artifact"
        elif ref.endswith("dataset-manifest.json") and present:
            manifest, json_error = json_payload_status(path)
            if json_error:
                usable = False
                status = json_error
            else:
                dataset_id = str(manifest.get("metadata", {}).get("dataset_id", ""))
                samples = manifest.get("samples", [])
                purpose = str(manifest.get("metadata", {}).get("purpose", ""))
                if manifest.get("kind") != "MLDatasetManifest":
                    usable = False
                    status = "invalid_content"
                elif dataset_id != "ml-prod-candidate-v1" or purpose == "smoke":
                    usable = False
                    status = "smoke_artifact"
                elif not isinstance(samples, list) or not samples:
                    usable = False
                    status = "empty_dataset"
                else:
                    usable = True
                    status = "usable"
        elif ref.endswith(".json") and "ml-prod-candidate-v1-ml" in ref and present:
            payload, json_error = json_payload_status(path)
            expected_lane = benchmark_lane(ref)
            if json_error:
                usable = False
                status = json_error
            elif ref.endswith("-ml3-agent-parity-fixture.json"):
                boundary = str(payload.get("metadata", {}).get("claim_boundary", "")).lower()
                if payload.get("kind") != "MLAgentParityFixture":
                    usable = False
                    status = "invalid_content"
                elif "synthetic" in boundary or "does not prove" in boundary:
                    usable = False
                    status = "smoke_artifact"
                else:
                    usable = True
                    status = "usable"
            elif payload.get("kind") != "MLBenchmarkReport":
                usable = False
                status = "invalid_content"
            elif expected_lane is not None and payload.get("lane") != expected_lane:
                usable = False
                status = "wrong_lane"
            elif payload.get("quality_gate", {}).get("status") != "pass":
                usable = False
                status = "quality_gate_not_pass"
            elif "smoke" in str(payload.get("claim_boundary", "")).lower() or "smoke" in str(
                payload.get("dataset", {}).get("dataset_id", "")
            ).lower():
                usable = False
                status = "smoke_artifact"
            else:
                usable = True
                status = "usable"
        elif ref.endswith("ml-prod-candidate-v1-model-card.md") and present:
            text = path.read_text(encoding="utf-8", errors="replace").lower()
            if "ml-prod-candidate-v1" not in text or "ml-1" not in text:
                usable = False
                status = "invalid_content"
            elif "smoke" in text or "synthetic" in text:
                usable = False
                status = "smoke_artifact"
            else:
                usable = True
                status = "usable"
        elif ref.endswith("ml-prod-candidate-v1-model-contract.json") and present:
            try:
                validate_contract(path, MODEL_CONTRACT_SCHEMA, validate_model_contract)
                contract = load_json(path)
            except (ContractError, OSError, json.JSONDecodeError):
                usable = False
                status = "invalid_content"
            else:
                claim_boundary = str(contract.get("metadata", {}).get("claim_boundary", "")).lower()
                quality_status = str(contract.get("quality_gates", {}).get("status", ""))
                if "smoke" in claim_boundary or "synthetic" in claim_boundary:
                    usable = False
                    status = "smoke_artifact"
                elif quality_status != "pass":
                    usable = False
                    status = "quality_gate_not_pass"
                else:
                    usable = True
                    status = "usable"
        elif ref.endswith("ml_public_claims_guard.py") and present:
            usable = True
            status = "usable"
        return {
            "ref": ref,
            "type": "file",
            "present": present,
            "usable": usable,
            "status": status,
        }

    audited_requirements: list[dict[str, Any]] = []
    for requirement in completion_requirements:
        phase = str(requirement["phase"])
        phase_state = phase_evidence.get(phase, {})
        validation_launcher = str(phase_state.get("validation_launcher", ""))
        execute_launcher = str(phase_state.get("execute_launcher", ""))
        pending_targets = list(phase_state.get("pending_targets", []))
        evidence = [evidence_probe(str(ref)) for ref in requirement["required_evidence"]]
        all_evidence_usable = all(bool(item["usable"]) for item in evidence)
        audited_requirements.append(
            {
                **requirement,
                "status": "proven" if all_evidence_usable else "missing_evidence",
                "phase_state": phase_state.get("current_state", "evidence_exists" if phase == "00-public-claim-boundary" else "unknown"),
                "execute_guard_env": phase_state.get("execute_guard_env", ""),
                "command_available": bool(validation_launcher and execute_launcher),
                "validation_command": f".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\{validation_launcher}"
                if validation_launcher
                else "",
                "execute_command": f".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\{execute_launcher}"
                if execute_launcher
                else "",
                "command_claim_boundary": str(
                    phase_state.get(
                        "claim_boundary",
                        "No guarded command is required for already-proven coordination boundary evidence.",
                    )
                ),
                "pending_targets": pending_targets,
                "evidence": evidence,
                "evidence_state": "proven" if all_evidence_usable else "not_proven",
            }
        )

    missing_requirement_ids = [str(item["id"]) for item in audited_requirements if item["status"] != "proven"]
    audited_evidence = [
        evidence
        for requirement in audited_requirements
        for evidence in requirement["evidence"]
    ]
    evidence_by_status: dict[str, int] = {}
    for evidence in audited_evidence:
        status = str(evidence["status"])
        evidence_by_status[status] = evidence_by_status.get(status, 0) + 1
    next_unproven = next((item for item in audited_requirements if item["status"] != "proven"), None)
    next_unproven_requirement = {
        "id": str(next_unproven["id"]) if next_unproven else "",
        "phase": str(next_unproven["phase"]) if next_unproven else "",
        "phase_state": str(next_unproven["phase_state"]) if next_unproven else "",
        "execute_guard_env": str(next_unproven["execute_guard_env"]) if next_unproven else "",
        "pending_targets": [str(item) for item in next_unproven.get("pending_targets", [])] if next_unproven else [],
        "required_evidence": [str(item) for item in next_unproven.get("required_evidence", [])] if next_unproven else [],
        "missing_or_unusable_evidence": [
            str(evidence["ref"])
            for evidence in next_unproven.get("evidence", [])
            if not bool(evidence["usable"])
        ]
        if next_unproven
        else [],
    }
    complete = not missing_requirement_ids and bool(source_summary["platform_production_candidate_ready"])
    any_evidence_usable = any(
        bool(evidence["usable"])
        for requirement in audited_requirements
        for evidence in requirement["evidence"]
    )
    completion_state = "complete" if complete else "partial_evidence" if any_evidence_usable else "not_executed"
    return {
        "complete": complete,
        "completion_state": completion_state,
        "claim_boundary": (
            "Completion audit for the full ML execution objective. It is false until real governed "
            "acquisition, manifest publication, candidate training/export, ONNX/agent parity, "
            "service benchmark, platform replay, and holdout evidence all exist."
        ),
        "requirements": audited_requirements,
        "missing_requirement_ids": missing_requirement_ids,
        "evidence_status_summary": {
            "total_required_evidence": len(audited_evidence),
            "present_required_evidence": sum(1 for evidence in audited_evidence if bool(evidence["present"])),
            "usable_required_evidence": sum(1 for evidence in audited_evidence if bool(evidence["usable"])),
            "missing_required_evidence": sum(1 for evidence in audited_evidence if not bool(evidence["present"])),
            "unusable_present_required_evidence": sum(
                1 for evidence in audited_evidence if bool(evidence["present"]) and not bool(evidence["usable"])
            ),
            "by_status": dict(sorted(evidence_by_status.items())),
        },
        "next_unproven_requirement": next_unproven_requirement,
        "platform_completion_summary": platform["completion_summary"],
        "platform_requirement_ids": [str(item["requirement_id"]) for item in platform["completion_requirements"]],
        "platform_requirement_ids_match": [str(item["id"]) for item in audited_requirements]
        == [str(item["requirement_id"]) for item in platform["completion_requirements"]],
        "platform_production_candidate_ready": bool(source_summary["platform_production_candidate_ready"]),
        "platform_blockers": int(source_summary["platform_blocker_count"]),
        "platform_blocker_ids": [
            str(item.get("id", item) if isinstance(item, dict) else item)
            for item in platform.get("blockers", [])
        ],
    }


def build_report(
    *,
    report_id: str,
    execution_status_path: Path,
    parallel_work_packages_path: Path,
    platform_readiness_path: Path,
    wave1_operator_handoff_path: Path,
    benchmark_critical_path_path: Path,
    benchmark_actionability_audit_path: Path,
    unblock_validation_status_path: Path,
    prelab_contract_coverage_path: Path,
    next_action_validation_run_path: Path,
) -> dict[str, Any]:
    execution_status_mode = validate_contract(execution_status_path, EXECUTION_STATUS_SCHEMA, validate_execution_status)
    parallel = load_json(parallel_work_packages_path)
    if parallel.get("api_version") != "tamandua.io/ml-parallel-work-packages/v1" or parallel.get("kind") != "MLParallelWorkPackages":
        raise ValueError(f"{parallel_work_packages_path}: expected ML parallel work packages artifact")
    parallel_mode = "built-in"
    platform_mode = validate_contract(
        platform_readiness_path,
        ML_PLATFORM_READINESS_AUDIT_SCHEMA,
        validate_ml_platform_readiness_audit,
    )
    wave1_mode = validate_contract(
        wave1_operator_handoff_path,
        WAVE1_OPERATOR_HANDOFF_INDEX_SCHEMA,
        validate_wave1_operator_handoff_index,
    )
    critical_path_mode = validate_contract(
        benchmark_critical_path_path,
        ML_BENCHMARK_CRITICAL_PATH_SCHEMA,
        validate_ml_benchmark_critical_path,
    )
    actionability_mode = validate_contract(
        benchmark_actionability_audit_path,
        ML_BENCHMARK_ACTIONABILITY_AUDIT_SCHEMA,
        validate_ml_benchmark_actionability_audit,
    )
    unblock_validation_mode = validate_contract(
        unblock_validation_status_path,
        ML_UNBLOCK_VALIDATION_STATUS_SCHEMA,
        validate_ml_unblock_validation_status,
    )
    prelab = load_json(prelab_contract_coverage_path)
    if prelab.get("api_version") != "tamandua.io/ml-prelab-contract-coverage/v1" or prelab.get("kind") != "MLPrelabContractCoverage":
        raise ValueError(f"{prelab_contract_coverage_path}: expected ML pre-lab contract coverage artifact")
    prelab_mode = "built-in"
    next_action_validation_mode = validate_contract(
        next_action_validation_run_path,
        NEXT_ACTION_RUN_SCHEMA,
        validate_next_action_run,
    )

    status = load_json(execution_status_path)
    platform = load_json(platform_readiness_path)
    wave1 = load_json(wave1_operator_handoff_path)
    critical_path = load_json(benchmark_critical_path_path)
    actionability = load_json(benchmark_actionability_audit_path)
    unblock_validation = load_json(unblock_validation_status_path)
    next_action_run = load_json(next_action_validation_run_path)
    transcript_capture_contract = wave1.get("transcript_capture_contract", {})
    guarded_packet_path = resolve_repo_ref(str(transcript_capture_contract.get("guarded_run_command_packet_ref", "")))
    guarded_packet = load_json(guarded_packet_path)
    guarded_packet_schema_validated = run_jsonschema(
        guarded_packet,
        WAVE1_GUARDED_RUN_COMMAND_PACKET_SCHEMA,
        guarded_packet_path,
    )
    guarded_packet_vx_policy = guarded_packet["vx_policy"]
    guarded_packet_vx_summary = vx_policy_summary(guarded_packet_vx_policy)
    unblock_summary = unblock_validation["summary"]
    unblock_actionability_ready = (
        int(unblock_summary["total_items"]) > 0
        and int(unblock_summary["items_without_resolution_command_exposure"]) == 0
        and int(unblock_summary["handoff_items_without_resolution_command_exposure"]) == 0
        and int(unblock_summary["items_with_resolution_command_exposure"]) == int(unblock_summary["total_items"])
        and int(unblock_summary["handoff_items_with_resolution_command_exposure"]) == int(unblock_summary["total_items"])
    )

    wave1_summary = wave1.get("source_status_summary", {})
    action = first_next_action(status)
    claims = parallel["claims"]
    ready_validation_only_claim_ids = sorted_claim_ids(claims, "ready_validation_only")
    blocked_claim_ids = sorted(
        str(claim["claim_id"]) for claim in claims if str(claim.get("claim_status", "")).startswith("blocked_")
    )
    evidence_exists_claim_ids = sorted_claim_ids(claims, "evidence_exists")
    critical_first = critical_path["critical_path"][0]
    critical_last = critical_path["critical_path"][-1]
    wave1_subsequence = wave1_operator_subsequence(wave1)
    wave1_subsequence_steps = [str(item["step"]) for item in wave1_subsequence]
    next_action_validation = next_action_validation_evidence(
        next_action_validation_run_path=next_action_validation_run_path,
        validation_mode=next_action_validation_mode,
        run=next_action_run,
        action=action,
    )
    execution_sequence = build_execution_sequence(
        critical_path["critical_path"],
        wave1_subsequence=wave1_subsequence,
    )
    source_summary = {
        "execution_status_validated": execution_status_mode == "jsonschema+built-in",
        "parallel_work_packages_validated": parallel_mode in {"jsonschema+built-in", "built-in"},
        "platform_readiness_validated": platform_mode == "jsonschema+built-in",
        "wave1_operator_handoff_validated": wave1_mode == "jsonschema+built-in",
        "benchmark_critical_path_validated": critical_path_mode == "jsonschema+built-in",
        "benchmark_actionability_audit_validated": actionability_mode == "jsonschema+built-in",
        "benchmark_actionability_ready": bool(actionability["actionable"]),
        "benchmark_actionability_gap_count": int(actionability["summary"]["actionability_gap_count"]),
        "benchmark_actionability_queue_items": int(actionability["summary"]["queue_items"]),
        "benchmark_actionability_queue_items_with_resolution_command": int(
            actionability["summary"]["queue_items_with_resolution_command"]
        ),
        "benchmark_actionability_critical_path_steps": int(actionability["summary"]["critical_path_steps"]),
        "benchmark_actionability_critical_path_steps_with_resolution_command": int(
            actionability["summary"]["critical_path_steps_with_resolution_command"]
        ),
        "benchmark_actionability_handoff_files": int(actionability["summary"]["handoff_files"]),
        "benchmark_actionability_handoff_files_with_resolution_command": int(
            actionability["summary"]["handoff_files_with_resolution_command"]
        ),
        "benchmark_actionability_validation_only": bool(actionability["summary"]["validation_commands_are_validation_only"]),
        "benchmark_actionability_evidence_usable_for_goal": int(actionability["summary"]["evidence_usable_for_goal"]),
        "benchmark_standalone_detection_surface_covered": bool(
            actionability["summary"]["standalone_detection_surface_covered"]
        ),
        "benchmark_agent_onnx_detection_surface_covered": bool(
            actionability["summary"]["agent_onnx_detection_surface_covered"]
        ),
        "benchmark_tamandua_detection_surface_covered": bool(actionability["summary"]["tamandua_detection_surface_covered"]),
        "benchmark_detection_surface_contract_ready": bool(
            actionability["summary"]["benchmark_detection_surface_contract_ready"]
        ),
        "unblock_validation_status_validated": unblock_validation_mode == "jsonschema+built-in",
        "unblock_actionability_ready": unblock_actionability_ready,
        "unblock_total_items": int(unblock_summary["total_items"]),
        "unblock_pending_items": int(unblock_summary["pending"]),
        "unblock_items_with_resolution_command_exposure": int(
            unblock_summary["items_with_resolution_command_exposure"]
        ),
        "unblock_items_without_resolution_command_exposure": int(
            unblock_summary["items_without_resolution_command_exposure"]
        ),
        "unblock_handoff_items_with_resolution_command_exposure": int(
            unblock_summary["handoff_items_with_resolution_command_exposure"]
        ),
        "unblock_handoff_items_without_resolution_command_exposure": int(
            unblock_summary["handoff_items_without_resolution_command_exposure"]
        ),
        "prelab_contract_coverage_validated": prelab_mode in {"jsonschema+built-in", "built-in"},
        "next_action_validation_run_validated": next_action_validation_mode == "jsonschema+built-in",
        "next_action_validation_run_ready": bool(next_action_validation["ready_validation_only_evidence"]),
        "next_action_validation_run_returncode": next_action_validation["returncode"],
        "next_action_validation_run_safety_assertions_passed": bool(next_action_validation["safety_assertions_passed"]),
        "next_action_validation_run_guard_absent": bool(next_action_validation["execute_guard_absent"]),
        "next_action_validation_run_matches_next_gate": bool(next_action_validation["matches_next_gate"]),
        "next_action_validation_run_no_real_operation_evidence": bool(next_action_validation["no_real_operation_evidence"]),
        "next_action_validation_run_data_root_outside_repo": bool(next_action_validation["data_root_outside_repo"]),
        "prelab_contract_coverage_complete": bool(prelab["complete"]),
        "wave1_safe_for_operator": bool(wave1["safe_for_operator"]),
        "wave1_blocker_count": len(wave1["blockers"]),
        "wave1_goal_snapshot_anchor_check_passed": bool(wave1_summary.get("goal_snapshot_anchor_check_passed")),
        "wave1_lab_standby_readiness_validated": bool(wave1_summary.get("ml_lab_standby_readiness_validated")),
        "wave1_local_training_readiness_validated": bool(wave1_summary.get("ml_local_training_readiness_validated")),
        "wave1_lab_standby_readiness_ready": bool(wave1_summary.get("ml_lab_standby_readiness_ready")),
        "wave1_local_training_readiness_ready": bool(wave1_summary.get("ml_local_training_readiness_ready")),
        "wave1_packet_consistency_lab_standby_guard_proof_mismatch_count": int(
            wave1_summary.get("packet_consistency_lab_standby_guard_proof_mismatch_count", 0)
        ),
        "wave1_packet_consistency_ml_lab_standby_guards_unset": bool(
            wave1_summary.get("packet_consistency_ml_lab_standby_guards_unset")
        ),
        "wave1_pre_execution_transcript_contract_validation_before_run": str(
            wave1_summary.get("pre_execution_transcript_contract_validation_before_run", "")
        ),
        "wave1_pre_execution_transcript_contract_valid_before_run": bool(
            wave1_summary.get("pre_execution_transcript_contract_valid_before_run")
        ),
        "wave1_pre_execution_transcript_contract_missing_before_run": bool(
            wave1_summary.get("pre_execution_transcript_contract_missing_before_run")
        ),
        "wave1_acceptance_intake_transcript_contract_validation": str(
            wave1_summary.get("acceptance_intake_transcript_contract_validation", "")
        ),
        "wave1_acceptance_intake_transcript_contract_valid": bool(
            wave1_summary.get("acceptance_intake_transcript_contract_valid")
        ),
        "wave1_transcript_contract_valid_for_manifest_publish": bool(
            wave1_summary.get("transcript_contract_valid_for_manifest_publish")
            or wave1_summary.get("acceptance_intake_transcript_contract_valid")
        ),
        "wave1_acquisition_transcript_guarded_run_command_packet_sha256": str(
            wave1_summary.get("acquisition_transcript_guarded_run_command_packet_sha256", "")
        ),
        "wave1_acquisition_transcript_stdout_sha256": str(wave1_summary.get("acquisition_transcript_stdout_sha256", "")),
        "wave1_acquisition_transcript_stderr_sha256": str(wave1_summary.get("acquisition_transcript_stderr_sha256", "")),
        "wave1_manifest_transcript_guarded_run_command_packet_sha256": str(
            wave1_summary.get("manifest_transcript_guarded_run_command_packet_sha256", "")
        ),
        "wave1_manifest_transcript_stdout_sha256": str(wave1_summary.get("manifest_transcript_stdout_sha256", "")),
        "wave1_manifest_transcript_stderr_sha256": str(wave1_summary.get("manifest_transcript_stderr_sha256", "")),
        "wave1_transcript_hashes_match_between_receipts": bool(
            wave1_summary.get("transcript_hashes_match_between_receipts", False)
        ),
        "wave1_operator_path_steps": wave1_subsequence_steps,
        "wave1_operator_path_step_count": len(wave1_subsequence_steps),
        "wave1_operator_publish_guard_env": (
            next((item["guard_env"] for item in wave1_subsequence if item["step"] == "post_acquisition_publish"), "")
        ),
        "wave1_guarded_run_command_packet_schema_validated": guarded_packet_schema_validated,
        **guarded_packet_vx_summary,
        "next_action_package_id": str(action["package_id"]),
        "next_action_type": str(action["action_type"]),
        "next_action_wave": int(action["wave"]),
        "next_action_priority": int(action["priority"]),
        "next_action_execute_guard_env": action.get("execute_guard_env"),
        "platform_production_candidate_ready": bool(platform["production_candidate_ready"]),
        "platform_blocker_count": len(platform["blockers"]),
        "parallel_total_claims": int(parallel["summary"]["total_claims"]),
        "ready_validation_only": int(parallel["summary"]["ready_validation_only"]),
        "blocked": int(parallel["summary"]["blocked"]),
        "evidence_exists": len(evidence_exists_claim_ids),
        "ready_validation_only_claim_ids": ready_validation_only_claim_ids,
        "blocked_claim_ids": blocked_claim_ids,
        "critical_path_steps": int(critical_path["summary"]["total_steps"]),
        "critical_path_pending_items": int(critical_path["summary"]["pending_items_covered"]),
        "critical_path_evidence_item_count": int(critical_path["summary"].get("evidence_item_count", 0)),
        "critical_path_evidence_usable_for_goal": int(critical_path["summary"].get("evidence_usable_for_goal", 0)),
        "critical_path_first_phase": str(critical_path["summary"]["first_phase"]),
        "critical_path_last_phase": str(critical_path["summary"]["last_phase"]),
        "first_critical_target": str(critical_first["target"]),
        "last_critical_target": str(critical_last["target"]),
    }
    next_action_package_ok = action["package_id"] in {"ml_data_governed_acquisition", "ml_data_virusshare_fallback"}
    ready_for_lab_operator = (
        source_summary["prelab_contract_coverage_complete"]
        and source_summary["wave1_safe_for_operator"]
        and source_summary["wave1_goal_snapshot_anchor_check_passed"]
        and source_summary["wave1_lab_standby_readiness_validated"]
        and source_summary["wave1_local_training_readiness_validated"]
        and source_summary["wave1_lab_standby_readiness_ready"]
        and source_summary["wave1_local_training_readiness_ready"]
        and source_summary["wave1_packet_consistency_lab_standby_guard_proof_mismatch_count"] == 0
        and source_summary["wave1_packet_consistency_ml_lab_standby_guards_unset"]
        and source_summary["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
        and source_summary["wave1_pre_execution_transcript_contract_valid_before_run"] is False
        and source_summary["wave1_pre_execution_transcript_contract_missing_before_run"]
        and source_summary["wave1_operator_path_step_count"] == len(EXPECTED_WAVE1_OPERATOR_PATH_STEPS)
        and source_summary["wave1_operator_publish_guard_env"] == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
        and source_summary["wave1_guarded_run_command_packet_schema_validated"]
        and source_summary["wave1_guarded_packet_vx_archive_download_guard_env"]
        == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and source_summary["wave1_guarded_packet_vx_archive_download_guard_present"] is False
        and source_summary["wave1_guarded_packet_vx_download_authorized"] is False
        and source_summary["wave1_guarded_packet_vx_inventory_metadata_only"]
        and source_summary["wave1_guarded_packet_vx_samples_allowed_in_training_splits"] is False
        and source_summary["wave1_guarded_packet_vx_guard_must_remain_unset"]
        and source_summary["next_action_validation_run_ready"]
        and source_summary["benchmark_actionability_ready"]
        and source_summary["benchmark_actionability_gap_count"] == 0
        and source_summary["benchmark_actionability_validation_only"]
        and source_summary["benchmark_actionability_evidence_usable_for_goal"] == 0
        and source_summary["benchmark_detection_surface_contract_ready"]
        and source_summary["unblock_actionability_ready"]
        and next_action_package_ok
        and action["action_type"] == "launch_package"
        and action.get("execute_guard_env") == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    )

    blockers: list[str] = []
    if not ready_for_lab_operator:
        blockers.append("wave1_lab_operator_not_ready")
    if not source_summary["wave1_lab_standby_readiness_ready"]:
        blockers.append("wave1_lab_standby_readiness_not_ready")
    if not source_summary["wave1_goal_snapshot_anchor_check_passed"]:
        blockers.append("wave1_goal_snapshot_anchor_check_failed")
    if not source_summary["wave1_local_training_readiness_ready"]:
        blockers.append("wave1_local_training_readiness_not_ready")
    if source_summary["wave1_packet_consistency_lab_standby_guard_proof_mismatch_count"] != 0:
        blockers.append("wave1_lab_standby_guard_proof_mismatch")
    if not source_summary["wave1_packet_consistency_ml_lab_standby_guards_unset"]:
        blockers.append("wave1_lab_standby_execution_guards_set")
    if source_summary["wave1_pre_execution_transcript_contract_validation_before_run"] != "missing":
        blockers.append("wave1_pre_execution_transcript_contract_not_missing")
    if source_summary["wave1_pre_execution_transcript_contract_valid_before_run"]:
        blockers.append("wave1_pre_execution_transcript_contract_already_valid")
    if not source_summary["wave1_pre_execution_transcript_contract_missing_before_run"]:
        blockers.append("wave1_pre_execution_transcript_contract_missing_flag_false")
    if source_summary["wave1_operator_path_step_count"] != len(EXPECTED_WAVE1_OPERATOR_PATH_STEPS):
        blockers.append("wave1_operator_path_incomplete")
    if source_summary["wave1_operator_publish_guard_env"] != "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH":
        blockers.append("wave1_manifest_publish_guard_missing")
    if not source_summary["wave1_guarded_run_command_packet_schema_validated"]:
        blockers.append("wave1_guarded_run_command_packet_schema_invalid")
    if source_summary["wave1_guarded_packet_vx_archive_download_guard_env"] != "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD":
        blockers.append("wave1_vx_download_guard_missing")
    if source_summary["wave1_guarded_packet_vx_archive_download_guard_present"]:
        blockers.append("wave1_vx_download_guard_set")
    if source_summary["wave1_guarded_packet_vx_download_authorized"]:
        blockers.append("wave1_vx_download_unexpectedly_authorized")
    if not source_summary["wave1_guarded_packet_vx_inventory_metadata_only"]:
        blockers.append("wave1_vx_inventory_not_metadata_only")
    if source_summary["wave1_guarded_packet_vx_samples_allowed_in_training_splits"]:
        blockers.append("wave1_vx_samples_allowed_in_training_splits")
    if platform["production_candidate_ready"]:
        blockers.append("unexpected_platform_ready_before_real_execution")
    if source_summary["critical_path_first_phase"] != "01-wave1-manifest-publication":
        blockers.append("critical_path_first_phase_not_wave1_manifest_publication")
    if not source_summary["benchmark_actionability_ready"]:
        blockers.append("benchmark_actionability_audit_not_ready")
    if source_summary["benchmark_actionability_gap_count"] != 0:
        blockers.append("benchmark_actionability_gaps_present")
    if not source_summary["benchmark_actionability_validation_only"]:
        blockers.append("benchmark_actionability_validation_boundary_failed")
    if not source_summary["benchmark_detection_surface_contract_ready"]:
        blockers.append("benchmark_detection_surface_contract_not_ready")
    if not source_summary["unblock_actionability_ready"]:
        blockers.append("unblock_resolution_command_exposure_incomplete")
    goal_completion_audit = build_goal_completion_audit(
        source_summary=source_summary,
        execution_sequence=execution_sequence,
        platform=platform,
    )
    missing_required_evidence_refs = [
        str(ref)
        for requirement in goal_completion_audit["requirements"]
        if requirement["status"] != "proven"
        for ref in requirement["required_evidence"]
    ]
    missing_required_evidence_by_requirement = {
        str(requirement["id"]): [str(ref) for ref in requirement["required_evidence"]]
        for requirement in goal_completion_audit["requirements"]
        if requirement["status"] != "proven"
    }

    return {
        "api_version": "tamandua.io/ml-execution-master-handoff/v1",
        "kind": "MLExecutionMasterHandoff",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-execution-master-handoff",
            "claim_boundary": (
                "No-execution ML execution master handoff only. It summarizes validated coordination "
                "artifacts and does not set guards, run launchers, acquire samples, publish manifests, "
                "train models, run inference, run benchmarks, or contact live services."
            ),
        },
        "source": {
            "execution_status": repo_ref(execution_status_path),
            "execution_status_validation": execution_status_mode,
            "parallel_work_packages": repo_ref(parallel_work_packages_path),
            "parallel_work_packages_validation": parallel_mode,
            "platform_readiness_audit": repo_ref(platform_readiness_path),
            "platform_readiness_audit_validation": platform_mode,
            "wave1_operator_handoff_index": repo_ref(wave1_operator_handoff_path),
            "wave1_operator_handoff_index_validation": wave1_mode,
            "wave1_guarded_run_command_packet": repo_ref(guarded_packet_path),
            "wave1_guarded_run_command_packet_validation": "jsonschema" if guarded_packet_schema_validated else "failed",
            "benchmark_critical_path": repo_ref(benchmark_critical_path_path),
            "benchmark_critical_path_validation": critical_path_mode,
            "benchmark_actionability_audit": repo_ref(benchmark_actionability_audit_path),
            "benchmark_actionability_audit_validation": actionability_mode,
            "unblock_validation_status": repo_ref(unblock_validation_status_path),
            "unblock_validation_status_validation": unblock_validation_mode,
            "prelab_contract_coverage": repo_ref(prelab_contract_coverage_path),
            "prelab_contract_coverage_validation": prelab_mode,
            "next_action_validation_run": repo_ref(next_action_validation_run_path),
            "next_action_validation_run_validation": next_action_validation_mode,
            "source_status_summary": source_summary,
        },
        "ready_for_lab_operator": ready_for_lab_operator,
        "blockers": blockers,
        "next_gate": {
            "package_id": action["package_id"],
            "action_type": action["action_type"],
            "wave": action["wave"],
            "priority": action["priority"],
            "validation_command": action.get("validation_command"),
            "execute_command": action.get("execute_command"),
            "execute_guard_env": action.get("execute_guard_env"),
            "claim_boundary": action.get("claim_boundary")
            or "Environment remediation only; does not acquire samples, publish manifests, train models, run inference, or run benchmarks.",
            "validation_run_evidence": next_action_validation,
        },
        "vx_policy": guarded_packet_vx_policy,
        "parallel_batches": parallel["recommended_batches"],
        "critical_path_head": critical_path["critical_path"][:3],
        "critical_path": critical_path["critical_path"],
        "execution_sequence": execution_sequence,
        "goal_completion_audit": goal_completion_audit,
        "summary": {
            "ready_for_lab_operator": ready_for_lab_operator,
            "goal_complete": goal_completion_audit["complete"],
            "completion_state": goal_completion_audit["completion_state"],
            "next_gate_package_id": action["package_id"],
            "next_gate_action_type": action["action_type"],
            "next_gate_validation_command": action.get("validation_command"),
            "next_gate_execute_command": action.get("execute_command"),
            "next_gate_execute_guard_env": action.get("execute_guard_env"),
            "next_gate_validation_run": repo_ref(next_action_validation_run_path),
            "next_gate_validation_run_ready": next_action_validation["ready_validation_only_evidence"],
            "next_gate_validation_run_returncode": next_action_validation["returncode"],
            "next_gate_validation_run_safety_assertions_passed": next_action_validation["safety_assertions_passed"],
            "next_gate_validation_run_guard_absent": next_action_validation["execute_guard_absent"],
            "next_gate_validation_run_matches_next_gate": next_action_validation["matches_next_gate"],
            "next_gate_validation_run_no_real_operation_evidence": next_action_validation["no_real_operation_evidence"],
            "next_gate_validation_run_data_root_outside_repo": next_action_validation["data_root_outside_repo"],
            "wave1_goal_snapshot_anchor_check_passed": source_summary["wave1_goal_snapshot_anchor_check_passed"],
            "wave1_lab_standby_readiness_ready": source_summary["wave1_lab_standby_readiness_ready"],
            "wave1_local_training_readiness_ready": source_summary["wave1_local_training_readiness_ready"],
            "wave1_packet_consistency_lab_standby_guard_proof_mismatch_count": source_summary[
                "wave1_packet_consistency_lab_standby_guard_proof_mismatch_count"
            ],
            "wave1_packet_consistency_ml_lab_standby_guards_unset": source_summary[
                "wave1_packet_consistency_ml_lab_standby_guards_unset"
            ],
            "wave1_pre_execution_transcript_contract_validation_before_run": source_summary[
                "wave1_pre_execution_transcript_contract_validation_before_run"
            ],
            "wave1_pre_execution_transcript_contract_valid_before_run": source_summary[
                "wave1_pre_execution_transcript_contract_valid_before_run"
            ],
            "wave1_pre_execution_transcript_contract_missing_before_run": source_summary[
                "wave1_pre_execution_transcript_contract_missing_before_run"
            ],
            "wave1_acceptance_intake_transcript_contract_validation": source_summary[
                "wave1_acceptance_intake_transcript_contract_validation"
            ],
            "wave1_acceptance_intake_transcript_contract_valid": source_summary[
                "wave1_acceptance_intake_transcript_contract_valid"
            ],
            "wave1_transcript_contract_valid_for_manifest_publish": source_summary[
                "wave1_transcript_contract_valid_for_manifest_publish"
            ],
            "wave1_acquisition_transcript_guarded_run_command_packet_sha256": source_summary[
                "wave1_acquisition_transcript_guarded_run_command_packet_sha256"
            ],
            "wave1_acquisition_transcript_stdout_sha256": source_summary["wave1_acquisition_transcript_stdout_sha256"],
            "wave1_acquisition_transcript_stderr_sha256": source_summary["wave1_acquisition_transcript_stderr_sha256"],
            "wave1_manifest_transcript_guarded_run_command_packet_sha256": source_summary[
                "wave1_manifest_transcript_guarded_run_command_packet_sha256"
            ],
            "wave1_manifest_transcript_stdout_sha256": source_summary["wave1_manifest_transcript_stdout_sha256"],
            "wave1_manifest_transcript_stderr_sha256": source_summary["wave1_manifest_transcript_stderr_sha256"],
            "wave1_transcript_hashes_match_between_receipts": source_summary[
                "wave1_transcript_hashes_match_between_receipts"
            ],
            "wave1_operator_path_steps": source_summary["wave1_operator_path_step_count"],
            "wave1_operator_publish_guard_env": source_summary["wave1_operator_publish_guard_env"],
            "wave1_guarded_run_command_packet_schema_validated": source_summary[
                "wave1_guarded_run_command_packet_schema_validated"
            ],
            **guarded_packet_vx_summary,
            "ready_validation_only_claims": len(ready_validation_only_claim_ids),
            "blocked_claims": len(blocked_claim_ids),
            "critical_path_steps": int(critical_path["summary"]["total_steps"]),
            "benchmark_actionability_ready": source_summary["benchmark_actionability_ready"],
            "benchmark_actionability_gap_count": source_summary["benchmark_actionability_gap_count"],
            "benchmark_actionability_queue_items": source_summary["benchmark_actionability_queue_items"],
            "benchmark_actionability_critical_path_steps": source_summary["benchmark_actionability_critical_path_steps"],
            "benchmark_actionability_handoff_files": source_summary["benchmark_actionability_handoff_files"],
            "benchmark_actionability_validation_only": source_summary["benchmark_actionability_validation_only"],
            "benchmark_standalone_detection_surface_covered": source_summary[
                "benchmark_standalone_detection_surface_covered"
            ],
            "benchmark_agent_onnx_detection_surface_covered": source_summary[
                "benchmark_agent_onnx_detection_surface_covered"
            ],
            "benchmark_tamandua_detection_surface_covered": source_summary["benchmark_tamandua_detection_surface_covered"],
            "benchmark_detection_surface_contract_ready": source_summary["benchmark_detection_surface_contract_ready"],
            "unblock_actionability_ready": source_summary["unblock_actionability_ready"],
            "unblock_total_items": source_summary["unblock_total_items"],
            "unblock_pending_items": source_summary["unblock_pending_items"],
            "unblock_items_with_resolution_command_exposure": source_summary[
                "unblock_items_with_resolution_command_exposure"
            ],
            "unblock_items_without_resolution_command_exposure": source_summary[
                "unblock_items_without_resolution_command_exposure"
            ],
            "unblock_handoff_items_with_resolution_command_exposure": source_summary[
                "unblock_handoff_items_with_resolution_command_exposure"
            ],
            "unblock_handoff_items_without_resolution_command_exposure": source_summary[
                "unblock_handoff_items_without_resolution_command_exposure"
            ],
            "critical_path_evidence_item_count": source_summary["critical_path_evidence_item_count"],
            "critical_path_evidence_usable_for_goal": source_summary["critical_path_evidence_usable_for_goal"],
            "execution_sequence_phases": len(execution_sequence),
            "goal_missing_requirements": len(goal_completion_audit["missing_requirement_ids"]),
            "goal_required_evidence_total": goal_completion_audit["evidence_status_summary"]["total_required_evidence"],
            "goal_present_required_evidence": goal_completion_audit["evidence_status_summary"]["present_required_evidence"],
            "goal_usable_required_evidence": goal_completion_audit["evidence_status_summary"]["usable_required_evidence"],
            "goal_missing_required_evidence": goal_completion_audit["evidence_status_summary"]["missing_required_evidence"],
            "goal_unusable_present_required_evidence": goal_completion_audit["evidence_status_summary"][
                "unusable_present_required_evidence"
            ],
            "next_unproven_requirement_id": goal_completion_audit["next_unproven_requirement"]["id"],
            "next_unproven_requirement_phase": goal_completion_audit["next_unproven_requirement"]["phase"],
            "next_unproven_execute_guard_env": goal_completion_audit["next_unproven_requirement"]["execute_guard_env"],
            "missing_requirement_ids": goal_completion_audit["missing_requirement_ids"],
            "missing_required_evidence_refs": missing_required_evidence_refs,
            "missing_required_evidence_by_requirement": missing_required_evidence_by_requirement,
            "platform_blockers": len(platform["blockers"]),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Execution Master Handoff",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for lab operator: `{report['ready_for_lab_operator']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Next Gate",
        "",
    ]
    for key, value in report["next_gate"].items():
        if key == "validation_run_evidence":
            continue
        lines.append(f"- `{key}`: `{value}`")
    evidence = report["next_gate"]["validation_run_evidence"]
    lines.extend(
        [
            "",
            "## Next Gate Validation Run",
            "",
            f"- artifact: `{evidence['artifact']}`",
            f"- artifact_validation: `{evidence['artifact_validation']}`",
            f"- mode: `{evidence['mode']}`",
            f"- returncode: `{evidence['returncode']}`",
            f"- execute_guard_absent: `{evidence['execute_guard_absent']}`",
            f"- selected_action_only: `{evidence['selected_action_only']}`",
            f"- no_real_operation_evidence: `{evidence['no_real_operation_evidence']}`",
            f"- data_root_outside_repo: `{evidence['data_root_outside_repo']}`",
            f"- matches_next_gate: `{evidence['matches_next_gate']}`",
            f"- ready_validation_only_evidence: `{evidence['ready_validation_only_evidence']}`",
        ]
    )
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source"]["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Critical Path Head", ""])
    for item in report["critical_path_head"]:
        lines.append(f"- step `{item['step']}` phase=`{item['phase']}` target=`{item['target']}`")
    lines.extend(["", "## Execution Sequence", ""])
    for item in report["execution_sequence"]:
        lines.append(f"### {item['order']}. {item['title']}")
        lines.append(f"- phase: `{item['phase']}`")
        lines.append(f"- state: `{item['current_state']}`")
        lines.append(f"- validation_launcher: `{item['validation_launcher']}`")
        lines.append(f"- execute_launcher: `{item['execute_launcher']}`")
        lines.append(f"- execute_guard_env: `{item['execute_guard_env']}`")
        if item["operator_subsequence"]:
            lines.append("- operator_subsequence:")
            for substep in item["operator_subsequence"]:
                guard = substep["guard_env"] or "none"
                lines.append(
                    f"  - `{substep['order']}` `{substep['step']}` "
                    f"guard=`{guard}` required_before=`{substep['required_before']}`"
                )
        lines.append(f"- pending_targets: `{', '.join(item['pending_targets']) if item['pending_targets'] else 'none'}`")
        lines.append(f"- impacted_lanes: `{', '.join(item['impacted_lanes']) if item['impacted_lanes'] else 'none'}`")
        lines.append("")
    audit = report["goal_completion_audit"]
    lines.extend(["## Goal Completion Audit", ""])
    lines.append(f"- complete: `{audit['complete']}`")
    lines.append(f"- completion_state: `{audit['completion_state']}`")
    lines.append(f"- missing_requirements: `{len(audit['missing_requirement_ids'])}`")
    evidence_summary = audit["evidence_status_summary"]
    lines.append(f"- required_evidence_total: `{evidence_summary['total_required_evidence']}`")
    lines.append(f"- present_required_evidence: `{evidence_summary['present_required_evidence']}`")
    lines.append(f"- usable_required_evidence: `{evidence_summary['usable_required_evidence']}`")
    lines.append(f"- missing_required_evidence: `{evidence_summary['missing_required_evidence']}`")
    lines.append(f"- unusable_present_required_evidence: `{evidence_summary['unusable_present_required_evidence']}`")
    next_unproven = audit["next_unproven_requirement"]
    lines.append(
        f"- next_unproven_requirement: `{next_unproven['id'] or 'none'}` "
        f"phase=`{next_unproven['phase'] or 'none'}` guard=`{next_unproven['execute_guard_env'] or 'none'}`"
    )
    lines.append("")
    for item in audit["requirements"]:
        lines.append(
            f"- `{item['id']}` phase=`{item['phase']}` status=`{item['status']}` "
            f"state=`{item['phase_state']}`"
        )
        for evidence in item["evidence"]:
            presence = "present" if evidence["present"] else "missing"
            usability = "usable" if evidence["usable"] else "not_usable"
            lines.append(f"  - {presence}/{usability}/{evidence['status']}: `{evidence['ref']}`")
    lines.append("")
    lines.extend(["## Full Critical Path", ""])
    for item in report["critical_path"]:
        lines.append(
            f"{item['step']}. `{item['phase']}` target=`{item['target']}` "
            f"lanes=`{', '.join(item['impacted_lanes'])}` items=`{', '.join(item['pending_item_ids'])}`"
        )
    lines.extend(["", "## Blockers", ""])
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--parallel-work-packages", type=Path, default=DEFAULT_PARALLEL)
    parser.add_argument("--platform-readiness-audit", type=Path, default=DEFAULT_PLATFORM)
    parser.add_argument("--wave1-operator-handoff-index", type=Path, default=DEFAULT_WAVE1_HANDOFF)
    parser.add_argument("--benchmark-critical-path", type=Path, default=DEFAULT_CRITICAL_PATH)
    parser.add_argument("--benchmark-actionability-audit", type=Path, default=DEFAULT_ACTIONABILITY_AUDIT)
    parser.add_argument("--unblock-validation-status", type=Path, default=DEFAULT_UNBLOCK_VALIDATION_STATUS)
    parser.add_argument("--prelab-contract-coverage", type=Path, default=DEFAULT_PRELAB_COVERAGE)
    parser.add_argument("--next-action-validation-run", type=Path, default=DEFAULT_NEXT_ACTION_VALIDATION_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--report-id", default="20260621T_ml_execution_master_handoff_post_platform_onnx_runtime")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            execution_status_path=args.execution_status,
            parallel_work_packages_path=args.parallel_work_packages,
            platform_readiness_path=args.platform_readiness_audit,
            wave1_operator_handoff_path=args.wave1_operator_handoff_index,
            benchmark_critical_path_path=args.benchmark_critical_path,
            benchmark_actionability_audit_path=args.benchmark_actionability_audit,
            unblock_validation_status_path=args.unblock_validation_status,
            prelab_contract_coverage_path=args.prelab_contract_coverage,
            next_action_validation_run_path=args.next_action_validation_run,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_execution_master_handoff={'ready' if report['ready_for_lab_operator'] else 'blocked'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
