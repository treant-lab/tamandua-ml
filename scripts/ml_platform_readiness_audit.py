#!/usr/bin/env python3
"""
Build a no-execution readiness audit for the Tamandua ML platform plan.

This audit consolidates Wave 1, Wave 2, and Wave 3 readiness evidence. It does
not acquire samples, train models, export ONNX, run inference, build fixtures,
or contact live services.
"""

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
    BENCHMARK_SCHEMA,
    DATASET_SCHEMA,
    MODEL_CONTRACT_SCHEMA,
    WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA,
    WAVE1_ACQUISITION_RECEIPT_SCHEMA,
    WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA,
    WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
    WAVE1_GO_NO_GO_SCHEMA,
    WAVE2_ML1_READINESS_SCHEMA,
    WAVE2_ML2_ML3_READINESS_SCHEMA,
    WAVE2_ML4_READINESS_SCHEMA,
    WAVE3_ML5_READINESS_SCHEMA,
    WAVE3_ML6_READINESS_SCHEMA,
    ContractError,
    validate_contract,
    validate_benchmark_report,
    validate_dataset_manifest,
    validate_model_contract,
    validate_wave1_acceptance_checklist,
    validate_wave1_acquisition_receipt,
    validate_wave1_acquisition_transcript,
    validate_wave1_go_no_go,
    validate_wave1_manifest_publish_receipt,
    validate_wave2_ml1_readiness,
    validate_wave2_ml2_ml3_readiness,
    validate_wave2_ml4_readiness,
    validate_wave3_ml5_readiness,
    validate_wave3_ml6_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"


READINESS_INPUTS = [
    {
        "lane": "Wave 1",
        "name": "guarded_real_acquisition",
        "path_arg": "wave1_go_no_go",
        "ready_field": "go_for_guarded_real_acquisition",
        "schema": WAVE1_GO_NO_GO_SCHEMA,
        "validator": validate_wave1_go_no_go,
        "ready_blocker": "wave1_guarded_acquisition_not_go",
    },
    {
        "lane": "Wave 2",
        "name": "ml1_candidate",
        "path_arg": "wave2_ml1_readiness",
        "ready_field": "ready_for_ml1_candidate",
        "schema": WAVE2_ML1_READINESS_SCHEMA,
        "validator": validate_wave2_ml1_readiness,
        "ready_blocker": "ml1_candidate_not_ready",
    },
    {
        "lane": "Wave 2",
        "name": "ml2_ml3_parity",
        "path_arg": "wave2_ml2_ml3_readiness",
        "ready_field": "ready_for_ml2_ml3_parity",
        "schema": WAVE2_ML2_ML3_READINESS_SCHEMA,
        "validator": validate_wave2_ml2_ml3_readiness,
        "ready_blocker": "ml2_ml3_parity_not_ready",
    },
    {
        "lane": "Wave 2",
        "name": "ml4_service_benchmark",
        "path_arg": "wave2_ml4_readiness",
        "ready_field": "ready_for_ml4_service_benchmark",
        "schema": WAVE2_ML4_READINESS_SCHEMA,
        "validator": validate_wave2_ml4_readiness,
        "ready_blocker": "ml4_service_benchmark_not_ready",
    },
    {
        "lane": "Wave 3",
        "name": "ml5_pipeline_replay",
        "path_arg": "wave3_ml5_readiness",
        "ready_field": "ready_for_ml5_pipeline_replay",
        "schema": WAVE3_ML5_READINESS_SCHEMA,
        "validator": validate_wave3_ml5_readiness,
        "ready_blocker": "ml5_pipeline_replay_not_ready",
    },
    {
        "lane": "Wave 3",
        "name": "ml6_cross_time_holdout",
        "path_arg": "wave3_ml6_readiness",
        "ready_field": "ready_for_ml6_holdout",
        "schema": WAVE3_ML6_READINESS_SCHEMA,
        "validator": validate_wave3_ml6_readiness,
        "ready_blocker": "ml6_cross_time_holdout_not_ready",
    },
]

GOAL_PHASE_BY_REQUIREMENT = {
    "wave1_governed_acquisition": "01-wave1-manifest-publication",
    "wave1_sanitized_manifest": "01-wave1-manifest-publication",
    "ml1_model_quality": "02-ml1-candidate-quality",
    "ml1_model_contract_and_card": "02-ml1-candidate-quality",
    "ml2_pytorch_onnx_parity": "03-onnx-agent-parity",
    "ml3_agent_onnx_parity": "03-onnx-agent-parity",
    "ml4_service_benchmark": "04-service-benchmark",
    "ml5_tamandua_replay": "05-platform-replay",
    "ml6_cross_time_holdout": "06-cross-time-holdout",
    "public_claim_evidence_boundary": "00-claim-boundary",
}

GOAL_EXECUTE_GUARD_BY_REQUIREMENT = {
    "wave1_governed_acquisition": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "wave1_sanitized_manifest": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
    "ml1_model_quality": "TAMANDUA_ALLOW_ML_TRAINING",
    "ml1_model_contract_and_card": "TAMANDUA_ALLOW_ML_TRAINING",
    "ml2_pytorch_onnx_parity": "TAMANDUA_ALLOW_ML_PARITY",
    "ml3_agent_onnx_parity": "TAMANDUA_ALLOW_ML_PARITY",
    "ml4_service_benchmark": "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
    "ml5_tamandua_replay": "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
    "ml6_cross_time_holdout": "TAMANDUA_ALLOW_ML_HOLDOUT",
    "public_claim_evidence_boundary": "none",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def validate_ref(path: Path, schema: Path, validator: Any) -> tuple[bool, str, dict[str, Any] | None]:
    try:
        mode = validate_contract(path, schema, validator)
        return True, f"{path} ({mode})", load_json(path)
    except (ContractError, OSError, ValueError) as exc:
        return False, str(exc), None


def artifact_state(path: Path, *, artifact_name: str = "") -> dict[str, Any]:
    exists = path.exists()
    state: dict[str, Any] = {"path": str(path), "exists": exists, "usable": exists, "status": "usable" if exists else "missing"}
    if not exists:
        return state
    if path.is_file() and path.stat().st_size == 0:
        state.update({"usable": False, "status": "empty_file"})
        return state

    def load_payload() -> dict[str, Any] | None:
        try:
            return load_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            state.update({"usable": False, "status": "invalid_json"})
            return None

    def validate_payload(schema: Path, validator: Any) -> dict[str, Any] | None:
        try:
            validate_contract(path, schema, validator)
            return load_json(path)
        except (ContractError, OSError, ValueError, json.JSONDecodeError):
            state.update({"usable": False, "status": "invalid_content"})
            return None

    if artifact_name == "wave1_acquisition_transcript":
        payload = validate_payload(WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA, validate_wave1_acquisition_transcript)
        if payload is not None:
            guard_env = payload.get("guard_env", {})
            usable = (
                int(payload.get("returncode", -1)) == 0
                and bool(payload.get("data_root_outside_repo")) is True
                and guard_env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1"
            )
            state.update({"usable": usable, "status": "usable" if usable else "blocked_artifact"})
    elif artifact_name == "wave1_acquisition_receipt":
        payload = validate_payload(WAVE1_ACQUISITION_RECEIPT_SCHEMA, validate_wave1_acquisition_receipt)
        if payload is not None:
            usable = bool(payload.get("ready_for_manifest_publish")) and not payload.get("blockers")
            state.update({"usable": usable, "status": "usable" if usable else "blocked_artifact"})
    elif artifact_name == "wave1_manifest_publish_receipt":
        payload = validate_payload(WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA, validate_wave1_manifest_publish_receipt)
        if payload is not None:
            usable = bool(payload.get("manifest_publish_complete")) and not payload.get("blockers")
            state.update({"usable": usable, "status": "usable" if usable else "blocked_artifact"})
    elif artifact_name == "wave1_acceptance_checklist":
        payload = validate_payload(WAVE1_ACCEPTANCE_CHECKLIST_SCHEMA, validate_wave1_acceptance_checklist)
        if payload is not None:
            usable = bool(payload.get("accepted_for_ml1")) and not payload.get("blockers")
            state.update({"usable": usable, "status": "usable" if usable else "blocked_artifact"})
    elif artifact_name == "dataset_manifest":
        payload = validate_payload(DATASET_SCHEMA, validate_dataset_manifest)
        if payload is not None:
            metadata = payload.get("metadata", {})
            samples = payload.get("samples", [])
            usable = (
                payload.get("kind") == "MLDatasetManifest"
                and metadata.get("dataset_id") == "ml-prod-candidate-v1"
                and metadata.get("purpose") != "smoke"
                and isinstance(samples, list)
                and bool(samples)
            )
            state.update({"usable": usable, "status": "usable" if usable else "invalid_content"})
    elif artifact_name in {
        "ml1_report",
        "ml2_report",
        "ml3_agent_parity_report",
        "ml4_service_report",
        "ml5_pipeline_report",
        "ml6_holdout_report",
    }:
        payload = validate_payload(BENCHMARK_SCHEMA, validate_benchmark_report)
        expected_lane = {
            "ml1_report": "ML-1",
            "ml2_report": "ML-2",
            "ml3_agent_parity_report": "ML-3",
            "ml4_service_report": "ML-4",
            "ml5_pipeline_report": "ML-5",
            "ml6_holdout_report": "ML-6",
        }[artifact_name]
        if payload is not None:
            if payload.get("lane") != expected_lane:
                state.update({"usable": False, "status": "wrong_lane"})
            elif payload.get("quality_gate", {}).get("status") != "pass":
                state.update({"usable": False, "status": "quality_gate_not_pass"})
            elif "smoke" in str(payload.get("claim_boundary", "")).lower() or "smoke" in str(payload.get("dataset", {}).get("dataset_id", "")).lower():
                state.update({"usable": False, "status": "smoke_artifact"})
            else:
                state.update({"usable": True, "status": "usable"})
    elif artifact_name == "model_contract":
        payload = validate_payload(MODEL_CONTRACT_SCHEMA, validate_model_contract)
        if payload is not None:
            quality_status = str(payload.get("quality_gates", {}).get("status", ""))
            claim_boundary = str(payload.get("metadata", {}).get("claim_boundary", "")).lower()
            if "smoke" in claim_boundary or "synthetic" in claim_boundary:
                state.update({"usable": False, "status": "smoke_artifact"})
            elif quality_status != "pass":
                state.update({"usable": False, "status": "quality_gate_not_pass"})
            else:
                state.update({"usable": True, "status": "usable"})
    elif artifact_name == "model_card":
        text = path.read_text(encoding="utf-8", errors="replace").lower()
        usable = "ml-prod-candidate-v1" in text and "ml-1" in text and "smoke" not in text and "synthetic" not in text
        state.update({"usable": usable, "status": "usable" if usable else "invalid_content"})
    elif artifact_name == "onnx_model":
        state.update({"usable": path.is_file() and path.stat().st_size > 0, "status": "usable" if path.is_file() and path.stat().st_size > 0 else "invalid_content"})
    elif artifact_name == "public_claim_evidence_boundary":
        state.update({"usable": exists, "status": "usable" if exists else "missing"})
    else:
        load_payload()
    return state


def requirement_state(
    *,
    requirement_id: str,
    lane: str,
    title: str,
    evidence: list[Path],
    blockers: list[str],
) -> dict[str, Any]:
    evidence_refs = [artifact_state(path, artifact_name=artifact_name(path)) for path in evidence]
    missing_refs = [state["path"] for state in evidence_refs if not state["exists"]]
    unusable_refs = [state for state in evidence_refs if state["exists"] and not state["usable"]]
    status = "proven" if not blockers and not missing_refs and not unusable_refs else "missing" if missing_refs else "incomplete"
    return {
        "requirement_id": requirement_id,
        "lane": lane,
        "title": title,
        "status": status,
        "evidence_refs": evidence_refs,
        "blockers": [
            *blockers,
            *[f"missing_evidence:{ref}" for ref in missing_refs],
            *[f"unusable_evidence:{state['status']}:{state['path']}" for state in unusable_refs],
        ],
    }


def goal_snapshot_from_requirements(requirements: list[dict[str, Any]]) -> dict[str, Any]:
    goal_requirements = [
        requirement
        for requirement in requirements
        if str(requirement["requirement_id"]) != "public_claim_evidence_boundary"
    ]
    missing_requirements = [requirement for requirement in goal_requirements if requirement["status"] != "proven"]
    evidence_refs = [evidence for requirement in requirements for evidence in requirement["evidence_refs"]]
    status_counts: dict[str, int] = {}
    for evidence in evidence_refs:
        status = str(evidence["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    next_requirement = missing_requirements[0] if missing_requirements else None
    if next_requirement is None:
        next_unproven = {
            "id": "none",
            "phase": "complete",
            "phase_state": "complete",
            "execute_guard_env": "none",
            "pending_targets": [],
            "required_evidence": [],
            "missing_or_unusable_evidence": [],
        }
    else:
        requirement_id = str(next_requirement["requirement_id"])
        required_evidence = [str(evidence["path"]) for evidence in next_requirement["evidence_refs"]]
        missing_or_unusable = [
            str(evidence["path"])
            for evidence in next_requirement["evidence_refs"]
            if not bool(evidence["exists"]) or not bool(evidence["usable"])
        ]
        pending_targets = [
            str(blocker).split(":", 1)[-1]
            for blocker in next_requirement["blockers"]
            if not str(blocker).startswith(("missing_evidence:", "unusable_evidence:"))
        ]
        next_unproven = {
            "id": requirement_id,
            "phase": GOAL_PHASE_BY_REQUIREMENT.get(requirement_id, "unknown"),
            "phase_state": "ready_validation_only",
            "execute_guard_env": GOAL_EXECUTE_GUARD_BY_REQUIREMENT.get(requirement_id, "unknown"),
            "pending_targets": pending_targets,
            "required_evidence": required_evidence,
            "missing_or_unusable_evidence": missing_or_unusable,
        }
    return {
        "goal_complete": not missing_requirements,
        "completion_state": "complete" if not missing_requirements else "partial_evidence",
        "goal_missing_requirements": len(missing_requirements),
        "goal_required_evidence_total": len(evidence_refs),
        "goal_present_required_evidence": sum(1 for evidence in evidence_refs if evidence["exists"]),
        "goal_usable_required_evidence": sum(1 for evidence in evidence_refs if evidence["usable"]),
        "goal_missing_required_evidence": sum(1 for evidence in evidence_refs if not evidence["exists"]),
        "goal_unusable_present_required_evidence": sum(
            1 for evidence in evidence_refs if evidence["exists"] and not evidence["usable"]
        ),
        "next_unproven_requirement_id": str(next_unproven["id"]),
        "next_unproven_requirement_phase": str(next_unproven["phase"]),
        "next_unproven_execute_guard_env": str(next_unproven["execute_guard_env"]),
        "missing_requirement_ids": [str(requirement["requirement_id"]) for requirement in missing_requirements],
        "evidence_status_summary": {
            "total_required_evidence": len(evidence_refs),
            "present_required_evidence": sum(1 for evidence in evidence_refs if evidence["exists"]),
            "usable_required_evidence": sum(1 for evidence in evidence_refs if evidence["usable"]),
            "missing_required_evidence": sum(1 for evidence in evidence_refs if not evidence["exists"]),
            "unusable_present_required_evidence": sum(
                1 for evidence in evidence_refs if evidence["exists"] and not evidence["usable"]
            ),
            "by_status": status_counts,
        },
        "next_unproven_requirement": next_unproven,
    }


def unblock_action_for_requirement(requirement: dict[str, Any]) -> str:
    requirement_id = str(requirement["requirement_id"])
    actions = {
        "wave1_governed_acquisition": (
            "Run the guarded Wave 1 acquisition packet in the isolated lab, then publish the validated "
            "acquisition transcript and receipt."
        ),
        "wave1_sanitized_manifest": (
            "Publish the sanitized production candidate dataset manifest and Wave 1 acceptance checklist after "
            "the governed acquisition receipt is usable."
        ),
        "ml1_model_quality": (
            "Train/evaluate the ML-1 candidate against the production candidate dataset and publish a passing "
            "standalone benchmark report."
        ),
        "ml1_model_contract_and_card": (
            "Generate the candidate model contract and model card from passing ML-1 evidence."
        ),
        "ml2_pytorch_onnx_parity": (
            "Export the candidate ONNX model and publish PyTorch versus ONNX parity evidence."
        ),
        "ml3_agent_onnx_parity": (
            "Run the Rust agent ONNX parity benchmark with the exported candidate model."
        ),
        "ml4_service_benchmark": (
            "Run the live FastAPI ML service benchmark with the production candidate model contract."
        ),
        "ml5_tamandua_replay": (
            "Run the full Tamandua replay benchmark with ML-1, ML-3, and ML-4 evidence linked."
        ),
        "ml6_cross_time_holdout": (
            "Run the cross-time holdout benchmark against the governed holdout window."
        ),
    }
    return actions.get(requirement_id, "Resolve the requirement blockers, publish its evidence, and rerun readiness.")


def next_unblock_actions_from_requirements(requirements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for requirement in requirements:
        if str(requirement["requirement_id"]) == "public_claim_evidence_boundary":
            continue
        if str(requirement["status"]) == "proven":
            continue
        requirement_id = str(requirement["requirement_id"])
        actions.append(
            {
                "order": len(actions) + 1,
                "requirement_id": requirement_id,
                "lane": str(requirement["lane"]),
                "phase": GOAL_PHASE_BY_REQUIREMENT.get(requirement_id, "unknown"),
                "execute_guard_env": GOAL_EXECUTE_GUARD_BY_REQUIREMENT.get(requirement_id, "unknown"),
                "status": str(requirement["status"]),
                "action": unblock_action_for_requirement(requirement),
                "evidence_refs": [str(evidence["path"]) for evidence in requirement["evidence_refs"]],
                "blockers": [str(blocker) for blocker in requirement["blockers"]],
            }
        )
    return actions


def artifact_name(path: Path) -> str:
    name = path.name
    if name == "20260604T-ml-wave1-real-acquisition-transcript.json":
        return "wave1_acquisition_transcript"
    if name == "20260604T-ml-wave1-acquisition-receipt.json":
        return "wave1_acquisition_receipt"
    if name == "20260604T-ml-wave1-manifest-publish-receipt.json":
        return "wave1_manifest_publish_receipt"
    if name == "20260604T-ml-wave1-acceptance-checklist.json":
        return "wave1_acceptance_checklist"
    if name == "ml-prod-candidate-v1-dataset-manifest.json":
        return "dataset_manifest"
    if name == "ml-prod-candidate-v1-ml1.json":
        return "ml1_report"
    if name == "ml-prod-candidate-v1-model-contract.json":
        return "model_contract"
    if name == "ml-prod-candidate-v1-model-card.md":
        return "model_card"
    if name == "malware_smell.onnx":
        return "onnx_model"
    if name == "ml-prod-candidate-v1-ml2-parity.json":
        return "ml2_report"
    if name == "ml-prod-candidate-v1-ml3-agent-parity.json":
        return "ml3_agent_parity_report"
    if name == "ml-prod-candidate-v1-ml4-api.json":
        return "ml4_service_report"
    if name == "ml-prod-candidate-v1-ml5-pipeline.json":
        return "ml5_pipeline_report"
    if name == "ml-prod-candidate-v1-ml6-holdout.json":
        return "ml6_holdout_report"
    if name == "ml_public_claims_guard.py":
        return "public_claim_evidence_boundary"
    return ""


def build_report(
    *,
    report_id: str,
    wave1_go_no_go: Path,
    wave2_ml1_readiness: Path,
    wave2_ml2_ml3_readiness: Path,
    wave2_ml4_readiness: Path,
    wave3_ml5_readiness: Path,
    wave3_ml6_readiness: Path,
    wave1_acquisition_transcript: Path,
    wave1_acquisition_receipt: Path,
    wave1_manifest_publish_receipt: Path,
    wave1_acceptance_checklist: Path,
    dataset_manifest: Path,
    ml1_report: Path,
    model_contract: Path,
    model_card: Path,
    onnx_model: Path,
    ml2_report: Path,
    ml3_agent_parity_report: Path,
    ml4_service_report: Path,
    ml5_pipeline_report: Path,
    ml6_holdout_report: Path,
) -> dict[str, Any]:
    paths = {
        "wave1_go_no_go": wave1_go_no_go,
        "wave2_ml1_readiness": wave2_ml1_readiness,
        "wave2_ml2_ml3_readiness": wave2_ml2_ml3_readiness,
        "wave2_ml4_readiness": wave2_ml4_readiness,
        "wave3_ml5_readiness": wave3_ml5_readiness,
        "wave3_ml6_readiness": wave3_ml6_readiness,
    }
    lane_states: list[dict[str, Any]] = []
    blockers: list[str] = []

    for spec in READINESS_INPUTS:
        path = paths[spec["path_arg"]]
        valid, detail, payload = validate_ref(path, spec["schema"], spec["validator"])
        ready = bool(payload and payload.get(spec["ready_field"]))
        report_blockers = list(payload.get("blockers", [])) if payload else []
        if not valid:
            blockers.append(f"invalid_readiness:{spec['name']}")
            report_blockers.append(f"invalid_readiness:{detail}")
        if valid and not ready:
            blockers.append(spec["ready_blocker"])
            if not report_blockers:
                report_blockers.append(spec["ready_blocker"])
        for blocker in report_blockers:
            blockers.append(f"{spec['name']}:{blocker}")
        lane_states.append(
            {
                "lane": spec["lane"],
                "name": spec["name"],
                "evidence_ref": str(path),
                "valid": valid,
                "ready": ready,
                "ready_field": spec["ready_field"],
                "detail": detail,
                "blockers": report_blockers,
            }
        )

    required_artifacts = {
        "wave1_acquisition_transcript": artifact_state(wave1_acquisition_transcript, artifact_name="wave1_acquisition_transcript"),
        "wave1_acquisition_receipt": artifact_state(wave1_acquisition_receipt, artifact_name="wave1_acquisition_receipt"),
        "wave1_manifest_publish_receipt": artifact_state(wave1_manifest_publish_receipt, artifact_name="wave1_manifest_publish_receipt"),
        "wave1_acceptance_checklist": artifact_state(wave1_acceptance_checklist, artifact_name="wave1_acceptance_checklist"),
        "dataset_manifest": artifact_state(dataset_manifest, artifact_name="dataset_manifest"),
        "ml1_report": artifact_state(ml1_report, artifact_name="ml1_report"),
        "model_contract": artifact_state(model_contract, artifact_name="model_contract"),
        "model_card": artifact_state(model_card, artifact_name="model_card"),
        "onnx_model": artifact_state(onnx_model, artifact_name="onnx_model"),
        "ml2_report": artifact_state(ml2_report, artifact_name="ml2_report"),
        "ml3_agent_parity_report": artifact_state(ml3_agent_parity_report, artifact_name="ml3_agent_parity_report"),
        "ml4_service_report": artifact_state(ml4_service_report, artifact_name="ml4_service_report"),
        "ml5_pipeline_report": artifact_state(ml5_pipeline_report, artifact_name="ml5_pipeline_report"),
        "ml6_holdout_report": artifact_state(ml6_holdout_report, artifact_name="ml6_holdout_report"),
    }
    for name, state in required_artifacts.items():
        if not state["exists"]:
            blockers.append(f"missing_artifact:{name}")
        elif not state["usable"]:
            blockers.append(f"unusable_artifact:{name}:{state['status']}")

    lane_blockers = {state["name"]: list(state["blockers"]) for state in lane_states}
    completion_requirements = [
        requirement_state(
            requirement_id="wave1_governed_acquisition",
            lane="Wave 1",
            title="Governed MalwareBazaar/goodware acquisition completed in isolated lab",
            evidence=[wave1_acquisition_transcript, wave1_acquisition_receipt],
            blockers=lane_blockers["guarded_real_acquisition"],
        ),
        requirement_state(
            requirement_id="wave1_sanitized_manifest",
            lane="Wave 1",
            title="Sanitized production candidate dataset manifest published",
            evidence=[wave1_manifest_publish_receipt, wave1_acceptance_checklist, dataset_manifest],
            blockers=[],
        ),
        requirement_state(
            requirement_id="ml1_model_quality",
            lane="ML-1",
            title="Standalone model quality benchmark completed against production candidate dataset",
            evidence=[ml1_report],
            blockers=lane_blockers["ml1_candidate"],
        ),
        requirement_state(
            requirement_id="ml1_model_contract_and_card",
            lane="ML-1",
            title="Candidate model contract and model card generated from ML-1 evidence",
            evidence=[model_contract, model_card],
            blockers=lane_blockers["ml1_candidate"],
        ),
        requirement_state(
            requirement_id="ml2_pytorch_onnx_parity",
            lane="ML-2",
            title="PyTorch versus ONNX parity benchmark completed",
            evidence=[onnx_model, ml2_report],
            blockers=lane_blockers["ml2_ml3_parity"],
        ),
        requirement_state(
            requirement_id="ml3_agent_onnx_parity",
            lane="ML-3",
            title="Agent-side ONNX parity benchmark completed with Rust agent evidence",
            evidence=[onnx_model, ml3_agent_parity_report],
            blockers=lane_blockers["ml2_ml3_parity"],
        ),
        requirement_state(
            requirement_id="ml4_service_benchmark",
            lane="ML-4",
            title="Live FastAPI ML service benchmark completed",
            evidence=[ml4_service_report],
            blockers=lane_blockers["ml4_service_benchmark"],
        ),
        requirement_state(
            requirement_id="ml5_tamandua_replay",
            lane="ML-5",
            title="Full Tamandua replay benchmark completed with ML candidate linked",
            evidence=[ml5_pipeline_report],
            blockers=lane_blockers["ml5_pipeline_replay"],
        ),
        requirement_state(
            requirement_id="ml6_cross_time_holdout",
            lane="ML-6",
            title="Cross-time holdout benchmark completed against governed holdout",
            evidence=[ml6_holdout_report],
            blockers=lane_blockers["ml6_cross_time_holdout"],
        ),
        requirement_state(
            requirement_id="public_claim_evidence_boundary",
            lane="ML-0",
            title="Public ML claims remain bounded until all ML-1..ML-6 evidence is proven",
            evidence=[ROOT / "tools/detection_validation/ml_public_claims_guard.py"],
            blockers=[],
        ),
    ]
    completion_summary = {
        "total_requirements": len(completion_requirements),
        "proven": sum(1 for item in completion_requirements if item["status"] == "proven"),
        "incomplete": sum(1 for item in completion_requirements if item["status"] == "incomplete"),
        "missing": sum(1 for item in completion_requirements if item["status"] == "missing"),
        "goal_ready": all(item["status"] == "proven" for item in completion_requirements),
        **goal_snapshot_from_requirements(completion_requirements),
    }
    next_unblock_actions = next_unblock_actions_from_requirements(completion_requirements)

    production_candidate_ready = (
        not blockers
        and all(state["valid"] and state["ready"] for state in lane_states)
        and completion_summary["goal_ready"]
    )
    return {
        "api_version": "tamandua.io/ml-platform-readiness-audit/v1",
        "kind": "MLPlatformReadinessAudit",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-platform-readiness-audit",
            "claim_boundary": (
                "No-execution ML platform readiness audit only. Does not acquire samples, train models, "
                "export ONNX, run inference, build fixtures, run benchmarks, or contact live services."
            ),
        },
        "source": {
            "readiness_inputs": {name: str(path) for name, path in paths.items()},
        },
        "production_candidate_ready": production_candidate_ready,
        "blockers": blockers,
        "lane_states": lane_states,
        "required_artifacts": required_artifacts,
        "completion_summary": completion_summary,
        "completion_requirements": completion_requirements,
        "next_unblock_actions": next_unblock_actions,
        "next_operator_action": (
            "Production candidate evidence is complete; run the final contract validator before promotion."
            if production_candidate_ready
            else "Continue the guarded ML execution queue in dependency order: Wave 1 acquisition, sanitized manifest publication, ML-1, ML-2/ML-3, ML-4, ML-5, then ML-6."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Platform Readiness Audit",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Production candidate ready: `{report['production_candidate_ready']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Blockers",
        "",
    ]
    if report["blockers"]:
        lines.extend(f"- `{blocker}`" for blocker in report["blockers"])
    else:
        lines.append("- `none`")
    lines.extend(["", "## Lane States", ""])
    for state in report["lane_states"]:
        lines.append(
            f"- `{state['name']}` ({state['lane']}): valid=`{state['valid']}`, ready=`{state['ready']}` - {state['detail']}"
        )
    lines.extend(["", "## Required Artifacts", ""])
    for name, state in report["required_artifacts"].items():
        lines.append(
            f"- `{name}`: exists=`{state['exists']}` usable=`{state['usable']}` status=`{state['status']}` path=`{state['path']}`"
        )
    lines.extend(
        [
            "",
            "## Completion Summary",
            "",
            f"- Total requirements: `{report['completion_summary']['total_requirements']}`",
            f"- Proven: `{report['completion_summary']['proven']}`",
            f"- Incomplete: `{report['completion_summary']['incomplete']}`",
            f"- Missing: `{report['completion_summary']['missing']}`",
            f"- Goal ready: `{report['completion_summary']['goal_ready']}`",
            "",
            "## Completion Requirements",
            "",
        ]
    )
    for item in report["completion_requirements"]:
        lines.append(
            f"- `{item['requirement_id']}` ({item['lane']}): status=`{item['status']}` - {item['title']}"
        )
    lines.extend(["", "## Next Unblock Actions", ""])
    if report["next_unblock_actions"]:
        for item in report["next_unblock_actions"]:
            lines.append(
                f"- `{item['order']}` `{item['requirement_id']}` ({item['phase']}): {item['action']}"
            )
    else:
        lines.append("- `none`")
    lines.extend(["", "## Next Operator Action", "", report["next_operator_action"], ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave1-go-no-go", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-go-no-go.json")
    parser.add_argument("--wave2-ml1-readiness", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave2-ml1-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--wave2-ml2-ml3-readiness", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--wave2-ml4-readiness", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave2-ml4-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--wave3-ml5-readiness", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave3-ml5-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--wave3-ml6-readiness", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave3-ml6-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--wave1-acquisition-transcript", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.json")
    parser.add_argument("--wave1-acquisition-receipt", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json")
    parser.add_argument("--wave1-manifest-publish-receipt", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.json")
    parser.add_argument("--wave1-acceptance-checklist", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-acceptance-checklist.json")
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json")
    parser.add_argument("--ml1-report", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-ml1.json")
    parser.add_argument("--model-contract", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-model-contract.json")
    parser.add_argument("--model-card", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-model-card.md")
    parser.add_argument(
        "--onnx-model",
        type=Path,
        default=DEFAULT_RUNS / "ml-prod-candidate-v1-artifacts/malware_smell.onnx",
    )
    parser.add_argument("--ml2-report", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-ml2-parity.json")
    parser.add_argument("--ml3-agent-parity-report", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-ml3-agent-parity.json")
    parser.add_argument("--ml4-service-report", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-ml4-api.json")
    parser.add_argument("--ml5-pipeline-report", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-ml5-pipeline.json")
    parser.add_argument("--ml6-holdout-report", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-ml6-holdout.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-platform-readiness-post-win-template-gate-threading.md")
    parser.add_argument("--report-id", default="20260621T_ml_platform_readiness_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        wave1_go_no_go=args.wave1_go_no_go,
        wave2_ml1_readiness=args.wave2_ml1_readiness,
        wave2_ml2_ml3_readiness=args.wave2_ml2_ml3_readiness,
        wave2_ml4_readiness=args.wave2_ml4_readiness,
        wave3_ml5_readiness=args.wave3_ml5_readiness,
        wave3_ml6_readiness=args.wave3_ml6_readiness,
        wave1_acquisition_transcript=args.wave1_acquisition_transcript,
        wave1_acquisition_receipt=args.wave1_acquisition_receipt,
        wave1_manifest_publish_receipt=args.wave1_manifest_publish_receipt,
        wave1_acceptance_checklist=args.wave1_acceptance_checklist,
        dataset_manifest=args.dataset_manifest,
        ml1_report=args.ml1_report,
        model_contract=args.model_contract,
        model_card=args.model_card,
        onnx_model=args.onnx_model,
        ml2_report=args.ml2_report,
        ml3_agent_parity_report=args.ml3_agent_parity_report,
        ml4_service_report=args.ml4_service_report,
        ml5_pipeline_report=args.ml5_pipeline_report,
        ml6_holdout_report=args.ml6_holdout_report,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    state = "ready" if report["production_candidate_ready"] else "blocked"
    print(f"ml_platform_readiness={state} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
