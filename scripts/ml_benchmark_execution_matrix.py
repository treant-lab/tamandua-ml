#!/usr/bin/env python3
"""
Emit a no-execution benchmark execution matrix for Tamandua ML lanes.

The matrix turns the benchmark plan into a machine-checkable artifact. It does
not acquire samples, train models, export ONNX, run inference, run benchmarks,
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
DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
TOOLS = ROOT / "tools" / "detection_validation"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    EXECUTION_STATUS_SCHEMA,
    ML_PARALLEL_WORK_PACKAGES_SCHEMA,
    ML_PLATFORM_READINESS_AUDIT_SCHEMA,
    run_jsonschema,
    validate_execution_status,
    validate_ml_parallel_work_packages,
    validate_ml_platform_readiness_audit,
)


BENCHMARK_MODALITIES = {
    "ML-0": {
        "mode": "pipeline_smoke",
        "execution_surface": "planning_smoke",
        "detection_target": "none",
        "integration_level": "contract_only",
        "requires_candidate_model": False,
        "requires_agent_onnx": False,
        "requires_tamandua_integration": False,
    },
    "ML-1": {
        "mode": "standalone_model_detection",
        "execution_surface": "python_model",
        "detection_target": "model_verdict",
        "integration_level": "standalone",
        "requires_candidate_model": True,
        "requires_agent_onnx": False,
        "requires_tamandua_integration": False,
    },
    "ML-2": {
        "mode": "pytorch_onnx_parity",
        "execution_surface": "python_onnxruntime",
        "detection_target": "onnx_verdict_parity",
        "integration_level": "export_parity",
        "requires_candidate_model": True,
        "requires_agent_onnx": False,
        "requires_tamandua_integration": False,
    },
    "ML-3": {
        "mode": "agent_onnx_local_detection",
        "execution_surface": "rust_agent_onnx",
        "detection_target": "agent_local_verdict",
        "integration_level": "agent_local",
        "requires_candidate_model": True,
        "requires_agent_onnx": True,
        "requires_tamandua_integration": True,
    },
    "ML-4": {
        "mode": "tamandua_service_detection",
        "execution_surface": "fastapi_ml_service",
        "detection_target": "service_prediction_response",
        "integration_level": "service_api",
        "requires_candidate_model": True,
        "requires_agent_onnx": False,
        "requires_tamandua_integration": True,
    },
    "ML-5": {
        "mode": "tamandua_end_to_end_replay",
        "execution_surface": "tamandua_platform_replay",
        "detection_target": "pipeline_alert_and_verdict",
        "integration_level": "full_platform",
        "requires_candidate_model": True,
        "requires_agent_onnx": True,
        "requires_tamandua_integration": True,
    },
    "ML-6": {
        "mode": "cross_time_holdout_detection",
        "execution_surface": "python_model_holdout",
        "detection_target": "post_cutoff_model_verdict",
        "integration_level": "robustness_holdout",
        "requires_candidate_model": True,
        "requires_agent_onnx": False,
        "requires_tamandua_integration": False,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def validate_artifact(path: Path, schema: Path | None, validator: Any | None) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if schema is None or validator is None:
        return True, "exists"
    try:
        payload = load_json(path)
        run_jsonschema(payload, schema, path)
        validator(payload, path)
    except Exception as exc:  # noqa: BLE001 - report validation mode, do not crash generation.
        return False, f"failed:{exc}"
    return True, "jsonschema+built-in"


def evidence_status_for_artifact(name: str, claim: str, exists: bool) -> str:
    if not exists:
        return "missing"
    text = f"{name} {claim}".lower()
    if "smoke" in text:
        return "smoke_artifact"
    if "dry-run" in text or "dry run" in text:
        return "contract_dry_run"
    if "fixture" in text:
        return "fixture_only"
    if "metadata-only" in text or "metadata only" in text:
        return "metadata_only"
    return "candidate_required_artifact"


def evidence_usable_for_goal(status: str) -> bool:
    return False


def artifact(name: str, path: Path, claim: str) -> dict[str, Any]:
    exists = path.exists()
    status = evidence_status_for_artifact(name, claim, exists)
    return {
        "name": name,
        "path": str(path),
        "exists": exists,
        "evidence_status": status,
        "evidence_usable_for_goal": evidence_usable_for_goal(status),
        "claim": claim,
    }


def command(path: Path, *, execute: bool) -> str:
    suffix = " -Execute" if execute else ""
    return f"& '{path}'{suffix}"


def action_by_package(execution_status: dict[str, Any]) -> dict[str, dict[str, Any]]:
    actions: dict[str, dict[str, Any]] = {}
    for action in execution_status.get("next_actions", []):
        if isinstance(action, dict) and action.get("package_id"):
            actions.setdefault(str(action["package_id"]), action)
    return actions


def parallel_work_summary(parallel_work_packages: Path, valid: bool) -> dict[str, Any]:
    if not valid:
        return {
            "parallel_claims": 0,
            "ready_validation_only_claims": 0,
            "blocked_claims": 0,
            "evidence_exists_claims": 0,
            "ready_validation_only_claim_ids": [],
            "blocked_claim_ids": [],
            "evidence_exists_claim_ids": [],
        }
    payload = load_json(parallel_work_packages)
    claims = payload.get("claims", [])
    if not isinstance(claims, list):
        claims = []
    ready_ids: list[str] = []
    blocked_ids: list[str] = []
    evidence_ids: list[str] = []
    for claim_value in claims:
        if not isinstance(claim_value, dict):
            continue
        claim_id = str(claim_value.get("claim_id", ""))
        status = str(claim_value.get("claim_status", ""))
        if status == "ready_validation_only":
            ready_ids.append(claim_id)
        elif status.startswith("blocked_"):
            blocked_ids.append(claim_id)
        elif status == "evidence_exists":
            evidence_ids.append(claim_id)
    return {
        "parallel_claims": len(claims),
        "ready_validation_only_claims": len(ready_ids),
        "blocked_claims": len(blocked_ids),
        "evidence_exists_claims": len(evidence_ids),
        "ready_validation_only_claim_ids": ready_ids,
        "blocked_claim_ids": blocked_ids,
        "evidence_exists_claim_ids": evidence_ids,
    }


def parallel_goal_snapshot(parallel_work_packages: Path, valid: bool) -> dict[str, Any]:
    if not valid:
        return {
            "goal_complete": False,
            "completion_state": "not_executed",
            "goal_snapshot_anchor_check_passed": False,
            "goal_missing_requirements": 9,
            "goal_required_evidence_total": 16,
            "goal_present_required_evidence": 0,
            "goal_usable_required_evidence": 0,
            "goal_missing_required_evidence": 16,
            "goal_unusable_present_required_evidence": 0,
            "next_unproven_requirement_id": "wave1_governed_acquisition",
            "next_unproven_requirement_phase": "01-wave1-manifest-publication",
            "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "missing_requirement_ids": [],
            "evidence_status_summary": {},
            "next_unproven_requirement": {},
        }
    payload = load_json(parallel_work_packages)
    source_summary = payload.get("source", {}).get("source_status_summary", {})
    if not isinstance(source_summary, dict):
        raise ValueError(f"{parallel_work_packages}: source_status_summary must be an object")
    return {
        "goal_complete": bool(source_summary["goal_complete"]),
        "completion_state": str(source_summary["completion_state"]),
        "goal_snapshot_anchor_check_passed": bool(source_summary["goal_snapshot_anchor_check_passed"]),
        "goal_missing_requirements": int(source_summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(source_summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(source_summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(source_summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(source_summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(source_summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(source_summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(source_summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(source_summary["next_unproven_execute_guard_env"]),
        "missing_requirement_ids": source_summary["missing_requirement_ids"],
        "evidence_status_summary": source_summary["evidence_status_summary"],
        "next_unproven_requirement": source_summary["next_unproven_requirement"],
    }


def guarded_commands(
    *,
    launcher: Path | None,
    guard_env: str | None,
    action: dict[str, Any] | None = None,
) -> dict[str, str | None]:
    if action and (action.get("validation_command") or action.get("execute_command") or action.get("execute_guard_env")):
        return {
            "validation_command": action.get("validation_command"),
            "execute_command": action.get("execute_command"),
            "execute_guard_env": action.get("execute_guard_env"),
        }
    if launcher is None:
        return {"validation_command": None, "execute_command": None, "execute_guard_env": None}
    return {
        "validation_command": command(launcher, execute=False),
        "execute_command": command(launcher, execute=True),
        "execute_guard_env": guard_env,
    }


def classify(blockers: list[str], evidence: list[dict[str, Any]], action: dict[str, Any] | None = None) -> str:
    if action and action.get("validation_command") and not blockers:
        return "ready_validation_only"
    if blockers:
        if any(blocker.startswith("missing_env:") for blocker in blockers):
            return "blocked_env"
        if any(blocker.startswith("missing_") or blocker.startswith("missing_artifact:") for blocker in blockers):
            return "blocked_artifact"
        return "blocked_dependency"
    if any(item["exists"] for item in evidence):
        return "evidence_exists"
    return "blocked_artifact"


def lane_evidence_status(current_status: str, evidence: list[dict[str, Any]]) -> str:
    if current_status == "ready_validation_only":
        return "validation_only_not_evidence"
    if current_status.startswith("blocked_"):
        return current_status
    statuses = {str(item.get("evidence_status", "")) for item in evidence if item.get("exists")}
    if "smoke_artifact" in statuses:
        return "smoke_artifact"
    if "contract_dry_run" in statuses:
        return "contract_dry_run"
    if "metadata_only" in statuses:
        return "metadata_only"
    return "coordination_only"


def lane(
    *,
    lane_id: str,
    title: str,
    scope: str,
    parallel_group: str,
    dependencies: list[str],
    required_evidence: list[str],
    current_evidence: list[dict[str, Any]],
    guarded: dict[str, str | None],
    blockers: list[str],
    promotion_gate: str,
    claim_boundary: str,
    action: dict[str, Any] | None = None,
) -> dict[str, Any]:
    current_status = classify(blockers, current_evidence, action)
    evidence_status = lane_evidence_status(current_status, current_evidence)
    return {
        "lane_id": lane_id,
        "title": title,
        "scope": scope,
        "benchmark_modality": BENCHMARK_MODALITIES[lane_id],
        "parallel_group": parallel_group,
        "current_status": current_status,
        "evidence_status": evidence_status,
        "evidence_usable_for_goal": evidence_usable_for_goal(evidence_status),
        "dependencies": dependencies,
        "required_evidence": required_evidence,
        "current_evidence": current_evidence,
        "guarded_commands": guarded,
        "blockers": blockers,
        "promotion_gate": promotion_gate,
        "claim_boundary": claim_boundary,
    }


def readiness_blockers(path: Path, ready_field: str) -> list[str]:
    payload = load_json(path)
    if payload.get(ready_field) is True:
        return []
    blockers = payload.get("blockers", [])
    return [str(blocker) for blocker in blockers] if isinstance(blockers, list) else ["invalid_readiness_blockers"]


def build_report(
    *,
    report_id: str,
    benchmark_plan: Path,
    platform_readiness_audit: Path,
    parallel_work_packages: Path,
    execution_status: Path,
    handoff_dir: Path,
) -> dict[str, Any]:
    status_payload = load_json(execution_status)
    actions = action_by_package(status_payload)
    source_checks = {
        "benchmark_plan": validate_artifact(benchmark_plan, None, None),
        "platform_readiness_audit": validate_artifact(
            platform_readiness_audit,
            ML_PLATFORM_READINESS_AUDIT_SCHEMA,
            validate_ml_platform_readiness_audit,
        ),
        "parallel_work_packages": validate_artifact(
            parallel_work_packages,
            ML_PARALLEL_WORK_PACKAGES_SCHEMA,
            validate_ml_parallel_work_packages,
        ),
        "execution_status": validate_artifact(execution_status, EXECUTION_STATUS_SCHEMA, validate_execution_status),
    }
    upstream_parallel = parallel_work_summary(parallel_work_packages, source_checks["parallel_work_packages"][0])
    upstream_goal = parallel_goal_snapshot(parallel_work_packages, source_checks["parallel_work_packages"][0])

    ml1_readiness = DEFAULT_RUNS / "20260604T-ml-wave2-ml1-readiness-probe.json"
    ml2_ml3_readiness = DEFAULT_RUNS / "20260604T-ml-wave2-ml2-ml3-readiness-probe.json"
    ml4_readiness = DEFAULT_RUNS / "20260604T-ml-wave2-ml4-readiness-probe.json"
    ml5_readiness = DEFAULT_RUNS / "20260604T-ml-wave3-ml5-readiness-probe.json"
    ml6_readiness = DEFAULT_RUNS / "20260604T-ml-wave3-ml6-readiness-probe.json"
    dataset_manifest = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
    ml1_report = DEFAULT_RUNS / "ml-prod-candidate-v1-ml1.json"
    candidate_onnx = DEFAULT_RUNS / "ml-prod-candidate-v1-artifacts/malware_smell.onnx"
    ml2_report = DEFAULT_RUNS / "ml-prod-candidate-v1-ml2-onnx-parity.json"
    ml3_report = DEFAULT_RUNS / "ml-prod-candidate-v1-ml3-agent-parity.json"
    ml4_report = DEFAULT_RUNS / "ml-prod-candidate-v1-ml4-api.json"
    ml5_report = DEFAULT_RUNS / "ml-prod-candidate-v1-ml5-pipeline.json"
    ml6_report = DEFAULT_RUNS / "ml-prod-candidate-v1-ml6-holdout.json"

    lanes = [
        lane(
            lane_id="ML-0",
            title="Pipeline smoke",
            scope="pipeline_smoke",
            parallel_group="contract-smoke",
            dependencies=[],
            required_evidence=["Smoke benchmark report", "Smoke ONNX export", "Smoke model card"],
            current_evidence=[
                artifact("ml1_smoke_report", DEFAULT_RUNS / "20260604T-ml1-smoke.json", "Smoke-only ML-1 contract evidence"),
                artifact("pipeline_smoke_report", DEFAULT_RUNS / "20260604T173304Z-ml-pipeline-smoke.json", "Pipeline operability only"),
                artifact("onnx_parity_smoke", DEFAULT_RUNS / "20260604T174020Z-ml-onnx-parity-smoke.json", "Smoke parity only"),
            ],
            guarded=guarded_commands(launcher=None, guard_env=None),
            blockers=[],
            promotion_gate="No production promotion. ML-0 proves only pipeline operability.",
            claim_boundary="Smoke and contract evidence only; no production detection-quality claim.",
        ),
        lane(
            lane_id="ML-1",
            title="Isolated model quality",
            scope="isolated_model",
            parallel_group="model-quality",
            dependencies=["Wave-1"],
            required_evidence=[
                "Canonical production dataset manifest",
                "ML-1 benchmark report with pass quality gate",
                "Model card referencing the canonical manifest",
            ],
            current_evidence=[
                artifact("canonical_dataset_manifest", dataset_manifest, "Required before candidate ML-1"),
                artifact("candidate_ml1_report", ml1_report, "Required isolated quality evidence"),
            ],
            guarded=guarded_commands(
                launcher=handoff_dir / "wave_2_ml1_candidate_launcher.ps1",
                guard_env="TAMANDUA_ALLOW_ML_TRAINING",
                action=actions.get("ml1_train_candidate_and_model_card"),
            ),
            blockers=readiness_blockers(ml1_readiness, "ready_for_ml1_candidate"),
            promotion_gate="Quality gate pass with explicit accuracy, FPR, and FNR thresholds on non-synthetic malware/goodware samples.",
            claim_boundary="Standalone model quality only; does not prove ONNX, agent, service, or platform impact.",
            action=actions.get("ml1_train_candidate_and_model_card"),
        ),
        lane(
            lane_id="ML-2",
            title="PyTorch vs ONNX parity",
            scope="onnx_parity",
            parallel_group="parity",
            dependencies=["ML-1"],
            required_evidence=["Candidate ONNX artifact", "ML-2 parity benchmark report", "Verdict agreement and confidence delta metrics"],
            current_evidence=[
                artifact("candidate_onnx", candidate_onnx, "Required candidate ONNX model"),
                artifact("candidate_ml2_report", ml2_report, "Required ML-2 ONNX parity evidence"),
                artifact("smoke_onnx_parity", DEFAULT_RUNS / "20260604T174020Z-ml-onnx-parity-smoke.json", "Smoke-only parity evidence"),
            ],
            guarded=guarded_commands(
                launcher=handoff_dir / "wave_2_ml2_ml3_parity_launcher.ps1",
                guard_env="TAMANDUA_ALLOW_ML_PARITY",
                action=actions.get("ml2_ml3_onnx_agent_parity"),
            ),
            blockers=readiness_blockers(ml2_ml3_readiness, "ready_for_ml2_ml3_parity"),
            promotion_gate="ONNX verdict parity on frozen ML-1 sample set before model packaging.",
            claim_boundary="ONNX parity only; does not prove Rust agent execution or service behavior.",
            action=actions.get("ml2_ml3_onnx_agent_parity"),
        ),
        lane(
            lane_id="ML-3",
            title="Agent local inference",
            scope="agent_local",
            parallel_group="parity",
            dependencies=["ML-1", "ML-2"],
            required_evidence=["Agent parity fixture", "Rust agent ONNX load/run report", "Latency and memory metrics"],
            current_evidence=[
                artifact("agent_parity_fixture", DEFAULT_RUNS / "20260604T174850Z-ml-agent-parity-fixture.json", "Fixture contract only"),
                artifact("candidate_ml3_report", ml3_report, "Required Rust agent parity evidence"),
            ],
            guarded=guarded_commands(
                launcher=handoff_dir / "wave_2_ml2_ml3_parity_launcher.ps1",
                guard_env="TAMANDUA_ALLOW_ML_PARITY",
                action=actions.get("ml2_ml3_onnx_agent_parity"),
            ),
            blockers=readiness_blockers(ml2_ml3_readiness, "ready_for_ml2_ml3_parity"),
            promotion_gate="Rust agent ONNX inference must match Python ONNX verdicts before observe-mode rollout.",
            claim_boundary="Agent-local inference evidence only; fixture evidence is not final Rust ONNX parity.",
            action=actions.get("ml2_ml3_onnx_agent_parity"),
        ),
        lane(
            lane_id="ML-4",
            title="ML service API integration",
            scope="service_api",
            parallel_group="service",
            dependencies=["ML-1"],
            required_evidence=["Live service benchmark report", "API auth configured", "Route/status/prediction agreement checks"],
            current_evidence=[
                artifact("ml4_contract_dry_run", DEFAULT_RUNS / "20260604T-ml4-api-contract-dry-run.json", "Contract dry-run only"),
                artifact("candidate_ml4_report", ml4_report, "Required live service evidence"),
            ],
            guarded=guarded_commands(
                launcher=handoff_dir / "wave_2_ml4_service_launcher.ps1",
                guard_env="TAMANDUA_ALLOW_ML_SERVICE_BENCH",
                action=actions.get("ml4_live_service_benchmark"),
            ),
            blockers=readiness_blockers(ml4_readiness, "ready_for_ml4_service_benchmark"),
            promotion_gate="Live FastAPI/Phoenix service checks must pass with candidate ML-1 evidence and API auth.",
            claim_boundary="Live service integration only; does not prove full Tamandua replay or holdout robustness.",
            action=actions.get("ml4_live_service_benchmark"),
        ),
        lane(
            lane_id="ML-5",
            title="Full Tamandua pipeline replay",
            scope="platform_replay",
            parallel_group="platform-replay",
            dependencies=["ML-1", "ML-2", "ML-3", "ML-4"],
            required_evidence=["Replay fixture", "End-to-end Tamandua alert/replay report", "Pipeline verdict and alert mapping metrics"],
            current_evidence=[
                artifact("ml5_contract_dry_run", DEFAULT_RUNS / "20260604T-ml5-pipeline-contract-dry-run.json", "Contract dry-run only"),
                artifact("candidate_ml5_report", ml5_report, "Required full pipeline replay evidence"),
            ],
            guarded=guarded_commands(
                launcher=handoff_dir / "wave_3_ml5_pipeline_launcher.ps1",
                guard_env="TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
                action=actions.get("ml5_full_pipeline_replay"),
            ),
            blockers=readiness_blockers(ml5_readiness, "ready_for_ml5_pipeline_replay"),
            promotion_gate="Full replay must show model verdicts survive Tamandua event, alert, and evidence pipelines.",
            claim_boundary="Full platform replay evidence only; does not replace cross-time holdout robustness.",
            action=actions.get("ml5_full_pipeline_replay"),
        ),
        lane(
            lane_id="ML-6",
            title="Cross-time holdout robustness",
            scope="cross_time_holdout",
            parallel_group="holdout",
            dependencies=["ML-1"],
            required_evidence=["Training cutoff", "VX/holdout prediction outcomes", "Holdout robustness benchmark report"],
            current_evidence=[
                artifact("vx_inventory", DEFAULT_RUNS / "ml-vx-inthewild-inventory.json", "Metadata-only holdout inventory"),
                artifact("ml6_contract_dry_run", DEFAULT_RUNS / "20260604T-ml6-holdout-contract-dry-run.json", "Contract dry-run only"),
                artifact("candidate_ml6_report", ml6_report, "Required cross-time holdout evidence"),
            ],
            guarded=guarded_commands(
                launcher=handoff_dir / "wave_3_ml6_holdout_launcher.ps1",
                guard_env="TAMANDUA_ALLOW_ML_HOLDOUT",
                action=actions.get("ml6_cross_time_holdout"),
            ),
            blockers=readiness_blockers(ml6_readiness, "ready_for_ml6_holdout"),
            promotion_gate="Holdout report must use explicit training cutoff and non-overlapping post-cutoff samples.",
            claim_boundary="Robustness evidence only; VX inventory is metadata-only unless separately approved.",
            action=actions.get("ml6_cross_time_holdout"),
        ),
    ]

    evidence_exists = sum(1 for item in lanes if item["current_status"] == "evidence_exists")
    ready_validation_only = sum(1 for item in lanes if item["current_status"] == "ready_validation_only")
    blocked = sum(1 for item in lanes if item["current_status"].startswith("blocked_"))
    isolated_lanes = sum(1 for item in lanes if item["scope"] in {"pipeline_smoke", "isolated_model", "onnx_parity"})
    tamandua_lanes = sum(1 for item in lanes if item["scope"] in {"agent_local", "service_api", "platform_replay"})
    standalone_detection_lanes = sum(
        1 for item in lanes if item["benchmark_modality"]["mode"] == "standalone_model_detection"
    )
    agent_onnx_detection_lanes = sum(1 for item in lanes if item["benchmark_modality"]["requires_agent_onnx"] is True)
    tamandua_detection_lanes = sum(
        1 for item in lanes if item["benchmark_modality"]["requires_tamandua_integration"] is True
    )
    standalone_detection_surface_covered = standalone_detection_lanes >= 1
    agent_onnx_detection_surface_covered = agent_onnx_detection_lanes >= 1
    tamandua_detection_surface_covered = tamandua_detection_lanes >= 1
    benchmark_detection_surface_contract_ready = (
        standalone_detection_surface_covered
        and agent_onnx_detection_surface_covered
        and tamandua_detection_surface_covered
    )
    lanes_with_validation_commands = sum(1 for item in lanes if item["guarded_commands"]["validation_command"])
    lanes_with_execute_guards = sum(1 for item in lanes if item["guarded_commands"]["execute_guard_env"])
    lane_evidence_usable_for_goal = sum(1 for item in lanes if item["evidence_usable_for_goal"] is True)
    current_evidence_usable_for_goal = sum(
        1
        for item in lanes
        for evidence in item["current_evidence"]
        if evidence.get("evidence_usable_for_goal") is True
    )
    source_status_summary = {
        "benchmark_plan_present": source_checks["benchmark_plan"][0],
        "platform_readiness_audit_valid": source_checks["platform_readiness_audit"][0],
        "parallel_work_packages_valid": source_checks["parallel_work_packages"][0],
        "execution_status_valid": source_checks["execution_status"][0],
        "source_inputs_valid": sum(1 for passed, _mode in source_checks.values() if passed),
        "source_input_count": len(source_checks),
        "total_lanes": len(lanes),
        "blocked_lanes": blocked,
        "evidence_exists_lanes": evidence_exists,
        "ready_validation_only_lanes": ready_validation_only,
        "isolated_model_lanes": isolated_lanes,
        "tamandua_integration_lanes": tamandua_lanes,
        "standalone_detection_lanes": standalone_detection_lanes,
        "agent_onnx_detection_lanes": agent_onnx_detection_lanes,
        "tamandua_detection_lanes": tamandua_detection_lanes,
        "standalone_detection_surface_covered": standalone_detection_surface_covered,
        "agent_onnx_detection_surface_covered": agent_onnx_detection_surface_covered,
        "tamandua_detection_surface_covered": tamandua_detection_surface_covered,
        "benchmark_detection_surface_contract_ready": benchmark_detection_surface_contract_ready,
        "lanes_with_validation_commands": lanes_with_validation_commands,
        "lanes_with_execute_guards": lanes_with_execute_guards,
        "lane_evidence_usable_for_goal": lane_evidence_usable_for_goal,
        "current_evidence_usable_for_goal": current_evidence_usable_for_goal,
        **upstream_goal,
    }

    return {
        "api_version": "tamandua.io/ml-benchmark-execution-matrix/v1",
        "kind": "MLBenchmarkExecutionMatrix",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-execution-matrix",
            "claim_boundary": (
                "No-execution ML benchmark planning matrix only. Does not acquire samples, train models, "
                "export ONNX, run inference, run benchmarks, or contact live services."
            ),
        },
        "source": {
            "benchmark_plan": str(benchmark_plan),
            "benchmark_plan_validation": source_checks["benchmark_plan"][1],
            "platform_readiness_audit": str(platform_readiness_audit),
            "platform_readiness_audit_validation": source_checks["platform_readiness_audit"][1],
            "parallel_work_packages": str(parallel_work_packages),
            "parallel_work_packages_validation": source_checks["parallel_work_packages"][1],
            "execution_status": str(execution_status),
            "execution_status_validation": source_checks["execution_status"][1],
            "source_status_summary": source_status_summary,
            "source_parallel_work_summary": upstream_parallel,
        },
        "summary": {
            "total_lanes": len(lanes),
            "evidence_exists": evidence_exists,
            "ready_validation_only": ready_validation_only,
            "blocked": blocked,
            "evidence_usable_for_goal": lane_evidence_usable_for_goal,
            "goal_complete": upstream_goal["goal_complete"],
            "completion_state": upstream_goal["completion_state"],
            "goal_snapshot_anchor_check_passed": upstream_goal["goal_snapshot_anchor_check_passed"],
            "goal_usable_required_evidence": upstream_goal["goal_usable_required_evidence"],
            "goal_required_evidence_total": upstream_goal["goal_required_evidence_total"],
            "next_unproven_requirement_id": upstream_goal["next_unproven_requirement_id"],
            "next_unproven_execute_guard_env": upstream_goal["next_unproven_execute_guard_env"],
            "upstream_ready_validation_only": upstream_parallel["ready_validation_only_claims"],
            "upstream_blocked": upstream_parallel["blocked_claims"],
            "isolated_model_lanes": isolated_lanes,
            "tamandua_integration_lanes": tamandua_lanes,
            "standalone_detection_lanes": standalone_detection_lanes,
            "agent_onnx_detection_lanes": agent_onnx_detection_lanes,
            "tamandua_detection_lanes": tamandua_detection_lanes,
            "standalone_detection_surface_covered": standalone_detection_surface_covered,
            "agent_onnx_detection_surface_covered": agent_onnx_detection_surface_covered,
            "tamandua_detection_surface_covered": tamandua_detection_surface_covered,
            "benchmark_detection_surface_contract_ready": benchmark_detection_surface_contract_ready,
        },
        "lanes": lanes,
        "recommended_batches": [
            {
                "batch_id": "ml-benchmark-evidence-review",
                "lane_ids": [item["lane_id"] for item in lanes if item["current_status"] == "evidence_exists"],
                "mode": "evidence_review",
                "claim_boundary": "Review existing smoke/dry-run evidence only; do not promote it as production quality.",
            },
            {
                "batch_id": "ml-benchmark-validation-ready",
                "lane_ids": [item["lane_id"] for item in lanes if item["current_status"] == "ready_validation_only"],
                "mode": "validation_only",
                "claim_boundary": "Run validation-only benchmark launchers without execution guard env vars.",
            },
            {
                "batch_id": "ml-benchmark-blocked-followup",
                "lane_ids": [item["lane_id"] for item in lanes if item["current_status"].startswith("blocked_")],
                "mode": "dependency_followup",
                "claim_boundary": "Collect missing manifest, candidate reports, API env, cutoff, or replay outcomes.",
            },
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Execution Matrix",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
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
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source"]["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Lanes", ""])
    for item in report["lanes"]:
        lines.append(f"### {item['lane_id']}: {item['title']}")
        lines.append(f"- status: `{item['current_status']}`")
        lines.append(
            f"- evidence_status: `{item['evidence_status']}`, usable_for_goal=`{item['evidence_usable_for_goal']}`"
        )
        lines.append(f"- scope: `{item['scope']}`")
        modality = item["benchmark_modality"]
        lines.append(
            "- benchmark_modality: "
            f"`{modality['mode']}` surface=`{modality['execution_surface']}` "
            f"target=`{modality['detection_target']}` integration=`{modality['integration_level']}`"
        )
        lines.append(f"- parallel_group: `{item['parallel_group']}`")
        lines.append(f"- dependencies: `{', '.join(item['dependencies']) if item['dependencies'] else 'none'}`")
        if item["blockers"]:
            lines.append(f"- blockers: `{', '.join(item['blockers'])}`")
        else:
            lines.append("- blockers: `none`")
        commands = item["guarded_commands"]
        if commands["validation_command"]:
            lines.append(f"- validation: `{commands['validation_command']}`")
        if commands["execute_guard_env"]:
            lines.append(f"- execute_guard_env: `{commands['execute_guard_env']}`")
        lines.append(f"- promotion_gate: {item['promotion_gate']}")
        lines.append("")
    lines.extend(["## Recommended Batches", ""])
    for batch in report["recommended_batches"]:
        lane_ids = ", ".join(batch["lane_ids"]) if batch["lane_ids"] else "none"
        lines.append(f"- `{batch['batch_id']}` mode=`{batch['mode']}` lanes=`{lane_ids}`")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-plan", type=Path, default=ROOT / "docs/apps/tamandua_ml/ML_BENCHMARK_VALIDATION_PLAN.md")
    parser.add_argument("--platform-readiness-audit", type=Path, default=DEFAULT_RUNS / "20260604T-ml-platform-readiness-audit.json")
    parser.add_argument("--parallel-work-packages", type=Path, default=DEFAULT_RUNS / "20260604T-ml-parallel-work-packages.json")
    parser.add_argument("--execution-status", type=Path, default=DEFAULT_RUNS / "20260604T-ml-execution-status.json")
    parser.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-benchmark-execution-matrix.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-benchmark-execution-matrix.md")
    parser.add_argument("--report-id", default="20260604T_ml_benchmark_execution_matrix")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        benchmark_plan=args.benchmark_plan,
        platform_readiness_audit=args.platform_readiness_audit,
        parallel_work_packages=args.parallel_work_packages,
        execution_status=args.execution_status,
        handoff_dir=args.handoff_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(
        "ml_benchmark_execution_matrix="
        f"evidence_exists:{report['summary']['evidence_exists']} "
        f"ready_validation_only:{report['summary']['ready_validation_only']} "
        f"blocked:{report['summary']['blocked']} json={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
