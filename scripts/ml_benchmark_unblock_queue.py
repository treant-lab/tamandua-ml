#!/usr/bin/env python3
"""
Emit a no-execution unblock queue for ML benchmark lanes.

This queue is derived from the benchmark execution matrix and per-lane handoff
bundle. It does not execute launchers, acquire samples, train models, run
inference, run benchmarks, publish manifests, or contact live services.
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
    ML_BENCHMARK_EXECUTION_MATRIX_SCHEMA,
    ML_BENCHMARK_HANDOFF_BUNDLE_SCHEMA,
    ML_BENCHMARK_HANDOFF_CONSISTENCY_SCHEMA,
    ML_PLATFORM_READINESS_AUDIT_SCHEMA,
    ContractError,
    validate_contract,
    validate_ml_benchmark_execution_matrix,
    validate_ml_benchmark_handoff_bundle,
    validate_ml_benchmark_handoff_consistency,
    validate_ml_platform_readiness_audit,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_MATRIX = DEFAULT_RUNS / "20260604T-ml-benchmark-execution-matrix.json"
DEFAULT_BUNDLE = DEFAULT_RUNS / "20260604T-ml-benchmark-handoff-bundle.json"
DEFAULT_CONSISTENCY = DEFAULT_RUNS / "20260604T-ml-benchmark-handoff-consistency.json"
DEFAULT_PLATFORM_READINESS = DEFAULT_RUNS / "20260621T-ml-platform-readiness-post-win-template-gate-threading.json"

CATEGORY_PRIORITY = {
    "dependency": 10,
    "artifact": 20,
    "env": 30,
    "other": 90,
}


WAVE1_VALIDATION_COMMAND = ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1"
WAVE1_EXECUTE_COMMAND = (
    ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute"
)
WAVE1_EXECUTE_GUARD_ENV = "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
VX_ARCHIVE_DOWNLOAD_GUARD_ENV = "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"

RESOLUTION_COMMANDS = {
    "wave1_governed_acquisition": {
        "validation_command": WAVE1_VALIDATION_COMMAND,
        "execute_command": WAVE1_EXECUTE_COMMAND,
        "execute_guard_env": WAVE1_EXECUTE_GUARD_ENV,
    },
    "wave2_ml1_candidate": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_TRAINING",
    },
    "wave2_ml2_ml3_parity": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml2_ml3_parity_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml2_ml3_parity_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_PARITY",
    },
    "wave2_ml4_service": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml4_service_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml4_service_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
    },
    "ml5_outcome_builder": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\build_ml_replay_holdout_outcomes.py "
            "--kind ml5 --input docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml5-replay-results.json "
            "--output docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml5-replay-outcomes.json "
            "--dataset-id ml-prod-candidate-v1 "
            "--model-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml1.json "
            "--ml-service-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml4-api.json "
            "--agent-parity-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml3-agent-parity.json"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "ml6_outcome_builder": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\build_ml_replay_holdout_outcomes.py "
            "--kind ml6 --input docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml6-holdout-results.json "
            "--output docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json "
            "--dataset-id ml-prod-candidate-v1 "
            "--training-cutoff $env:TAMANDUA_ML_TRAINING_CUTOFF "
            "--model-report-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml1.json"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "ml1_model_contract_builder": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\generate_model_contract.py "
            "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml1.json "
            "--dataset-manifest docs\\benchmarks\\runs\\ml-prod-candidate-v1-dataset-manifest.json "
            "--onnx-model docs\\benchmarks\\runs\\ml-prod-candidate-v1-artifacts\\malware_smell.onnx "
            "--output docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "ml1_model_card_builder": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\generate_model_card.py "
            "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml1.json "
            "--dataset-manifest docs\\benchmarks\\runs\\ml-prod-candidate-v1-dataset-manifest.json "
            "--model-contract docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json "
            "--output docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-card.md"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "wave3_ml5_pipeline": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_3_ml5_pipeline_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_3_ml5_pipeline_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
    },
    "wave3_ml6_holdout": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_3_ml6_holdout_launcher.ps1",
        "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_3_ml6_holdout_launcher.ps1 -Execute",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_HOLDOUT",
    },
    "ml4_api_key_env_validation": {
        "validation_command": (
            "powershell -NoProfile -Command "
            "\"$value=[Environment]::GetEnvironmentVariable('TAMANDUA_ML_API_KEY','Process'); "
            "if ([string]::IsNullOrWhiteSpace($value) -or $value -eq '<ml-service-api-key>' -or $value.StartsWith('<')) "
            "{ throw 'TAMANDUA_ML_API_KEY missing or placeholder' }; "
            "Write-Host 'TAMANDUA_ML_API_KEY present (value redacted)'\""
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "ml6_training_cutoff_env_validation": {
        "validation_command": (
            "powershell -NoProfile -Command "
            "\"$value=[Environment]::GetEnvironmentVariable('TAMANDUA_ML_TRAINING_CUTOFF','Process'); "
            "if ([string]::IsNullOrWhiteSpace($value) -or $value -eq '<candidate-training-cutoff-iso8601>' -or $value.StartsWith('<')) "
            "{ throw 'TAMANDUA_ML_TRAINING_CUTOFF missing or placeholder' }; "
            "try { [DateTimeOffset]::Parse($value) | Out-Null } catch { throw 'TAMANDUA_ML_TRAINING_CUTOFF must be ISO-8601' }; "
            "Write-Host 'TAMANDUA_ML_TRAINING_CUTOFF present and parseable'\""
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "ml_prelab_validation_refresh": {
        "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\ml_prelab_validation_launcher.ps1",
        "execute_command": None,
        "execute_guard_env": None,
    },
    "ml_lab_standby_guard_validation": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\ml_lab_standby_readiness.py "
            "--output docs\\benchmarks\\runs\\20260604T-ml-lab-standby-readiness.json "
            "--markdown-output docs\\benchmarks\\runs\\20260604T-ml-lab-standby-readiness.md "
            "--report-id 20260604T_ml_lab_standby_readiness"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
    "ml_master_handoff_refresh": {
        "validation_command": (
            "python apps\\tamandua_ml\\scripts\\ml_execution_master_handoff.py "
            "--output docs\\benchmarks\\runs\\20260604T-ml-execution-master-handoff.json "
            "--markdown-output docs\\benchmarks\\runs\\20260604T-ml-execution-master-handoff.md "
            "--report-id 20260604T_ml_execution_master_handoff"
        ),
        "execute_command": None,
        "execute_guard_env": None,
    },
}

TARGET_RESOLUTION_KIND = {
    "wave1_manifest_publish_receipt_valid": "wave1_governed_acquisition",
    "manifest_publish_receipt_incomplete": "wave1_governed_acquisition",
    "missing_canonical_dataset_manifest": "wave1_governed_acquisition",
    "wave2_ml1_readiness_blocked": "wave2_ml1_candidate",
    "wave2_ml1_readiness_valid": "wave2_ml1_candidate",
    "missing_ml1_benchmark_report": "wave2_ml1_candidate",
    "missing_ml1_model_contract": "ml1_model_contract_builder",
    "missing_ml1_model_card": "ml1_model_card_builder",
    "missing_candidate_onnx_model": "wave2_ml1_candidate",
    "missing_candidate_onnx_metadata": "wave2_ml1_candidate",
    "wave2_ml2_ml3_readiness_blocked": "wave2_ml2_ml3_parity",
    "wave2_ml2_ml3_readiness_valid": "wave2_ml2_ml3_parity",
    "missing_ml3_agent_parity_report": "wave2_ml2_ml3_parity",
    "rustc_below_minimum_for_agent_onnx_parity": "wave2_ml2_ml3_parity",
    "wave2_ml4_readiness_blocked": "wave2_ml4_service",
    "wave2_ml4_readiness_valid": "wave2_ml4_service",
    "missing_ml4_service_report": "wave2_ml4_service",
    "missing_ml5_replay_outcomes": "ml5_outcome_builder",
    "missing_ml6_holdout_prediction_outcomes": "ml6_outcome_builder",
    "TAMANDUA_ML_API_KEY": "ml4_api_key_env_validation",
    "TAMANDUA_ML_TRAINING_CUTOFF": "ml6_training_cutoff_env_validation",
    "ml_execution_master_handoff_not_ready": "ml_prelab_validation_refresh",
    "ml_execution_master_handoff_valid": "ml_master_handoff_refresh",
    "ml_execution_master_handoff_lab_execution_guards_set": "ml_lab_standby_guard_validation",
    "wave2_ml1_lab_execution_guards_set": "ml_lab_standby_guard_validation",
    "wave2_ml2_ml3_lab_execution_guards_set": "ml_lab_standby_guard_validation",
    "wave2_ml4_lab_execution_guards_set": "ml_lab_standby_guard_validation",
    "wave1_governed_acquisition": "wave1_governed_acquisition",
    "wave1_sanitized_manifest": "wave1_governed_acquisition",
    "ml1_model_contract_and_card": "wave2_ml1_candidate",
    "ml2_pytorch_onnx_parity": "wave2_ml2_ml3_parity",
    "ml3_agent_onnx_parity": "wave2_ml2_ml3_parity",
    "ml4_service_benchmark": "wave2_ml4_service",
    "ml5_tamandua_replay": "wave3_ml5_pipeline",
    "ml5_pipeline_report": "wave3_ml5_pipeline",
    "ml6_cross_time_holdout": "wave3_ml6_holdout",
}

SKIPPED_BENCHMARK_LANE_BLOCKERS = {
    "ml_execution_master_handoff_not_ready",
    "ml_execution_master_handoff_valid",
    "ml_execution_master_handoff_lab_execution_guards_set",
    "wave2_ml1_lab_execution_guards_set",
    "wave2_ml2_ml3_lab_execution_guards_set",
    "wave2_ml4_lab_execution_guards_set",
}

ARTIFACT_REQUIREMENTS = {
    "missing_canonical_dataset_manifest": (
        "Publish `ml-prod-candidate-v1-dataset-manifest.json` from the guarded sanitized manifest flow; "
        "the manifest must use resolved labels only, external raw-sample storage refs, and purpose=training."
    ),
    "missing_ml1_benchmark_report": (
        "Produce `ml-prod-candidate-v1-ml1.json` with lane ML-1, dataset_id `ml-prod-candidate-v1`, "
        "canonical manifest ref, malware/goodware sample coverage, and quality_gate.status=pass."
    ),
    "missing_ml1_model_contract": (
        "Produce `ml-prod-candidate-v1-model-contract.json` from the canonical ML-1 benchmark, dataset manifest, "
        "and ONNX artifact; the contract must validate against schemas/ml_model_contract_v1.schema.json."
    ),
    "missing_ml1_model_card": (
        "Produce `ml-prod-candidate-v1-model-card.md` from the canonical ML-1 benchmark, dataset manifest, "
        "and generated model contract; the card must reference the candidate contract and readiness."
    ),
    "missing_candidate_onnx_model": (
        "Export canonical `ml-prod-candidate-v1-artifacts/malware_smell.onnx`; ML-2/ML-3 readiness "
        "records nonzero byte size, lowercase SHA-256, and canonical artifact path before parity can run."
    ),
    "missing_candidate_onnx_metadata": (
        "Export canonical `ml-prod-candidate-v1-artifacts/malware_smell.json` beside the ONNX model; "
        "the sidecar must reference `ml-prod-candidate-v1-model-contract.json`, use malware_smell_onnx, "
        "and record input/output/preprocessing contract fields before ML-2/ML-3 parity can run."
    ),
    "missing_ml3_agent_parity_report": (
        "Produce canonical `ml-prod-candidate-v1-ml3-agent-parity.json`; the report must prove production-candidate "
        "fixture consumption, sample_count, verdict agreement, probability delta limits, and Rust agent ONNX parity evidence. "
        "`20260621T-ml3-agent-parity-with-win-template-local-inference.json` is useful synthetic agent-side evidence "
        "and records the current WIN-TEMPLATE false-positive candidate, but it does not satisfy this candidate artifact gate."
    ),
    "missing_ml4_service_report": (
        "Produce `ml-prod-candidate-v1-ml4-api.json` from the guarded FastAPI benchmark with a clean "
        "http/https base URL origin, API auth, ML-1 candidate evidence, and quality_gate.status=pass."
    ),
    "missing_ml5_replay_outcomes": (
        "Produce metadata-only `ml-prod-candidate-v1-ml5-replay-outcomes.json` with nonempty samples[], "
        "malicious and benign coverage, no raw binaries, and deterministic_detected/ml_detected verdicts."
    ),
    "missing_ml6_holdout_prediction_outcomes": (
        "Produce `ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json` using an explicit ISO-8601 "
        "training cutoff and non-overlapping holdout sources; VX/InTheWild remains metadata-only holdout_candidate evidence."
    ),
}

ENV_REQUIREMENTS = {
    "TAMANDUA_ML_API_KEY": (
        "Set a non-placeholder service API key in the isolated benchmark environment; do not inline it in commands or artifacts."
    ),
    "TAMANDUA_ML_TRAINING_CUTOFF": (
        "Set a non-placeholder ISO-8601 cutoff that represents the candidate training boundary before ML-6 holdout."
    ),
}

COMPLETION_REQUIREMENT_LANES = {
    "wave1_governed_acquisition": "ML-1",
    "wave1_sanitized_manifest": "ML-1",
    "ml1_model_contract_and_card": "ML-1",
    "ml2_pytorch_onnx_parity": "ML-2",
    "ml3_agent_onnx_parity": "ML-3",
    "ml4_service_benchmark": "ML-4",
    "ml5_tamandua_replay": "ML-5",
    "ml6_cross_time_holdout": "ML-6",
}

SKIPPED_COMPLETION_REQUIREMENTS = {
    # Already represented by the lane blocker `missing_ml1_benchmark_report`.
    "ml1_model_quality",
    # ML-0 smoke/claim-boundary evidence is not a benchmark execution lane.
    "public_claim_evidence_boundary",
}

EXTRA_PLATFORM_ARTIFACT_ITEMS = {
    "ml5_pipeline_report": {
        "lane_id": "ML-5",
        "title": "Full Tamandua replay benchmark report exists and is usable",
    },
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def parse_blocker(blocker: str) -> dict[str, str]:
    if blocker.startswith("missing_env:"):
        return {"category": "env", "target": blocker.split(":", 1)[1]}
    if blocker.startswith("missing_"):
        return {"category": "artifact", "target": blocker}
    if blocker.endswith("_blocked") or blocker.endswith("_incomplete") or blocker.endswith("_readiness_valid"):
        return {"category": "dependency", "target": blocker}
    return {"category": "other", "target": blocker}


def description_for(lane: dict[str, Any], blocker: str, category: str, target: str) -> str:
    if category == "env":
        requirement = ENV_REQUIREMENTS.get(target, f"Set non-placeholder `{target}` before guarded benchmark work.")
        return f"{requirement} Required before `{lane['lane_id']}` can satisfy `{lane['promotion_gate']}`."
    if category == "artifact":
        requirement = ARTIFACT_REQUIREMENTS.get(target, f"Produce evidence for `{target}`.")
        return f"{requirement} Required before `{lane['lane_id']}` can satisfy `{lane['promotion_gate']}`."
    if category == "dependency":
        return f"Clear upstream dependency blocker `{target}` before `{lane['lane_id']}` can proceed."
    return f"Resolve benchmark blocker `{blocker}` for `{lane['lane_id']}`."


def resolution_plan_for(category: str, target: str) -> dict[str, Any]:
    if target in TARGET_RESOLUTION_KIND:
        kind = TARGET_RESOLUTION_KIND[target]
        commands = RESOLUTION_COMMANDS[kind]
        if kind == "wave1_governed_acquisition":
            operator_note = (
                "Run Wave 1 validation-only first. Guarded execute is allowed only in the isolated lab "
                "with the real acquisition guard set; post-acquisition refresh and guarded manifest "
                "publication remain governed by the Wave 1 operator sequence. Keep "
                f"{VX_ARCHIVE_DOWNLOAD_GUARD_ENV} unset; VX/InTheWild remains metadata-only "
                "holdout_candidate context and must not enter train/validation/test splits."
            )
        elif kind == "ml5_outcome_builder":
            operator_note = (
                "Build metadata-only ML-5 replay outcomes from governed replay result metadata after ML-3 "
                "and ML-4 are green. The builder validates malicious/benign coverage, "
                "deterministic_detected/ml_detected verdicts, and raw-sample exclusion before writing the artifact."
            )
        elif kind == "ml6_outcome_builder":
            operator_note = (
                "Build metadata-only ML-6 holdout prediction outcomes from governed holdout result metadata "
                "after the explicit ISO-8601 training cutoff is set. VX/InTheWild remains metadata-only "
                "holdout_candidate evidence and raw samples are excluded."
            )
        elif kind == "ml4_api_key_env_validation":
            operator_note = (
                "Validate that TAMANDUA_ML_API_KEY is set out-of-band and is not the placeholder. "
                "The command redacts the value and does not write it to artifacts; do not inline the API key."
            )
        elif kind == "ml6_training_cutoff_env_validation":
            operator_note = (
                "Validate that TAMANDUA_ML_TRAINING_CUTOFF is set out-of-band, non-placeholder, and parseable "
                "as an ISO-8601 timestamp before ML-6 holdout."
            )
        else:
            target_note = ARTIFACT_REQUIREMENTS.get(target, f"Resolve upstream benchmark blocker `{target}`.")
            if target == "rustc_below_minimum_for_agent_onnx_parity":
                target_note = (
                    "Upgrade the Rust toolchain to `rustc >= 1.88.0`, then rerun ML-2/ML-3 readiness "
                    "and parity validation before guarded parity execution."
                )
            operator_note = (
                f"Run the {kind} launcher in validation-only mode first. Guarded execute is allowed only "
                f"after upstream evidence exists and `{commands['execute_guard_env']}` is set in the isolated lab. "
                f"{target_note}"
            )
        return {
            "kind": kind,
            "command_available": True,
            "validation_command": commands["validation_command"],
            "execute_command": commands["execute_command"],
            "execute_guard_env": commands["execute_guard_env"],
            "operator_note": operator_note,
        }
    if category == "env":
        note = ENV_REQUIREMENTS.get(target, f"Set non-placeholder `{target}` in the isolated benchmark environment.")
        return {
            "kind": "env",
            "command_available": False,
            "validation_command": None,
            "execute_command": None,
            "execute_guard_env": None,
            "operator_note": note,
        }
    if category == "artifact":
        note = ARTIFACT_REQUIREMENTS.get(target, f"Produce benchmark prerequisite artifact `{target}` before rerunning the lane.")
        return {
            "kind": "artifact",
            "command_available": False,
            "validation_command": None,
            "execute_command": None,
            "execute_guard_env": None,
            "operator_note": note,
        }
    if category == "dependency":
        return {
            "kind": "dependency",
            "command_available": False,
            "validation_command": None,
            "execute_command": None,
            "execute_guard_env": None,
            "operator_note": f"Resolve upstream dependency blocker `{target}` before rerunning the lane.",
        }
    return {
        "kind": "other",
        "command_available": False,
        "validation_command": None,
        "execute_command": None,
        "execute_guard_env": None,
        "operator_note": f"Resolve blocker `{target}` and refresh benchmark coordination evidence.",
    }


def platform_completion_items(
    *,
    platform: dict[str, Any],
    lane_by_id: dict[str, dict[str, Any]],
    handoff_by_lane: dict[str, str],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for requirement in platform.get("completion_requirements", []):
        requirement_id = str(requirement.get("requirement_id", ""))
        if requirement_id in SKIPPED_COMPLETION_REQUIREMENTS or str(requirement.get("status")) == "proven":
            continue
        lane_id = COMPLETION_REQUIREMENT_LANES.get(requirement_id)
        if lane_id is None:
            continue
        lane = lane_by_id[lane_id]
        items.append(
            {
                "unblock_id": "",
                "priority": 0,
                "lane_id": lane_id,
                "scope": lane["scope"],
                "parallel_group": lane["parallel_group"],
                "category": "other",
                "target": requirement_id,
                "blocker": f"completion_requirement:{requirement_id}:{requirement.get('status')}",
                "handoff_ref": handoff_by_lane[lane_id],
                "description": (
                    f"Complete platform requirement `{requirement_id}` before `{lane_id}` can contribute production-candidate evidence. "
                    f"{requirement.get('title', '')}"
                ),
                "resolution_state": "pending",
                "resolution_plan": resolution_plan_for("other", requirement_id),
            }
        )

    required_artifacts = platform.get("required_artifacts", {})
    if isinstance(required_artifacts, dict):
        for artifact_name, config in EXTRA_PLATFORM_ARTIFACT_ITEMS.items():
            artifact = required_artifacts.get(artifact_name, {})
            if not isinstance(artifact, dict) or bool(artifact.get("usable")):
                continue
            lane_id = str(config["lane_id"])
            if lane_id not in lane_by_id or lane_id not in handoff_by_lane:
                continue
            lane = lane_by_id[lane_id]
            items.append(
                {
                    "unblock_id": "",
                    "priority": 0,
                    "lane_id": lane_id,
                    "scope": lane["scope"],
                    "parallel_group": lane["parallel_group"],
                    "category": "other",
                    "target": artifact_name,
                    "blocker": f"required_artifact:{artifact_name}:{artifact.get('status', 'unknown')}",
                    "handoff_ref": handoff_by_lane[lane_id],
                    "description": (
                        f"Produce usable platform artifact `{artifact_name}` before `{lane_id}` can close. "
                        f"{config['title']}."
                    ),
                    "resolution_state": "pending",
                    "resolution_plan": resolution_plan_for("other", artifact_name),
                }
            )
    return items


def build_report(
    *,
    report_id: str,
    matrix_path: Path,
    bundle_path: Path,
    consistency_path: Path,
    platform_readiness_path: Path,
) -> dict[str, Any]:
    matrix_mode = validate_contract(matrix_path, ML_BENCHMARK_EXECUTION_MATRIX_SCHEMA, validate_ml_benchmark_execution_matrix)
    bundle_mode = validate_contract(bundle_path, ML_BENCHMARK_HANDOFF_BUNDLE_SCHEMA, validate_ml_benchmark_handoff_bundle)
    consistency_mode = validate_contract(
        consistency_path,
        ML_BENCHMARK_HANDOFF_CONSISTENCY_SCHEMA,
        validate_ml_benchmark_handoff_consistency,
    )
    platform_mode = validate_contract(
        platform_readiness_path,
        ML_PLATFORM_READINESS_AUDIT_SCHEMA,
        validate_ml_platform_readiness_audit,
    )
    matrix = load_json(matrix_path)
    bundle = load_json(bundle_path)
    consistency = load_json(consistency_path)
    platform = load_json(platform_readiness_path)
    if consistency.get("consistent") is not True:
        raise ValueError(f"{consistency_path}: benchmark handoff consistency must be true before building unblock queue")
    consistency_summary = consistency.get("summary", {}) if isinstance(consistency.get("summary"), dict) else {}
    matrix_source_summary = matrix.get("source", {}).get("source_status_summary", {})
    if not isinstance(matrix_source_summary, dict):
        raise ValueError(f"{matrix_path}: source_status_summary must be an object")
    goal_snapshot = {
        "goal_complete": bool(matrix_source_summary["goal_complete"]),
        "completion_state": str(matrix_source_summary["completion_state"]),
        "goal_snapshot_anchor_check_passed": bool(matrix_source_summary["goal_snapshot_anchor_check_passed"]),
        "goal_missing_requirements": int(matrix_source_summary["goal_missing_requirements"]),
        "goal_required_evidence_total": int(matrix_source_summary["goal_required_evidence_total"]),
        "goal_present_required_evidence": int(matrix_source_summary["goal_present_required_evidence"]),
        "goal_usable_required_evidence": int(matrix_source_summary["goal_usable_required_evidence"]),
        "goal_missing_required_evidence": int(matrix_source_summary["goal_missing_required_evidence"]),
        "goal_unusable_present_required_evidence": int(matrix_source_summary["goal_unusable_present_required_evidence"]),
        "next_unproven_requirement_id": str(matrix_source_summary["next_unproven_requirement_id"]),
        "next_unproven_requirement_phase": str(matrix_source_summary["next_unproven_requirement_phase"]),
        "next_unproven_execute_guard_env": str(matrix_source_summary["next_unproven_execute_guard_env"]),
        "missing_requirement_ids": matrix_source_summary["missing_requirement_ids"],
        "evidence_status_summary": matrix_source_summary["evidence_status_summary"],
        "next_unproven_requirement": matrix_source_summary["next_unproven_requirement"],
    }
    upstream_ready_validation_only = int(consistency_summary.get("upstream_ready_validation_only", 0))
    upstream_blocked = int(consistency_summary.get("upstream_blocked", 0))

    handoff_by_lane = {item["lane_id"]: item["path"] for item in bundle["lane_files"]}
    lane_by_id = {lane["lane_id"]: lane for lane in matrix["lanes"]}
    items: list[dict[str, Any]] = []
    for lane in matrix["lanes"]:
        if lane["lane_id"] == "ML-0":
            continue
        for blocker in lane.get("blockers", []):
            if str(blocker) in SKIPPED_BENCHMARK_LANE_BLOCKERS:
                continue
            parsed = parse_blocker(str(blocker))
            items.append(
                {
                    "unblock_id": f"ml-benchmark-unblock-{len(items) + 1:03d}",
                    "priority": 0,
                    "lane_id": lane["lane_id"],
                    "scope": lane["scope"],
                    "parallel_group": lane["parallel_group"],
                    "category": parsed["category"],
                    "target": parsed["target"],
                    "blocker": str(blocker),
                    "handoff_ref": handoff_by_lane[lane["lane_id"]],
                    "description": description_for(lane, str(blocker), parsed["category"], parsed["target"]),
                    "resolution_state": "pending",
                    "resolution_plan": resolution_plan_for(parsed["category"], parsed["target"]),
                }
            )
    items.extend(platform_completion_items(platform=platform, lane_by_id=lane_by_id, handoff_by_lane=handoff_by_lane))

    items.sort(key=lambda item: (CATEGORY_PRIORITY[item["category"]], item["lane_id"], item["target"]))
    for index, item in enumerate(items, start=1):
        item["unblock_id"] = f"ml-benchmark-unblock-{index:03d}"
        item["priority"] = index
    category_counts = {
        "dependency": sum(1 for item in items if item["category"] == "dependency"),
        "artifact": sum(1 for item in items if item["category"] == "artifact"),
        "env": sum(1 for item in items if item["category"] == "env"),
        "other": sum(1 for item in items if item["category"] == "other"),
    }
    blocked_lane_ids = sorted({str(item["lane_id"]) for item in items})
    source_status_summary = {
        "benchmark_execution_matrix_validated": matrix_mode in {"jsonschema+built-in", "built-in"},
        "benchmark_handoff_bundle_validated": bundle_mode in {"jsonschema+built-in", "built-in"},
        "benchmark_handoff_consistency_validated": consistency_mode in {"jsonschema+built-in", "built-in"},
        "platform_readiness_audit_validated": platform_mode in {"jsonschema+built-in", "built-in"},
        "handoff_consistency_passed": consistency.get("consistent") is True,
        "source_lane_count": len(matrix.get("lanes", [])),
        "blocked_lane_count": len(blocked_lane_ids),
        "blocked_lane_ids": blocked_lane_ids,
        "pending_items": len(items),
        "dependency_items": category_counts["dependency"],
        "artifact_items": category_counts["artifact"],
        "env_items": category_counts["env"],
        "other_items": category_counts["other"],
        "unique_handoff_refs": len({str(item["handoff_ref"]) for item in items}),
        "upstream_ready_validation_only": upstream_ready_validation_only,
        "upstream_blocked": upstream_blocked,
        "priority_sequence_valid": [item["priority"] for item in items] == list(range(1, len(items) + 1)),
        "items_with_resolution_command_exposure": sum(
            1 for item in items if item["resolution_plan"]["command_available"] is True
        ),
        "items_without_resolution_command_exposure": sum(
            1 for item in items if item["resolution_plan"]["command_available"] is not True
        ),
        **goal_snapshot,
    }

    return {
        "api_version": "tamandua.io/ml-benchmark-unblock-queue/v1",
        "kind": "MLBenchmarkUnblockQueue",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-benchmark-unblock-queue",
            "claim_boundary": (
                "No-execution ML benchmark unblock queue only. It normalizes blocked benchmark lane inputs "
                "and does not execute launchers, acquire samples, train models, run inference, run benchmarks, "
                "publish manifests, or contact services."
            ),
        },
        "source": {
            "benchmark_execution_matrix": str(matrix_path),
            "benchmark_execution_matrix_validation": matrix_mode,
            "benchmark_handoff_bundle": str(bundle_path),
            "benchmark_handoff_bundle_validation": bundle_mode,
            "benchmark_handoff_consistency": str(consistency_path),
            "benchmark_handoff_consistency_validation": consistency_mode,
            "ml_platform_readiness_audit": str(platform_readiness_path),
            "ml_platform_readiness_audit_validation": platform_mode,
            "source_status_summary": source_status_summary,
        },
        "summary": {
            "total_items": len(items),
            "dependency": category_counts["dependency"],
            "artifact": category_counts["artifact"],
            "env": category_counts["env"],
            "other": category_counts["other"],
            "blocked_lanes": len(blocked_lane_ids),
            "upstream_ready_validation_only": upstream_ready_validation_only,
            "upstream_blocked": upstream_blocked,
            "items_with_resolution_command_exposure": source_status_summary["items_with_resolution_command_exposure"],
            "items_without_resolution_command_exposure": source_status_summary["items_without_resolution_command_exposure"],
            "goal_complete": goal_snapshot["goal_complete"],
            "completion_state": goal_snapshot["completion_state"],
            "goal_snapshot_anchor_check_passed": goal_snapshot["goal_snapshot_anchor_check_passed"],
            "goal_usable_required_evidence": goal_snapshot["goal_usable_required_evidence"],
            "goal_required_evidence_total": goal_snapshot["goal_required_evidence_total"],
            "next_unproven_requirement_id": goal_snapshot["next_unproven_requirement_id"],
            "next_unproven_execute_guard_env": goal_snapshot["next_unproven_execute_guard_env"],
        },
        "items": items,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Benchmark Unblock Queue",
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
    lines.extend(["", "## Items", ""])
    for item in report["items"]:
        lines.append(
            f"- `{item['unblock_id']}` priority=`{item['priority']}` lane=`{item['lane_id']}` "
            f"category=`{item['category']}` target=`{item['target']}`"
        )
        lines.append(f"  - handoff: `{item['handoff_ref']}`")
        plan = item.get("resolution_plan", {})
        if plan:
            lines.append(
                f"  - resolution_plan: kind=`{plan.get('kind')}` command_available=`{plan.get('command_available')}` "
                f"guard=`{plan.get('execute_guard_env')}`"
            )
            if plan.get("validation_command"):
                lines.append(f"  - validation_command: `{plan.get('validation_command')}`")
        lines.append(f"  - {item['description']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--consistency", type=Path, default=DEFAULT_CONSISTENCY)
    parser.add_argument("--platform-readiness-audit", type=Path, default=DEFAULT_PLATFORM_READINESS)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-queue-post-win-template-gate-threading.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-benchmark-unblock-queue-post-win-template-gate-threading.md")
    parser.add_argument("--report-id", default="20260621T_ml_benchmark_unblock_queue_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            matrix_path=args.matrix,
            bundle_path=args.bundle,
            consistency_path=args.consistency,
            platform_readiness_path=args.platform_readiness_audit,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_benchmark_unblock_queue=items:{report['summary']['total_items']} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
