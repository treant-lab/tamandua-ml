#!/usr/bin/env python3
"""
Build a no-execution readiness probe for Wave 3 ML-6 holdout robustness.

The probe does not build fixtures or run holdout benchmarks. It records whether
candidate ML-1 evidence, holdout metadata, an explicit training cutoff, and
holdout prediction outcomes exist before allowing ML-6 robustness evidence.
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
    BENCHMARK_SCHEMA,
    EXECUTION_STATUS_SCHEMA,
    ML6_HOLDOUT_PREDICTION_OUTCOMES_SCHEMA,
    MODEL_CONTRACT_SCHEMA,
    VX_UNDERGROUND_INVENTORY_SCHEMA,
    WAVE2_ML1_READINESS_SCHEMA,
    WAVE3_ML5_READINESS_SCHEMA,
    ContractError,
    validate_benchmark_report,
    validate_contract,
    validate_execution_status,
    validate_ml6_holdout_prediction_outcomes,
    validate_model_contract,
    validate_vx_underground_inventory,
    validate_wave2_ml1_readiness,
    validate_wave3_ml5_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_ML1_READINESS = DEFAULT_RUNS / "20260621T-ml-wave2-ml1-readiness-post-win-template-gate-threading.json"
DEFAULT_ML5_READINESS = DEFAULT_RUNS / "20260621T-ml-wave3-ml5-readiness-post-win-template-gate-threading.json"
DEFAULT_ML1_REPORT = DEFAULT_RUNS / "ml-prod-candidate-v1-ml1.json"
DEFAULT_MODEL_CONTRACT = DEFAULT_RUNS / "ml-prod-candidate-v1-model-contract.json"
DEFAULT_MODEL_CARD = DEFAULT_RUNS / "ml-prod-candidate-v1-model-card.md"
DEFAULT_VX_INVENTORY = DEFAULT_RUNS / "ml-vx-inthewild-inventory.json"
DEFAULT_HOLDOUT_OUTCOMES = DEFAULT_RUNS / "ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json"
DEFAULT_LAUNCHER = DEFAULT_HANDOFF / "wave_3_ml6_holdout_launcher.ps1"


REQUIRED_INPUTS = [
    ROOT / "apps/tamandua_ml/scripts/build_ml6_holdout_fixture.py",
    ROOT / "apps/tamandua_ml/scripts/ml6_holdout_robustness_benchmark.py",
    ROOT / "schemas/ml6_holdout_prediction_fixture_v1.schema.json",
]
GOAL_SNAPSHOT_FIELDS = [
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
    "evidence_status_summary",
    "next_unproven_requirement",
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def validate_artifact(path: Path, schema: Path, validator: Any) -> tuple[bool, str, str]:
    try:
        mode = validate_contract(path, schema, validator)
    except ContractError as exc:
        return False, str(exc), "failed"
    return True, f"{path} ({mode})", mode


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def goal_snapshot_from_readiness(path: Path) -> dict[str, Any]:
    try:
        readiness = load_json(path)
        source = readiness.get("source", {}) if isinstance(readiness.get("source"), dict) else {}
        source_summary = source.get("source_status_summary", {}) if isinstance(source.get("source_status_summary"), dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        source_summary = {}
    return {field: source_summary.get(field, [] if field == "missing_requirement_ids" else {}) for field in GOAL_SNAPSHOT_FIELDS}


def cutoff_present(environ: dict[str, str]) -> bool:
    value = environ.get("TAMANDUA_ML_TRAINING_CUTOFF", "")
    return bool(value.strip()) and value != "<candidate-training-cutoff-iso8601>"


def cutoff_is_iso8601(environ: dict[str, str]) -> tuple[bool, str]:
    value = environ.get("TAMANDUA_ML_TRAINING_CUTOFF", "").strip()
    if not value or value == "<candidate-training-cutoff-iso8601>":
        return False, "missing_or_placeholder"
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False, value
    return True, value


def inspect_candidate_ml1_report(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    try:
        report = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        for name in (
            "ml1_report_lane_is_ml1",
            "ml1_report_dataset_candidate",
            "ml1_report_quality_gate_passed",
            "ml1_report_has_malware_goodware_samples",
        ):
            add_check(checks, name, False, detail)
        return checks, ["ml1_benchmark_report_invalid"]

    lane_ok = report.get("lane") == "ML-1"
    add_check(checks, "ml1_report_lane_is_ml1", lane_ok, str(report.get("lane")))
    if not lane_ok:
        blockers.append("ml1_benchmark_report_not_ml1")

    dataset = report.get("dataset") if isinstance(report.get("dataset"), dict) else {}
    dataset_ok = dataset.get("dataset_id") == "ml-prod-candidate-v1" and str(dataset.get("manifest_ref", "")).endswith(
        "ml-prod-candidate-v1-dataset-manifest.json"
    )
    add_check(checks, "ml1_report_dataset_candidate", dataset_ok, str(dataset))
    if not dataset_ok:
        blockers.append("ml1_benchmark_report_wrong_dataset")

    quality_gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    quality_ok = quality_gate.get("status") == "pass"
    add_check(checks, "ml1_report_quality_gate_passed", quality_ok, str(quality_gate.get("status")))
    if not quality_ok:
        blockers.append("ml1_benchmark_report_quality_gate_not_pass")

    sample_counts = dataset.get("sample_counts") if isinstance(dataset.get("sample_counts"), dict) else {}
    samples_ok = (
        isinstance(sample_counts.get("malware"), int)
        and isinstance(sample_counts.get("goodware"), int)
        and sample_counts["malware"] > 0
        and sample_counts["goodware"] > 0
    )
    add_check(checks, "ml1_report_has_malware_goodware_samples", samples_ok, str(sample_counts))
    if not samples_ok:
        blockers.append("ml1_benchmark_report_missing_class_coverage")

    return checks, blockers


def inspect_model_card(path: Path, model_contract: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary = {
        "ml1_model_card_present": path.exists(),
        "ml1_model_card_nonempty": False,
        "ml1_model_card_references_contract": False,
        "ml1_model_card_readiness": "",
        "ml1_model_card_readiness_production_candidate": False,
    }
    add_check(checks, "ml1_model_card_present", path.exists(), str(path))
    if not path.exists():
        blockers.append("missing_ml1_model_card")
        add_check(checks, "ml1_model_card_nonempty", False, str(path))
        add_check(checks, "ml1_model_card_references_contract", False, str(model_contract))
        add_check(checks, "ml1_model_card_readiness_production_candidate", False, str(path))
        return checks, blockers, summary

    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        detail = str(exc)
        blockers.append("ml1_model_card_unreadable")
        add_check(checks, "ml1_model_card_nonempty", False, detail)
        add_check(checks, "ml1_model_card_references_contract", False, detail)
        add_check(checks, "ml1_model_card_readiness_production_candidate", False, detail)
        return checks, blockers, summary

    nonempty = bool(content.strip())
    references_contract = model_contract.name in content and "Model contract:" in content
    readiness = ""
    for line in content.splitlines():
        if line.strip().lower().startswith("readiness:"):
            readiness = line.split(":", 1)[1].strip().strip("`")
            break
    readiness_ok = readiness == "production_candidate"
    summary["ml1_model_card_nonempty"] = nonempty
    summary["ml1_model_card_references_contract"] = references_contract
    summary["ml1_model_card_readiness"] = readiness
    summary["ml1_model_card_readiness_production_candidate"] = readiness_ok
    add_check(checks, "ml1_model_card_nonempty", nonempty, str(path))
    add_check(checks, "ml1_model_card_references_contract", references_contract, model_contract.name)
    add_check(checks, "ml1_model_card_readiness_production_candidate", readiness_ok, readiness or "missing")
    if not nonempty:
        blockers.append("ml1_model_card_empty")
    if not references_contract:
        blockers.append("ml1_model_card_missing_contract_ref")
    if not readiness_ok:
        blockers.append("ml1_model_card_not_production_candidate")
    return checks, blockers, summary


def inspect_model_contract_quality(path: Path, exists: bool) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary = {
        "ml1_model_contract_quality_gate_status": "",
        "ml1_model_contract_quality_gate_passed": False,
    }
    if not exists:
        add_check(checks, "ml1_model_contract_quality_gate_passed", False, str(path))
        return checks, blockers, summary

    try:
        contract = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        add_check(checks, "ml1_model_contract_quality_gate_passed", False, str(exc))
        blockers.append("ml1_model_contract_quality_gate_not_pass")
        return checks, blockers, summary

    quality_gates = contract.get("quality_gates") if isinstance(contract.get("quality_gates"), dict) else {}
    status = str(quality_gates.get("status", ""))
    passed = status == "pass"
    summary["ml1_model_contract_quality_gate_status"] = status
    summary["ml1_model_contract_quality_gate_passed"] = passed
    add_check(checks, "ml1_model_contract_quality_gate_passed", passed, status or "missing")
    if not passed:
        blockers.append("ml1_model_contract_quality_gate_not_pass")
    return checks, blockers, summary


def inspect_vx_inventory(path: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any], str]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary: dict[str, Any] = {
        "vx_inventory_contract_valid": False,
        "vx_inventory_archive_count": 0,
        "vx_inventory_role": "",
        "vx_inventory_used_in_training": True,
        "vx_inventory_metadata_only": False,
    }
    validation_mode = "missing"
    if not path.exists():
        for name in (
            "vx_inventory_contract_valid",
            "vx_inventory_holdout_role",
            "vx_inventory_excludes_training",
            "vx_inventory_metadata_only",
            "vx_inventory_archive_count_positive",
        ):
            add_check(checks, name, False, str(path))
        return checks, blockers, summary, validation_mode

    passed, detail, validation_mode = validate_artifact(path, VX_UNDERGROUND_INVENTORY_SCHEMA, validate_vx_underground_inventory)
    summary["vx_inventory_contract_valid"] = passed
    add_check(checks, "vx_inventory_contract_valid", passed, detail)
    if not passed:
        blockers.append("vx_inventory_contract_invalid")

    try:
        inventory = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        for name in (
            "vx_inventory_holdout_role",
            "vx_inventory_excludes_training",
            "vx_inventory_metadata_only",
            "vx_inventory_archive_count_positive",
        ):
            add_check(checks, name, False, detail)
        return checks, blockers + ["vx_inventory_unreadable"], summary, validation_mode

    metadata = inventory.get("metadata") if isinstance(inventory.get("metadata"), dict) else {}
    archives = inventory.get("archives") if isinstance(inventory.get("archives"), list) else []
    role = str(metadata.get("inventory_role", ""))
    used_in_training = metadata.get("used_in_training")
    metadata_only = (
        metadata.get("archive_downloaded") is False
        and metadata.get("raw_archives_in_repo") is False
        and metadata.get("archive_extraction_performed") is False
        and metadata.get("endpoint_exposed") is False
    )
    summary.update(
        {
            "vx_inventory_archive_count": len(archives),
            "vx_inventory_role": role,
            "vx_inventory_used_in_training": used_in_training,
            "vx_inventory_metadata_only": metadata_only,
        }
    )

    holdout_role = role == "holdout_candidate"
    excludes_training = used_in_training is False
    archive_count_positive = len(archives) > 0
    for name, passed_check, blocker in (
        ("vx_inventory_holdout_role", holdout_role, "vx_inventory_not_holdout_candidate"),
        ("vx_inventory_excludes_training", excludes_training, "vx_inventory_used_in_training"),
        ("vx_inventory_metadata_only", metadata_only, "vx_inventory_not_metadata_only"),
        ("vx_inventory_archive_count_positive", archive_count_positive, "vx_inventory_empty"),
    ):
        add_check(checks, name, passed_check, str(path))
        if not passed_check:
            blockers.append(blocker)

    return checks, blockers, summary, validation_mode


def build_report(
    *,
    report_id: str,
    status_path: Path,
    ml1_readiness_path: Path,
    ml5_readiness_path: Path,
    ml1_report: Path,
    model_contract: Path,
    model_card: Path,
    vx_inventory: Path,
    holdout_outcomes: Path,
    launcher: Path,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = environ if environ is not None else dict(os.environ)
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    source_validations: dict[str, str] = {}

    for name, source_key, path, schema, validator in [
        ("execution_status_valid", "execution_status_validation", status_path, EXECUTION_STATUS_SCHEMA, validate_execution_status),
        (
            "wave2_ml1_readiness_valid",
            "wave2_ml1_readiness_validation",
            ml1_readiness_path,
            WAVE2_ML1_READINESS_SCHEMA,
            validate_wave2_ml1_readiness,
        ),
        (
            "wave3_ml5_readiness_valid",
            "wave3_ml5_readiness_validation",
            ml5_readiness_path,
            WAVE3_ML5_READINESS_SCHEMA,
            validate_wave3_ml5_readiness,
        ),
    ]:
        passed, detail, mode = validate_artifact(path, schema, validator)
        source_validations[source_key] = mode
        add_check(checks, name, passed, detail)
        if not passed:
            blockers.append(name)

    ml5_ready = False
    if ml5_readiness_path.exists():
        try:
            ml5_readiness = json.loads(ml5_readiness_path.read_text(encoding="utf-8"))
            ml5_ready = bool(ml5_readiness.get("ready_for_ml5_pipeline_replay"))
            ml5_detail = str(ml5_readiness.get("blockers", []))
        except (OSError, json.JSONDecodeError) as exc:
            ml5_detail = str(exc)
    else:
        ml5_detail = f"missing: {ml5_readiness_path}"
    add_check(checks, "wave3_ml5_ready_for_pipeline_replay", ml5_ready, ml5_detail)
    if not ml5_ready:
        blockers.append("wave3_ml5_readiness_blocked")

    ml1_ready = False
    ml1_guard_proof_mismatch_count = 0
    ml1_lab_guards_unset = False
    if ml1_readiness_path.exists():
        try:
            readiness = json.loads(ml1_readiness_path.read_text(encoding="utf-8"))
            ml1_ready = bool(readiness.get("ready_for_ml1_candidate"))
            readiness_summary = readiness.get("source", {}).get("source_status_summary", {})
            ml1_guard_proof_mismatch_count = int(
                readiness_summary.get("ml_execution_master_handoff_lab_guard_proof_mismatch_count", 0)
            )
            ml1_lab_guards_unset = bool(readiness_summary.get("ml_execution_master_handoff_ml_lab_standby_guards_unset"))
            detail = str(readiness.get("blockers", []))
        except (OSError, json.JSONDecodeError) as exc:
            detail = str(exc)
    else:
        detail = f"missing: {ml1_readiness_path}"
    add_check(checks, "wave2_ml1_ready_for_candidate", ml1_ready, detail)
    if not ml1_ready:
        blockers.append("wave2_ml1_readiness_blocked")
    ml1_guard_proof_clean = ml1_guard_proof_mismatch_count == 0
    add_check(
        checks,
        "wave2_ml1_lab_guard_proof_clean",
        ml1_guard_proof_clean,
        f"ml_execution_master_handoff_lab_guard_proof_mismatch_count={ml1_guard_proof_mismatch_count}",
    )
    if not ml1_guard_proof_clean:
        blockers.append("wave2_ml1_lab_guard_proof_mismatch")
    add_check(
        checks,
        "wave2_ml1_ml_lab_standby_guards_unset",
        ml1_lab_guards_unset,
        f"ml_execution_master_handoff_ml_lab_standby_guards_unset={ml1_lab_guards_unset}",
    )
    if not ml1_lab_guards_unset:
        blockers.append("wave2_ml1_lab_execution_guards_set")
    goal_snapshot = goal_snapshot_from_readiness(ml5_readiness_path)

    ml1_exists = ml1_report.exists()
    add_check(checks, "ml1_benchmark_report_present", ml1_exists, str(ml1_report))
    ml1_report_validation = "missing"
    if ml1_exists:
        passed, detail, ml1_report_validation = validate_artifact(ml1_report, BENCHMARK_SCHEMA, validate_benchmark_report)
        add_check(checks, "ml1_benchmark_report_valid", passed, detail)
        if not passed:
            blockers.append("ml1_benchmark_report_invalid")
        ml1_content_checks, ml1_content_blockers = inspect_candidate_ml1_report(ml1_report)
        checks.extend(ml1_content_checks)
        blockers.extend(ml1_content_blockers)
    else:
        blockers.append("missing_ml1_benchmark_report")
        for name in (
            "ml1_report_lane_is_ml1",
            "ml1_report_dataset_candidate",
            "ml1_report_quality_gate_passed",
            "ml1_report_has_malware_goodware_samples",
        ):
            add_check(checks, name, False, str(ml1_report))

    model_contract_exists = model_contract.exists()
    model_contract_validation = "missing"
    add_check(checks, "ml1_model_contract_present", model_contract_exists, str(model_contract))
    if model_contract_exists:
        passed, detail, model_contract_validation = validate_artifact(model_contract, MODEL_CONTRACT_SCHEMA, validate_model_contract)
        add_check(checks, "ml1_model_contract_valid", passed, detail)
        if not passed:
            blockers.append("ml1_model_contract_invalid")
    else:
        blockers.append("missing_ml1_model_contract")
        add_check(checks, "ml1_model_contract_valid", False, str(model_contract))

    contract_quality_checks, contract_quality_blockers, contract_quality_summary = inspect_model_contract_quality(
        model_contract, model_contract_exists
    )
    checks.extend(contract_quality_checks)
    blockers.extend(contract_quality_blockers)

    model_card_checks, model_card_blockers, model_card_summary = inspect_model_card(model_card, model_contract)
    checks.extend(model_card_checks)
    blockers.extend(model_card_blockers)

    cutoff_ok = cutoff_present(env)
    add_check(checks, "training_cutoff_present", cutoff_ok, "present" if cutoff_ok else "missing_or_placeholder")
    if not cutoff_ok:
        blockers.append("missing_env:TAMANDUA_ML_TRAINING_CUTOFF")
    cutoff_format_ok, cutoff_detail = cutoff_is_iso8601(env)
    add_check(checks, "training_cutoff_iso8601", cutoff_format_ok, cutoff_detail)
    if cutoff_ok and not cutoff_format_ok:
        blockers.append("invalid_env:TAMANDUA_ML_TRAINING_CUTOFF")

    vx_exists = vx_inventory.exists()
    add_check(checks, "vx_inventory_present", vx_exists, str(vx_inventory))
    vx_summary = {
        "vx_inventory_contract_valid": False,
        "vx_inventory_archive_count": 0,
        "vx_inventory_role": "",
        "vx_inventory_used_in_training": True,
        "vx_inventory_metadata_only": False,
    }
    vx_inventory_validation = "missing"
    if not vx_exists:
        blockers.append("missing_vx_inventory")
        for name in (
            "vx_inventory_contract_valid",
            "vx_inventory_holdout_role",
            "vx_inventory_excludes_training",
            "vx_inventory_metadata_only",
            "vx_inventory_archive_count_positive",
        ):
            add_check(checks, name, False, str(vx_inventory))
    else:
        vx_checks, vx_blockers, vx_summary, vx_inventory_validation = inspect_vx_inventory(vx_inventory)
        checks.extend(vx_checks)
        blockers.extend(vx_blockers)

    outcomes_exist = holdout_outcomes.exists()
    add_check(checks, "ml6_holdout_prediction_outcomes_present", outcomes_exist, str(holdout_outcomes))
    if not outcomes_exist:
        blockers.append("missing_ml6_holdout_prediction_outcomes")
    else:
        passed, detail, mode = validate_artifact(
            holdout_outcomes,
            ML6_HOLDOUT_PREDICTION_OUTCOMES_SCHEMA,
            validate_ml6_holdout_prediction_outcomes,
        )
        source_validations["ml6_holdout_prediction_outcomes_validation"] = mode
        add_check(checks, "ml6_holdout_prediction_outcomes_contract_valid", passed, detail)
        if not passed:
            blockers.append("ml6_holdout_prediction_outcomes_contract_invalid")

    add_check(checks, "ml6_launcher_exists", launcher.exists(), str(launcher))
    if not launcher.exists():
        blockers.append("missing_ml6_launcher")

    for required in REQUIRED_INPUTS:
        exists = required.exists()
        required_display = display_path(required)
        add_check(checks, f"required_input_exists:{required_display}", exists, str(required))
        if not exists:
            blockers.append(f"missing_required_input:{required_display}")

    ready = not blockers
    validation_command = f"& '{launcher}'"
    execute_command = f"& '{launcher}' -Execute"
    return {
        "api_version": "tamandua.io/ml-wave3-ml6-readiness-probe/v1",
        "kind": "MLWave3ML6ReadinessProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave3-ml6-readiness-probe",
            "claim_boundary": (
                "No-execution ML-6 readiness probe only. Does not build fixtures, run holdout "
                "benchmarks, train models, run inference, or contact live services."
            ),
        },
        "configuration": {
            "status_ref": str(status_path),
            "wave2_ml1_readiness_ref": str(ml1_readiness_path),
            "wave3_ml5_readiness_ref": str(ml5_readiness_path),
            "ml1_report": str(ml1_report),
            "model_contract": str(model_contract),
            "model_card": str(model_card),
            "vx_inventory": str(vx_inventory),
            "holdout_outcomes": str(holdout_outcomes),
            "launcher": str(launcher),
        },
        "source": {
            "execution_status": str(status_path),
            "execution_status_validation": source_validations["execution_status_validation"],
            "wave2_ml1_readiness": str(ml1_readiness_path),
            "wave2_ml1_readiness_validation": source_validations["wave2_ml1_readiness_validation"],
            "wave3_ml5_readiness": str(ml5_readiness_path),
            "wave3_ml5_readiness_validation": source_validations["wave3_ml5_readiness_validation"],
            "ml1_report": str(ml1_report),
            "ml1_report_validation": ml1_report_validation,
            "ml1_model_contract": str(model_contract),
            "ml1_model_contract_validation": model_contract_validation,
            "ml1_model_card": str(model_card),
            "vx_inventory": str(vx_inventory),
            "vx_inventory_validation": vx_inventory_validation,
            "holdout_outcomes": str(holdout_outcomes),
            "source_status_summary": {
                **goal_snapshot,
                "wave3_ml5_ready_for_pipeline_replay": ml5_ready,
                "wave2_ml1_ready_for_candidate": ml1_ready,
                "wave2_ml1_lab_guard_proof_mismatch_count": ml1_guard_proof_mismatch_count,
                "wave2_ml1_ml_lab_standby_guards_unset": ml1_lab_guards_unset,
                "ml1_benchmark_report_present": ml1_exists,
                "ml1_model_contract_present": model_contract_exists,
                "ml1_model_contract_valid": model_contract_validation == "jsonschema+built-in",
                **contract_quality_summary,
                **model_card_summary,
                "training_cutoff_present": cutoff_ok,
                "training_cutoff_iso8601": cutoff_format_ok,
                "vx_inventory_present": vx_exists,
                **vx_summary,
                "ml6_holdout_prediction_outcomes_present": outcomes_exist,
                "ml6_launcher_exists": launcher.exists(),
                "required_input_count": len(REQUIRED_INPUTS),
                "required_inputs_present": sum(1 for required in REQUIRED_INPUTS if required.exists()),
                "blocker_count": len(blockers),
                "blockers": blockers,
            },
        },
        "ready_for_ml6_holdout": ready,
        "blockers": blockers,
        "checks": checks,
        "operator_sequence": [
            {
                "step": 1,
                "mode": "validation_only",
                "command": validation_command,
                "claim_boundary": "Validates ML-6 prerequisites and prints fixture/holdout commands without running them.",
            },
            {
                "step": 2,
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_HOLDOUT = '1'",
                "required_env": {
                    "TAMANDUA_ML_TRAINING_CUTOFF": "<candidate-training-cutoff-iso8601>",
                    "TAMANDUA_ALLOW_ML_HOLDOUT": "1",
                },
                "command": execute_command,
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_HOLDOUT -ErrorAction SilentlyContinue",
                "claim_boundary": "Builds ML-6 holdout fixture, validates it, and runs the governed holdout robustness benchmark.",
            },
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 3 ML-6 Readiness Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for ML-6 holdout: `{report['ready_for_ml6_holdout']}`",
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
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source"]["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    lines.extend(["", "## Operator Sequence", ""])
    for step in report["operator_sequence"]:
        lines.append(f"### Step {step['step']}: {step['mode']}")
        if step.get("guard_set_command"):
            lines.extend(["", "Guard set:", "", "```powershell", step["guard_set_command"], "```"])
        if step.get("required_env"):
            lines.append("")
            lines.append("Required env:")
            for name, value in step["required_env"].items():
                lines.append(f"- `{name}`: `{value}`")
        lines.extend(["", "Command:", "", "```powershell", step["command"], "```", ""])
        if step.get("guard_cleanup_command"):
            lines.extend(["Guard cleanup:", "", "```powershell", step["guard_cleanup_command"], "```", ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--ml1-readiness", type=Path, default=DEFAULT_ML1_READINESS)
    parser.add_argument("--ml5-readiness", type=Path, default=DEFAULT_ML5_READINESS)
    parser.add_argument("--ml1-report", type=Path, default=DEFAULT_ML1_REPORT)
    parser.add_argument("--model-contract", type=Path, default=DEFAULT_MODEL_CONTRACT)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD)
    parser.add_argument("--vx-inventory", type=Path, default=DEFAULT_VX_INVENTORY)
    parser.add_argument("--holdout-outcomes", type=Path, default=DEFAULT_HOLDOUT_OUTCOMES)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave3-ml6-readiness-post-win-template-gate-threading.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260621T-ml-wave3-ml6-readiness-post-win-template-gate-threading.md")
    parser.add_argument("--report-id", default="20260621T_ml_wave3_ml6_readiness_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        status_path=args.status,
        ml1_readiness_path=args.ml1_readiness,
        ml5_readiness_path=args.ml5_readiness,
        ml1_report=args.ml1_report,
        model_contract=args.model_contract,
        model_card=args.model_card,
        vx_inventory=args.vx_inventory,
        holdout_outcomes=args.holdout_outcomes,
        launcher=args.launcher,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    state = "ready" if report["ready_for_ml6_holdout"] else "blocked"
    print(f"wave3_ml6_readiness={state} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
