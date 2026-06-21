#!/usr/bin/env python3
"""
Build a no-execution readiness probe for Wave 3 ML-5 pipeline replay.

The probe does not build fixtures or run replay benchmarks. It records whether
the candidate model, agent parity, service benchmark, and replay outcome
artifacts exist before allowing ML-5 full pipeline replay.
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
    EXECUTION_STATUS_SCHEMA,
    ML5_REPLAY_OUTCOMES_SCHEMA,
    MODEL_CONTRACT_SCHEMA,
    WAVE2_ML2_ML3_READINESS_SCHEMA,
    WAVE2_ML4_READINESS_SCHEMA,
    ContractError,
    validate_benchmark_report,
    validate_contract,
    validate_execution_status,
    validate_ml5_replay_outcomes,
    validate_model_contract,
    validate_wave2_ml2_ml3_readiness,
    validate_wave2_ml4_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_ML2_ML3_READINESS = DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading.json"
DEFAULT_ML4_READINESS = DEFAULT_RUNS / "20260621T-ml-wave2-ml4-readiness-post-win-template-gate-threading.json"
DEFAULT_ML1_REPORT = DEFAULT_RUNS / "ml-prod-candidate-v1-ml1.json"
DEFAULT_MODEL_CONTRACT = DEFAULT_RUNS / "ml-prod-candidate-v1-model-contract.json"
DEFAULT_MODEL_CARD = DEFAULT_RUNS / "ml-prod-candidate-v1-model-card.md"
DEFAULT_ML3_REPORT = DEFAULT_RUNS / "ml-prod-candidate-v1-ml3-agent-parity.json"
DEFAULT_ML3_AGENT_SIDE_EVIDENCE = DEFAULT_RUNS / "20260621T-ml3-agent-parity-with-win-template-local-inference.json"
DEFAULT_ML4_REPORT = DEFAULT_RUNS / "ml-prod-candidate-v1-ml4-api.json"
DEFAULT_REPLAY_OUTCOMES = DEFAULT_RUNS / "ml-prod-candidate-v1-ml5-replay-outcomes.json"
DEFAULT_LAUNCHER = DEFAULT_HANDOFF / "wave_3_ml5_pipeline_launcher.ps1"
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave3-ml5-readiness-post-win-template-gate-threading.json"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave3-ml5-readiness-post-win-template-gate-threading.md"


REQUIRED_INPUTS = [
    ROOT / "apps/tamandua_ml/scripts/build_ml5_pipeline_fixture.py",
    ROOT / "apps/tamandua_ml/scripts/ml5_pipeline_benchmark.py",
    ROOT / "schemas/ml5_pipeline_fixture_v1.schema.json",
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

MALICIOUS_LABELS = {"malware", "suspicious", "trojan", "ransomware", "spyware", "adware", "worm", "backdoor", "unknown_malware"}
BENIGN_LABELS = {"goodware", "benign"}
RAW_SAMPLE_KEYS = {"binary_content", "raw_bytes", "bytes", "payload_b64", "file_bytes"}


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


def inspect_replay_outcomes(path: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary = {
        "ml5_replay_outcome_sample_count": 0,
        "ml5_replay_outcomes_have_malicious": False,
        "ml5_replay_outcomes_have_benign": False,
        "ml5_replay_outcomes_no_raw_samples": False,
        "ml5_replay_outcomes_have_pipeline_verdicts": False,
    }
    try:
        payload = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        for name in (
            "ml5_replay_outcomes_nonempty",
            "ml5_replay_outcomes_have_malicious",
            "ml5_replay_outcomes_have_benign",
            "ml5_replay_outcomes_no_raw_samples",
            "ml5_replay_outcomes_have_pipeline_verdicts",
        ):
            add_check(checks, name, False, detail)
        return checks, ["ml5_replay_outcomes_invalid"], summary

    samples = payload.get("samples") if isinstance(payload.get("samples"), list) else []
    summary["ml5_replay_outcome_sample_count"] = len(samples)
    nonempty = len(samples) > 0
    add_check(checks, "ml5_replay_outcomes_nonempty", nonempty, f"samples={len(samples)}")
    if not nonempty:
        blockers.append("ml5_replay_outcomes_empty")

    labels = {str(item.get("label", "")).lower() for item in samples if isinstance(item, dict)}
    malicious = bool(labels.intersection(MALICIOUS_LABELS)) or any(bool(item.get("expected_malicious")) for item in samples if isinstance(item, dict))
    benign = bool(labels.intersection(BENIGN_LABELS)) or any(item.get("expected_malicious") is False for item in samples if isinstance(item, dict))
    summary["ml5_replay_outcomes_have_malicious"] = malicious
    summary["ml5_replay_outcomes_have_benign"] = benign
    add_check(checks, "ml5_replay_outcomes_have_malicious", malicious, str(sorted(labels)))
    add_check(checks, "ml5_replay_outcomes_have_benign", benign, str(sorted(labels)))
    if not malicious:
        blockers.append("ml5_replay_outcomes_missing_malicious")
    if not benign:
        blockers.append("ml5_replay_outcomes_missing_benign")

    no_raw = all(isinstance(item, dict) and RAW_SAMPLE_KEYS.isdisjoint(item) for item in samples)
    summary["ml5_replay_outcomes_no_raw_samples"] = no_raw
    add_check(checks, "ml5_replay_outcomes_no_raw_samples", no_raw, str(path))
    if not no_raw:
        blockers.append("ml5_replay_outcomes_contain_raw_samples")

    verdicts = all(
        isinstance(item, dict) and "deterministic_detected" in item and "ml_detected" in item
        for item in samples
    )
    summary["ml5_replay_outcomes_have_pipeline_verdicts"] = verdicts
    add_check(checks, "ml5_replay_outcomes_have_pipeline_verdicts", verdicts, str(path))
    if not verdicts:
        blockers.append("ml5_replay_outcomes_missing_pipeline_verdicts")

    return checks, blockers, summary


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


def add_benchmark_dependency(
    *,
    checks: list[dict[str, Any]],
    blockers: list[str],
    check_name: str,
    valid_check_name: str,
    blocker_name: str,
    invalid_blocker_name: str,
    expected_lane: str,
    quality_check_name: str,
    quality_blocker_name: str,
    path: Path,
    require_candidate_dataset: bool = False,
    source_validations: dict[str, str] | None = None,
    validation_key: str | None = None,
) -> None:
    exists = path.exists()
    add_check(checks, check_name, exists, str(path))
    if source_validations is not None and validation_key is not None:
        source_validations[validation_key] = "missing"
    if exists:
        passed, detail, mode = validate_artifact(path, BENCHMARK_SCHEMA, validate_benchmark_report)
        if source_validations is not None and validation_key is not None:
            source_validations[validation_key] = mode
        add_check(checks, valid_check_name, passed, detail)
        if not passed:
            blockers.append(invalid_blocker_name)
        content_checks, content_blockers = inspect_benchmark_report(
            path,
            expected_lane=expected_lane,
            quality_check_name=quality_check_name,
            quality_blocker_name=quality_blocker_name,
            require_candidate_dataset=require_candidate_dataset,
        )
        checks.extend(content_checks)
        blockers.extend(content_blockers)
    else:
        blockers.append(blocker_name)
        add_check(checks, quality_check_name, False, str(path))
        add_check(checks, f"{quality_check_name}_sample_coverage", False, str(path))
        if require_candidate_dataset:
            add_check(checks, f"{quality_check_name}_candidate_dataset", False, str(path))


def inspect_agent_side_evidence(
    *,
    checks: list[dict[str, Any]],
    path: Path,
    source_validations: dict[str, str],
) -> dict[str, Any]:
    source_validations["ml3_agent_side_evidence_validation"] = "missing"
    summary = {
        "ml3_agent_side_evidence_present": path.exists(),
        "ml3_agent_side_evidence_valid": False,
        "ml3_agent_side_evidence_quality_gate_passed": False,
        "ml3_agent_side_evidence_sample_count": 0,
        "ml3_agent_side_evidence_win_template_attached": False,
    }
    add_check(checks, "ml3_agent_side_evidence_present", path.exists(), str(path))
    if not path.exists():
        add_check(checks, "ml3_agent_side_evidence_valid", False, str(path))
        add_check(checks, "ml3_agent_side_evidence_quality_gate_passed", False, str(path))
        add_check(checks, "ml3_agent_side_evidence_win_template_attached", False, str(path))
        return summary

    passed, detail, mode = validate_artifact(path, BENCHMARK_SCHEMA, validate_benchmark_report)
    source_validations["ml3_agent_side_evidence_validation"] = mode
    summary["ml3_agent_side_evidence_valid"] = passed
    add_check(checks, "ml3_agent_side_evidence_valid", passed, detail)
    try:
        report = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        add_check(checks, "ml3_agent_side_evidence_quality_gate_passed", False, str(exc))
        add_check(checks, "ml3_agent_side_evidence_win_template_attached", False, str(exc))
        return summary

    dataset = report.get("dataset") if isinstance(report.get("dataset"), dict) else {}
    counts = dataset.get("sample_counts") if isinstance(dataset.get("sample_counts"), dict) else {}
    sample_count = counts.get("total") if isinstance(counts.get("total"), int) else 0
    quality_gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    checks_payload = quality_gate.get("checks") if isinstance(quality_gate.get("checks"), list) else []
    win_template_attached = any(
        isinstance(item, dict)
        and item.get("name") == "win_template_ml_probe"
        and item.get("status") == "pass"
        for item in checks_payload
    )
    quality_passed = report.get("lane") == "ML-3" and quality_gate.get("status") == "pass" and sample_count > 0
    summary["ml3_agent_side_evidence_quality_gate_passed"] = quality_passed
    summary["ml3_agent_side_evidence_sample_count"] = sample_count
    summary["ml3_agent_side_evidence_win_template_attached"] = win_template_attached
    add_check(
        checks,
        "ml3_agent_side_evidence_quality_gate_passed",
        quality_passed,
        f"lane={report.get('lane')} gate={quality_gate.get('status')} samples={sample_count}",
    )
    add_check(checks, "ml3_agent_side_evidence_win_template_attached", win_template_attached, str(path))
    return summary


def inspect_benchmark_report(
    path: Path,
    *,
    expected_lane: str,
    quality_check_name: str,
    quality_blocker_name: str,
    require_candidate_dataset: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    try:
        report = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        add_check(checks, quality_check_name, False, detail)
        add_check(checks, f"{quality_check_name}_sample_coverage", False, detail)
        if require_candidate_dataset:
            add_check(checks, f"{quality_check_name}_candidate_dataset", False, detail)
        return checks, [quality_blocker_name]

    lane_ok = report.get("lane") == expected_lane
    quality_gate = report.get("quality_gate") if isinstance(report.get("quality_gate"), dict) else {}
    gate_ok = quality_gate.get("status") == "pass"
    add_check(checks, quality_check_name, lane_ok and gate_ok, f"lane={report.get('lane')} gate={quality_gate.get('status')}")
    if not lane_ok or not gate_ok:
        blockers.append(quality_blocker_name)

    dataset = report.get("dataset") if isinstance(report.get("dataset"), dict) else {}
    counts = dataset.get("sample_counts") if isinstance(dataset.get("sample_counts"), dict) else {}
    sample_ok = isinstance(counts.get("total"), int) and counts["total"] > 0
    add_check(checks, f"{quality_check_name}_sample_coverage", sample_ok, str(counts))
    if not sample_ok:
        blockers.append(f"{quality_blocker_name}_sample_coverage")

    if require_candidate_dataset:
        dataset_ok = dataset.get("dataset_id") == "ml-prod-candidate-v1" and str(dataset.get("manifest_ref", "")).endswith(
            "ml-prod-candidate-v1-dataset-manifest.json"
        )
        add_check(checks, f"{quality_check_name}_candidate_dataset", dataset_ok, str(dataset))
        if not dataset_ok:
            blockers.append(f"{quality_blocker_name}_candidate_dataset")

    return checks, blockers


def add_readiness_state_check(
    *,
    checks: list[dict[str, Any]],
    blockers: list[str],
    path: Path,
    field: str,
    check_name: str,
    blocker_name: str,
) -> tuple[bool, int, bool]:
    ready = False
    guard_proof_mismatch_count = 0
    lab_guards_unset = False
    if path.exists():
        try:
            readiness = json.loads(path.read_text(encoding="utf-8"))
            ready = bool(readiness.get(field))
            readiness_summary = readiness.get("source", {}).get("source_status_summary", {})
            guard_proof_mismatch_count = int(readiness_summary.get("wave2_ml1_lab_guard_proof_mismatch_count", 0))
            lab_guards_unset = bool(readiness_summary.get("wave2_ml1_ml_lab_standby_guards_unset"))
            detail = str(readiness.get("blockers", []))
        except (OSError, json.JSONDecodeError) as exc:
            detail = str(exc)
    else:
        detail = f"missing: {path}"
    add_check(checks, check_name, ready, detail)
    if not ready:
        blockers.append(blocker_name)
    return ready, guard_proof_mismatch_count, lab_guards_unset


def build_report(
    *,
    report_id: str,
    status_path: Path,
    ml2_ml3_readiness_path: Path,
    ml4_readiness_path: Path,
    ml1_report: Path,
    model_contract: Path,
    model_card: Path,
    ml3_report: Path,
    ml3_agent_side_evidence: Path,
    ml4_report: Path,
    replay_outcomes: Path,
    launcher: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    source_validations: dict[str, str] = {}

    for name, source_key, path, schema, validator in [
        ("execution_status_valid", "execution_status_validation", status_path, EXECUTION_STATUS_SCHEMA, validate_execution_status),
        (
            "wave2_ml2_ml3_readiness_valid",
            "wave2_ml2_ml3_readiness_validation",
            ml2_ml3_readiness_path,
            WAVE2_ML2_ML3_READINESS_SCHEMA,
            validate_wave2_ml2_ml3_readiness,
        ),
        (
            "wave2_ml4_readiness_valid",
            "wave2_ml4_readiness_validation",
            ml4_readiness_path,
            WAVE2_ML4_READINESS_SCHEMA,
            validate_wave2_ml4_readiness,
        ),
    ]:
        passed, detail, mode = validate_artifact(path, schema, validator)
        source_validations[source_key] = mode
        add_check(checks, name, passed, detail)
        if not passed:
            blockers.append(name)

    ml2_ml3_ready, ml2_ml3_guard_proof_mismatch_count, ml2_ml3_lab_guards_unset = add_readiness_state_check(
        checks=checks,
        blockers=blockers,
        path=ml2_ml3_readiness_path,
        field="ready_for_ml2_ml3_parity",
        check_name="wave2_ml2_ml3_ready_for_parity",
        blocker_name="wave2_ml2_ml3_readiness_blocked",
    )
    ml2_ml3_guard_proof_clean = ml2_ml3_guard_proof_mismatch_count == 0
    add_check(
        checks,
        "wave2_ml2_ml3_lab_guard_proof_clean",
        ml2_ml3_guard_proof_clean,
        f"wave2_ml1_lab_guard_proof_mismatch_count={ml2_ml3_guard_proof_mismatch_count}",
    )
    if not ml2_ml3_guard_proof_clean:
        blockers.append("wave2_ml2_ml3_lab_guard_proof_mismatch")
    add_check(
        checks,
        "wave2_ml2_ml3_ml_lab_standby_guards_unset",
        ml2_ml3_lab_guards_unset,
        f"wave2_ml1_ml_lab_standby_guards_unset={ml2_ml3_lab_guards_unset}",
    )
    if not ml2_ml3_lab_guards_unset:
        blockers.append("wave2_ml2_ml3_lab_execution_guards_set")

    ml4_ready, ml4_guard_proof_mismatch_count, ml4_lab_guards_unset = add_readiness_state_check(
        checks=checks,
        blockers=blockers,
        path=ml4_readiness_path,
        field="ready_for_ml4_service_benchmark",
        check_name="wave2_ml4_ready_for_service_benchmark",
        blocker_name="wave2_ml4_readiness_blocked",
    )
    ml4_guard_proof_clean = ml4_guard_proof_mismatch_count == 0
    add_check(
        checks,
        "wave2_ml4_lab_guard_proof_clean",
        ml4_guard_proof_clean,
        f"wave2_ml1_lab_guard_proof_mismatch_count={ml4_guard_proof_mismatch_count}",
    )
    if not ml4_guard_proof_clean:
        blockers.append("wave2_ml4_lab_guard_proof_mismatch")
    add_check(
        checks,
        "wave2_ml4_ml_lab_standby_guards_unset",
        ml4_lab_guards_unset,
        f"wave2_ml1_ml_lab_standby_guards_unset={ml4_lab_guards_unset}",
    )
    if not ml4_lab_guards_unset:
        blockers.append("wave2_ml4_lab_execution_guards_set")
    goal_snapshot = goal_snapshot_from_readiness(ml2_ml3_readiness_path)

    add_benchmark_dependency(
        checks=checks,
        blockers=blockers,
        check_name="ml1_benchmark_report_present",
        valid_check_name="ml1_benchmark_report_valid",
        blocker_name="missing_ml1_benchmark_report",
        invalid_blocker_name="ml1_benchmark_report_invalid",
        expected_lane="ML-1",
        quality_check_name="ml1_benchmark_report_candidate_passed",
        quality_blocker_name="ml1_benchmark_report_quality_gate_not_pass",
        path=ml1_report,
        require_candidate_dataset=True,
        source_validations=source_validations,
        validation_key="ml1_report_validation",
    )

    model_contract_exists = model_contract.exists()
    source_validations["ml1_model_contract_validation"] = "missing"
    add_check(checks, "ml1_model_contract_present", model_contract_exists, str(model_contract))
    if model_contract_exists:
        passed, detail, mode = validate_artifact(model_contract, MODEL_CONTRACT_SCHEMA, validate_model_contract)
        source_validations["ml1_model_contract_validation"] = mode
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

    add_benchmark_dependency(
        checks=checks,
        blockers=blockers,
        check_name="ml3_agent_parity_report_present",
        valid_check_name="ml3_agent_parity_report_valid",
        blocker_name="missing_ml3_agent_parity_report",
        invalid_blocker_name="ml3_agent_parity_report_invalid",
        expected_lane="ML-3",
        quality_check_name="ml3_agent_parity_report_passed",
        quality_blocker_name="ml3_agent_parity_report_quality_gate_not_pass",
        path=ml3_report,
        source_validations=source_validations,
        validation_key="ml3_report_validation",
    )
    agent_side_summary = inspect_agent_side_evidence(
        checks=checks,
        path=ml3_agent_side_evidence,
        source_validations=source_validations,
    )
    add_benchmark_dependency(
        checks=checks,
        blockers=blockers,
        check_name="ml4_service_report_present",
        valid_check_name="ml4_service_report_valid",
        blocker_name="missing_ml4_service_report",
        invalid_blocker_name="ml4_service_report_invalid",
        expected_lane="ML-4",
        quality_check_name="ml4_service_report_passed",
        quality_blocker_name="ml4_service_report_quality_gate_not_pass",
        path=ml4_report,
        source_validations=source_validations,
        validation_key="ml4_report_validation",
    )

    replay_exists = replay_outcomes.exists()
    add_check(checks, "ml5_replay_outcomes_present", replay_exists, str(replay_outcomes))
    replay_summary = {
        "ml5_replay_outcome_sample_count": 0,
        "ml5_replay_outcomes_have_malicious": False,
        "ml5_replay_outcomes_have_benign": False,
        "ml5_replay_outcomes_no_raw_samples": False,
        "ml5_replay_outcomes_have_pipeline_verdicts": False,
    }
    if not replay_exists:
        blockers.append("missing_ml5_replay_outcomes")
        for name in (
            "ml5_replay_outcomes_nonempty",
            "ml5_replay_outcomes_have_malicious",
            "ml5_replay_outcomes_have_benign",
            "ml5_replay_outcomes_no_raw_samples",
            "ml5_replay_outcomes_have_pipeline_verdicts",
        ):
            add_check(checks, name, False, str(replay_outcomes))
    else:
        passed, detail, mode = validate_artifact(replay_outcomes, ML5_REPLAY_OUTCOMES_SCHEMA, validate_ml5_replay_outcomes)
        source_validations["ml5_replay_outcomes_validation"] = mode
        add_check(checks, "ml5_replay_outcomes_contract_valid", passed, detail)
        if not passed:
            blockers.append("ml5_replay_outcomes_contract_invalid")
        replay_checks, replay_blockers, replay_summary = inspect_replay_outcomes(replay_outcomes)
        checks.extend(replay_checks)
        blockers.extend(replay_blockers)

    add_check(checks, "ml5_launcher_exists", launcher.exists(), str(launcher))
    if not launcher.exists():
        blockers.append("missing_ml5_launcher")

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
        "api_version": "tamandua.io/ml-wave3-ml5-readiness-probe/v1",
        "kind": "MLWave3ML5ReadinessProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave3-ml5-readiness-probe",
            "claim_boundary": (
                "No-execution ML-5 readiness probe only. Does not build fixtures, run replay "
                "benchmarks, train models, run inference, or contact live services."
            ),
        },
        "configuration": {
            "status_ref": str(status_path),
            "wave2_ml2_ml3_readiness_ref": str(ml2_ml3_readiness_path),
            "wave2_ml4_readiness_ref": str(ml4_readiness_path),
            "ml1_report": str(ml1_report),
            "model_contract": str(model_contract),
            "model_card": str(model_card),
            "ml3_report": str(ml3_report),
            "ml3_agent_side_evidence": str(ml3_agent_side_evidence),
            "ml4_report": str(ml4_report),
            "replay_outcomes": str(replay_outcomes),
            "launcher": str(launcher),
        },
        "source": {
            "execution_status": str(status_path),
            "execution_status_validation": source_validations["execution_status_validation"],
            "wave2_ml2_ml3_readiness": str(ml2_ml3_readiness_path),
            "wave2_ml2_ml3_readiness_validation": source_validations["wave2_ml2_ml3_readiness_validation"],
            "wave2_ml4_readiness": str(ml4_readiness_path),
            "wave2_ml4_readiness_validation": source_validations["wave2_ml4_readiness_validation"],
            "ml1_report": str(ml1_report),
            "ml1_report_validation": source_validations["ml1_report_validation"],
            "ml1_model_contract": str(model_contract),
            "ml1_model_contract_validation": source_validations["ml1_model_contract_validation"],
            "ml1_model_card": str(model_card),
            "ml3_report": str(ml3_report),
            "ml3_report_validation": source_validations["ml3_report_validation"],
            "ml3_agent_side_evidence": str(ml3_agent_side_evidence),
            "ml3_agent_side_evidence_validation": source_validations["ml3_agent_side_evidence_validation"],
            "ml4_report": str(ml4_report),
            "ml4_report_validation": source_validations["ml4_report_validation"],
            "replay_outcomes": str(replay_outcomes),
            "source_status_summary": {
                **goal_snapshot,
                "wave2_ml2_ml3_ready_for_parity": ml2_ml3_ready,
                "wave2_ml2_ml3_lab_guard_proof_mismatch_count": ml2_ml3_guard_proof_mismatch_count,
                "wave2_ml2_ml3_ml_lab_standby_guards_unset": ml2_ml3_lab_guards_unset,
                "wave2_ml4_ready_for_service_benchmark": ml4_ready,
                "wave2_ml4_lab_guard_proof_mismatch_count": ml4_guard_proof_mismatch_count,
                "wave2_ml4_ml_lab_standby_guards_unset": ml4_lab_guards_unset,
                "ml1_benchmark_report_present": ml1_report.exists(),
                "ml1_model_contract_present": model_contract_exists,
                "ml1_model_contract_valid": source_validations["ml1_model_contract_validation"] == "jsonschema+built-in",
                **contract_quality_summary,
                **model_card_summary,
                "ml3_agent_parity_report_present": ml3_report.exists(),
                **agent_side_summary,
                "ml4_service_report_present": ml4_report.exists(),
                "ml5_replay_outcomes_present": replay_exists,
                **replay_summary,
                "ml5_launcher_exists": launcher.exists(),
                "required_input_count": len(REQUIRED_INPUTS),
                "required_inputs_present": sum(1 for required in REQUIRED_INPUTS if required.exists()),
                "blocker_count": len(blockers),
                "blockers": blockers,
            },
        },
        "ready_for_ml5_pipeline_replay": ready,
        "blockers": blockers,
        "checks": checks,
        "operator_sequence": [
            {
                "step": 1,
                "mode": "validation_only",
                "command": validation_command,
                "claim_boundary": "Validates ML-5 prerequisites and prints fixture/replay commands without running them.",
            },
            {
                "step": 2,
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_PIPELINE_REPLAY = '1'",
                "required_env": {"TAMANDUA_ALLOW_ML_PIPELINE_REPLAY": "1"},
                "command": execute_command,
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_PIPELINE_REPLAY -ErrorAction SilentlyContinue",
                "claim_boundary": "Builds ML-5 replay fixture, validates it, and runs the controlled pipeline replay benchmark.",
            },
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 3 ML-5 Readiness Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for ML-5 pipeline replay: `{report['ready_for_ml5_pipeline_replay']}`",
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
    parser.add_argument("--ml2-ml3-readiness", type=Path, default=DEFAULT_ML2_ML3_READINESS)
    parser.add_argument("--ml4-readiness", type=Path, default=DEFAULT_ML4_READINESS)
    parser.add_argument("--ml1-report", type=Path, default=DEFAULT_ML1_REPORT)
    parser.add_argument("--model-contract", type=Path, default=DEFAULT_MODEL_CONTRACT)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD)
    parser.add_argument("--ml3-report", type=Path, default=DEFAULT_ML3_REPORT)
    parser.add_argument("--ml3-agent-side-evidence", type=Path, default=DEFAULT_ML3_AGENT_SIDE_EVIDENCE)
    parser.add_argument("--ml4-report", type=Path, default=DEFAULT_ML4_REPORT)
    parser.add_argument("--replay-outcomes", type=Path, default=DEFAULT_REPLAY_OUTCOMES)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--report-id", default="20260621T_ml_wave3_ml5_readiness_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        status_path=args.status,
        ml2_ml3_readiness_path=args.ml2_ml3_readiness,
        ml4_readiness_path=args.ml4_readiness,
        ml1_report=args.ml1_report,
        model_contract=args.model_contract,
        model_card=args.model_card,
        ml3_report=args.ml3_report,
        ml3_agent_side_evidence=args.ml3_agent_side_evidence,
        ml4_report=args.ml4_report,
        replay_outcomes=args.replay_outcomes,
        launcher=args.launcher,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    state = "ready" if report["ready_for_ml5_pipeline_replay"] else "blocked"
    print(f"wave3_ml5_readiness={state} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
