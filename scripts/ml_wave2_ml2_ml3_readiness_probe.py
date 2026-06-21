#!/usr/bin/env python3
"""
Build a no-execution readiness probe for Wave 2 ML-2/ML-3 parity.

The probe does not run ONNX parity, build fixtures, run cargo, train models, or
contact live services. It records whether the candidate ML-1 report and ONNX
artifact exist before allowing parity work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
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
    MODEL_CONTRACT_SCHEMA,
    WAVE2_ML1_READINESS_SCHEMA,
    ContractError,
    validate_benchmark_report,
    validate_contract,
    validate_execution_status,
    validate_model_contract,
    validate_wave2_ml1_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_ML1_READINESS = DEFAULT_RUNS / "20260621T-ml-wave2-ml1-readiness-post-win-template-gate-threading.json"
DEFAULT_ML1_REPORT = DEFAULT_RUNS / "ml-prod-candidate-v1-ml1.json"
DEFAULT_MODEL_CONTRACT = DEFAULT_RUNS / "ml-prod-candidate-v1-model-contract.json"
DEFAULT_ONNX_MODEL = DEFAULT_RUNS / "ml-prod-candidate-v1-artifacts/malware_smell.onnx"
DEFAULT_ONNX_METADATA = DEFAULT_RUNS / "ml-prod-candidate-v1-artifacts/malware_smell.json"
DEFAULT_LAUNCHER = DEFAULT_HANDOFF / "wave_2_ml2_ml3_parity_launcher.ps1"
DEFAULT_DATA_ROOT = Path(os.environ.get("TAMANDUA_ML_DATA_ROOT", str(ROOT.parent / "tamandua_ml_lab_data")))
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading.json"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave2-ml2-ml3-readiness-post-win-template-gate-threading.md"
MIN_RUSTC_FOR_AGENT_ONNX_PARITY = (1, 88, 0)
MIN_RUSTC_FOR_AGENT_ONNX_PARITY_TEXT = "1.88.0"
MIN_ONNXRUNTIME_FOR_AGENT_ONNX_PARITY = (1, 23, 0)
MIN_ONNXRUNTIME_FOR_AGENT_ONNX_PARITY_TEXT = "1.23.0"


REQUIRED_INPUTS = [
    ROOT / "apps/tamandua_ml/scripts/onnx_parity.py",
    ROOT / "apps/tamandua_ml/scripts/build_agent_parity_fixture.py",
    ROOT / "apps/tamandua_ml/scripts/ml3_agent_parity_report.py",
    ROOT / "apps/tamandua_agent/tests/ml_agent_parity_fixture_contract.rs",
    ROOT / "apps/tamandua_agent/src/bin/ml_agent_onnx_parity.rs",
]

CANONICAL_ONNX_PARENT = "ml-prod-candidate-v1-artifacts"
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


def goal_snapshot_from_upstream(source_summary: dict[str, Any]) -> dict[str, Any]:
    return {field: source_summary.get(field, [] if field == "missing_requirement_ids" else {}) for field in GOAL_SNAPSHOT_FIELDS}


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


def outside_repo(path: Path) -> bool:
    resolved_path = path.expanduser().resolve()
    resolved_root = ROOT.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        return True
    return False


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def parse_rustc_version(output: str) -> tuple[int, int, int] | None:
    match = re.search(r"rustc\s+(\d+)\.(\d+)\.(\d+)", output)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def rustc_version_probe() -> dict[str, Any]:
    try:
        completed = subprocess.run(["rustc", "--version"], check=False, capture_output=True, text=True)
    except OSError as exc:
        return {
            "present": False,
            "version": None,
            "version_tuple": None,
            "meets_minimum": False,
            "detail": str(exc),
        }

    output = (completed.stdout or completed.stderr or "").strip()
    version_tuple = parse_rustc_version(output)
    meets_minimum = version_tuple is not None and version_tuple >= MIN_RUSTC_FOR_AGENT_ONNX_PARITY
    return {
        "present": completed.returncode == 0 and version_tuple is not None,
        "version": output,
        "version_tuple": list(version_tuple) if version_tuple is not None else None,
        "meets_minimum": meets_minimum,
        "detail": output or f"returncode={completed.returncode}",
    }


def parse_semver_prefix(output: str) -> tuple[int, int, int] | None:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", output)
    if not match:
        return None
    return tuple(int(part) for part in match.groups())


def onnxruntime_dylib_probe() -> dict[str, Any]:
    configured_value = os.environ.get("ORT_DYLIB_PATH", "").strip()
    configured = bool(configured_value) and not configured_value.startswith("<")
    path = Path(configured_value) if configured else None
    exists = path is not None and path.exists() and path.is_file()
    is_dll = path is not None and path.name.lower() == "onnxruntime.dll"
    version: str | None = None
    version_tuple: tuple[int, int, int] | None = None
    detail = "ORT_DYLIB_PATH missing or placeholder"

    if exists:
        try:
            quoted_path = json.dumps(str(path))
            completed = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"$p = {quoted_path}; (Get-Item -LiteralPath $p).VersionInfo.ProductVersion",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            version = (completed.stdout or completed.stderr or "").strip() or None
            version_tuple = parse_semver_prefix(version or "")
            detail = version or f"returncode={completed.returncode}"
        except OSError as exc:
            detail = str(exc)
    elif configured:
        detail = str(path)

    meets_minimum = version_tuple is not None and version_tuple >= MIN_ONNXRUNTIME_FOR_AGENT_ONNX_PARITY
    return {
        "configured": configured,
        "path": str(path) if path is not None else "",
        "exists": exists,
        "is_dll": is_dll,
        "version": version,
        "version_tuple": list(version_tuple) if version_tuple is not None else None,
        "meets_minimum": meets_minimum,
        "detail": detail,
    }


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


def inspect_candidate_onnx_model(path: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary = {"size_bytes": 0, "sha256": "", "canonical_path": False}
    canonical_path = path.name == "malware_smell.onnx" and path.parent.name == CANONICAL_ONNX_PARENT
    summary["canonical_path"] = canonical_path
    add_check(checks, "candidate_onnx_model_canonical_path", canonical_path, str(path))
    if not canonical_path:
        blockers.append("candidate_onnx_model_not_canonical_path")

    if path.exists() and path.is_file():
        size_bytes = path.stat().st_size
        summary["size_bytes"] = size_bytes
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        summary["sha256"] = digest
        add_check(checks, "candidate_onnx_model_sha256_recorded", bool(digest), digest)
    else:
        add_check(checks, "candidate_onnx_model_sha256_recorded", False, "missing")

    return checks, blockers, summary


def inspect_candidate_onnx_metadata(path: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary: dict[str, Any] = {
        "present": False,
        "sha256": "",
        "size_bytes": 0,
        "contract_ref": "",
        "model_contract_type": "",
        "input_shape": [],
        "num_classes": 0,
        "opset_version": 0,
        "io_names_valid": False,
        "preprocessing_valid": False,
        "interface_valid": False,
    }
    if not path.exists() or not path.is_file():
        add_check(checks, "candidate_onnx_metadata_present", False, str(path))
        add_check(checks, "candidate_onnx_metadata_contract_ref_candidate", False, "missing")
        add_check(checks, "candidate_onnx_metadata_contract_type_valid", False, "missing")
        add_check(checks, "candidate_onnx_metadata_io_names_valid", False, "missing")
        add_check(checks, "candidate_onnx_metadata_preprocessing_valid", False, "missing")
        add_check(checks, "candidate_onnx_metadata_interface_valid", False, "missing")
        return checks, ["missing_candidate_onnx_metadata"], summary

    summary["present"] = True
    summary["size_bytes"] = path.stat().st_size
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    summary["sha256"] = digest
    add_check(checks, "candidate_onnx_metadata_present", True, str(path))

    try:
        metadata = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        for name in (
            "candidate_onnx_metadata_contract_ref_candidate",
            "candidate_onnx_metadata_contract_type_valid",
            "candidate_onnx_metadata_io_names_valid",
            "candidate_onnx_metadata_preprocessing_valid",
            "candidate_onnx_metadata_interface_valid",
        ):
            add_check(checks, name, False, detail)
        return checks, ["candidate_onnx_metadata_invalid"], summary

    summary["contract_ref"] = str(metadata.get("contract_ref", ""))
    summary["model_contract_type"] = str(metadata.get("model_contract_type", ""))
    summary["input_shape"] = metadata.get("input_shape", []) if isinstance(metadata.get("input_shape"), list) else []
    summary["num_classes"] = int(metadata.get("num_classes", 0)) if isinstance(metadata.get("num_classes"), int) else 0
    summary["opset_version"] = int(metadata.get("opset_version", 0)) if isinstance(metadata.get("opset_version"), int) else 0
    contract_ref_ok = summary["contract_ref"] == "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json"
    add_check(checks, "candidate_onnx_metadata_contract_ref_candidate", contract_ref_ok, summary["contract_ref"])
    if not contract_ref_ok:
        blockers.append("candidate_onnx_metadata_wrong_contract_ref")

    contract_type_ok = summary["model_contract_type"] == "malware_smell_onnx"
    add_check(checks, "candidate_onnx_metadata_contract_type_valid", contract_type_ok, summary["model_contract_type"])
    if not contract_type_ok:
        blockers.append("candidate_onnx_metadata_wrong_contract_type")

    io_names_ok = metadata.get("input_name") == "input" and metadata.get("output_name") == "output"
    summary["io_names_valid"] = io_names_ok
    add_check(checks, "candidate_onnx_metadata_io_names_valid", io_names_ok, f"{metadata.get('input_name')}->{metadata.get('output_name')}")
    if not io_names_ok:
        blockers.append("candidate_onnx_metadata_wrong_io_names")

    preprocessing_ok = metadata.get("image_size") == 64 and metadata.get("preprocessing_version") == "binary_to_image_64_rgb_v1"
    summary["preprocessing_valid"] = preprocessing_ok
    add_check(
        checks,
        "candidate_onnx_metadata_preprocessing_valid",
        preprocessing_ok,
        f"image_size={metadata.get('image_size')}; preprocessing_version={metadata.get('preprocessing_version')}",
    )
    if not preprocessing_ok:
        blockers.append("candidate_onnx_metadata_wrong_preprocessing")

    interface_ok = (
        summary["input_shape"] == [1, 3, 64, 64]
        and summary["num_classes"] == 8
        and summary["opset_version"] == 17
    )
    summary["interface_valid"] = interface_ok
    add_check(
        checks,
        "candidate_onnx_metadata_interface_valid",
        interface_ok,
        f"input_shape={summary['input_shape']}; num_classes={summary['num_classes']}; opset_version={summary['opset_version']}",
    )
    if not interface_ok:
        blockers.append("candidate_onnx_metadata_wrong_interface")

    return checks, blockers, summary


def inspect_candidate_model_contract(
    path: Path, onnx_summary: dict[str, Any], onnx_metadata_summary: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any], str]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary: dict[str, Any] = {
        "present": False,
        "valid": False,
        "artifact_sha256": "",
        "artifact_size_bytes": 0,
        "artifact_sha256_matches_onnx": False,
        "artifact_size_matches_onnx": False,
        "metadata_sha256": "",
        "metadata_size_bytes": 0,
        "metadata_sha256_matches_sidecar": False,
        "metadata_size_matches_sidecar": False,
    }
    validation_mode = "missing"

    if not path.exists() or not path.is_file():
        add_check(checks, "ml1_model_contract_present", False, str(path))
        add_check(checks, "ml1_model_contract_valid", False, "missing")
        add_check(checks, "ml1_model_contract_artifact_sha256_matches_onnx", False, "missing")
        add_check(checks, "ml1_model_contract_artifact_size_matches_onnx", False, "missing")
        add_check(checks, "ml1_model_contract_metadata_sha256_matches_sidecar", False, "missing")
        add_check(checks, "ml1_model_contract_metadata_size_matches_sidecar", False, "missing")
        return checks, ["missing_ml1_model_contract"], summary, validation_mode

    summary["present"] = True
    add_check(checks, "ml1_model_contract_present", True, str(path))
    passed, detail, validation_mode = validate_artifact(path, MODEL_CONTRACT_SCHEMA, validate_model_contract)
    summary["valid"] = passed
    add_check(checks, "ml1_model_contract_valid", passed, detail)
    if not passed:
        blockers.append("ml1_model_contract_invalid")

    try:
        contract = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        add_check(checks, "ml1_model_contract_artifact_sha256_matches_onnx", False, detail)
        add_check(checks, "ml1_model_contract_artifact_size_matches_onnx", False, detail)
        add_check(checks, "ml1_model_contract_metadata_sha256_matches_sidecar", False, detail)
        add_check(checks, "ml1_model_contract_metadata_size_matches_sidecar", False, detail)
        blockers.append("ml1_model_contract_invalid")
        return checks, blockers, summary, validation_mode

    artifact = contract.get("artifact") if isinstance(contract.get("artifact"), dict) else {}
    artifact_sha = str(artifact.get("sha256", ""))
    artifact_size_raw = artifact.get("size_bytes", 0)
    artifact_size = artifact_size_raw if isinstance(artifact_size_raw, int) else 0
    metadata_sha = str(artifact.get("metadata_sha256", ""))
    metadata_size_raw = artifact.get("metadata_size_bytes", 0)
    metadata_size = metadata_size_raw if isinstance(metadata_size_raw, int) else 0
    summary["artifact_sha256"] = artifact_sha
    summary["artifact_size_bytes"] = artifact_size
    summary["metadata_sha256"] = metadata_sha
    summary["metadata_size_bytes"] = metadata_size

    onnx_sha = str(onnx_summary.get("sha256", ""))
    sha_matches = bool(onnx_sha) and artifact_sha == onnx_sha
    summary["artifact_sha256_matches_onnx"] = sha_matches
    add_check(checks, "ml1_model_contract_artifact_sha256_matches_onnx", sha_matches, artifact_sha or "missing")
    if not sha_matches:
        blockers.append("ml1_model_contract_onnx_sha_mismatch")

    onnx_size = int(onnx_summary.get("size_bytes", 0))
    size_matches = onnx_size > 0 and artifact_size == onnx_size
    summary["artifact_size_matches_onnx"] = size_matches
    add_check(checks, "ml1_model_contract_artifact_size_matches_onnx", size_matches, str(artifact_size))
    if not size_matches:
        blockers.append("ml1_model_contract_onnx_size_mismatch")

    onnx_metadata_sha = str(onnx_metadata_summary.get("sha256", ""))
    metadata_sha_matches = bool(onnx_metadata_sha) and metadata_sha == onnx_metadata_sha
    summary["metadata_sha256_matches_sidecar"] = metadata_sha_matches
    add_check(checks, "ml1_model_contract_metadata_sha256_matches_sidecar", metadata_sha_matches, metadata_sha or "missing")
    if not metadata_sha_matches:
        blockers.append("ml1_model_contract_onnx_metadata_sha_mismatch")

    onnx_metadata_size = int(onnx_metadata_summary.get("size_bytes", 0))
    metadata_size_matches = onnx_metadata_size > 0 and metadata_size == onnx_metadata_size
    summary["metadata_size_matches_sidecar"] = metadata_size_matches
    add_check(checks, "ml1_model_contract_metadata_size_matches_sidecar", metadata_size_matches, str(metadata_size))
    if not metadata_size_matches:
        blockers.append("ml1_model_contract_onnx_metadata_size_mismatch")

    return checks, blockers, summary, validation_mode


def build_report(
    *,
    report_id: str,
    status_path: Path,
    ml1_readiness_path: Path,
    ml1_report: Path,
    model_contract: Path = DEFAULT_MODEL_CONTRACT,
    onnx_model: Path,
    onnx_metadata: Path,
    launcher: Path,
    data_root: Path,
) -> dict[str, Any]:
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
    ]:
        passed, detail, mode = validate_artifact(path, schema, validator)
        source_validations[source_key] = mode
        add_check(checks, name, passed, detail)
        if not passed:
            blockers.append(name)

    ml1_ready = False
    ml1_guard_proof_mismatch_count = 0
    ml1_lab_guards_unset = False
    readiness_summary: dict[str, Any] = {}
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
    goal_snapshot = goal_snapshot_from_upstream(readiness_summary)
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

    onnx_exists = onnx_model.exists()
    add_check(checks, "candidate_onnx_model_present", onnx_exists, str(onnx_model))
    if not onnx_exists:
        blockers.append("missing_candidate_onnx_model")
    onnx_nonempty = onnx_exists and onnx_model.is_file() and onnx_model.stat().st_size > 0
    add_check(checks, "candidate_onnx_model_nonempty", onnx_nonempty, str(onnx_model))
    if onnx_exists and not onnx_nonempty:
        blockers.append("candidate_onnx_model_empty")
    onnx_checks, onnx_blockers, onnx_summary = inspect_candidate_onnx_model(onnx_model)
    checks.extend(onnx_checks)
    blockers.extend(onnx_blockers)
    onnx_metadata_checks, onnx_metadata_blockers, onnx_metadata_summary = inspect_candidate_onnx_metadata(onnx_metadata)
    checks.extend(onnx_metadata_checks)
    blockers.extend(onnx_metadata_blockers)
    model_contract_checks, model_contract_blockers, model_contract_summary, model_contract_validation = inspect_candidate_model_contract(
        model_contract, onnx_summary, onnx_metadata_summary
    )
    checks.extend(model_contract_checks)
    blockers.extend(model_contract_blockers)

    rustc_probe = rustc_version_probe()
    add_check(checks, "rustc_present_for_agent_onnx_parity", bool(rustc_probe["present"]), str(rustc_probe["detail"]))
    if not rustc_probe["present"]:
        blockers.append("rustc_missing_for_agent_onnx_parity")
    add_check(
        checks,
        "rustc_meets_minimum_for_agent_onnx_parity",
        bool(rustc_probe["meets_minimum"]),
        f"required>={MIN_RUSTC_FOR_AGENT_ONNX_PARITY_TEXT}; observed={rustc_probe['version']}",
    )
    if rustc_probe["present"] and not rustc_probe["meets_minimum"]:
        blockers.append("rustc_below_minimum_for_agent_onnx_parity")

    ort_probe = onnxruntime_dylib_probe()
    add_check(
        checks,
        "ort_dylib_path_configured_for_agent_onnx_parity",
        bool(ort_probe["configured"]),
        str(ort_probe["detail"]),
    )
    if not ort_probe["configured"]:
        blockers.append("missing_env:ORT_DYLIB_PATH")
    add_check(
        checks,
        "ort_dylib_path_exists_for_agent_onnx_parity",
        bool(ort_probe["exists"]),
        str(ort_probe["path"] or ort_probe["detail"]),
    )
    if ort_probe["configured"] and not ort_probe["exists"]:
        blockers.append("ort_dylib_path_missing_for_agent_onnx_parity")
    add_check(
        checks,
        "ort_dylib_path_is_dll_for_agent_onnx_parity",
        bool(ort_probe["is_dll"]),
        str(ort_probe["path"] or ort_probe["detail"]),
    )
    if ort_probe["configured"] and ort_probe["exists"] and not ort_probe["is_dll"]:
        blockers.append("ort_dylib_path_not_onnxruntime_dll")
    add_check(
        checks,
        "ort_dylib_meets_minimum_for_agent_onnx_parity",
        bool(ort_probe["meets_minimum"]),
        f"required>={MIN_ONNXRUNTIME_FOR_AGENT_ONNX_PARITY_TEXT}; observed={ort_probe['version']}",
    )
    if ort_probe["configured"] and ort_probe["exists"] and not ort_probe["meets_minimum"]:
        blockers.append("ort_dylib_below_minimum_for_agent_onnx_parity")

    add_check(checks, "ml2_ml3_launcher_exists", launcher.exists(), str(launcher))
    if not launcher.exists():
        blockers.append("missing_ml2_ml3_launcher")

    data_root_ok = outside_repo(data_root)
    add_check(checks, "data_root_outside_repo", data_root_ok, str(data_root))
    if not data_root_ok:
        blockers.append("data_root_inside_repo")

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
        "api_version": "tamandua.io/ml-wave2-ml2-ml3-readiness-probe/v1",
        "kind": "MLWave2ML2ML3ReadinessProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave2-ml2-ml3-readiness-probe",
            "claim_boundary": (
                "No-execution ML-2/ML-3 readiness probe only. Does not run ONNX parity, "
                "build fixtures, run cargo, train models, run inference, or contact live services."
            ),
        },
        "configuration": {
            "status_ref": str(status_path),
            "wave2_ml1_readiness_ref": str(ml1_readiness_path),
            "ml1_report": str(ml1_report),
            "model_contract": str(model_contract),
            "onnx_model": str(onnx_model),
            "onnx_metadata": str(onnx_metadata),
            "launcher": str(launcher),
            "data_root": str(data_root),
        },
        "source": {
            "execution_status": str(status_path),
            "execution_status_validation": source_validations["execution_status_validation"],
            "wave2_ml1_readiness": str(ml1_readiness_path),
            "wave2_ml1_readiness_validation": source_validations["wave2_ml1_readiness_validation"],
            "ml1_report": str(ml1_report),
            "ml1_report_validation": ml1_report_validation,
            "model_contract": str(model_contract),
            "ml1_model_contract_validation": model_contract_validation,
            "onnx_model": str(onnx_model),
            "onnx_metadata": str(onnx_metadata),
            "source_status_summary": {
                **goal_snapshot,
                "wave2_ml1_ready_for_candidate": ml1_ready,
                "wave2_ml1_lab_guard_proof_mismatch_count": ml1_guard_proof_mismatch_count,
                "wave2_ml1_ml_lab_standby_guards_unset": ml1_lab_guards_unset,
                "ml1_benchmark_report_present": ml1_exists,
                "ml1_model_contract_present": model_contract_summary["present"],
                "ml1_model_contract_valid": model_contract_summary["valid"],
                "ml1_model_contract_artifact_sha256": model_contract_summary["artifact_sha256"],
                "ml1_model_contract_artifact_size_bytes": model_contract_summary["artifact_size_bytes"],
                "ml1_model_contract_artifact_sha256_matches_onnx": model_contract_summary["artifact_sha256_matches_onnx"],
                "ml1_model_contract_artifact_size_matches_onnx": model_contract_summary["artifact_size_matches_onnx"],
                "ml1_model_contract_metadata_sha256": model_contract_summary["metadata_sha256"],
                "ml1_model_contract_metadata_size_bytes": model_contract_summary["metadata_size_bytes"],
                "ml1_model_contract_metadata_sha256_matches_sidecar": model_contract_summary["metadata_sha256_matches_sidecar"],
                "ml1_model_contract_metadata_size_matches_sidecar": model_contract_summary["metadata_size_matches_sidecar"],
                "candidate_onnx_model_present": onnx_exists,
                "candidate_onnx_model_nonempty": onnx_nonempty,
                "candidate_onnx_model_size_bytes": onnx_summary["size_bytes"],
                "candidate_onnx_model_sha256": onnx_summary["sha256"],
                "candidate_onnx_model_canonical_path": onnx_summary["canonical_path"],
                "candidate_onnx_metadata_present": onnx_metadata_summary["present"],
                "candidate_onnx_metadata_sha256": onnx_metadata_summary["sha256"],
                "candidate_onnx_metadata_contract_ref": onnx_metadata_summary["contract_ref"],
                "candidate_onnx_metadata_model_contract_type": onnx_metadata_summary["model_contract_type"],
                "candidate_onnx_metadata_input_shape": onnx_metadata_summary["input_shape"],
                "candidate_onnx_metadata_num_classes": onnx_metadata_summary["num_classes"],
                "candidate_onnx_metadata_opset_version": onnx_metadata_summary["opset_version"],
                "candidate_onnx_metadata_io_names_valid": onnx_metadata_summary["io_names_valid"],
                "candidate_onnx_metadata_preprocessing_valid": onnx_metadata_summary["preprocessing_valid"],
                "candidate_onnx_metadata_interface_valid": onnx_metadata_summary["interface_valid"],
                "rustc_version": rustc_probe["version"],
                "rustc_minimum_version": MIN_RUSTC_FOR_AGENT_ONNX_PARITY_TEXT,
                "rustc_present_for_agent_onnx_parity": bool(rustc_probe["present"]),
                "rustc_meets_minimum_for_agent_onnx_parity": bool(rustc_probe["meets_minimum"]),
                "ort_dylib_path": str(ort_probe["path"]),
                "ort_dylib_version": ort_probe["version"],
                "ort_dylib_minimum_version": MIN_ONNXRUNTIME_FOR_AGENT_ONNX_PARITY_TEXT,
                "ort_dylib_path_configured_for_agent_onnx_parity": bool(ort_probe["configured"]),
                "ort_dylib_path_exists_for_agent_onnx_parity": bool(ort_probe["exists"]),
                "ort_dylib_path_is_dll_for_agent_onnx_parity": bool(ort_probe["is_dll"]),
                "ort_dylib_meets_minimum_for_agent_onnx_parity": bool(ort_probe["meets_minimum"]),
                "ml2_ml3_launcher_exists": launcher.exists(),
                "data_root_outside_repo": data_root_ok,
                "required_input_count": len(REQUIRED_INPUTS),
                "required_inputs_present": sum(1 for required in REQUIRED_INPUTS if required.exists()),
                "blocker_count": len(blockers),
                "blockers": blockers,
            },
        },
        "ready_for_ml2_ml3_parity": ready,
        "blockers": blockers,
        "checks": checks,
        "operator_sequence": [
            {
                "step": 1,
                "mode": "validation_only",
                "command": validation_command,
                "claim_boundary": "Validates ML-2/ML-3 prerequisites and prints parity commands without running them.",
            },
            {
                "step": 2,
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_PARITY = '1'",
                "required_env": {
                    "TAMANDUA_ML_DATA_ROOT": str(data_root),
                    "TAMANDUA_ALLOW_ML_PARITY": "1",
                    "ORT_DYLIB_PATH": str(ort_probe["path"]) if ort_probe["configured"] else "<compatible onnxruntime.dll>",
                },
                "command": execute_command,
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_PARITY -ErrorAction SilentlyContinue",
                "claim_boundary": "Runs ML-2 ONNX parity plus ML-3 fixture contract/Rust agent parity commands.",
            },
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 2 ML-2/ML-3 Readiness Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for ML-2/ML-3 parity: `{report['ready_for_ml2_ml3_parity']}`",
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
    parser.add_argument("--ml1-report", type=Path, default=DEFAULT_ML1_REPORT)
    parser.add_argument("--model-contract", type=Path, default=DEFAULT_MODEL_CONTRACT)
    parser.add_argument("--onnx-model", type=Path, default=DEFAULT_ONNX_MODEL)
    parser.add_argument("--onnx-metadata", type=Path, default=DEFAULT_ONNX_METADATA)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--report-id", default="20260621T_ml_wave2_ml2_ml3_readiness_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        status_path=args.status,
        ml1_readiness_path=args.ml1_readiness,
        ml1_report=args.ml1_report,
        model_contract=args.model_contract,
        onnx_model=args.onnx_model,
        onnx_metadata=args.onnx_metadata,
        launcher=args.launcher,
        data_root=args.data_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    state = "ready" if report["ready_for_ml2_ml3_parity"] else "blocked"
    print(f"wave2_ml2_ml3_readiness={state} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
