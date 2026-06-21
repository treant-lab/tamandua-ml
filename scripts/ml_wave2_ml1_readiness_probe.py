#!/usr/bin/env python3
"""
Build a no-execution readiness probe for Wave 2 ML-1 candidate training.

The probe does not train, export, benchmark, publish manifests, run inference,
or contact live services. It validates upstream Wave 1 handoff evidence and
records whether ML-1 can be launched from the current manifest/artifact state.
"""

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
    DATASET_SCHEMA,
    EXECUTION_STATUS_SCHEMA,
    ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
    ML_LOCAL_TRAINING_READINESS_SCHEMA,
    WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
    WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_dataset_manifest,
    validate_execution_status,
    validate_ml_execution_master_handoff,
    validate_ml_local_training_readiness,
    validate_wave1_manifest_publish_receipt,
    validate_wave1_operator_launch_brief,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
DEFAULT_STATUS = DEFAULT_RUNS / "20260604T-ml-execution-status.json"
DEFAULT_MASTER_HANDOFF = DEFAULT_RUNS / "20260621T-ml-execution-master-handoff-post-win-template-gate-threading.json"
DEFAULT_LOCAL_TRAINING_READINESS = DEFAULT_RUNS / "20260604T-ml-local-training-readiness.json"
DEFAULT_WAVE1_BRIEF = DEFAULT_RUNS / "20260604T-ml-wave1-operator-launch-brief.json"
DEFAULT_MANIFEST_PUBLISH_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.json"
DEFAULT_DATASET_MANIFEST = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
DEFAULT_LAUNCHER = DEFAULT_HANDOFF / "wave_2_ml1_candidate_launcher.ps1"
DEFAULT_DATA_ROOT = Path(os.environ.get("TAMANDUA_ML_DATA_ROOT", str(ROOT.parent / "tamandua_ml_lab_data")))
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave2-ml1-readiness-post-win-template-gate-threading.json"
DEFAULT_MARKDOWN_OUTPUT = DEFAULT_RUNS / "20260621T-ml-wave2-ml1-readiness-post-win-template-gate-threading.md"


REQUIRED_INPUTS = [
    ROOT / "apps/tamandua_ml/train.py",
    ROOT / "apps/tamandua_ml/scripts/export_onnx.py",
    ROOT / "apps/tamandua_ml/scripts/ml1_model_benchmark.py",
    ROOT / "apps/tamandua_ml/scripts/generate_model_contract.py",
    ROOT / "apps/tamandua_ml/scripts/generate_model_card.py",
    ROOT / "docs/apps/tamandua_ml/examples/ml_model_contract_malware_smell_onnx_v1.json",
]

PRODUCTION_CANDIDATE_DATASET_ID = "ml-prod-candidate-v1"


def goal_snapshot_from_master(master_handoff: dict[str, Any] | None) -> dict[str, Any]:
    if not master_handoff:
        return {
            "goal_complete": False,
            "completion_state": "not_executed",
            "goal_missing_requirements": 0,
            "goal_required_evidence_total": 0,
            "goal_present_required_evidence": 0,
            "goal_usable_required_evidence": 0,
            "goal_missing_required_evidence": 0,
            "goal_unusable_present_required_evidence": 0,
            "next_unproven_requirement_id": "",
            "next_unproven_requirement_phase": "",
            "next_unproven_execute_guard_env": "",
            "missing_requirement_ids": [],
            "evidence_status_summary": {},
            "next_unproven_requirement": {},
        }
    summary = master_handoff.get("summary", {}) if isinstance(master_handoff.get("summary"), dict) else {}
    audit = master_handoff.get("goal_completion_audit", {}) if isinstance(master_handoff.get("goal_completion_audit"), dict) else {}
    evidence_summary = audit.get("evidence_status_summary", {}) if isinstance(audit.get("evidence_status_summary"), dict) else {}
    next_unproven = audit.get("next_unproven_requirement", {}) if isinstance(audit.get("next_unproven_requirement"), dict) else {}
    return {
        "goal_complete": bool(summary.get("goal_complete", False)),
        "completion_state": str(summary.get("completion_state", "not_executed")),
        "goal_missing_requirements": int(summary.get("goal_missing_requirements", 0)),
        "goal_required_evidence_total": int(summary.get("goal_required_evidence_total", 0)),
        "goal_present_required_evidence": int(summary.get("goal_present_required_evidence", 0)),
        "goal_usable_required_evidence": int(summary.get("goal_usable_required_evidence", 0)),
        "goal_missing_required_evidence": int(summary.get("goal_missing_required_evidence", 0)),
        "goal_unusable_present_required_evidence": int(summary.get("goal_unusable_present_required_evidence", 0)),
        "next_unproven_requirement_id": str(summary.get("next_unproven_requirement_id", "")),
        "next_unproven_requirement_phase": str(summary.get("next_unproven_requirement_phase", "")),
        "next_unproven_execute_guard_env": str(summary.get("next_unproven_execute_guard_env", "")),
        "missing_requirement_ids": [str(item) for item in summary.get("missing_requirement_ids", [])],
        "evidence_status_summary": evidence_summary,
        "next_unproven_requirement": next_unproven,
    }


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


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_candidate_dataset_manifest(path: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    summary = {
        "dataset_id": "",
        "purpose": "",
        "raw_sample_storage_external": False,
        "resolved_label_count": 0,
        "unresolved_label_count": 0,
    }
    try:
        manifest = load_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        detail = str(exc)
        for name in (
            "canonical_dataset_manifest_dataset_id_candidate",
            "canonical_dataset_manifest_purpose_training",
            "canonical_dataset_manifest_storage_external",
            "canonical_dataset_manifest_labels_resolved",
        ):
            add_check(checks, name, False, detail)
        return checks, ["canonical_dataset_manifest_candidate_contract_unreadable"], summary

    metadata = manifest.get("metadata", {}) if isinstance(manifest.get("metadata"), dict) else {}
    storage = manifest.get("storage", {}) if isinstance(manifest.get("storage"), dict) else {}
    samples = manifest.get("samples", []) if isinstance(manifest.get("samples"), list) else []
    dataset_id = str(metadata.get("dataset_id", ""))
    purpose = str(metadata.get("purpose", ""))
    raw_storage = str(storage.get("raw_sample_storage", ""))
    unresolved_labels = [
        str(sample.get("label", ""))
        for sample in samples
        if isinstance(sample, dict) and str(sample.get("label", "")) not in {"malware", "goodware"}
    ]
    resolved_label_count = sum(
        1 for sample in samples if isinstance(sample, dict) and str(sample.get("label", "")) in {"malware", "goodware"}
    )
    summary.update(
        {
            "dataset_id": dataset_id,
            "purpose": purpose,
            "raw_sample_storage_external": raw_storage.startswith("external://"),
            "resolved_label_count": resolved_label_count,
            "unresolved_label_count": len(unresolved_labels),
        }
    )

    dataset_id_ok = dataset_id == PRODUCTION_CANDIDATE_DATASET_ID
    add_check(checks, "canonical_dataset_manifest_dataset_id_candidate", dataset_id_ok, dataset_id)
    if not dataset_id_ok:
        blockers.append("canonical_dataset_manifest_wrong_dataset_id")

    purpose_ok = purpose == "training"
    add_check(checks, "canonical_dataset_manifest_purpose_training", purpose_ok, purpose)
    if not purpose_ok:
        blockers.append("canonical_dataset_manifest_not_training_purpose")

    storage_ok = raw_storage.startswith("external://")
    add_check(checks, "canonical_dataset_manifest_storage_external", storage_ok, raw_storage)
    if not storage_ok:
        blockers.append("canonical_dataset_manifest_storage_not_external")

    labels_ok = bool(samples) and not unresolved_labels
    add_check(checks, "canonical_dataset_manifest_labels_resolved", labels_ok, f"unresolved={len(unresolved_labels)}")
    if not labels_ok:
        blockers.append("canonical_dataset_manifest_unresolved_labels")

    return checks, blockers, summary


def build_report(
    *,
    report_id: str,
    status_path: Path,
    master_handoff_path: Path,
    local_training_readiness_path: Path,
    wave1_brief_path: Path,
    manifest_publish_receipt_path: Path,
    dataset_manifest: Path,
    launcher: Path,
    data_root: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    source_validations: dict[str, str] = {}
    manifest_publish_receipt_valid = False

    for name, source_key, path, schema, validator in [
        ("execution_status_valid", "execution_status_validation", status_path, EXECUTION_STATUS_SCHEMA, validate_execution_status),
        (
            "ml_execution_master_handoff_valid",
            "ml_execution_master_handoff_validation",
            master_handoff_path,
            ML_EXECUTION_MASTER_HANDOFF_SCHEMA,
            validate_ml_execution_master_handoff,
        ),
        (
            "ml_local_training_readiness_valid",
            "ml_local_training_readiness_validation",
            local_training_readiness_path,
            ML_LOCAL_TRAINING_READINESS_SCHEMA,
            validate_ml_local_training_readiness,
        ),
        (
            "wave1_operator_launch_brief_valid",
            "wave1_operator_launch_brief_validation",
            wave1_brief_path,
            WAVE1_OPERATOR_LAUNCH_BRIEF_SCHEMA,
            validate_wave1_operator_launch_brief,
        ),
        (
            "wave1_manifest_publish_receipt_valid",
            "wave1_manifest_publish_receipt_validation",
            manifest_publish_receipt_path,
            WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
            validate_wave1_manifest_publish_receipt,
        ),
    ]:
        passed, detail, mode = validate_artifact(path, schema, validator)
        source_validations[source_key] = mode
        add_check(checks, name, passed, detail)
        if name == "wave1_manifest_publish_receipt_valid":
            manifest_publish_receipt_valid = passed
        if not passed:
            blockers.append(name)

    master_ready = False
    master_guard_proof_mismatch_count = 0
    master_lab_guards_unset = False
    master_handoff_payload: dict[str, Any] | None = None
    try:
        master_handoff_payload = load_json(master_handoff_path)
        master_ready = bool(master_handoff_payload.get("ready_for_lab_operator"))
        master_source_summary = master_handoff_payload.get("source", {}).get("source_status_summary", {})
        master_guard_proof_mismatch_count = int(
            master_source_summary.get("wave1_packet_consistency_lab_standby_guard_proof_mismatch_count", 0)
        )
        master_lab_guards_unset = bool(master_source_summary.get("wave1_packet_consistency_ml_lab_standby_guards_unset"))
    except (OSError, json.JSONDecodeError):
        master_ready = False
    goal_snapshot = goal_snapshot_from_master(master_handoff_payload)
    add_check(checks, "ml_execution_master_handoff_ready", master_ready, str(master_handoff_path))
    if not master_ready:
        blockers.append("ml_execution_master_handoff_not_ready")
    master_guard_proof_clean = master_guard_proof_mismatch_count == 0
    add_check(
        checks,
        "ml_execution_master_handoff_lab_guard_proof_clean",
        master_guard_proof_clean,
        f"wave1_packet_consistency_lab_standby_guard_proof_mismatch_count={master_guard_proof_mismatch_count}",
    )
    if not master_guard_proof_clean:
        blockers.append("ml_execution_master_handoff_lab_guard_proof_mismatch")
    add_check(
        checks,
        "ml_execution_master_handoff_ml_lab_standby_guards_unset",
        master_lab_guards_unset,
        f"wave1_packet_consistency_ml_lab_standby_guards_unset={master_lab_guards_unset}",
    )
    if not master_lab_guards_unset:
        blockers.append("ml_execution_master_handoff_lab_execution_guards_set")

    local_training_ready = False
    if source_validations.get("ml_local_training_readiness_validation") == "jsonschema+built-in":
        try:
            local_training_ready = bool(load_json(local_training_readiness_path).get("passed"))
        except (OSError, json.JSONDecodeError):
            local_training_ready = False
    add_check(checks, "ml_local_training_readiness_ready", local_training_ready, str(local_training_readiness_path))
    if not local_training_ready:
        blockers.append("ml_local_training_readiness_not_ready")

    manifest_publish_complete = False
    manifest_publish_receipt_canonical_sha256 = ""
    if manifest_publish_receipt_valid:
        try:
            receipt = json.loads(manifest_publish_receipt_path.read_text(encoding="utf-8"))
            manifest_publish_complete = bool(receipt.get("manifest_publish_complete"))
            receipt_summary = receipt.get("source_status_summary", {}) if isinstance(receipt.get("source_status_summary"), dict) else {}
            manifest_publish_receipt_canonical_sha256 = str(receipt_summary.get("canonical_dataset_manifest_sha256", ""))
            detail = str(receipt.get("blockers", []))
        except (OSError, json.JSONDecodeError) as exc:
            detail = str(exc)
    elif manifest_publish_receipt_path.exists():
        detail = "receipt exists but failed contract validation"
    else:
        detail = f"missing: {manifest_publish_receipt_path}"
    add_check(checks, "manifest_publish_receipt_complete", manifest_publish_complete, detail)
    if not manifest_publish_complete:
        blockers.append("manifest_publish_receipt_incomplete")

    manifest_exists = dataset_manifest.exists()
    add_check(checks, "canonical_dataset_manifest_present", manifest_exists, str(dataset_manifest))
    dataset_manifest_sha256 = file_sha256(dataset_manifest) if manifest_exists else ""
    dataset_manifest_validation = "missing"
    dataset_candidate_summary = {
        "dataset_id": "",
        "purpose": "",
        "raw_sample_storage_external": False,
        "resolved_label_count": 0,
        "unresolved_label_count": 0,
    }
    if manifest_exists:
        passed, detail, dataset_manifest_validation = validate_artifact(dataset_manifest, DATASET_SCHEMA, validate_dataset_manifest)
        add_check(checks, "canonical_dataset_manifest_valid", passed, detail)
        if not passed:
            blockers.append("canonical_dataset_manifest_invalid")
        else:
            dataset_checks, dataset_blockers, dataset_candidate_summary = inspect_candidate_dataset_manifest(dataset_manifest)
            checks.extend(dataset_checks)
            blockers.extend(dataset_blockers)
    else:
        blockers.append("missing_canonical_dataset_manifest")

    dataset_manifest_matches_receipt_sha256 = (
        bool(dataset_manifest_sha256)
        and bool(manifest_publish_receipt_canonical_sha256)
        and dataset_manifest_sha256 == manifest_publish_receipt_canonical_sha256
    )
    add_check(
        checks,
        "canonical_dataset_manifest_sha256_matches_publish_receipt",
        dataset_manifest_matches_receipt_sha256,
        json.dumps(
            {
                "dataset_manifest_sha256": dataset_manifest_sha256,
                "receipt_canonical_dataset_manifest_sha256": manifest_publish_receipt_canonical_sha256,
            },
            sort_keys=True,
        ),
    )
    if manifest_exists and manifest_publish_complete and not dataset_manifest_matches_receipt_sha256:
        blockers.append("canonical_dataset_manifest_sha256_mismatch")

    add_check(checks, "ml1_launcher_exists", launcher.exists(), str(launcher))
    if not launcher.exists():
        blockers.append("missing_ml1_launcher")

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
        "api_version": "tamandua.io/ml-wave2-ml1-readiness-probe/v1",
        "kind": "MLWave2ML1ReadinessProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave2-ml1-readiness-probe",
            "claim_boundary": (
                "No-execution ML-1 readiness probe only. Does not train models, export ONNX, "
                "run benchmarks, publish manifests, run inference, or contact live services."
            ),
        },
        "configuration": {
            "status_ref": str(status_path),
            "ml_execution_master_handoff_ref": str(master_handoff_path),
            "ml_local_training_readiness_ref": str(local_training_readiness_path),
            "wave1_operator_launch_brief_ref": str(wave1_brief_path),
            "wave1_manifest_publish_receipt_ref": str(manifest_publish_receipt_path),
            "dataset_manifest": str(dataset_manifest),
            "launcher": str(launcher),
            "data_root": str(data_root),
        },
        "source": {
            "execution_status": str(status_path),
            "execution_status_validation": source_validations["execution_status_validation"],
            "ml_execution_master_handoff": str(master_handoff_path),
            "ml_execution_master_handoff_validation": source_validations["ml_execution_master_handoff_validation"],
            "ml_local_training_readiness": str(local_training_readiness_path),
            "ml_local_training_readiness_validation": source_validations["ml_local_training_readiness_validation"],
            "wave1_operator_launch_brief": str(wave1_brief_path),
            "wave1_operator_launch_brief_validation": source_validations["wave1_operator_launch_brief_validation"],
            "wave1_manifest_publish_receipt": str(manifest_publish_receipt_path),
            "wave1_manifest_publish_receipt_validation": source_validations["wave1_manifest_publish_receipt_validation"],
            "dataset_manifest": str(dataset_manifest),
            "dataset_manifest_validation": dataset_manifest_validation,
            "source_status_summary": {
                **goal_snapshot,
                "manifest_publish_receipt_complete": manifest_publish_complete,
                "manifest_publish_receipt_canonical_dataset_manifest_sha256": manifest_publish_receipt_canonical_sha256,
                "ml_execution_master_handoff_ready": master_ready,
                "ml_execution_master_handoff_lab_guard_proof_mismatch_count": master_guard_proof_mismatch_count,
                "ml_execution_master_handoff_ml_lab_standby_guards_unset": master_lab_guards_unset,
                "ml_local_training_readiness_ready": local_training_ready,
                "canonical_dataset_manifest_present": manifest_exists,
                "canonical_dataset_manifest_sha256": dataset_manifest_sha256,
                "canonical_dataset_manifest_sha256_matches_publish_receipt": dataset_manifest_matches_receipt_sha256,
                "canonical_dataset_manifest_dataset_id": dataset_candidate_summary["dataset_id"],
                "canonical_dataset_manifest_purpose": dataset_candidate_summary["purpose"],
                "canonical_dataset_manifest_raw_sample_storage_external": dataset_candidate_summary[
                    "raw_sample_storage_external"
                ],
                "canonical_dataset_manifest_unresolved_label_count": dataset_candidate_summary["unresolved_label_count"],
                "ml1_launcher_exists": launcher.exists(),
                "data_root_outside_repo": data_root_ok,
                "required_input_count": len(REQUIRED_INPUTS),
                "required_inputs_present": sum(1 for required in REQUIRED_INPUTS if required.exists()),
                "blocker_count": len(blockers),
                "blockers": blockers,
            },
        },
        "ready_for_ml1_candidate": ready,
        "blockers": blockers,
        "checks": checks,
        "operator_sequence": [
            {
                "step": 1,
                "mode": "validation_only",
                "command": validation_command,
                "claim_boundary": "Validates ML-1 prerequisites and prints training/export/benchmark commands without running them.",
            },
            {
                "step": 2,
                "mode": "execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_TRAINING = '1'",
                "required_env": {
                    "TAMANDUA_ML_DATA_ROOT": str(data_root),
                    "TAMANDUA_ALLOW_ML_TRAINING": "1",
                },
                "command": execute_command,
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_TRAINING -ErrorAction SilentlyContinue",
                "claim_boundary": "Runs candidate training, ONNX export, ML-1 benchmark, model-contract generation, and model-card generation.",
            },
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 2 ML-1 Readiness Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for ML-1 candidate: `{report['ready_for_ml1_candidate']}`",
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
    parser.add_argument("--ml-execution-master-handoff", type=Path, default=DEFAULT_MASTER_HANDOFF)
    parser.add_argument("--ml-local-training-readiness", type=Path, default=DEFAULT_LOCAL_TRAINING_READINESS)
    parser.add_argument("--wave1-brief", type=Path, default=DEFAULT_WAVE1_BRIEF)
    parser.add_argument("--manifest-publish-receipt", type=Path, default=DEFAULT_MANIFEST_PUBLISH_RECEIPT)
    parser.add_argument("--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN_OUTPUT)
    parser.add_argument("--report-id", default="20260621T_ml_wave2_ml1_readiness_post_win_template_gate_threading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        status_path=args.status,
        master_handoff_path=args.ml_execution_master_handoff,
        local_training_readiness_path=args.ml_local_training_readiness,
        wave1_brief_path=args.wave1_brief,
        manifest_publish_receipt_path=args.manifest_publish_receipt,
        dataset_manifest=args.dataset_manifest,
        launcher=args.launcher,
        data_root=args.data_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    state = "ready" if report["ready_for_ml1_candidate"] else "blocked"
    print(f"wave2_ml1_readiness={state} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
