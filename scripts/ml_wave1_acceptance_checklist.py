#!/usr/bin/env python3
"""
Build a no-execution Wave 1 acceptance checklist for ML-1 handoff.

The checklist consolidates packet consistency, acquisition receipt, manifest
publish receipt, closure gate, and ML-1 readiness into one acceptance decision.
It does not run launchers, acquisition, publication, training, inference,
benchmarks, or live services.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    DATASET_SCHEMA,
    WAVE1_ACQUISITION_RECEIPT_SCHEMA,
    WAVE1_CLOSURE_GATE_SCHEMA,
    WAVE1_EXECUTION_PACKET_CONSISTENCY_SCHEMA,
    WAVE1_LAB_RUN_INTAKE_SCHEMA,
    WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
    WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
    WAVE2_ML1_READINESS_SCHEMA,
    ContractError,
    validate_contract,
    validate_dataset_manifest,
    validate_wave1_acquisition_receipt,
    validate_wave1_closure_gate,
    validate_wave1_execution_packet_consistency,
    validate_wave1_lab_run_intake,
    validate_wave1_lab_transcript_template,
    validate_wave1_manifest_publish_receipt,
    validate_wave2_ml1_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PACKET_CONSISTENCY = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet-consistency.json"
DEFAULT_LAB_RUN_INTAKE = DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.json"
DEFAULT_LAB_TRANSCRIPT_TEMPLATE = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
DEFAULT_ACQUISITION_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json"
DEFAULT_MANIFEST_PUBLISH_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.json"
DEFAULT_CLOSURE_GATE = DEFAULT_RUNS / "20260604T-ml-wave1-closure-gate.json"
DEFAULT_ML1_READINESS = DEFAULT_RUNS / "20260604T-ml-wave2-ml1-readiness-probe.json"
DEFAULT_CANONICAL_MANIFEST = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
EXPECTED_VX_POLICY = {
    "vx_inventory_ref": "docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json",
    "vx_inventory_metadata_only": True,
    "vx_samples_in_training_splits": False,
    "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
    "vx_archive_download_guard_must_be_unset": True,
    "operator_note": (
        "Wave 1 records the VX InTheWild inventory as metadata-only holdout context. "
        "It must not download VX archives or include VX samples in train/val/test splits."
    ),
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def validate_existing(path: Path, schema: Path, validator: Any) -> tuple[bool, str, str]:
    try:
        mode = validate_contract(path, schema, validator)
    except ContractError as exc:
        return False, str(exc), "failed"
    return True, f"{path} ({mode})", mode


def dataset_sample_count(path: Path) -> tuple[bool, str, str, int]:
    if not path.exists():
        return False, f"missing: {path}", "missing", 0
    try:
        mode = validate_contract(path, DATASET_SCHEMA, validate_dataset_manifest)
        manifest = load_json(path)
    except (ContractError, OSError, ValueError, json.JSONDecodeError) as exc:
        return False, str(exc), "failed", 0
    samples = manifest.get("samples", [])
    return True, f"{path} ({mode})", mode, len(samples) if isinstance(samples, list) else 0


def criterion(name: str, passed: bool, evidence: str) -> dict[str, Any]:
    return {"name": name, "passed": passed, "required_evidence": evidence}


def build_checklist(
    *,
    report_id: str,
    packet_consistency_path: Path,
    lab_run_intake_path: Path,
    lab_transcript_template_path: Path,
    acquisition_receipt_path: Path,
    manifest_publish_receipt_path: Path,
    closure_gate_path: Path,
    ml1_readiness_path: Path,
    canonical_manifest_path: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    source_artifact_hashes = {
        "execution_packet_consistency": {
            "path": str(packet_consistency_path),
            "sha256": file_sha256(packet_consistency_path),
        },
        "wave1_lab_run_intake": {
            "path": str(lab_run_intake_path),
            "sha256": file_sha256(lab_run_intake_path),
        },
        "wave1_lab_transcript_template": {
            "path": str(lab_transcript_template_path),
            "sha256": file_sha256(lab_transcript_template_path),
        },
        "acquisition_receipt": {
            "path": str(acquisition_receipt_path),
            "sha256": file_sha256(acquisition_receipt_path),
        },
        "manifest_publish_receipt": {
            "path": str(manifest_publish_receipt_path),
            "sha256": file_sha256(manifest_publish_receipt_path),
        },
        "closure_gate": {
            "path": str(closure_gate_path),
            "sha256": file_sha256(closure_gate_path),
        },
        "ml1_readiness": {
            "path": str(ml1_readiness_path),
            "sha256": file_sha256(ml1_readiness_path),
        },
    }

    packet_valid, packet_detail, packet_validation = validate_existing(
        packet_consistency_path,
        WAVE1_EXECUTION_PACKET_CONSISTENCY_SCHEMA,
        validate_wave1_execution_packet_consistency,
    )
    add_check(checks, "execution_packet_consistency_valid", packet_valid, packet_detail)
    packet = load_json(packet_consistency_path) if packet_valid else {"consistent": False, "blockers": ["execution_packet_consistency_invalid"]}
    packet_consistent = bool(packet.get("consistent"))
    if not packet_consistent:
        blockers.extend(str(blocker) for blocker in packet.get("blockers", []))
        blockers.append("execution_packet_consistency_not_green")

    intake_valid, intake_detail, intake_validation = validate_existing(
        lab_run_intake_path,
        WAVE1_LAB_RUN_INTAKE_SCHEMA,
        validate_wave1_lab_run_intake,
    )
    add_check(checks, "lab_run_intake_valid", intake_valid, intake_detail)
    intake = load_json(lab_run_intake_path) if intake_valid else {"ready_for_post_acquisition_refresh": False, "blockers": ["lab_run_intake_invalid"]}
    intake_ready = bool(intake.get("ready_for_post_acquisition_refresh"))
    if not intake_ready:
        blockers.extend(str(blocker) for blocker in intake.get("blockers", []))
        blockers.append("lab_run_intake_not_ready_for_post_acquisition_refresh")

    transcript_template_valid, transcript_template_detail, transcript_template_validation = validate_existing(
        lab_transcript_template_path,
        WAVE1_LAB_TRANSCRIPT_TEMPLATE_SCHEMA,
        validate_wave1_lab_transcript_template,
    )
    add_check(checks, "lab_transcript_template_valid", transcript_template_valid, transcript_template_detail)
    if not transcript_template_valid:
        blockers.append("lab_transcript_template_invalid")

    acquisition_valid, acquisition_detail, acquisition_validation = validate_existing(
        acquisition_receipt_path,
        WAVE1_ACQUISITION_RECEIPT_SCHEMA,
        validate_wave1_acquisition_receipt,
    )
    add_check(checks, "acquisition_receipt_valid", acquisition_valid, acquisition_detail)
    acquisition = load_json(acquisition_receipt_path) if acquisition_valid else {"ready_for_manifest_publish": False, "blockers": ["acquisition_receipt_invalid"]}
    acquisition_ready = bool(acquisition.get("ready_for_manifest_publish"))
    if not acquisition_ready:
        blockers.extend(str(blocker) for blocker in acquisition.get("blockers", []))
        blockers.append("acquisition_receipt_not_ready_for_publish")

    publish_valid, publish_detail, publish_validation = validate_existing(
        manifest_publish_receipt_path,
        WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
        validate_wave1_manifest_publish_receipt,
    )
    add_check(checks, "manifest_publish_receipt_valid", publish_valid, publish_detail)
    publish = load_json(manifest_publish_receipt_path) if publish_valid else {"manifest_publish_complete": False, "blockers": ["manifest_publish_receipt_invalid"]}
    manifest_publish_complete = bool(publish.get("manifest_publish_complete"))
    if not manifest_publish_complete:
        blockers.extend(str(blocker) for blocker in publish.get("blockers", []))
        blockers.append("manifest_publish_receipt_incomplete")

    closure_valid, closure_detail, closure_validation = validate_existing(
        closure_gate_path, WAVE1_CLOSURE_GATE_SCHEMA, validate_wave1_closure_gate
    )
    add_check(checks, "wave1_closure_gate_valid", closure_valid, closure_detail)
    closure = load_json(closure_gate_path) if closure_valid else {"wave1_closed": False, "blockers": ["wave1_closure_gate_invalid"]}
    closure_summary = closure.get("source", {}).get("source_status_summary", {})
    closure_expected_vx_policy_valid = (
        closure.get("vx_policy") == EXPECTED_VX_POLICY
        and closure_summary.get("post_acquisition_expected_vx_policy_valid") is True
        and closure_summary.get("expected_vx_inventory_metadata_only") is True
        and closure_summary.get("expected_vx_samples_in_training_splits") is False
        and closure_summary.get("expected_vx_archive_download_guard_env") == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and closure_summary.get("expected_vx_archive_download_guard_must_be_unset") is True
    )
    add_check(
        checks,
        "closure_expected_vx_policy_metadata_only_boundary",
        closure_expected_vx_policy_valid,
        json.dumps(
            {
                "closure_vx_policy_valid": closure.get("vx_policy") == EXPECTED_VX_POLICY,
                "post_acquisition_expected_vx_policy_valid": closure_summary.get("post_acquisition_expected_vx_policy_valid"),
                "expected_vx_policy": EXPECTED_VX_POLICY,
            },
            sort_keys=True,
        ),
    )
    if not closure_expected_vx_policy_valid:
        blockers.append("closure_expected_vx_policy_invalid")
    wave1_closed = bool(closure.get("wave1_closed"))
    if not wave1_closed:
        blockers.extend(str(blocker) for blocker in closure.get("blockers", []))
        blockers.append("wave1_closure_gate_open")

    ml1_valid, ml1_detail, ml1_validation = validate_existing(
        ml1_readiness_path, WAVE2_ML1_READINESS_SCHEMA, validate_wave2_ml1_readiness
    )
    add_check(checks, "ml1_readiness_valid", ml1_valid, ml1_detail)
    ml1 = load_json(ml1_readiness_path) if ml1_valid else {"ready_for_ml1_candidate": False, "blockers": ["ml1_readiness_invalid"]}
    ml1_ready = bool(ml1.get("ready_for_ml1_candidate"))
    if not ml1_ready:
        blockers.extend(str(blocker) for blocker in ml1.get("blockers", []))
        blockers.append("ml1_readiness_not_green")

    manifest_valid, manifest_detail, manifest_validation, manifest_samples = dataset_sample_count(canonical_manifest_path)
    add_check(checks, "canonical_dataset_manifest_valid", manifest_valid, manifest_detail)
    if not manifest_valid:
        blockers.append("missing_or_invalid_canonical_dataset_manifest")

    criteria = [
        criterion("packet_consistency_green", packet_consistent, str(packet_consistency_path)),
        criterion("lab_run_intake_accepted", intake_ready, str(lab_run_intake_path)),
        criterion("lab_transcript_template_valid", transcript_template_valid, str(lab_transcript_template_path)),
        criterion("external_acquisition_manifest_accepted", acquisition_ready, str(acquisition_receipt_path)),
        criterion("sanitized_manifest_publication_accepted", manifest_publish_complete, str(manifest_publish_receipt_path)),
        criterion("canonical_dataset_manifest_valid", manifest_valid, str(canonical_manifest_path)),
        criterion("wave1_closure_gate_green", wave1_closed, str(closure_gate_path)),
        criterion("closure_expected_vx_policy_metadata_only", closure_expected_vx_policy_valid, str(closure_gate_path)),
        criterion("ml1_readiness_green", ml1_ready, str(ml1_readiness_path)),
    ]

    unique_blockers = sorted(set(blockers))
    accepted = not unique_blockers and all(item["passed"] is True for item in criteria)
    if not intake_ready:
        next_action = "Run guarded Wave 1 acquisition in the isolated lab, validate the lab-run intake, then rerun this checklist."
    elif not acquisition_ready:
        next_action = "Rerun the acquisition receipt, then rerun this checklist."
    elif not manifest_publish_complete or not manifest_valid:
        next_action = "Run guarded sanitized manifest publication, then rerun publish receipt, ML-1 readiness, closure gate, and this checklist."
    elif not wave1_closed or not ml1_ready:
        next_action = "Rerun Wave 1 closure gate and Wave 2 ML-1 readiness until both are green."
    else:
        next_action = "Wave 1 is accepted for ML-1; run Wave 2 ML-1 validation-only before guarded training."

    passed_checks = sum(1 for check in checks if check["passed"] is True)
    failed_checks = sum(1 for check in checks if check["passed"] is not True)
    passed_criteria = sum(1 for item in criteria if item["passed"] is True)
    failed_criteria = sum(1 for item in criteria if item["passed"] is not True)
    return {
        "api_version": "tamandua.io/ml-wave1-acceptance-checklist/v1",
        "kind": "MLWave1AcceptanceChecklist",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-acceptance-checklist",
            "claim_boundary": (
                "No-execution Wave 1 acceptance checklist only. It consolidates existing artifacts and "
                "does not run launchers, acquisition, publication, training, inference, benchmarks, or live services."
            ),
        },
        "accepted_for_ml1": accepted,
        "blockers": unique_blockers,
        "configuration": {
            "execution_packet_consistency": str(packet_consistency_path),
            "wave1_lab_run_intake": str(lab_run_intake_path),
            "wave1_lab_transcript_template": str(lab_transcript_template_path),
            "acquisition_receipt": str(acquisition_receipt_path),
            "manifest_publish_receipt": str(manifest_publish_receipt_path),
            "closure_gate": str(closure_gate_path),
            "ml1_readiness": str(ml1_readiness_path),
            "canonical_dataset_manifest": str(canonical_manifest_path),
        },
        "source_artifact_hashes": source_artifact_hashes,
        "vx_policy": dict(EXPECTED_VX_POLICY),
        "source": {
            "execution_packet_consistency": str(packet_consistency_path),
            "execution_packet_consistency_validation": packet_validation,
            "wave1_lab_run_intake": str(lab_run_intake_path),
            "wave1_lab_run_intake_validation": intake_validation,
            "wave1_lab_transcript_template": str(lab_transcript_template_path),
            "wave1_lab_transcript_template_validation": transcript_template_validation,
            "acquisition_receipt": str(acquisition_receipt_path),
            "acquisition_receipt_validation": acquisition_validation,
            "manifest_publish_receipt": str(manifest_publish_receipt_path),
            "manifest_publish_receipt_validation": publish_validation,
            "closure_gate": str(closure_gate_path),
            "closure_gate_validation": closure_validation,
            "ml1_readiness": str(ml1_readiness_path),
            "ml1_readiness_validation": ml1_validation,
            "canonical_dataset_manifest": str(canonical_manifest_path),
            "canonical_dataset_manifest_validation": manifest_validation,
            "source_status_summary": {
                "accepted_for_ml1": accepted,
                "packet_consistent": packet_consistent,
                "lab_run_intake_ready_for_post_acquisition_refresh": intake_ready,
                "lab_transcript_template_valid": transcript_template_valid,
                "acquisition_ready_for_manifest_publish": acquisition_ready,
                "manifest_publish_complete": manifest_publish_complete,
                "wave1_closed": wave1_closed,
                "closure_expected_vx_policy_valid": closure_expected_vx_policy_valid,
                "acquisition_transcript_guarded_run_command_packet_sha256": str(
                    closure_summary.get("acquisition_transcript_guarded_run_command_packet_sha256", "")
                ),
                "acquisition_transcript_stdout_sha256": str(
                    closure_summary.get("acquisition_transcript_stdout_sha256", "")
                ),
                "acquisition_transcript_stderr_sha256": str(
                    closure_summary.get("acquisition_transcript_stderr_sha256", "")
                ),
                "manifest_transcript_guarded_run_command_packet_sha256": str(
                    closure_summary.get("manifest_transcript_guarded_run_command_packet_sha256", "")
                ),
                "manifest_transcript_stdout_sha256": str(
                    closure_summary.get("manifest_transcript_stdout_sha256", "")
                ),
                "manifest_transcript_stderr_sha256": str(
                    closure_summary.get("manifest_transcript_stderr_sha256", "")
                ),
                "transcript_hashes_match_between_receipts": bool(
                    closure_summary.get("transcript_hashes_match_between_receipts", False)
                ),
                "pre_execution_transcript_contract_validation_before_run": str(
                    closure_summary.get("pre_execution_transcript_contract_validation_before_run", "")
                ),
                "pre_execution_transcript_contract_valid_before_run": bool(
                    closure_summary.get("pre_execution_transcript_contract_valid_before_run", True)
                ),
                "pre_execution_transcript_contract_missing_before_run": bool(
                    closure_summary.get("pre_execution_transcript_contract_missing_before_run", False)
                ),
                "intake_transcript_contract_validation": str(
                    closure_summary.get("intake_transcript_contract_validation", "")
                ),
                "intake_transcript_contract_valid": bool(closure_summary.get("intake_transcript_contract_valid", False)),
                "transcript_contract_valid_for_manifest_publish": bool(
                    closure_summary.get("transcript_contract_valid_for_manifest_publish", False)
                ),
                "wave1_pre_execution_transcript_contract_validation_before_run": str(
                    closure_summary.get(
                        "wave1_pre_execution_transcript_contract_validation_before_run",
                        closure_summary.get("pre_execution_transcript_contract_validation_before_run", ""),
                    )
                ),
                "wave1_pre_execution_transcript_contract_valid_before_run": bool(
                    closure_summary.get(
                        "wave1_pre_execution_transcript_contract_valid_before_run",
                        closure_summary.get("pre_execution_transcript_contract_valid_before_run", True),
                    )
                ),
                "wave1_pre_execution_transcript_contract_missing_before_run": bool(
                    closure_summary.get(
                        "wave1_pre_execution_transcript_contract_missing_before_run",
                        closure_summary.get("pre_execution_transcript_contract_missing_before_run", False),
                    )
                ),
                "wave1_acceptance_intake_transcript_contract_validation": str(
                    closure_summary.get(
                        "wave1_acceptance_intake_transcript_contract_validation",
                        closure_summary.get("intake_transcript_contract_validation", ""),
                    )
                ),
                "wave1_acceptance_intake_transcript_contract_valid": bool(
                    closure_summary.get(
                        "wave1_acceptance_intake_transcript_contract_valid",
                        closure_summary.get("intake_transcript_contract_valid", False),
                    )
                ),
                "wave1_transcript_contract_valid_for_manifest_publish": bool(
                    closure_summary.get(
                        "wave1_transcript_contract_valid_for_manifest_publish",
                        closure_summary.get("transcript_contract_valid_for_manifest_publish", False),
                    )
                ),
                "expected_vx_inventory_ref": EXPECTED_VX_POLICY["vx_inventory_ref"],
                "expected_vx_inventory_metadata_only": EXPECTED_VX_POLICY["vx_inventory_metadata_only"],
                "expected_vx_samples_in_training_splits": EXPECTED_VX_POLICY["vx_samples_in_training_splits"],
                "expected_vx_archive_download_guard_env": EXPECTED_VX_POLICY["vx_archive_download_guard_env"],
                "expected_vx_archive_download_guard_must_be_unset": EXPECTED_VX_POLICY["vx_archive_download_guard_must_be_unset"],
                "ml1_ready_for_candidate": ml1_ready,
                "canonical_dataset_manifest_present": canonical_manifest_path.exists(),
                "canonical_dataset_manifest_samples": manifest_samples,
                "check_count": len(checks),
                "passed_checks": passed_checks,
                "failed_checks": failed_checks,
                "criteria_count": len(criteria),
                "passed_criteria": passed_criteria,
                "failed_criteria": failed_criteria,
                "blocker_count": len(unique_blockers),
                "blockers": unique_blockers,
                "next_required_action": next_action,
                "goal_complete": bool(closure_summary.get("goal_complete", False)),
                "completion_state": str(closure_summary.get("completion_state", "partial_evidence")),
                "goal_missing_requirements": int(closure_summary.get("goal_missing_requirements", 9)),
                "goal_required_evidence_total": int(closure_summary.get("goal_required_evidence_total", 0)),
                "goal_present_required_evidence": int(closure_summary.get("goal_present_required_evidence", 0)),
                "goal_usable_required_evidence": int(closure_summary.get("goal_usable_required_evidence", 0)),
                "goal_missing_required_evidence": int(closure_summary.get("goal_missing_required_evidence", 0)),
                "goal_unusable_present_required_evidence": int(closure_summary.get("goal_unusable_present_required_evidence", 0)),
                "next_unproven_requirement_id": str(closure_summary.get("next_unproven_requirement_id", "")),
                "next_unproven_requirement_phase": str(closure_summary.get("next_unproven_requirement_phase", "")),
                "next_unproven_execute_guard_env": str(closure_summary.get("next_unproven_execute_guard_env", "")),
                "evidence_status_summary": closure_summary.get("evidence_status_summary", {}),
                "next_unproven_requirement": closure_summary.get("next_unproven_requirement", {}),
            },
        },
        "summary": {
            "packet_consistent": packet_consistent,
            "lab_run_intake_ready": intake_ready,
            "lab_transcript_template_ready": transcript_template_valid,
            "acquisition_ready_for_publish": acquisition_ready,
            "manifest_publish_complete": manifest_publish_complete,
            "wave1_closed": wave1_closed,
            "closure_expected_vx_policy_valid": closure_expected_vx_policy_valid,
            "ml1_ready": ml1_ready,
            "canonical_dataset_manifest_present": canonical_manifest_path.exists(),
            "canonical_dataset_manifest_samples": manifest_samples,
        },
        "checks": checks,
        "acceptance_criteria": criteria,
        "next_required_action": next_action,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Acceptance Checklist",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Accepted for ML-1: `{report['accepted_for_ml1']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Next Required Action",
        "",
        report["next_required_action"],
        "",
        "## Summary",
        "",
    ]
    for key, value in report["summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Source Fingerprints", ""])
    for name, source_hash in report["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: `{source_hash['sha256']}` (`{source_hash['path']}`)")
    lines.extend(["", "## Source Status Summary", ""])
    for key, value in report["source"]["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## VX Policy", ""])
    for key, value in report["vx_policy"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Blockers", ""])
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Acceptance Criteria", ""])
    for item in report["acceptance_criteria"]:
        lines.append(f"- `{item['name']}`: `{item['passed']}` - {item['required_evidence']}")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-packet-consistency", type=Path, default=DEFAULT_PACKET_CONSISTENCY)
    parser.add_argument("--wave1-lab-run-intake", type=Path, default=DEFAULT_LAB_RUN_INTAKE)
    parser.add_argument("--wave1-lab-transcript-template", type=Path, default=DEFAULT_LAB_TRANSCRIPT_TEMPLATE)
    parser.add_argument("--acquisition-receipt", type=Path, default=DEFAULT_ACQUISITION_RECEIPT)
    parser.add_argument("--manifest-publish-receipt", type=Path, default=DEFAULT_MANIFEST_PUBLISH_RECEIPT)
    parser.add_argument("--closure-gate", type=Path, default=DEFAULT_CLOSURE_GATE)
    parser.add_argument("--ml1-readiness", type=Path, default=DEFAULT_ML1_READINESS)
    parser.add_argument("--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-acceptance-checklist.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-acceptance-checklist.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_acceptance_checklist")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_checklist(
        report_id=args.report_id,
        packet_consistency_path=args.execution_packet_consistency,
        lab_run_intake_path=args.wave1_lab_run_intake,
        lab_transcript_template_path=args.wave1_lab_transcript_template,
        acquisition_receipt_path=args.acquisition_receipt,
        manifest_publish_receipt_path=args.manifest_publish_receipt,
        closure_gate_path=args.closure_gate,
        ml1_readiness_path=args.ml1_readiness,
        canonical_manifest_path=args.canonical_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_wave1_acceptance_checklist={'accepted' if report['accepted_for_ml1'] else 'blocked'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
