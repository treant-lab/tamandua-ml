#!/usr/bin/env python3
"""
Emit a no-execution closure gate for ML Wave 1.

Wave 1 is closed only after guarded acquisition has produced an external
manifest, the sanitized canonical dataset manifest exists and validates, and
Wave 2 ML-1 readiness is green. This script does not run acquisition, publish
manifests, train models, run inference, or contact live services.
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
    DATASET_SCHEMA,
    WAVE1_ACQUISITION_RECEIPT_SCHEMA,
    WAVE1_EXECUTION_PACKET_SCHEMA,
    WAVE1_GO_NO_GO_SCHEMA,
    WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
    WAVE1_POST_ACQUISITION_GO_NO_GO_SUMMARY_SCHEMA,
    WAVE2_ML1_READINESS_SCHEMA,
    ContractError,
    validate_contract,
    validate_dataset_manifest,
    validate_wave1_acquisition_receipt,
    validate_wave1_execution_packet,
    validate_wave1_go_no_go,
    validate_wave1_manifest_publish_receipt,
    validate_wave1_post_acquisition_go_no_go_summary,
    validate_wave2_ml1_readiness,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_GO_NO_GO = DEFAULT_RUNS / "20260604T-ml-wave1-go-no-go.json"
DEFAULT_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.json"
DEFAULT_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json"
DEFAULT_MANIFEST_PUBLISH_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.json"
DEFAULT_POST_ACQUISITION_GO_NO_GO = DEFAULT_RUNS / "20260604T-ml-wave1-post-acquisition-go-no-go-summary.json"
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


def validate_optional_dataset_manifest(path: Path) -> tuple[bool, str, str, int]:
    if not path.exists():
        return False, f"missing: {path}", "missing", 0
    try:
        mode = validate_contract(path, DATASET_SCHEMA, validate_dataset_manifest)
        manifest = load_json(path)
    except (ContractError, OSError, ValueError, json.JSONDecodeError) as exc:
        return False, str(exc), "failed", 0
    samples = manifest.get("samples", [])
    return True, f"{path} ({mode})", mode, len(samples) if isinstance(samples, list) else 0


def build_gate(
    *,
    report_id: str,
    go_no_go_path: Path,
    execution_packet_path: Path,
    acquisition_receipt_path: Path,
    manifest_publish_receipt_path: Path,
    post_acquisition_go_no_go_path: Path,
    ml1_readiness_path: Path,
    canonical_manifest: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    source_validations: dict[str, str] = {}
    manifest_publish_receipt_valid = False
    source_artifact_hashes = {
        "wave1_go_no_go": {"path": str(go_no_go_path), "sha256": file_sha256(go_no_go_path)},
        "wave1_execution_packet": {"path": str(execution_packet_path), "sha256": file_sha256(execution_packet_path)},
        "wave1_acquisition_receipt": {"path": str(acquisition_receipt_path), "sha256": file_sha256(acquisition_receipt_path)},
        "wave1_manifest_publish_receipt": {
            "path": str(manifest_publish_receipt_path),
            "sha256": file_sha256(manifest_publish_receipt_path),
        },
        "wave1_post_acquisition_go_no_go": {
            "path": str(post_acquisition_go_no_go_path),
            "sha256": file_sha256(post_acquisition_go_no_go_path),
        },
        "wave2_ml1_readiness": {"path": str(ml1_readiness_path), "sha256": file_sha256(ml1_readiness_path)},
    }

    for name, source_key, path, schema, validator in [
        ("wave1_go_no_go_valid", "wave1_go_no_go_validation", go_no_go_path, WAVE1_GO_NO_GO_SCHEMA, validate_wave1_go_no_go),
        (
            "wave1_execution_packet_valid",
            "wave1_execution_packet_validation",
            execution_packet_path,
            WAVE1_EXECUTION_PACKET_SCHEMA,
            validate_wave1_execution_packet,
        ),
        (
            "wave1_acquisition_receipt_valid",
            "wave1_acquisition_receipt_validation",
            acquisition_receipt_path,
            WAVE1_ACQUISITION_RECEIPT_SCHEMA,
            validate_wave1_acquisition_receipt,
        ),
        (
            "wave1_manifest_publish_receipt_valid",
            "wave1_manifest_publish_receipt_validation",
            manifest_publish_receipt_path,
            WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
            validate_wave1_manifest_publish_receipt,
        ),
        (
            "wave1_post_acquisition_go_no_go_valid",
            "wave1_post_acquisition_go_no_go_validation",
            post_acquisition_go_no_go_path,
            WAVE1_POST_ACQUISITION_GO_NO_GO_SUMMARY_SCHEMA,
            validate_wave1_post_acquisition_go_no_go_summary,
        ),
        (
            "wave2_ml1_readiness_valid",
            "wave2_ml1_readiness_validation",
            ml1_readiness_path,
            WAVE2_ML1_READINESS_SCHEMA,
            validate_wave2_ml1_readiness,
        ),
    ]:
        try:
            mode = validate_contract(path, schema, validator)
            add_check(checks, name, True, f"{path} ({mode})")
            source_validations[source_key] = mode
            if name == "wave1_manifest_publish_receipt_valid":
                manifest_publish_receipt_valid = True
        except ContractError as exc:
            add_check(checks, name, False, str(exc))
            source_validations[source_key] = "failed"
            blockers.append(name)

    go_no_go = load_json(go_no_go_path)
    packet = load_json(execution_packet_path)
    receipt = load_json(acquisition_receipt_path)
    manifest_receipt = load_json(manifest_publish_receipt_path)
    post_acquisition = load_json(post_acquisition_go_no_go_path)
    post_acquisition_summary = post_acquisition["source_status_summary"]
    post_expected_vx_policy_valid = (
        post_acquisition.get("vx_policy") == EXPECTED_VX_POLICY
        and post_acquisition_summary.get("acquisition_receipt_expected_vx_policy_valid") is True
        and post_acquisition_summary.get("manifest_receipt_expected_vx_policy_valid") is True
        and post_acquisition_summary.get("expected_vx_inventory_metadata_only") is True
        and post_acquisition_summary.get("expected_vx_samples_in_training_splits") is False
        and post_acquisition_summary.get("expected_vx_archive_download_guard_env") == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and post_acquisition_summary.get("expected_vx_archive_download_guard_must_be_unset") is True
    )
    ml1 = load_json(ml1_readiness_path)

    go_for_acquisition = bool(go_no_go.get("go_for_guarded_real_acquisition"))
    add_check(checks, "go_for_guarded_real_acquisition", go_for_acquisition, str(go_for_acquisition))
    if not go_for_acquisition:
        blockers.append("wave1_not_go_for_guarded_acquisition")

    packet_ready = bool(packet.get("safe_to_hand_to_operator"))
    add_check(checks, "execution_packet_safe_to_operator", packet_ready, str(packet_ready))
    if not packet_ready:
        blockers.append("wave1_execution_packet_not_safe")

    receipt_ready = bool(receipt.get("ready_for_manifest_publish"))
    add_check(checks, "acquisition_receipt_ready_for_publish", receipt_ready, str(receipt.get("blockers", [])))
    if not receipt_ready:
        blockers.extend(str(blocker) for blocker in receipt.get("blockers", []))

    manifest_receipt_complete = manifest_publish_receipt_valid and bool(manifest_receipt.get("manifest_publish_complete"))
    add_check(checks, "manifest_publish_receipt_complete", manifest_receipt_complete, str(manifest_receipt.get("blockers", [])))
    if not manifest_receipt_complete:
        blockers.extend(str(blocker) for blocker in manifest_receipt.get("blockers", []))

    add_check(
        checks,
        "post_acquisition_expected_vx_policy_metadata_only_boundary",
        post_expected_vx_policy_valid,
        json.dumps(
            {
                "post_acquisition_vx_policy_valid": post_acquisition.get("vx_policy") == EXPECTED_VX_POLICY,
                "acquisition_receipt_expected_vx_policy_valid": post_acquisition_summary.get(
                    "acquisition_receipt_expected_vx_policy_valid"
                ),
                "manifest_receipt_expected_vx_policy_valid": post_acquisition_summary.get(
                    "manifest_receipt_expected_vx_policy_valid"
                ),
                "expected_vx_policy": EXPECTED_VX_POLICY,
            },
            sort_keys=True,
        ),
    )
    if not post_expected_vx_policy_valid:
        blockers.append("post_acquisition_expected_vx_policy_invalid")

    manifest_valid, manifest_detail, manifest_validation, sample_count = validate_optional_dataset_manifest(canonical_manifest)
    add_check(checks, "canonical_dataset_manifest_valid", manifest_valid, manifest_detail)
    if not manifest_valid:
        blockers.append("missing_or_invalid_canonical_dataset_manifest")

    ml1_ready = bool(ml1.get("ready_for_ml1_candidate"))
    add_check(checks, "wave2_ml1_ready", ml1_ready, str(ml1.get("blockers", [])))
    if not ml1_ready:
        blockers.extend(str(blocker) for blocker in ml1.get("blockers", []))

    unique_blockers = sorted(set(blockers))
    closed = not unique_blockers
    if not receipt_ready:
        next_action = "Run guarded Wave 1 acquisition in the isolated lab, then rerun the acquisition receipt."
    elif not manifest_receipt_complete:
        next_action = "Publish the sanitized manifest, rerun the manifest publish receipt, then rerun ML-1 readiness."
    elif not manifest_valid:
        next_action = (
            "Publish the sanitized canonical dataset manifest with "
            "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1', then rerun ML-1 readiness."
        )
    elif not ml1_ready:
        next_action = "Rerun Wave 2 ML-1 readiness and resolve any remaining launcher/input blockers."
    else:
        next_action = "Wave 1 is closed; run Wave 2 ML-1 validation-only before guarded training."

    passed_checks = sum(1 for check in checks if check["passed"] is True)
    failed_checks = sum(1 for check in checks if check["passed"] is not True)
    return {
        "api_version": "tamandua.io/ml-wave1-closure-gate/v1",
        "kind": "MLWave1ClosureGate",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-closure-gate",
            "claim_boundary": (
                "No-execution Wave 1 closure gate only. It inspects existing artifacts and does not "
                "run acquisition, publish manifests, train models, run inference, or contact services."
            ),
        },
        "wave1_closed": closed,
        "blockers": unique_blockers,
        "configuration": {
            "wave1_go_no_go": str(go_no_go_path),
            "wave1_execution_packet": str(execution_packet_path),
            "wave1_acquisition_receipt": str(acquisition_receipt_path),
            "wave1_manifest_publish_receipt": str(manifest_publish_receipt_path),
            "wave1_post_acquisition_go_no_go": str(post_acquisition_go_no_go_path),
            "wave2_ml1_readiness": str(ml1_readiness_path),
            "canonical_dataset_manifest": str(canonical_manifest),
        },
        "source_artifact_hashes": source_artifact_hashes,
        "vx_policy": dict(EXPECTED_VX_POLICY),
        "source": {
            "wave1_go_no_go": str(go_no_go_path),
            "wave1_go_no_go_validation": source_validations["wave1_go_no_go_validation"],
            "wave1_execution_packet": str(execution_packet_path),
            "wave1_execution_packet_validation": source_validations["wave1_execution_packet_validation"],
            "wave1_acquisition_receipt": str(acquisition_receipt_path),
            "wave1_acquisition_receipt_validation": source_validations["wave1_acquisition_receipt_validation"],
            "wave1_manifest_publish_receipt": str(manifest_publish_receipt_path),
            "wave1_manifest_publish_receipt_validation": source_validations["wave1_manifest_publish_receipt_validation"],
            "wave1_post_acquisition_go_no_go": str(post_acquisition_go_no_go_path),
            "wave1_post_acquisition_go_no_go_validation": source_validations["wave1_post_acquisition_go_no_go_validation"],
            "wave2_ml1_readiness": str(ml1_readiness_path),
            "wave2_ml1_readiness_validation": source_validations["wave2_ml1_readiness_validation"],
            "canonical_dataset_manifest": str(canonical_manifest),
            "canonical_dataset_manifest_validation": manifest_validation,
            "source_status_summary": {
                "wave1_closed": closed,
                "go_for_guarded_real_acquisition": go_for_acquisition,
                "execution_packet_safe_to_operator": packet_ready,
                "receipt_ready_for_publish": receipt_ready,
                "manifest_publish_complete": manifest_receipt_complete,
                "post_acquisition_expected_vx_policy_valid": post_expected_vx_policy_valid,
                "acquisition_transcript_guarded_run_command_packet_sha256": str(
                    post_acquisition_summary.get("acquisition_transcript_guarded_run_command_packet_sha256", "")
                ),
                "acquisition_transcript_stdout_sha256": str(
                    post_acquisition_summary.get("acquisition_transcript_stdout_sha256", "")
                ),
                "acquisition_transcript_stderr_sha256": str(
                    post_acquisition_summary.get("acquisition_transcript_stderr_sha256", "")
                ),
                "manifest_transcript_guarded_run_command_packet_sha256": str(
                    post_acquisition_summary.get("manifest_transcript_guarded_run_command_packet_sha256", "")
                ),
                "manifest_transcript_stdout_sha256": str(
                    post_acquisition_summary.get("manifest_transcript_stdout_sha256", "")
                ),
                "manifest_transcript_stderr_sha256": str(
                    post_acquisition_summary.get("manifest_transcript_stderr_sha256", "")
                ),
                "transcript_hashes_match_between_receipts": bool(
                    post_acquisition_summary.get("transcript_hashes_match_between_receipts", False)
                ),
                "pre_execution_transcript_contract_validation_before_run": str(
                    post_acquisition_summary["pre_execution_transcript_contract_validation_before_run"]
                ),
                "pre_execution_transcript_contract_valid_before_run": bool(
                    post_acquisition_summary["pre_execution_transcript_contract_valid_before_run"]
                ),
                "pre_execution_transcript_contract_missing_before_run": bool(
                    post_acquisition_summary["pre_execution_transcript_contract_missing_before_run"]
                ),
                "intake_transcript_contract_validation": str(
                    post_acquisition_summary["intake_transcript_contract_validation"]
                ),
                "intake_transcript_contract_valid": bool(post_acquisition_summary["intake_transcript_contract_valid"]),
                "transcript_contract_valid_for_manifest_publish": bool(
                    post_acquisition_summary["transcript_contract_valid_for_manifest_publish"]
                ),
                "wave1_pre_execution_transcript_contract_validation_before_run": str(
                    post_acquisition_summary.get(
                        "wave1_pre_execution_transcript_contract_validation_before_run",
                        post_acquisition_summary["pre_execution_transcript_contract_validation_before_run"],
                    )
                ),
                "wave1_pre_execution_transcript_contract_valid_before_run": bool(
                    post_acquisition_summary.get(
                        "wave1_pre_execution_transcript_contract_valid_before_run",
                        post_acquisition_summary["pre_execution_transcript_contract_valid_before_run"],
                    )
                ),
                "wave1_pre_execution_transcript_contract_missing_before_run": bool(
                    post_acquisition_summary.get(
                        "wave1_pre_execution_transcript_contract_missing_before_run",
                        post_acquisition_summary["pre_execution_transcript_contract_missing_before_run"],
                    )
                ),
                "wave1_acceptance_intake_transcript_contract_validation": str(
                    post_acquisition_summary.get(
                        "wave1_acceptance_intake_transcript_contract_validation",
                        post_acquisition_summary["intake_transcript_contract_validation"],
                    )
                ),
                "wave1_acceptance_intake_transcript_contract_valid": bool(
                    post_acquisition_summary.get(
                        "wave1_acceptance_intake_transcript_contract_valid",
                        post_acquisition_summary["intake_transcript_contract_valid"],
                    )
                ),
                "wave1_transcript_contract_valid_for_manifest_publish": bool(
                    post_acquisition_summary.get(
                        "wave1_transcript_contract_valid_for_manifest_publish",
                        post_acquisition_summary["transcript_contract_valid_for_manifest_publish"],
                    )
                ),
                "expected_vx_inventory_ref": EXPECTED_VX_POLICY["vx_inventory_ref"],
                "expected_vx_inventory_metadata_only": EXPECTED_VX_POLICY["vx_inventory_metadata_only"],
                "expected_vx_samples_in_training_splits": EXPECTED_VX_POLICY["vx_samples_in_training_splits"],
                "expected_vx_archive_download_guard_env": EXPECTED_VX_POLICY["vx_archive_download_guard_env"],
                "expected_vx_archive_download_guard_must_be_unset": EXPECTED_VX_POLICY["vx_archive_download_guard_must_be_unset"],
                "wave2_ml1_ready": ml1_ready,
                "canonical_dataset_manifest_present": canonical_manifest.exists(),
                "canonical_dataset_manifest_samples": sample_count,
                "check_count": len(checks),
                "passed_checks": passed_checks,
                "failed_checks": failed_checks,
                "blocker_count": len(unique_blockers),
                "blockers": unique_blockers,
                "next_required_action": next_action,
                "goal_complete": bool(post_acquisition_summary["goal_complete"]),
                "completion_state": str(post_acquisition_summary["completion_state"]),
                "goal_missing_requirements": int(post_acquisition_summary["goal_missing_requirements"]),
                "goal_required_evidence_total": int(post_acquisition_summary["goal_required_evidence_total"]),
                "goal_present_required_evidence": int(post_acquisition_summary["goal_present_required_evidence"]),
                "goal_usable_required_evidence": int(post_acquisition_summary["goal_usable_required_evidence"]),
                "goal_missing_required_evidence": int(post_acquisition_summary["goal_missing_required_evidence"]),
                "goal_unusable_present_required_evidence": int(post_acquisition_summary["goal_unusable_present_required_evidence"]),
                "next_unproven_requirement_id": str(post_acquisition_summary["next_unproven_requirement_id"]),
                "next_unproven_requirement_phase": str(post_acquisition_summary["next_unproven_requirement_phase"]),
                "next_unproven_execute_guard_env": str(post_acquisition_summary["next_unproven_execute_guard_env"]),
                "evidence_status_summary": post_acquisition_summary["evidence_status_summary"],
                "next_unproven_requirement": post_acquisition_summary["next_unproven_requirement"],
            },
        },
        "summary": {
            "canonical_dataset_manifest_present": canonical_manifest.exists(),
            "canonical_dataset_manifest_samples": sample_count,
            "receipt_ready_for_publish": receipt_ready,
            "manifest_publish_complete": manifest_receipt_complete,
            "post_acquisition_expected_vx_policy_valid": post_expected_vx_policy_valid,
            "wave2_ml1_ready": ml1_ready,
        },
        "checks": checks,
        "next_required_action": next_action,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Closure Gate",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Wave 1 closed: `{report['wave1_closed']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Blockers",
        "",
    ]
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Next Required Action", "", report["next_required_action"], "", "## Summary", ""])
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
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go-no-go", type=Path, default=DEFAULT_GO_NO_GO)
    parser.add_argument("--execution-packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--acquisition-receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--manifest-publish-receipt", type=Path, default=DEFAULT_MANIFEST_PUBLISH_RECEIPT)
    parser.add_argument("--post-acquisition-go-no-go", type=Path, default=DEFAULT_POST_ACQUISITION_GO_NO_GO)
    parser.add_argument("--ml1-readiness", type=Path, default=DEFAULT_ML1_READINESS)
    parser.add_argument("--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-closure-gate.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-closure-gate.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_closure_gate")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_gate(
            report_id=args.report_id,
            go_no_go_path=args.go_no_go,
            execution_packet_path=args.execution_packet,
            acquisition_receipt_path=args.acquisition_receipt,
            manifest_publish_receipt_path=args.manifest_publish_receipt,
            post_acquisition_go_no_go_path=args.post_acquisition_go_no_go,
            ml1_readiness_path=args.ml1_readiness,
            canonical_manifest=args.canonical_manifest,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_wave1_closure_gate={'closed' if report['wave1_closed'] else 'open'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
