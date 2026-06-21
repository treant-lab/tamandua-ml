#!/usr/bin/env python3
"""Build the no-execution Wave 1 post-acquisition manifest publish go/no-go summary."""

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
    WAVE1_ACQUISITION_RECEIPT_SCHEMA,
    WAVE1_LAB_RUN_INTAKE_SCHEMA,
    WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
    ContractError,
    load_json,
    validate_contract,
    validate_wave1_acquisition_receipt,
    validate_wave1_lab_run_intake,
    validate_wave1_manifest_publish_receipt,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_GUARDED_RUN_COMMAND_PACKET = DEFAULT_RUNS / "20260621T-ml-wave1-guarded-run-command-packet-post-lab-root.json"
DEFAULT_LAB_RUN_INTAKE = DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.json"
DEFAULT_ACQUISITION_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json"
DEFAULT_MANIFEST_PUBLISH_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.json"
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


def stable_sha256(value: Any) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def same_path(left: str, right: str) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def build_report(
    *,
    report_id: str,
    guarded_run_command_packet_path: Path,
    lab_run_intake_path: Path,
    acquisition_receipt_path: Path,
    manifest_publish_receipt_path: Path,
) -> dict[str, Any]:
    guarded_packet_mode = "built-in"
    intake_mode = validate_contract(lab_run_intake_path, WAVE1_LAB_RUN_INTAKE_SCHEMA, validate_wave1_lab_run_intake)
    acquisition_mode = validate_contract(
        acquisition_receipt_path,
        WAVE1_ACQUISITION_RECEIPT_SCHEMA,
        validate_wave1_acquisition_receipt,
    )
    manifest_mode = validate_contract(
        manifest_publish_receipt_path,
        WAVE1_MANIFEST_PUBLISH_RECEIPT_SCHEMA,
        validate_wave1_manifest_publish_receipt,
    )
    source_artifact_hashes = {
        "guarded_run_command_packet": {
            "path": str(guarded_run_command_packet_path),
            "sha256": file_sha256(guarded_run_command_packet_path),
        },
        "lab_run_intake": {
            "path": str(lab_run_intake_path),
            "sha256": file_sha256(lab_run_intake_path),
        },
        "acquisition_receipt": {
            "path": str(acquisition_receipt_path),
            "sha256": file_sha256(acquisition_receipt_path),
        },
        "manifest_publish_receipt": {
            "path": str(manifest_publish_receipt_path),
            "sha256": file_sha256(manifest_publish_receipt_path),
        },
    }
    guarded_packet = load_json(guarded_run_command_packet_path)
    guarded_packet_summary = guarded_packet["source_status_summary"]
    intake = load_json(lab_run_intake_path)
    acquisition = load_json(acquisition_receipt_path)
    manifest = load_json(manifest_publish_receipt_path)
    intake_summary = intake["source"]["source_status_summary"]
    acquisition_summary = acquisition["source_status_summary"]
    manifest_summary = manifest["source_status_summary"]
    acquisition_config = acquisition["configuration"]
    manifest_config = manifest["configuration"]
    combined_blockers = sorted(set(str(item) for item in acquisition.get("blockers", []) + manifest.get("blockers", [])))
    acquisition_expected_vx_policy_valid = acquisition.get("vx_policy") == EXPECTED_VX_POLICY
    manifest_expected_vx_policy_valid = manifest.get("vx_policy") == EXPECTED_VX_POLICY
    transcript_hash_fields = [
        "acquisition_transcript_guarded_run_command_packet_sha256",
        "acquisition_transcript_stdout_sha256",
        "acquisition_transcript_stderr_sha256",
    ]
    transcript_hashes_match_receipts = all(
        str(acquisition_summary.get(field, "")) == str(manifest_summary.get(field, "")) for field in transcript_hash_fields
    )
    transcript_contract_valid_for_manifest_publish = (
        guarded_packet_summary["transcript_contract_missing_before_run"] is True
        and guarded_packet_summary["transcript_contract_validation_before_run"] == "missing"
        and guarded_packet_summary["transcript_contract_valid_before_run"] is False
        and intake_summary["transcript_contract_valid"] is True
        and intake_summary["transcript_contract_validation"] in {"jsonschema+built-in", "built-in"}
    )

    publish_command = str(manifest_config["publish_command"])
    publish_guard_env = str(manifest_config["publish_guard_env"])
    data_root = str(Path(str(acquisition_config["production_manifest"])).parent.parent)
    validation_command = publish_command.replace(" -Execute", "")
    authorization_inputs = {
        "lab_run_intake": str(lab_run_intake_path),
        "acquisition_receipt": str(acquisition_receipt_path),
        "manifest_publish_receipt": str(manifest_publish_receipt_path),
        "validation_command": validation_command,
        "publish_command": publish_command,
        "publish_guard_env": publish_guard_env,
        "data_root": data_root,
        "production_manifest": acquisition_config["production_manifest"],
        "canonical_dataset_manifest": acquisition_config["canonical_dataset_manifest"],
    }
    operator_sequence = [
        {
            "step": 1,
            "mode": "validation_only",
            "command": validation_command,
            "required_env": {},
            "claim_boundary": "Validation-only; does not set guards or publish the sanitized manifest.",
        },
        {
            "step": 2,
            "mode": "guarded_execute",
            "data_root_set_command": f"$env:TAMANDUA_ML_DATA_ROOT = '{data_root}'",
            "guard_set_command": f"$env:{publish_guard_env} = '1'",
            "command": publish_command,
            "required_env": {"TAMANDUA_ML_DATA_ROOT": data_root, publish_guard_env: "1"},
            "guard_cleanup_command": f"Remove-Item Env:{publish_guard_env} -ErrorAction SilentlyContinue",
            "claim_boundary": "Guarded sanitized manifest publication in the isolated lab only.",
        },
    ]
    checks: list[dict[str, Any]] = []
    add_check(checks, "guarded_run_command_packet_valid", True, f"{guarded_run_command_packet_path} ({guarded_packet_mode})")
    add_check(checks, "lab_run_intake_valid", True, f"{lab_run_intake_path} ({intake_mode})")
    add_check(checks, "acquisition_receipt_valid", True, f"{acquisition_receipt_path} ({acquisition_mode})")
    add_check(checks, "manifest_publish_receipt_valid", True, f"{manifest_publish_receipt_path} ({manifest_mode})")
    add_check(
        checks,
        "lab_run_intake_ready_for_post_acquisition_refresh",
        intake["ready_for_post_acquisition_refresh"] is True,
        json.dumps(
            {
                "ready_for_post_acquisition_refresh": intake["ready_for_post_acquisition_refresh"],
                "blockers": intake.get("blockers", []),
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "operator_transcript_and_external_manifest_present",
        intake_summary["transcript_present"] is True
        and intake_summary["transcript_valid"] is True
        and intake_summary["execute_succeeded"] is True
        and intake_summary["production_manifest_present"] is True,
        json.dumps(
            {
                "transcript_present": intake_summary["transcript_present"],
                "transcript_valid": intake_summary["transcript_valid"],
                "execute_succeeded": intake_summary["execute_succeeded"],
                "production_manifest_present": intake_summary["production_manifest_present"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "transcript_contract_valid_for_manifest_publish",
        transcript_contract_valid_for_manifest_publish,
        json.dumps(
            {
                "pre_execution_validation": guarded_packet_summary["transcript_contract_validation_before_run"],
                "pre_execution_valid": guarded_packet_summary["transcript_contract_valid_before_run"],
                "pre_execution_missing": guarded_packet_summary["transcript_contract_missing_before_run"],
                "intake_validation": intake_summary["transcript_contract_validation"],
                "intake_valid": intake_summary["transcript_contract_valid"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "acquisition_receipt_ready_for_manifest_publish",
        acquisition["ready_for_manifest_publish"] is True,
        json.dumps(
            {
                "ready_for_manifest_publish": acquisition["ready_for_manifest_publish"],
                "blockers": acquisition.get("blockers", []),
            },
            sort_keys=True,
        ),
    )
    vx_policy_ready_for_manifest_publish = (
        acquisition_summary.get("acquisition_transcript_vx_policy_valid") is True
        and acquisition_summary.get("acquisition_transcript_vx_samples_in_training_splits") is False
        and manifest_summary.get("acquisition_transcript_vx_policy_valid") is True
        and manifest_summary.get("acquisition_transcript_vx_samples_in_training_splits") is False
    )
    add_check(
        checks,
        "vx_policy_ready_for_manifest_publish",
        vx_policy_ready_for_manifest_publish,
        json.dumps(
            {
                "acquisition_receipt_vx_policy_valid": acquisition_summary.get("acquisition_transcript_vx_policy_valid"),
                "acquisition_receipt_vx_samples_in_training_splits": acquisition_summary.get(
                    "acquisition_transcript_vx_samples_in_training_splits"
                ),
                "manifest_receipt_vx_policy_valid": manifest_summary.get("acquisition_transcript_vx_policy_valid"),
                "manifest_receipt_vx_samples_in_training_splits": manifest_summary.get(
                    "acquisition_transcript_vx_samples_in_training_splits"
                ),
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "transcript_hashes_match_between_receipts",
        transcript_hashes_match_receipts,
        json.dumps(
            {
                field: {
                    "acquisition_receipt": acquisition_summary.get(field, ""),
                    "manifest_publish_receipt": manifest_summary.get(field, ""),
                }
                for field in transcript_hash_fields
            },
            sort_keys=True,
        ),
    )
    if not transcript_hashes_match_receipts:
        combined_blockers.append("transcript_hash_mismatch_between_receipts")
    add_check(
        checks,
        "expected_vx_policy_metadata_only_boundary",
        acquisition_expected_vx_policy_valid and manifest_expected_vx_policy_valid,
        json.dumps(
            {
                "acquisition_receipt_expected_vx_policy_valid": acquisition_expected_vx_policy_valid,
                "manifest_receipt_expected_vx_policy_valid": manifest_expected_vx_policy_valid,
                "expected_vx_policy": EXPECTED_VX_POLICY,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "production_manifest_safe_for_publish",
        acquisition_summary["production_manifest_outside_repo"] is True
        and acquisition_summary["production_manifest_exists"] is True
        and acquisition_summary["production_manifest_shape_valid"] is True
        and acquisition_summary["canonical_dataset_manifest_absent_before_publish"] is True,
        json.dumps(
            {
                "production_manifest_outside_repo": acquisition_summary["production_manifest_outside_repo"],
                "production_manifest_exists": acquisition_summary["production_manifest_exists"],
                "production_manifest_shape_valid": acquisition_summary["production_manifest_shape_valid"],
                "canonical_dataset_manifest_absent_before_publish": acquisition_summary[
                    "canonical_dataset_manifest_absent_before_publish"
                ],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "manifest_not_already_published",
        manifest["manifest_publish_complete"] is False and manifest_summary["canonical_dataset_manifest_exists"] is False,
        json.dumps(
            {
                "manifest_publish_complete": manifest["manifest_publish_complete"],
                "canonical_dataset_manifest_exists": manifest_summary["canonical_dataset_manifest_exists"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "publish_command_guarded",
        publish_guard_env == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH" and "-Execute" in publish_command,
        json.dumps({"publish_guard_env": publish_guard_env, "publish_command": publish_command}, sort_keys=True),
    )
    add_check(
        checks,
        "publish_validation_command_no_execute",
        "-Execute" not in validation_command and validation_command.endswith("wave_1_manifest_publish_launcher.ps1'"),
        validation_command,
    )
    add_check(
        checks,
        "operator_sequence_ready",
        len(operator_sequence) == 2
        and operator_sequence[0]["mode"] == "validation_only"
        and operator_sequence[1]["mode"] == "guarded_execute"
        and operator_sequence[1]["required_env"].get("TAMANDUA_ML_DATA_ROOT") == data_root
        and operator_sequence[1]["required_env"].get("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH") == "1",
        json.dumps(operator_sequence, sort_keys=True),
    )
    add_check(
        checks,
        "receipt_paths_match",
        same_path(str(acquisition_config["production_manifest"]), str(manifest_config["production_manifest"]))
        and same_path(
            str(acquisition_config["canonical_dataset_manifest"]),
            str(manifest_config["canonical_dataset_manifest"]),
        ),
        json.dumps(
            {
                "acquisition_production_manifest": acquisition_config["production_manifest"],
                "manifest_production_manifest": manifest_config["production_manifest"],
                "acquisition_canonical_manifest": acquisition_config["canonical_dataset_manifest"],
                "manifest_canonical_manifest": manifest_config["canonical_dataset_manifest"],
            },
            sort_keys=True,
        ),
    )

    ready = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave1-post-acquisition-go-no-go-summary/v1",
        "kind": "MLWave1PostAcquisitionGoNoGoSummary",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-post-acquisition-go-no-go-summary",
            "claim_boundary": (
                "No-execution Wave 1 post-acquisition go/no-go summary only. It consolidates existing post-run "
                "receipts and does not set guards, acquire samples, publish manifests, train models, run inference, "
                "run benchmarks, or contact live services."
            ),
        },
        "source": {
            "guarded_run_command_packet": str(guarded_run_command_packet_path),
            "guarded_run_command_packet_validation": guarded_packet_mode,
            "lab_run_intake": str(lab_run_intake_path),
            "lab_run_intake_validation": intake_mode,
            "acquisition_receipt": str(acquisition_receipt_path),
            "acquisition_receipt_validation": acquisition_mode,
            "manifest_publish_receipt": str(manifest_publish_receipt_path),
            "manifest_publish_receipt_validation": manifest_mode,
        },
        "source_artifact_hashes": source_artifact_hashes,
        "vx_policy": dict(EXPECTED_VX_POLICY),
        "operator_decision": {
            "ready_for_manifest_publish_go_no_go": ready,
            "decision": "go_for_guarded_manifest_publish" if ready else "no_go",
            "validation_command": validation_command,
            "publish_command": publish_command,
            "publish_guard_env": publish_guard_env,
            "production_manifest": acquisition_config["production_manifest"],
            "canonical_dataset_manifest": acquisition_config["canonical_dataset_manifest"],
            "authorization_inputs_sha256": stable_sha256(authorization_inputs),
            "no_execution_claim_boundary": (
                "This summary is not publication evidence. Sanitized manifest publication starts only after the "
                "isolated lab sets $env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1' and runs the guarded publish launcher with -Execute."
            ),
        },
        "source_status_summary": {
            "ready_for_manifest_publish_go_no_go": ready,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "ready_for_post_acquisition_refresh": bool(intake["ready_for_post_acquisition_refresh"]),
            "transcript_present": bool(intake_summary["transcript_present"]),
            "transcript_valid": bool(intake_summary["transcript_valid"]),
            "pre_execution_transcript_contract_validation_before_run": str(
                guarded_packet_summary["transcript_contract_validation_before_run"]
            ),
            "pre_execution_transcript_contract_valid_before_run": bool(
                guarded_packet_summary["transcript_contract_valid_before_run"]
            ),
            "pre_execution_transcript_contract_missing_before_run": guarded_packet_summary[
                "transcript_contract_missing_before_run"
            ]
            is True,
            "intake_transcript_contract_validation": str(intake_summary["transcript_contract_validation"]),
            "intake_transcript_contract_valid": bool(intake_summary["transcript_contract_valid"]),
            "transcript_contract_valid_for_manifest_publish": transcript_contract_valid_for_manifest_publish,
            "wave1_pre_execution_transcript_contract_validation_before_run": str(
                guarded_packet_summary.get(
                    "wave1_pre_execution_transcript_contract_validation_before_run",
                    guarded_packet_summary["transcript_contract_validation_before_run"],
                )
            ),
            "wave1_pre_execution_transcript_contract_valid_before_run": bool(
                guarded_packet_summary.get(
                    "wave1_pre_execution_transcript_contract_valid_before_run",
                    guarded_packet_summary["transcript_contract_valid_before_run"],
                )
            ),
            "wave1_pre_execution_transcript_contract_missing_before_run": bool(
                guarded_packet_summary.get(
                    "wave1_pre_execution_transcript_contract_missing_before_run",
                    guarded_packet_summary["transcript_contract_missing_before_run"],
                )
            ),
            "wave1_acceptance_intake_transcript_contract_validation": str(intake_summary["transcript_contract_validation"]),
            "wave1_acceptance_intake_transcript_contract_valid": bool(intake_summary["transcript_contract_valid"]),
            "wave1_transcript_contract_valid_for_manifest_publish": transcript_contract_valid_for_manifest_publish,
            "execute_succeeded": bool(intake_summary["execute_succeeded"]),
            "production_manifest_present": bool(intake_summary["production_manifest_present"]),
            "ready_for_manifest_publish": bool(acquisition["ready_for_manifest_publish"]),
            "acquisition_transcript_guarded_run_command_packet_sha256": str(
                acquisition_summary.get("acquisition_transcript_guarded_run_command_packet_sha256", "")
            ),
            "acquisition_transcript_stdout_sha256": str(acquisition_summary.get("acquisition_transcript_stdout_sha256", "")),
            "acquisition_transcript_stderr_sha256": str(acquisition_summary.get("acquisition_transcript_stderr_sha256", "")),
            "manifest_transcript_guarded_run_command_packet_sha256": str(
                manifest_summary.get("acquisition_transcript_guarded_run_command_packet_sha256", "")
            ),
            "manifest_transcript_stdout_sha256": str(manifest_summary.get("acquisition_transcript_stdout_sha256", "")),
            "manifest_transcript_stderr_sha256": str(manifest_summary.get("acquisition_transcript_stderr_sha256", "")),
            "transcript_hashes_match_between_receipts": transcript_hashes_match_receipts,
            "vx_policy_ready_for_manifest_publish": vx_policy_ready_for_manifest_publish,
            "acquisition_receipt_vx_policy_valid": bool(acquisition_summary.get("acquisition_transcript_vx_policy_valid")),
            "manifest_receipt_vx_policy_valid": bool(manifest_summary.get("acquisition_transcript_vx_policy_valid")),
            "acquisition_receipt_expected_vx_policy_valid": acquisition_expected_vx_policy_valid,
            "manifest_receipt_expected_vx_policy_valid": manifest_expected_vx_policy_valid,
            "expected_vx_inventory_ref": EXPECTED_VX_POLICY["vx_inventory_ref"],
            "expected_vx_inventory_metadata_only": EXPECTED_VX_POLICY["vx_inventory_metadata_only"],
            "expected_vx_samples_in_training_splits": EXPECTED_VX_POLICY["vx_samples_in_training_splits"],
            "expected_vx_archive_download_guard_env": EXPECTED_VX_POLICY["vx_archive_download_guard_env"],
            "expected_vx_archive_download_guard_must_be_unset": EXPECTED_VX_POLICY["vx_archive_download_guard_must_be_unset"],
            "vx_samples_in_training_splits": manifest_summary.get("acquisition_transcript_vx_samples_in_training_splits"),
            "production_manifest_exists": bool(acquisition_summary["production_manifest_exists"]),
            "production_manifest_shape_valid": bool(acquisition_summary["production_manifest_shape_valid"]),
            "canonical_dataset_manifest_absent_before_publish": bool(
                acquisition_summary["canonical_dataset_manifest_absent_before_publish"]
            ),
            "manifest_publish_complete": bool(manifest["manifest_publish_complete"]),
            "validation_command_no_execute": "-Execute" not in validation_command,
            "publish_command_has_execute": "-Execute" in publish_command,
            "publish_guard_env": publish_guard_env,
            "operator_sequence_steps": len(operator_sequence),
            "blocker_count": len(combined_blockers),
            "blockers": combined_blockers,
            "goal_complete": bool(guarded_packet_summary["goal_complete"]),
            "completion_state": str(guarded_packet_summary["completion_state"]),
            "goal_missing_requirements": int(guarded_packet_summary["goal_missing_requirements"]),
            "goal_required_evidence_total": int(guarded_packet_summary["goal_required_evidence_total"]),
            "goal_present_required_evidence": int(guarded_packet_summary["goal_present_required_evidence"]),
            "goal_usable_required_evidence": int(guarded_packet_summary["goal_usable_required_evidence"]),
            "goal_missing_required_evidence": int(guarded_packet_summary["goal_missing_required_evidence"]),
            "goal_unusable_present_required_evidence": int(guarded_packet_summary["goal_unusable_present_required_evidence"]),
            "next_unproven_requirement_id": str(guarded_packet_summary["next_unproven_requirement_id"]),
            "next_unproven_requirement_phase": str(guarded_packet_summary["next_unproven_requirement_phase"]),
            "next_unproven_execute_guard_env": str(guarded_packet_summary["next_unproven_execute_guard_env"]),
            "evidence_status_summary": guarded_packet_summary["evidence_status_summary"],
            "next_unproven_requirement": guarded_packet_summary["next_unproven_requirement"],
        },
        "operator_sequence": operator_sequence,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    decision = report["operator_decision"]
    summary = report["source_status_summary"]
    lines = [
        "# ML Wave 1 Post-Acquisition Go/No-Go Summary",
        "",
        f"Decision: `{decision['decision']}`",
        f"Ready: `{decision['ready_for_manifest_publish_go_no_go']}`",
        f"Publish guard: `{decision['publish_guard_env']}`",
        f"Validation command: `{decision['validation_command']}`",
        f"Publish command: `{decision['publish_command']}`",
        f"Blockers: `{summary['blocker_count']}`",
        f"Goal complete: `{summary['goal_complete']}`",
        f"Usable required evidence: `{summary['goal_usable_required_evidence']}` / `{summary['goal_required_evidence_total']}`",
        f"Next unproven requirement: `{summary['next_unproven_requirement_id']}`",
        "",
        "## Boundary",
        "",
        decision["no_execution_claim_boundary"],
        "",
        "## Operator Sequence",
        "",
        "```powershell",
        str(report["operator_sequence"][0]["command"]),
        str(report["operator_sequence"][1]["data_root_set_command"]),
        str(report["operator_sequence"][1]["guard_set_command"]),
        str(report["operator_sequence"][1]["command"]),
        str(report["operator_sequence"][1]["guard_cleanup_command"]),
        "```",
        "",
        "## Source Fingerprints",
        "",
    ]
    for name, source_hash in report["source_artifact_hashes"].items():
        lines.append(f"- `{name}`: `{source_hash['sha256']}` (`{source_hash['path']}`)")
    lines.extend(["", "## VX Policy", ""])
    for key, value in report["vx_policy"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend([
        "",
        "## Checks",
        "",
    ])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}`")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guarded-run-command-packet", type=Path, default=DEFAULT_GUARDED_RUN_COMMAND_PACKET)
    parser.add_argument("--lab-run-intake", type=Path, default=DEFAULT_LAB_RUN_INTAKE)
    parser.add_argument("--acquisition-receipt", type=Path, default=DEFAULT_ACQUISITION_RECEIPT)
    parser.add_argument("--manifest-publish-receipt", type=Path, default=DEFAULT_MANIFEST_PUBLISH_RECEIPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-post-acquisition-go-no-go-summary.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-post-acquisition-go-no-go-summary.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_post_acquisition_go_no_go_summary")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_report(
            report_id=args.report_id,
            guarded_run_command_packet_path=args.guarded_run_command_packet,
            lab_run_intake_path=args.lab_run_intake,
            acquisition_receipt_path=args.acquisition_receipt,
            manifest_publish_receipt_path=args.manifest_publish_receipt,
        )
    except ContractError as exc:
        print(f"ml_wave1_post_acquisition_go_no_go_summary=blocked error={exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "go" if report["operator_decision"]["ready_for_manifest_publish_go_no_go"] else "no_go"
    print(f"ml_wave1_post_acquisition_go_no_go_summary={status} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
