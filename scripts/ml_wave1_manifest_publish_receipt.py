#!/usr/bin/env python3
"""
Emit a no-execution receipt for Wave 1 sanitized manifest publication.

This receipt bridges the external acquisition manifest and the repo-safe
canonical dataset manifest used by ML-1. It does not run acquisition, publish
manifests, train models, run inference, or contact live services.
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
    WAVE1_ACQUISITION_RECEIPT_SCHEMA,
    ContractError,
    validate_contract,
    validate_dataset_manifest,
    validate_wave1_acquisition_receipt,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_DATA_ROOT = Path(os.environ.get("TAMANDUA_ML_DATA_ROOT", str(ROOT.parent / "tamandua_ml_lab")))
DEFAULT_PRODUCTION_MANIFEST = DEFAULT_DATA_ROOT / "production" / "manifest.json"
DEFAULT_CANONICAL_MANIFEST = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
DEFAULT_ACQUISITION_RECEIPT = DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json"

SPLIT_MAP = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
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
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def normalize_manifest_ref(value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = ROOT / path
    return path.expanduser().resolve()


def outside_repo(path: Path) -> bool:
    resolved_path = path.expanduser().resolve()
    resolved_root = ROOT.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError:
        return True
    return False


def validate_artifact(path: Path, schema: Path, validator: Any) -> tuple[bool, str]:
    try:
        mode = validate_contract(path, schema, validator)
    except ContractError as exc:
        return False, str(exc)
    return True, f"{path} ({mode})"


def external_samples(manifest: dict[str, Any]) -> list[tuple[str, str, str]]:
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("production manifest missing object field: splits")
    samples: list[tuple[str, str, str]] = []
    for split_name, contract_split in SPLIT_MAP.items():
        if split_name == "validation" and "val" in splits:
            continue
        entries = splits.get(split_name, [])
        if not isinstance(entries, list):
            raise ValueError(f"production manifest split {split_name!r} must be an array")
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise ValueError(f"{split_name}[{index}]: expected object")
            sha256 = str(entry.get("sha256", "")).lower()
            label = str(entry.get("label", "unknown")).lower()
            if label == "benign":
                label = "goodware"
            samples.append((sha256, contract_split, label))
    return samples


def canonical_samples(manifest: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise ValueError("canonical manifest missing array field: samples")
    result: list[tuple[str, str, str, str]] = []
    for index, entry in enumerate(samples):
        if not isinstance(entry, dict):
            raise ValueError(f"samples[{index}]: expected object")
        result.append(
            (
                str(entry.get("sha256", "")).lower(),
                str(entry.get("split", "")),
                str(entry.get("label", "")),
                str(entry.get("storage_ref", "")),
            )
        )
    return result


def count_by_split(samples: list[tuple[str, str, str]]) -> dict[str, int]:
    counts = {"train": 0, "validation": 0, "test": 0}
    for _, split, _ in samples:
        if split in counts:
            counts[split] += 1
    return counts


def build_receipt(
    *,
    report_id: str,
    acquisition_receipt: Path,
    production_manifest: Path,
    canonical_manifest: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    publish_command = (
        "& 'docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/"
        "wave_1_manifest_publish_launcher.ps1' -Execute"
    )
    publish_command_sha256 = hashlib.sha256(publish_command.encode("utf-8")).hexdigest()

    receipt_valid, receipt_detail = validate_artifact(
        acquisition_receipt,
        WAVE1_ACQUISITION_RECEIPT_SCHEMA,
        validate_wave1_acquisition_receipt,
    )
    add_check(checks, "acquisition_receipt_valid", receipt_valid, receipt_detail)
    receipt_ready = False
    acquisition_transcript_present = False
    acquisition_transcript_valid = False
    acquisition_transcript_execute_succeeded = False
    acquisition_transcript_validation = "missing"
    acquisition_transcript_guarded_run_command_packet_ref = ""
    acquisition_transcript_acquisition_command_sha256 = ""
    acquisition_transcript_guarded_run_command_packet_sha256 = ""
    acquisition_transcript_stdout_sha256 = ""
    acquisition_transcript_stderr_sha256 = ""
    acquisition_transcript_vx_policy_valid = False
    acquisition_transcript_vx_inventory_metadata_only = False
    acquisition_transcript_vx_samples_in_training_splits: bool | None = None
    acquisition_transcript_vx_archive_download_guard_env = ""
    acquisition_transcript_vx_archive_download_guard_must_be_unset = False
    acquisition_receipt_expected_vx_policy_valid = False
    receipt: dict[str, Any] = {}
    if receipt_valid:
        receipt = load_json(acquisition_receipt)
        receipt_ready = bool(receipt.get("ready_for_manifest_publish"))
        receipt_vx_policy = receipt.get("vx_policy", {})
        acquisition_receipt_expected_vx_policy_valid = receipt_vx_policy == EXPECTED_VX_POLICY
        receipt_source_summary = receipt.get("source_status_summary", {})
        if isinstance(receipt_source_summary, dict):
            acquisition_transcript_present = bool(receipt_source_summary.get("acquisition_transcript_present"))
            acquisition_transcript_valid = bool(receipt_source_summary.get("acquisition_transcript_valid"))
            acquisition_transcript_execute_succeeded = bool(
                receipt_source_summary.get("acquisition_transcript_execute_succeeded")
            )
            acquisition_transcript_validation = str(receipt_source_summary.get("acquisition_transcript_validation", "missing"))
            acquisition_transcript_guarded_run_command_packet_ref = str(
                receipt_source_summary.get("acquisition_transcript_guarded_run_command_packet_ref", "")
            )
            acquisition_transcript_acquisition_command_sha256 = str(
                receipt_source_summary.get("acquisition_transcript_acquisition_command_sha256", "")
            )
            acquisition_transcript_guarded_run_command_packet_sha256 = str(
                receipt_source_summary.get("acquisition_transcript_guarded_run_command_packet_sha256", "")
            )
            acquisition_transcript_stdout_sha256 = str(receipt_source_summary.get("acquisition_transcript_stdout_sha256", ""))
            acquisition_transcript_stderr_sha256 = str(receipt_source_summary.get("acquisition_transcript_stderr_sha256", ""))
            acquisition_transcript_vx_policy_valid = bool(
                receipt_source_summary.get("acquisition_transcript_vx_policy_valid")
            )
            acquisition_transcript_vx_inventory_metadata_only = bool(
                receipt_source_summary.get("acquisition_transcript_vx_inventory_metadata_only")
            )
            raw_vx_samples_in_training = receipt_source_summary.get("acquisition_transcript_vx_samples_in_training_splits")
            acquisition_transcript_vx_samples_in_training_splits = (
                raw_vx_samples_in_training if isinstance(raw_vx_samples_in_training, bool) else None
            )
            acquisition_transcript_vx_archive_download_guard_env = str(
                receipt_source_summary.get("acquisition_transcript_vx_archive_download_guard_env", "")
            )
            acquisition_transcript_vx_archive_download_guard_must_be_unset = bool(
                receipt_source_summary.get("acquisition_transcript_vx_archive_download_guard_must_be_unset")
            )
        add_check(checks, "acquisition_receipt_ready_for_publish", receipt_ready, str(receipt.get("blockers", [])))
        if not receipt_ready:
            blockers.extend(str(blocker) for blocker in receipt.get("blockers", []))
    else:
        add_check(checks, "acquisition_receipt_ready_for_publish", False, "receipt invalid or missing")
        blockers.append("acquisition_receipt_invalid")
    add_check(
        checks,
        "acquisition_receipt_expected_vx_policy_metadata_only_boundary",
        acquisition_receipt_expected_vx_policy_valid,
        json.dumps(EXPECTED_VX_POLICY, sort_keys=True),
    )
    if receipt_valid and not acquisition_receipt_expected_vx_policy_valid:
        blockers.append("acquisition_receipt_expected_vx_policy_invalid")
    add_check(
        checks,
        "acquisition_transcript_valid_for_publish",
        acquisition_transcript_present and acquisition_transcript_valid,
        json.dumps(
            {
                "present": acquisition_transcript_present,
                "valid": acquisition_transcript_valid,
                "validation": acquisition_transcript_validation,
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "acquisition_transcript_execute_succeeded_for_publish",
        acquisition_transcript_execute_succeeded,
        json.dumps({"execute_succeeded": acquisition_transcript_execute_succeeded}, sort_keys=True),
    )
    add_check(
        checks,
        "acquisition_transcript_vx_policy_valid_for_publish",
        acquisition_transcript_vx_policy_valid,
        json.dumps(
            {
                "vx_archive_download_guard_env": acquisition_transcript_vx_archive_download_guard_env,
                "vx_archive_download_guard_must_be_unset": acquisition_transcript_vx_archive_download_guard_must_be_unset,
                "vx_inventory_metadata_only": acquisition_transcript_vx_inventory_metadata_only,
                "vx_samples_in_training_splits": acquisition_transcript_vx_samples_in_training_splits,
            },
            sort_keys=True,
        ),
    )
    if receipt_valid and not acquisition_transcript_vx_policy_valid:
        blockers.append("acquisition_transcript_vx_policy_invalid_for_publish")

    receipt_config = receipt.get("configuration", {}) if isinstance(receipt.get("configuration"), dict) else {}
    expected_production_manifest = production_manifest.expanduser().resolve()
    receipt_production_manifest = receipt_config.get("production_manifest")
    receipt_matches_production_manifest = bool(receipt_production_manifest) and (
        normalize_manifest_ref(receipt_production_manifest) == expected_production_manifest
    )
    add_check(
        checks,
        "acquisition_receipt_references_production_manifest",
        receipt_matches_production_manifest,
        f"receipt={receipt_production_manifest!s} expected={production_manifest}",
    )
    if receipt_valid and not receipt_matches_production_manifest:
        blockers.append("acquisition_receipt_production_manifest_mismatch")

    expected_canonical_manifest = canonical_manifest.expanduser().resolve()
    receipt_canonical_manifest = receipt_config.get("canonical_dataset_manifest")
    receipt_matches_canonical_manifest = bool(receipt_canonical_manifest) and (
        normalize_manifest_ref(receipt_canonical_manifest) == expected_canonical_manifest
    )
    add_check(
        checks,
        "acquisition_receipt_references_canonical_manifest",
        receipt_matches_canonical_manifest,
        f"receipt={receipt_canonical_manifest!s} expected={canonical_manifest}",
    )
    if receipt_valid and not receipt_matches_canonical_manifest:
        blockers.append("acquisition_receipt_canonical_manifest_mismatch")

    manifest_outside_repo = outside_repo(production_manifest)
    add_check(checks, "production_manifest_outside_repo", manifest_outside_repo, str(production_manifest))
    if not manifest_outside_repo:
        blockers.append("production_manifest_inside_repo")

    production_exists = production_manifest.exists()
    add_check(checks, "production_manifest_exists", production_exists, str(production_manifest))
    if not production_exists:
        blockers.append("missing_external_production_manifest")
    production_manifest_sha256 = file_sha256(production_manifest) if production_exists else ""
    add_check(
        checks,
        "production_manifest_sha256_recorded",
        bool(production_manifest_sha256),
        production_manifest_sha256 or "missing production manifest",
    )

    external: list[tuple[str, str, str]] = []
    production_shape_valid = False
    if production_exists:
        try:
            external = external_samples(load_json(production_manifest))
            production_shape_valid = bool(external)
            detail = f"{len(external)} samples"
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            detail = str(exc)
    else:
        detail = "missing production manifest"
    add_check(checks, "production_manifest_shape_valid", production_shape_valid, detail)
    if production_exists and not production_shape_valid:
        blockers.append("invalid_external_production_manifest")

    receipt_summary = receipt.get("summary", {}) if isinstance(receipt.get("summary"), dict) else {}
    receipt_source_summary = receipt.get("source_status_summary", {}) if isinstance(receipt.get("source_status_summary"), dict) else {}
    inherited_goal_snapshot = {
        "goal_complete": bool(receipt_source_summary.get("goal_complete", False)),
        "next_unproven_requirement_id": str(receipt_source_summary.get("next_unproven_requirement_id", "")),
    }
    receipt_sample_count = receipt_summary.get("sample_count")
    sample_count_matches_receipt = bool(external) and receipt_sample_count == len(external)
    add_check(
        checks,
        "production_manifest_sample_count_matches_acquisition_receipt",
        sample_count_matches_receipt,
        f"receipt={receipt_sample_count} production={len(external)}",
    )
    if receipt_valid and production_shape_valid and not sample_count_matches_receipt:
        blockers.append("acquisition_receipt_sample_count_mismatch")

    canonical_exists = canonical_manifest.exists()
    add_check(checks, "canonical_dataset_manifest_exists", canonical_exists, str(canonical_manifest))
    if not canonical_exists:
        blockers.append("missing_canonical_dataset_manifest")
    canonical_dataset_manifest_sha256 = file_sha256(canonical_manifest) if canonical_exists else ""
    add_check(
        checks,
        "canonical_dataset_manifest_sha256_recorded",
        bool(canonical_dataset_manifest_sha256),
        canonical_dataset_manifest_sha256 or "missing canonical manifest",
    )

    canonical_valid = False
    canonical: list[tuple[str, str, str, str]] = []
    canonical_manifest_data: dict[str, Any] = {}
    if canonical_exists:
        canonical_valid, canonical_detail = validate_artifact(canonical_manifest, DATASET_SCHEMA, validate_dataset_manifest)
        if canonical_valid:
            try:
                canonical_manifest_data = load_json(canonical_manifest)
                canonical = canonical_samples(canonical_manifest_data)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                canonical_valid = False
                canonical_detail = str(exc)
    else:
        canonical_detail = "missing canonical manifest"
    add_check(checks, "canonical_dataset_manifest_valid", canonical_valid, canonical_detail)
    if canonical_exists and not canonical_valid:
        blockers.append("invalid_canonical_dataset_manifest")

    canonical_storage = (
        canonical_manifest_data.get("storage", {}) if isinstance(canonical_manifest_data.get("storage"), dict) else {}
    )
    canonical_raw_samples_not_in_git = canonical_valid and canonical_storage.get("raw_samples_in_git") is False
    add_check(
        checks,
        "canonical_manifest_raw_samples_not_in_git",
        canonical_raw_samples_not_in_git,
        str(canonical_storage.get("raw_samples_in_git", "missing")),
    )
    if canonical_exists and canonical_valid and not canonical_raw_samples_not_in_git:
        blockers.append("canonical_manifest_raw_samples_in_git")

    canonical_raw_sample_storage_external = canonical_valid and str(
        canonical_storage.get("raw_sample_storage", "")
    ).startswith("external://")
    add_check(
        checks,
        "canonical_manifest_raw_sample_storage_external",
        canonical_raw_sample_storage_external,
        str(canonical_storage.get("raw_sample_storage", "missing")),
    )
    if canonical_exists and canonical_valid and not canonical_raw_sample_storage_external:
        blockers.append("canonical_manifest_raw_sample_storage_not_external")

    canonical_storage_safe = bool(canonical) and all(storage_ref.startswith("external://") for _, _, _, storage_ref in canonical)
    add_check(checks, "canonical_manifest_storage_refs_external", canonical_storage_safe, str(canonical_manifest))
    if canonical_exists and canonical_valid and not canonical_storage_safe:
        blockers.append("canonical_manifest_storage_refs_not_external")

    canonical_storage_layout_valid = bool(canonical) and all(
        storage_ref == f"external://tamandua-ml-production/{split}/{sha256}"
        for sha256, split, _, storage_ref in canonical
    )
    add_check(
        checks,
        "canonical_manifest_storage_refs_match_expected_layout",
        canonical_storage_layout_valid,
        str(canonical_manifest),
    )
    if canonical_exists and canonical_valid and not canonical_storage_layout_valid:
        blockers.append("canonical_manifest_storage_refs_layout_mismatch")

    external_set = {(sha, split) for sha, split, _ in external}
    canonical_set = {(sha, split) for sha, split, _, _ in canonical}
    sha_split_match = bool(external_set) and external_set == canonical_set
    add_check(
        checks,
        "canonical_manifest_matches_external_sha_splits",
        sha_split_match,
        f"external={len(external_set)} canonical={len(canonical_set)}",
    )
    if production_shape_valid and canonical_valid and not sha_split_match:
        blockers.append("canonical_manifest_does_not_match_external_sha_splits")

    external_label_set = set(external)
    canonical_label_set = {(sha, split, label) for sha, split, label, _ in canonical}
    labels_match = bool(external_label_set) and external_label_set == canonical_label_set
    add_check(
        checks,
        "canonical_manifest_matches_external_labels",
        labels_match,
        f"external={len(external_label_set)} canonical={len(canonical_label_set)}",
    )
    if production_shape_valid and canonical_valid and not labels_match:
        blockers.append("canonical_manifest_does_not_match_external_labels")

    external_counts = count_by_split(external)
    canonical_counts = count_by_split([(sha, split, label) for sha, split, label, _ in canonical])
    split_counts_match = bool(external) and external_counts == canonical_counts
    add_check(checks, "canonical_manifest_split_counts_match_external", split_counts_match, f"{external_counts} vs {canonical_counts}")
    if production_shape_valid and canonical_valid and not split_counts_match:
        blockers.append("canonical_manifest_split_counts_mismatch")

    unique_blockers = sorted(set(blockers))
    complete = not unique_blockers and all(check["passed"] is True for check in checks)
    if not receipt_ready:
        next_action = "Run guarded Wave 1 acquisition in the isolated lab, then rerun the acquisition receipt."
    elif not canonical_valid:
        next_action = (
            "Run the guarded Wave 1 manifest publish launcher with "
            "TAMANDUA_ML_DATA_ROOT and $env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'."
        )
    elif not complete:
        next_action = "Reconcile canonical manifest SHA/split/storage checks, then rerun this receipt."
    else:
        next_action = "Manifest publication is complete; rerun Wave 2 ML-1 readiness and Wave 1 closure gate."

    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "manifest_publish_complete": complete,
        "receipt_ready_for_publish": receipt_ready,
        "acquisition_transcript_present": acquisition_transcript_present,
        "acquisition_transcript_valid": acquisition_transcript_valid,
        "acquisition_transcript_validation": acquisition_transcript_validation,
        "acquisition_transcript_execute_succeeded": acquisition_transcript_execute_succeeded,
        "acquisition_transcript_guarded_run_command_packet_ref": acquisition_transcript_guarded_run_command_packet_ref,
        "acquisition_transcript_acquisition_command_sha256": acquisition_transcript_acquisition_command_sha256,
        "acquisition_transcript_guarded_run_command_packet_sha256": acquisition_transcript_guarded_run_command_packet_sha256,
        "acquisition_transcript_stdout_sha256": acquisition_transcript_stdout_sha256,
        "acquisition_transcript_stderr_sha256": acquisition_transcript_stderr_sha256,
        "acquisition_transcript_vx_policy_valid": acquisition_transcript_vx_policy_valid,
        "acquisition_transcript_vx_inventory_metadata_only": acquisition_transcript_vx_inventory_metadata_only,
        "acquisition_transcript_vx_samples_in_training_splits": acquisition_transcript_vx_samples_in_training_splits,
        "acquisition_transcript_vx_archive_download_guard_env": acquisition_transcript_vx_archive_download_guard_env,
        "acquisition_transcript_vx_archive_download_guard_must_be_unset": acquisition_transcript_vx_archive_download_guard_must_be_unset,
        "acquisition_receipt_expected_vx_policy_valid": acquisition_receipt_expected_vx_policy_valid,
        "expected_vx_inventory_ref": EXPECTED_VX_POLICY["vx_inventory_ref"],
        "expected_vx_inventory_metadata_only": EXPECTED_VX_POLICY["vx_inventory_metadata_only"],
        "expected_vx_samples_in_training_splits": EXPECTED_VX_POLICY["vx_samples_in_training_splits"],
        "expected_vx_archive_download_guard_env": EXPECTED_VX_POLICY["vx_archive_download_guard_env"],
        "expected_vx_archive_download_guard_must_be_unset": EXPECTED_VX_POLICY["vx_archive_download_guard_must_be_unset"],
        "production_manifest_exists": check_by_name["production_manifest_exists"]["passed"] is True,
        "production_manifest_shape_valid": production_shape_valid,
        "production_manifest_sha256": production_manifest_sha256,
        "canonical_dataset_manifest_exists": canonical_exists,
        "canonical_dataset_manifest_valid": canonical_valid,
        "canonical_dataset_manifest_sha256": canonical_dataset_manifest_sha256,
        "canonical_manifest_raw_samples_not_in_git": canonical_raw_samples_not_in_git,
        "canonical_manifest_raw_sample_storage_external": canonical_raw_sample_storage_external,
        "canonical_manifest_storage_refs_external": canonical_storage_safe,
        "canonical_manifest_storage_refs_match_expected_layout": canonical_storage_layout_valid,
        "external_sample_count": len(external),
        "canonical_sample_count": len(canonical),
        "external_split_counts": external_counts,
        "canonical_split_counts": canonical_counts,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "blocker_count": len(unique_blockers),
        "blockers": unique_blockers,
        **inherited_goal_snapshot,
        "next_required_action": next_action,
    }

    return {
        "api_version": "tamandua.io/ml-wave1-manifest-publish-receipt/v1",
        "kind": "MLWave1ManifestPublishReceipt",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-manifest-publish-receipt",
            "claim_boundary": (
                "No-execution manifest publish receipt only. It inspects existing artifacts and does not "
                "run acquisition, publish manifests, train models, run inference, or contact services."
            ),
        },
        "manifest_publish_complete": complete,
        "blockers": unique_blockers,
        "source_status_summary": source_status_summary,
        "vx_policy": dict(EXPECTED_VX_POLICY),
        "configuration": {
            "acquisition_receipt": str(acquisition_receipt),
            "production_manifest": str(production_manifest),
            "production_manifest_sha256": production_manifest_sha256,
            "canonical_dataset_manifest": str(canonical_manifest),
            "canonical_dataset_manifest_sha256": canonical_dataset_manifest_sha256,
            "publish_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
            "publish_command": publish_command,
            "publish_command_sha256": publish_command_sha256,
        },
        "summary": {
            "external_sample_count": len(external),
            "canonical_sample_count": len(canonical),
            "external_split_counts": external_counts,
            "canonical_split_counts": canonical_counts,
            "production_manifest_sha256": production_manifest_sha256,
            "canonical_dataset_manifest_sha256": canonical_dataset_manifest_sha256,
            "receipt_ready_for_publish": receipt_ready,
            "acquisition_transcript_present": acquisition_transcript_present,
            "acquisition_transcript_valid": acquisition_transcript_valid,
            "acquisition_transcript_execute_succeeded": acquisition_transcript_execute_succeeded,
            "acquisition_transcript_vx_policy_valid": acquisition_transcript_vx_policy_valid,
            "acquisition_transcript_vx_samples_in_training_splits": acquisition_transcript_vx_samples_in_training_splits,
            "acquisition_receipt_expected_vx_policy_valid": acquisition_receipt_expected_vx_policy_valid,
        },
        "checks": checks,
        "next_required_action": next_action,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Manifest Publish Receipt",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Manifest publish complete: `{report['manifest_publish_complete']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Source Status Summary",
        "",
    ]
    for key, value in report["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## VX Policy", ""])
    for key, value in report["vx_policy"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend([
        "",
        "## Blockers",
        "",
    ])
    lines.extend(f"- `{blocker}`" for blocker in report["blockers"]) if report["blockers"] else lines.append("- `none`")
    lines.extend(["", "## Next Required Action", "", report["next_required_action"], "", "## Summary", ""])
    for key, value in report["summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acquisition-receipt", type=Path, default=DEFAULT_ACQUISITION_RECEIPT)
    parser.add_argument("--production-manifest", type=Path, default=DEFAULT_PRODUCTION_MANIFEST)
    parser.add_argument("--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-manifest-publish-receipt.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_manifest_publish_receipt")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_receipt(
            report_id=args.report_id,
            acquisition_receipt=args.acquisition_receipt,
            production_manifest=args.production_manifest,
            canonical_manifest=args.canonical_manifest,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    state = "complete" if report["manifest_publish_complete"] else "blocked"
    print(f"ml_wave1_manifest_publish_receipt={state} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
