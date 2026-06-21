#!/usr/bin/env python3
"""
Inspect the Wave 1 acquisition result without publishing or training.

This receipt validates the Wave 1 execution packet and checks whether the
external production manifest exists and is structurally usable for sanitized
manifest publication. It does not run acquisition, publish manifests, train
models, run inference, or contact live services.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    ACQUISITION_READINESS_SCHEMA,
    WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA,
    WAVE1_EXECUTION_PACKET_SCHEMA,
    WAVE1_LAB_RUN_INTAKE_SCHEMA,
    ContractError,
    validate_contract,
    validate_acquisition_readiness,
    validate_wave1_acquisition_transcript,
    validate_wave1_execution_packet,
    validate_wave1_lab_run_intake,
)


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_PACKET = DEFAULT_RUNS / "20260604T-ml-wave1-execution-packet.json"
DEFAULT_READINESS = DEFAULT_RUNS / "20260604T-ml-acquisition-readiness.json"
DEFAULT_LAB_RUN_INTAKE = DEFAULT_RUNS / "20260604T-ml-wave1-lab-run-intake.json"
DEFAULT_TRANSCRIPT = DEFAULT_RUNS / "20260604T-ml-wave1-real-acquisition-transcript.json"
SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")
TRAINING_SPLITS = ("train", "validation", "test")
GOODWARE_LABELS = {"goodware", "benign"}
VX_SOURCE_TOKENS = {"vx", "vxug", "vx_underground", "vx-underground", "inthewild", "in_the_wild"}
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


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def inside_repo(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def canonical_split_name(split_name: str) -> str:
    return "validation" if split_name == "val" else split_name


def validate_external_manifest_shape(manifest: dict[str, Any]) -> tuple[bool, list[str], dict[str, int]]:
    blockers: list[str] = []
    splits = manifest.get("splits")
    counts = {"train": 0, "val": 0, "validation": 0, "test": 0}
    if not isinstance(splits, dict):
        return False, ["production_manifest_missing_splits"], counts
    for split_name in ["train", "test"]:
        entries = splits.get(split_name)
        if not isinstance(entries, list) or not entries:
            blockers.append(f"production_manifest_missing_split:{split_name}")
        else:
            counts[split_name] = len(entries)
    val_entries = splits.get("val", splits.get("validation"))
    if not isinstance(val_entries, list) or not val_entries:
        blockers.append("production_manifest_missing_split:val")
    else:
        counts["val"] = len(val_entries)

    sample_blockers = 0
    labels: set[str] = set()
    labels_by_split: dict[str, set[str]] = {}
    seen_hashes: dict[str, str] = {}
    for split_name, entries in splits.items():
        if not isinstance(entries, list):
            continue
        canonical_split = canonical_split_name(str(split_name))
        labels_by_split.setdefault(canonical_split, set())
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                sample_blockers += 1
                if sample_blockers <= 3:
                    blockers.append(f"invalid_sample:{split_name}[{index}]")
                continue
            sha256 = str(entry.get("sha256", "")).lower()
            if not SHA256_RE.fullmatch(sha256):
                sample_blockers += 1
                if sample_blockers <= 3:
                    blockers.append(f"invalid_sha256:{split_name}[{index}]")
            elif sha256 in seen_hashes:
                blockers.append(f"duplicate_sha256:{split_name}[{index}]:{seen_hashes[sha256]}")
            else:
                seen_hashes[sha256] = f"{split_name}[{index}]"
            label = str(entry.get("label", "")).lower()
            if label not in {"malware", "goodware", "benign"}:
                blockers.append(f"production_manifest_unresolved_label:{split_name}[{index}]")
            labels.add(label)
            labels_by_split[canonical_split].add(label)
            source_text = " ".join(
                str(entry.get(field, "")).lower()
                for field in ("source", "source_id", "source_type", "provider", "dataset")
            )
            if any(token in source_text for token in VX_SOURCE_TOKENS):
                blockers.append(f"production_manifest_training_split_uses_vx_source:{split_name}[{index}]")
    for split_name in TRAINING_SPLITS:
        split_labels = labels_by_split.get(split_name, set())
        if "malware" not in split_labels:
            blockers.append(f"production_manifest_split_missing_malware_label:{split_name}")
        if not (GOODWARE_LABELS & split_labels):
            blockers.append(f"production_manifest_split_missing_goodware_label:{split_name}")
    if sample_blockers > 3:
        blockers.append(f"production_manifest_invalid_sample_entries:{sample_blockers}")
    if "malware" not in labels:
        blockers.append("production_manifest_missing_malware_label")
    if not (GOODWARE_LABELS & labels):
        blockers.append("production_manifest_missing_goodware_label")
    return not blockers, blockers, counts


def build_receipt(
    *,
    report_id: str,
    execution_packet_path: Path,
    acquisition_readiness_path: Path,
    lab_run_intake_path: Path,
    acquisition_transcript_path: Path,
) -> dict[str, Any]:
    packet_mode = validate_contract(execution_packet_path, WAVE1_EXECUTION_PACKET_SCHEMA, validate_wave1_execution_packet)
    readiness_mode = validate_contract(acquisition_readiness_path, ACQUISITION_READINESS_SCHEMA, validate_acquisition_readiness)
    intake_mode = validate_contract(lab_run_intake_path, WAVE1_LAB_RUN_INTAKE_SCHEMA, validate_wave1_lab_run_intake)
    packet = load_json(execution_packet_path)
    readiness = load_json(acquisition_readiness_path)
    intake = load_json(lab_run_intake_path)
    intake_summary = intake.get("source", {}).get("source_status_summary", {})
    inherited_goal_snapshot = {
        "goal_complete": bool(intake_summary.get("goal_complete", False)),
        "next_unproven_requirement_id": str(intake_summary.get("next_unproven_requirement_id", "")),
    }
    production_manifest = Path(packet["configuration"]["production_manifest"])
    canonical_manifest = Path(packet["configuration"]["canonical_dataset_manifest"])
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    split_counts = {"train": 0, "val": 0, "validation": 0, "test": 0}
    sample_count = 0
    transcript_present = acquisition_transcript_path.exists()
    transcript_valid = False
    transcript_mode = "missing"
    transcript_returncode: int | None = None
    transcript_execute_succeeded = False
    transcript_guarded_packet_ref = ""
    transcript_acquisition_command_sha256 = ""
    transcript_guarded_packet_sha256 = ""
    transcript_stdout_sha256 = ""
    transcript_stderr_sha256 = ""
    transcript_vx_policy_valid = False
    transcript_vx_inventory_metadata_only = False
    transcript_vx_samples_in_training_splits: bool | None = None
    transcript_vx_archive_download_guard_env = ""
    transcript_vx_archive_download_guard_must_be_unset = False

    add_check(checks, "execution_packet_valid", True, f"{execution_packet_path} ({packet_mode})")
    add_check(
        checks,
        "expected_vx_policy_metadata_only_boundary",
        True,
        json.dumps(EXPECTED_VX_POLICY, sort_keys=True),
    )
    readiness_passed = readiness.get("passed") is True
    add_check(checks, "acquisition_readiness_valid", readiness_passed, f"{acquisition_readiness_path} ({readiness_mode})")
    if not readiness_passed:
        blockers.append("acquisition_readiness_not_passed")
    intake_ready = intake.get("ready_for_post_acquisition_refresh") is True
    add_check(
        checks,
        "lab_run_intake_ready_for_post_acquisition_refresh",
        intake_ready,
        f"{lab_run_intake_path} ({intake_mode})",
    )
    if not intake_ready:
        blockers.append("lab_run_intake_not_ready_for_post_acquisition_refresh")
    add_check(checks, "acquisition_transcript_present", transcript_present, str(acquisition_transcript_path))
    if transcript_present:
        try:
            transcript_mode = validate_contract(
                acquisition_transcript_path,
                WAVE1_ACQUISITION_TRANSCRIPT_SCHEMA,
                validate_wave1_acquisition_transcript,
            )
            transcript = load_json(acquisition_transcript_path)
            transcript_valid = transcript_mode in {"jsonschema+built-in", "built-in"}
            transcript_returncode = int(transcript["returncode"])
            transcript_execute_succeeded = transcript_returncode == 0
            transcript_guarded_packet_ref = str(transcript["guarded_run_command_packet_ref"])
            transcript_acquisition_command_sha256 = str(transcript["acquisition_command_sha256"])
            transcript_guarded_packet_sha256 = str(transcript["guarded_run_command_packet_sha256"])
            transcript_stdout_sha256 = str(transcript["stdout_sha256"])
            transcript_stderr_sha256 = str(transcript["stderr_sha256"])
            vx_policy = transcript.get("vx_policy", {})
            if isinstance(vx_policy, dict):
                transcript_vx_inventory_metadata_only = vx_policy.get("vx_inventory_metadata_only") is True
                raw_vx_samples_in_training = vx_policy.get("vx_samples_in_training_splits")
                transcript_vx_samples_in_training_splits = (
                    raw_vx_samples_in_training if isinstance(raw_vx_samples_in_training, bool) else None
                )
                transcript_vx_archive_download_guard_env = str(vx_policy.get("vx_archive_download_guard_env", ""))
                transcript_vx_archive_download_guard_must_be_unset = (
                    vx_policy.get("vx_archive_download_guard_must_be_unset") is True
                )
                transcript_vx_policy_valid = (
                    transcript_vx_inventory_metadata_only
                    and transcript_vx_samples_in_training_splits is False
                    and transcript_vx_archive_download_guard_env == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
                    and transcript_vx_archive_download_guard_must_be_unset
                )
        except (ContractError, OSError, ValueError, json.JSONDecodeError) as exc:
            transcript_mode = "failed"
            add_check(checks, "acquisition_transcript_valid", False, str(exc))
            blockers.append("wave1_acquisition_transcript_invalid")
        else:
            add_check(checks, "acquisition_transcript_valid", transcript_valid, f"{acquisition_transcript_path} ({transcript_mode})")
            if not transcript_valid:
                blockers.append("wave1_acquisition_transcript_invalid")
    else:
        blockers.append("missing_wave1_acquisition_transcript")
        add_check(checks, "acquisition_transcript_valid", False, "transcript absent")
    add_check(
        checks,
        "acquisition_transcript_execute_succeeded",
        transcript_execute_succeeded,
        json.dumps({"returncode": transcript_returncode}, sort_keys=True),
    )
    add_check(
        checks,
        "acquisition_transcript_vx_policy_valid",
        transcript_vx_policy_valid,
        json.dumps(
            {
                "vx_archive_download_guard_env": transcript_vx_archive_download_guard_env,
                "vx_archive_download_guard_must_be_unset": transcript_vx_archive_download_guard_must_be_unset,
                "vx_inventory_metadata_only": transcript_vx_inventory_metadata_only,
                "vx_samples_in_training_splits": transcript_vx_samples_in_training_splits,
            },
            sort_keys=True,
        ),
    )
    if transcript_present and transcript_valid and not transcript_vx_policy_valid:
        blockers.append("wave1_acquisition_transcript_vx_policy_invalid")
    if transcript_present and transcript_valid and not transcript_execute_succeeded:
        blockers.append("wave1_acquisition_transcript_execute_failed")
    outside_repo = not inside_repo(production_manifest)
    add_check(checks, "production_manifest_outside_repo", outside_repo, str(production_manifest))
    if not outside_repo:
        blockers.append("production_manifest_inside_repo")
    exists = production_manifest.exists()
    add_check(checks, "production_manifest_exists", exists, str(production_manifest))
    if not exists:
        blockers.append("missing_external_production_manifest")
    canonical_absent = not canonical_manifest.exists()
    add_check(checks, "canonical_dataset_manifest_absent_before_publish", canonical_absent, str(canonical_manifest))
    if not canonical_absent:
        blockers.append("canonical_dataset_manifest_already_exists")

    if exists:
        try:
            manifest = load_json(production_manifest)
            shape_ok, shape_blockers, split_counts = validate_external_manifest_shape(manifest)
            sample_count = sum(split_counts.values())
            add_check(checks, "production_manifest_shape_valid", shape_ok, ",".join(shape_blockers) or "ok")
            blockers.extend(shape_blockers)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            add_check(checks, "production_manifest_shape_valid", False, str(exc))
            blockers.append("production_manifest_unreadable")
    else:
        add_check(checks, "production_manifest_shape_valid", False, "manifest absent")

    ready = not blockers
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "wave1_execution_packet_validated": packet_mode in {"jsonschema+built-in", "built-in"},
        "acquisition_readiness_validated": readiness_mode in {"jsonschema+built-in", "built-in"},
        "wave1_lab_run_intake_validated": intake_mode in {"jsonschema+built-in", "built-in"},
        "acquisition_readiness_passed": readiness_passed,
        "lab_run_intake_ready_for_post_acquisition_refresh": intake_ready,
        "acquisition_transcript_present": transcript_present,
        "acquisition_transcript_valid": transcript_valid,
        "acquisition_transcript_validation": transcript_mode,
        "acquisition_transcript_execute_returncode": transcript_returncode,
        "acquisition_transcript_execute_succeeded": transcript_execute_succeeded,
        "acquisition_transcript_guarded_run_command_packet_ref": transcript_guarded_packet_ref,
        "acquisition_transcript_acquisition_command_sha256": transcript_acquisition_command_sha256,
        "acquisition_transcript_guarded_run_command_packet_sha256": transcript_guarded_packet_sha256,
        "acquisition_transcript_stdout_sha256": transcript_stdout_sha256,
        "acquisition_transcript_stderr_sha256": transcript_stderr_sha256,
        "acquisition_transcript_vx_policy_valid": transcript_vx_policy_valid,
        "acquisition_transcript_vx_inventory_metadata_only": transcript_vx_inventory_metadata_only,
        "acquisition_transcript_vx_samples_in_training_splits": transcript_vx_samples_in_training_splits,
        "acquisition_transcript_vx_archive_download_guard_env": transcript_vx_archive_download_guard_env,
        "acquisition_transcript_vx_archive_download_guard_must_be_unset": transcript_vx_archive_download_guard_must_be_unset,
        "expected_vx_inventory_ref": EXPECTED_VX_POLICY["vx_inventory_ref"],
        "expected_vx_inventory_metadata_only": EXPECTED_VX_POLICY["vx_inventory_metadata_only"],
        "expected_vx_samples_in_training_splits": EXPECTED_VX_POLICY["vx_samples_in_training_splits"],
        "expected_vx_archive_download_guard_env": EXPECTED_VX_POLICY["vx_archive_download_guard_env"],
        "expected_vx_archive_download_guard_must_be_unset": EXPECTED_VX_POLICY["vx_archive_download_guard_must_be_unset"],
        "production_manifest_outside_repo": check_by_name["production_manifest_outside_repo"]["passed"] is True,
        "production_manifest_exists": exists,
        "canonical_dataset_manifest_absent_before_publish": canonical_absent,
        "production_manifest_shape_valid": check_by_name["production_manifest_shape_valid"]["passed"] is True,
        "sample_count": sample_count,
        "train": split_counts["train"],
        "validation": split_counts["val"] or split_counts["validation"],
        "test": split_counts["test"],
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "blocker_count": len(set(blockers)),
        "blockers": sorted(set(blockers)),
        **inherited_goal_snapshot,
        "ready_for_manifest_publish": ready,
    }
    return {
        "api_version": "tamandua.io/ml-wave1-acquisition-receipt/v1",
        "kind": "MLWave1AcquisitionReceipt",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-acquisition-receipt",
            "claim_boundary": (
                "No-execution Wave 1 acquisition receipt only. It inspects external manifest state "
                "and does not run acquisition, publish manifests, train models, run inference, or contact services."
            ),
        },
        "source_status_summary": source_status_summary,
        "vx_policy": dict(EXPECTED_VX_POLICY),
        "source": {
            "wave1_execution_packet": str(execution_packet_path),
            "wave1_execution_packet_validation": packet_mode,
            "acquisition_readiness": str(acquisition_readiness_path),
            "acquisition_readiness_validation": readiness_mode,
            "wave1_lab_run_intake": str(lab_run_intake_path),
            "wave1_lab_run_intake_validation": intake_mode,
            "wave1_acquisition_transcript": str(acquisition_transcript_path),
            "wave1_acquisition_transcript_validation": transcript_mode,
        },
        "ready_for_manifest_publish": ready,
        "blockers": sorted(set(blockers)),
        "configuration": {
            "production_manifest": str(production_manifest),
            "canonical_dataset_manifest": str(canonical_manifest),
            "publish_command": packet["commands"]["post_acquisition_publish"]["command"],
            "publish_guard_env": "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
        },
        "summary": {
            "sample_count": sample_count,
            "train": split_counts["train"],
            "validation": split_counts["val"] or split_counts["validation"],
            "test": split_counts["test"],
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Acquisition Receipt",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Ready for manifest publish: `{report['ready_for_manifest_publish']}`",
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
    lines.extend(["", "## Summary", ""])
    for key, value in report["summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--acquisition-readiness", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--wave1-lab-run-intake", type=Path, default=DEFAULT_LAB_RUN_INTAKE)
    parser.add_argument("--wave1-acquisition-transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-acquisition-receipt.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_acquisition_receipt")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = build_receipt(
            report_id=args.report_id,
            execution_packet_path=args.execution_packet,
            acquisition_readiness_path=args.acquisition_readiness,
            lab_run_intake_path=args.wave1_lab_run_intake,
            acquisition_transcript_path=args.wave1_acquisition_transcript,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_wave1_acquisition_receipt={'ready' if report['ready_for_manifest_publish'] else 'blocked'} json={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
