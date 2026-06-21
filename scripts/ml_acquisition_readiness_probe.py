#!/usr/bin/env python3
"""
No-execution readiness probe for the governed ML acquisition step.

The probe checks filesystem/env/artifact prerequisites only. It does not
download malware, collect goodware, train models, run inference, or contact
external services.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(TOOLS))

from validate_ml_contracts import (  # noqa: E402
    ContractError,
    validate_vx_underground_inventory,
    validate_wave1_acquisition_transcript,
)

DEFAULT_DATA_ROOT = Path(os.environ.get("TAMANDUA_ML_DATA_ROOT", ""))
DEFAULT_DRY_RUN = ROOT / "docs/benchmarks/runs/ml-prod-candidate-v1-acquisition-dry-run.json"
DEFAULT_VX_INVENTORY = ROOT / "docs/benchmarks/runs/ml-vx-inthewild-inventory.json"
DEFAULT_STATUS = ROOT / "docs/benchmarks/runs/20260604T-ml-execution-status.json"
DEFAULT_REAL_ACQUISITION_TRANSCRIPT = ROOT / "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"
DEFAULT_CANONICAL_DATASET_MANIFEST = ROOT / "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"
REAL_ACQUISITION_GUARD_ENV = "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
MANIFEST_PUBLISH_GUARD_ENV = "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
VX_ARCHIVE_DOWNLOAD_GUARD_ENV = "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
MALWAREBAZAAR_AUTH_KEY_ENV = "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
MIN_FREE_GIB = 50


def inside_repo(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    repo = ROOT.resolve()
    try:
        resolved.relative_to(repo)
        return True
    except ValueError:
        return False


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def transcript_contract_state(path: Path) -> dict[str, Any]:
    value = load_json(path)
    if value is None:
        return {
            "present": path.exists(),
            "valid": False,
            "validation": "missing" if not path.exists() else "failed",
            "returncode": None,
            "detail": str(path),
        }
    try:
        validate_wave1_acquisition_transcript(value, path)
        return {
            "present": True,
            "valid": True,
            "validation": "jsonschema+built-in",
            "returncode": value.get("returncode"),
            "detail": str(path),
        }
    except ContractError as exc:
        return {
            "present": True,
            "valid": False,
            "validation": "failed",
            "returncode": value.get("returncode"),
            "detail": str(exc),
        }


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str, **extra: Any) -> None:
    item = {"name": name, "passed": passed, "detail": detail}
    item.update(extra)
    checks.append(item)


def write_probe_file(directory: Path) -> bool:
    probe = directory / ".tamandua_ml_acquisition_probe"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
    except OSError:
        return False
    return True


def build_report(
    *,
    data_root: Path,
    dry_run_path: Path,
    vx_inventory_path: Path,
    status_path: Path,
    real_acquisition_transcript_path: Path = DEFAULT_REAL_ACQUISITION_TRANSCRIPT,
    canonical_dataset_manifest_path: Path = DEFAULT_CANONICAL_DATASET_MANIFEST,
    min_free_gib: int,
    report_id: str,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    data_root_present = bool(str(data_root))
    data_root_resolved = data_root.expanduser().resolve() if data_root_present else data_root
    production_dir = data_root_resolved / "production" if data_root_present else data_root / "production"
    raw_dir = data_root_resolved / "raw" if data_root_present else data_root / "raw"

    add_check(checks, "data_root_set", data_root_present, str(data_root))
    add_check(
        checks,
        "data_root_outside_repo",
        data_root_present and not inside_repo(data_root_resolved),
        str(data_root_resolved) if data_root_present else "missing",
    )

    production_writeable = data_root_present and write_probe_file(production_dir)
    raw_writeable = data_root_present and write_probe_file(raw_dir)
    add_check(checks, "production_dir_writeable", production_writeable, str(production_dir))
    add_check(checks, "raw_dir_writeable", raw_writeable, str(raw_dir))

    if data_root_present:
        usage = shutil.disk_usage(data_root_resolved if data_root_resolved.exists() else data_root_resolved.parent)
        free_gib = usage.free / (1024**3)
    else:
        free_gib = 0.0
    add_check(
        checks,
        "free_space_gib",
        free_gib >= min_free_gib,
        f"{free_gib:.2f} GiB free; required >= {min_free_gib} GiB",
        free_gib=round(free_gib, 2),
        min_free_gib=min_free_gib,
    )

    dry_run = load_json(dry_run_path)
    dry_run_vx_policy = dry_run.get("vx_policy") if isinstance(dry_run, dict) else None
    vx_policy = (
        dict(dry_run_vx_policy)
        if isinstance(dry_run_vx_policy, dict)
        else {
            "vx_inventory_ref": str(vx_inventory_path),
            "vx_inventory_metadata_only": True,
            "vx_samples_in_training_splits": False,
            "vx_archive_download_guard_env": VX_ARCHIVE_DOWNLOAD_GUARD_ENV,
            "vx_archive_download_guard_must_be_unset": True,
            "operator_note": (
                "Wave 1 readiness keeps VX inventory metadata-only. VX archive downloads require a separate "
                "approved run and must not be enabled here."
            ),
        }
    )
    add_check(
        checks,
        "acquisition_dry_run_exists",
        dry_run is not None,
        str(dry_run_path),
    )
    if dry_run is not None:
        add_check(
            checks,
            "dry_run_contract_shape_valid",
            dry_run.get("api_version") == "tamandua.io/ml-production-acquisition-dry-run/v1"
            and dry_run.get("kind") == "MLProductionAcquisitionDryRun"
            and dry_run.get("configuration", {}).get("vx_inventory") is not None,
            "dry-run api/kind present and VX inventory configured",
        )
        configured_output = Path(str(dry_run.get("configuration", {}).get("output_dir", ""))).expanduser()
        add_check(
            checks,
            "dry_run_output_matches_data_root",
            configured_output.resolve() == production_dir.resolve(),
            f"dry_run={configured_output}; expected={production_dir}",
        )
        add_check(
            checks,
            "dry_run_safety_no_downloads",
            dry_run.get("safety_gates", {}).get("downloads_raw_malware") is False,
            "dry-run must not claim raw malware downloads",
        )
        add_check(
            checks,
            "dry_run_vx_policy_metadata_only_boundary",
            isinstance(dry_run_vx_policy, dict)
            and dry_run_vx_policy.get("vx_archive_download_guard_env") == VX_ARCHIVE_DOWNLOAD_GUARD_ENV
            and dry_run_vx_policy.get("vx_archive_download_guard_must_be_unset") is True
            and dry_run_vx_policy.get("vx_inventory_metadata_only") is True
            and dry_run_vx_policy.get("vx_samples_in_training_splits") is False,
            json.dumps(dry_run_vx_policy or {}, sort_keys=True),
        )

    vx_inventory = load_json(vx_inventory_path)
    archives = vx_inventory.get("archives", []) if vx_inventory else []
    add_check(
        checks,
        "vx_inventory_metadata_present",
        vx_inventory is not None and isinstance(archives, list) and len(archives) > 0,
        f"{vx_inventory_path}; archives={len(archives) if isinstance(archives, list) else 'invalid'}",
    )
    if vx_inventory is not None:
        vx_contract_detail = "VX inventory contract is valid"
        vx_contract_valid = False
        try:
            validate_vx_underground_inventory(vx_inventory, vx_inventory_path)
            vx_contract_valid = True
        except ContractError as exc:
            vx_contract_detail = str(exc)
        add_check(
            checks,
            "vx_inventory_contract_shape_valid",
            vx_contract_valid,
            vx_contract_detail,
        )

    status = load_json(status_path)
    first_action = (status.get("next_actions") or [{}])[0] if status else {}
    add_check(
        checks,
        "status_next_action_is_acquisition",
        first_action.get("package_id") == "ml_data_governed_acquisition",
        str(first_action.get("package_id", "missing")),
    )

    manifest_path = production_dir / "manifest.json"
    add_check(
        checks,
        "production_manifest_absent_before_real_run",
        not manifest_path.exists(),
        str(manifest_path),
    )
    add_check(
        checks,
        "acquisition_guard_absent_before_real_run",
        not bool(os.environ.get(REAL_ACQUISITION_GUARD_ENV)),
        REAL_ACQUISITION_GUARD_ENV,
    )
    add_check(
        checks,
        "manifest_publish_guard_absent_before_real_run",
        not bool(os.environ.get(MANIFEST_PUBLISH_GUARD_ENV)),
        MANIFEST_PUBLISH_GUARD_ENV,
    )
    add_check(
        checks,
        "malware_bazaar_auth_key_present",
        bool(os.environ.get(MALWAREBAZAAR_AUTH_KEY_ENV)),
        f"{MALWAREBAZAAR_AUTH_KEY_ENV}=<redacted-present-or-absent>",
    )
    transcript_state = transcript_contract_state(real_acquisition_transcript_path)
    canonical_manifest_absent = not canonical_dataset_manifest_path.exists()
    production_manifest_absent = not manifest_path.exists()
    transcript_retry_clear = (
        bool(transcript_state["present"])
        and transcript_state["valid"] is False
        and canonical_manifest_absent
        and production_manifest_absent
    )
    add_check(
        checks,
        "real_acquisition_transcript_absent_before_real_run",
        not real_acquisition_transcript_path.exists() or transcript_retry_clear,
        str(real_acquisition_transcript_path),
        present=bool(transcript_state["present"]),
        contract_validation=str(transcript_state["validation"]),
        contract_valid=bool(transcript_state["valid"]),
        returncode=transcript_state["returncode"],
        retry_clear=transcript_retry_clear,
        retry_clear_detail=(
            "present transcript is contract-invalid and no canonical dataset manifest or production manifest exists"
            if transcript_retry_clear
            else str(transcript_state["detail"])
        ),
    )
    add_check(
        checks,
        "canonical_dataset_manifest_absent_before_real_run",
        not canonical_dataset_manifest_path.exists(),
        str(canonical_dataset_manifest_path),
    )

    passed = all(check["passed"] for check in checks)
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "data_root_set": check_by_name["data_root_set"]["passed"] is True,
        "data_root_outside_repo": check_by_name["data_root_outside_repo"]["passed"] is True,
        "production_dir_writeable": check_by_name["production_dir_writeable"]["passed"] is True,
        "raw_dir_writeable": check_by_name["raw_dir_writeable"]["passed"] is True,
        "free_space_gib": check_by_name["free_space_gib"].get("free_gib", 0.0),
        "min_free_gib": min_free_gib,
        "free_space_meets_minimum": check_by_name["free_space_gib"]["passed"] is True,
        "acquisition_dry_run_exists": check_by_name["acquisition_dry_run_exists"]["passed"] is True,
        "dry_run_contract_shape_valid": check_by_name.get("dry_run_contract_shape_valid", {}).get("passed") is True,
        "dry_run_output_matches_data_root": check_by_name.get("dry_run_output_matches_data_root", {}).get("passed") is True,
        "dry_run_safety_no_downloads": check_by_name.get("dry_run_safety_no_downloads", {}).get("passed") is True,
        "dry_run_vx_policy_metadata_only_boundary": (
            check_by_name.get("dry_run_vx_policy_metadata_only_boundary", {}).get("passed") is True
        ),
        "vx_inventory_ref": str(vx_policy.get("vx_inventory_ref", "")),
        "vx_inventory_metadata_only": bool(vx_policy.get("vx_inventory_metadata_only")),
        "vx_samples_in_training_splits": bool(vx_policy.get("vx_samples_in_training_splits")),
        "vx_archive_download_guard_env": str(vx_policy.get("vx_archive_download_guard_env", "")),
        "vx_archive_download_guard_must_be_unset": bool(vx_policy.get("vx_archive_download_guard_must_be_unset")),
        "vx_inventory_metadata_present": check_by_name["vx_inventory_metadata_present"]["passed"] is True,
        "vx_inventory_contract_shape_valid": check_by_name.get("vx_inventory_contract_shape_valid", {}).get("passed") is True,
        "status_next_action_is_acquisition": check_by_name["status_next_action_is_acquisition"]["passed"] is True,
        "production_manifest_absent_before_real_run": check_by_name["production_manifest_absent_before_real_run"]["passed"] is True,
        "acquisition_guard_absent_before_real_run": check_by_name["acquisition_guard_absent_before_real_run"]["passed"] is True,
        "manifest_publish_guard_absent_before_real_run": check_by_name["manifest_publish_guard_absent_before_real_run"]["passed"] is True,
        "malware_bazaar_auth_key_env": MALWAREBAZAAR_AUTH_KEY_ENV,
        "malware_bazaar_auth_key_present": check_by_name["malware_bazaar_auth_key_present"]["passed"] is True,
        "real_acquisition_transcript_absent_before_real_run": (
            check_by_name["real_acquisition_transcript_absent_before_real_run"]["passed"] is True
        ),
        "canonical_dataset_manifest_absent_before_real_run": (
            check_by_name["canonical_dataset_manifest_absent_before_real_run"]["passed"] is True
        ),
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "passed": passed,
    }
    return {
        "api_version": "tamandua.io/ml-acquisition-readiness/v1",
        "kind": "MLAcquisitionReadinessProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-acquisition-readiness-probe",
            "claim_boundary": (
                "No-execution acquisition readiness only. Does not download malware, collect goodware, "
                "train models, run inference, or contact external services."
            ),
        },
        "source_status_summary": source_status_summary,
        "vx_policy": vx_policy,
        "configuration": {
            "data_root": str(data_root),
            "production_dir": str(production_dir),
            "raw_dir": str(raw_dir),
            "dry_run_ref": str(dry_run_path),
            "vx_inventory_ref": str(vx_inventory_path),
            "execution_status_ref": str(status_path),
            "real_acquisition_guard_env": REAL_ACQUISITION_GUARD_ENV,
            "manifest_publish_guard_env": MANIFEST_PUBLISH_GUARD_ENV,
            "malware_bazaar_auth_key_env": MALWAREBAZAAR_AUTH_KEY_ENV,
            "real_acquisition_transcript": str(real_acquisition_transcript_path),
            "canonical_dataset_manifest": str(canonical_dataset_manifest_path),
            "min_free_gib": min_free_gib,
        },
        "passed": passed,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Acquisition Readiness Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Passed: `{report['passed']}`",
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
    lines.extend([
        "",
        "## VX Policy",
        "",
    ])
    for key, value in report["vx_policy"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend([
        "",
        "## Checks",
        "",
    ])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--dry-run", type=Path, default=DEFAULT_DRY_RUN)
    parser.add_argument("--vx-inventory", type=Path, default=DEFAULT_VX_INVENTORY)
    parser.add_argument("--status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--real-acquisition-transcript", type=Path, default=DEFAULT_REAL_ACQUISITION_TRANSCRIPT)
    parser.add_argument("--canonical-dataset-manifest", type=Path, default=DEFAULT_CANONICAL_DATASET_MANIFEST)
    parser.add_argument("--min-free-gib", type=int, default=MIN_FREE_GIB)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--report-id", default="ml_acquisition_readiness")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        data_root=args.data_root,
        dry_run_path=args.dry_run,
        vx_inventory_path=args.vx_inventory,
        status_path=args.status,
        real_acquisition_transcript_path=args.real_acquisition_transcript,
        canonical_dataset_manifest_path=args.canonical_dataset_manifest,
        min_free_gib=args.min_free_gib,
        report_id=args.report_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
