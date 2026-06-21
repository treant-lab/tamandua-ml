#!/usr/bin/env python3
"""
Summarize the Wave 1 governed acquisition go/no-go state.

This probe consolidates existing no-execution evidence. It does not download
malware, collect goodware, publish the canonical dataset manifest, train models,
run inference, or contact live services.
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
    validate_acquisition_dry_run,
    validate_acquisition_readiness,
    validate_dataset_manifest_publish_probe,
    validate_execution_status,
    validate_manifest_publish_transition,
)
from ml_goal_snapshot import goal_snapshot  # noqa: E402


DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_HANDOFF = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff"
DEFAULT_CANONICAL_MANIFEST = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
VX_POLICY = {
    "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
    "vx_archive_download_guard_present": False,
    "vx_download_authorized_by_go_no_go": False,
    "vx_inventory_metadata_only": True,
    "vx_samples_allowed_in_training_splits": False,
    "vx_guard_must_remain_unset_for_wave1_acquisition": True,
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def validate_ref(path: Path, validator: Any) -> tuple[bool, str]:
    try:
        validator(load_json(path), path)
    except Exception as exc:
        return False, str(exc)
    return True, str(path)


def build_report(
    *,
    report_id: str,
    readiness_path: Path,
    dry_run_path: Path,
    status_path: Path,
    transition_path: Path,
    publish_probe_path: Path,
    handoff_dir: Path,
    canonical_manifest: Path,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    readiness_ok, readiness_detail = validate_ref(readiness_path, validate_acquisition_readiness)
    add_check(checks, "acquisition_readiness_valid", readiness_ok, readiness_detail)

    dry_run_ok, dry_run_detail = validate_ref(dry_run_path, validate_acquisition_dry_run)
    add_check(checks, "acquisition_dry_run_valid", dry_run_ok, dry_run_detail)

    status_ok, status_detail = validate_ref(status_path, validate_execution_status)
    add_check(checks, "execution_status_valid", status_ok, status_detail)

    transition_ok, transition_detail = validate_ref(transition_path, validate_manifest_publish_transition)
    add_check(checks, "manifest_publish_transition_valid", transition_ok, transition_detail)

    publish_probe_ok, publish_probe_detail = validate_ref(publish_probe_path, validate_dataset_manifest_publish_probe)
    add_check(checks, "dataset_manifest_publish_probe_valid", publish_probe_ok, publish_probe_detail)

    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    add_check(checks, "wave1_real_acquisition_launcher_exists", launcher.exists(), str(launcher))

    canonical_absent = not canonical_manifest.exists()
    add_check(checks, "canonical_dataset_manifest_absent", canonical_absent, str(canonical_manifest))

    status = load_json(status_path) if status_ok else {}
    first_action = (status.get("next_actions") or [{}])[0]
    add_check(
        checks,
        "next_action_is_guarded_acquisition",
        first_action.get("action_type") == "launch_package"
        and first_action.get("package_id") == "ml_data_governed_acquisition"
        and first_action.get("execute_guard_env") == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        json.dumps(first_action, sort_keys=True),
    )
    add_check(
        checks,
        "vx_policy_metadata_only_boundary",
        VX_POLICY["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
        and VX_POLICY["vx_archive_download_guard_present"] is False
        and VX_POLICY["vx_download_authorized_by_go_no_go"] is False
        and VX_POLICY["vx_inventory_metadata_only"] is True
        and VX_POLICY["vx_samples_allowed_in_training_splits"] is False
        and VX_POLICY["vx_guard_must_remain_unset_for_wave1_acquisition"] is True,
        json.dumps(VX_POLICY, sort_keys=True),
    )

    go_for_guarded_real_acquisition = all(
        check["passed"]
        for check in checks
        if check["name"]
        in {
            "acquisition_readiness_valid",
            "acquisition_dry_run_valid",
            "execution_status_valid",
            "manifest_publish_transition_valid",
            "dataset_manifest_publish_probe_valid",
            "wave1_real_acquisition_launcher_exists",
            "canonical_dataset_manifest_absent",
            "next_action_is_guarded_acquisition",
            "vx_policy_metadata_only_boundary",
        }
    )
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        **goal_snapshot(),
        "acquisition_readiness_valid": check_by_name["acquisition_readiness_valid"]["passed"] is True,
        "acquisition_dry_run_valid": check_by_name["acquisition_dry_run_valid"]["passed"] is True,
        "execution_status_valid": check_by_name["execution_status_valid"]["passed"] is True,
        "manifest_publish_transition_valid": check_by_name["manifest_publish_transition_valid"]["passed"] is True,
        "dataset_manifest_publish_probe_valid": check_by_name["dataset_manifest_publish_probe_valid"]["passed"] is True,
        "wave1_real_acquisition_launcher_exists": check_by_name["wave1_real_acquisition_launcher_exists"]["passed"] is True,
        "canonical_dataset_manifest_absent": check_by_name["canonical_dataset_manifest_absent"]["passed"] is True,
        "next_action_is_guarded_acquisition": check_by_name["next_action_is_guarded_acquisition"]["passed"] is True,
        "vx_policy_metadata_only_boundary": check_by_name["vx_policy_metadata_only_boundary"]["passed"] is True,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "go_for_guarded_real_acquisition": go_for_guarded_real_acquisition,
        "ml1_blocked_until_canonical_manifest": canonical_absent,
        "canonical_manifest_path": str(canonical_manifest),
        "vx_archive_download_guard_env": VX_POLICY["vx_archive_download_guard_env"],
        "vx_archive_download_guard_present": VX_POLICY["vx_archive_download_guard_present"],
        "vx_download_authorized_by_go_no_go": VX_POLICY["vx_download_authorized_by_go_no_go"],
        "vx_inventory_metadata_only": VX_POLICY["vx_inventory_metadata_only"],
        "vx_samples_allowed_in_training_splits": VX_POLICY["vx_samples_allowed_in_training_splits"],
        "vx_guard_must_remain_unset_for_wave1_acquisition": VX_POLICY[
            "vx_guard_must_remain_unset_for_wave1_acquisition"
        ],
    }

    return {
        "api_version": "tamandua.io/ml-wave1-go-no-go/v1",
        "kind": "MLWave1GoNoGoProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-go-no-go-probe",
            "claim_boundary": (
                "No-execution Wave 1 go/no-go summary only. Does not download malware, collect goodware, "
                "publish the canonical dataset manifest, train models, run inference, or contact live services."
            ),
        },
        "source_status_summary": source_status_summary,
        "vx_policy": VX_POLICY,
        "configuration": {
            "readiness_ref": str(readiness_path),
            "dry_run_ref": str(dry_run_path),
            "execution_status_ref": str(status_path),
            "manifest_publish_transition_ref": str(transition_path),
            "dataset_manifest_publish_probe_ref": str(publish_probe_path),
            "handoff_dir": str(handoff_dir),
            "canonical_dataset_manifest": str(canonical_manifest),
        },
        "go_for_guarded_real_acquisition": go_for_guarded_real_acquisition,
        "ml1_blocked_until_canonical_manifest": canonical_absent,
        "checks": checks,
        "next_operator_action": (
            "Run wave_1_real_acquisition_launcher.ps1 -Execute only inside the isolated lab with "
            "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1', save the structured transcript, rerun "
            "wave_1_post_acquisition_refresh_launcher.ps1, and publish the sanitized canonical dataset manifest "
            "only after the acquisition receipt is ready. Keep TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset; "
            "vx/InTheWild stays metadata-only for Wave 1 acquisition."
            if go_for_guarded_real_acquisition
            else "Fix failed Wave 1 go/no-go checks before attempting real acquisition."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Go/No-Go Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Go for guarded real acquisition: `{report['go_for_guarded_real_acquisition']}`",
        f"ML-1 blocked until canonical manifest: `{report['ml1_blocked_until_canonical_manifest']}`",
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
    lines.extend(["", "## Next Operator Action", "", report["next_operator_action"], ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readiness", type=Path, default=DEFAULT_RUNS / "20260604T-ml-acquisition-readiness.json")
    parser.add_argument("--dry-run", type=Path, default=DEFAULT_RUNS / "ml-prod-candidate-v1-acquisition-dry-run.json")
    parser.add_argument("--status", type=Path, default=DEFAULT_RUNS / "20260604T-ml-execution-status.json")
    parser.add_argument("--manifest-publish-transition", type=Path, default=DEFAULT_RUNS / "20260604T-ml-manifest-publish-transition-probe.json")
    parser.add_argument("--dataset-manifest-publish-probe", type=Path, default=DEFAULT_RUNS / "20260604T-ml-dataset-manifest-publish-probe.json")
    parser.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-go-no-go.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-go-no-go.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_go_no_go")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        readiness_path=args.readiness,
        dry_run_path=args.dry_run,
        status_path=args.status,
        transition_path=args.manifest_publish_transition,
        publish_probe_path=args.dataset_manifest_publish_probe,
        handoff_dir=args.handoff_dir,
        canonical_manifest=args.canonical_manifest,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"wave1_go_no_go={'go' if report['go_for_guarded_real_acquisition'] else 'no_go'} json={args.output}")
    return 0 if report["go_for_guarded_real_acquisition"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
