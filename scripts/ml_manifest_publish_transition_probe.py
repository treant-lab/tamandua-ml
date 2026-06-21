#!/usr/bin/env python3
"""
Validate the post-acquisition manifest publication transition without execution.

This probe creates a synthetic external production manifest outside the Git
checkout, regenerates ML execution status against that external root, and
verifies the next executable action becomes the no-execution post-acquisition
refresh until the acquisition receipt is publish-ready. It does not download
malware, collect goodware, publish the canonical repo manifest, train models,
run inference, or contact live services.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
SCRIPT_DIR = Path(__file__).resolve().parent
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(TOOLS))

from ml_execution_status import build_status, render_markdown as render_status_markdown  # noqa: E402
from run_ml_next_action import build_report as build_next_action_report  # noqa: E402
from run_ml_next_action import command_for_action, env_snapshot, select_action  # noqa: E402
from validate_ml_contracts import validate_execution_status, validate_next_action_run  # noqa: E402


DEFAULT_HANDOFF_DIR = ROOT / "docs/benchmarks/runs/20260604T-ml-execution-plan.handoff"
DEFAULT_OUTPUT_DIR = ROOT / "docs/benchmarks/runs"
DEFAULT_SIMULATION_ROOT = ROOT.parent / "tamandua_ml_lab_data" / "transition_probe"


def inside_repo(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    repo = ROOT.resolve()
    try:
        resolved.relative_to(repo)
        return True
    except ValueError:
        return False


def synthetic_production_manifest() -> dict[str, Any]:
    return {
        "version": "1.0.0",
        "created_at": "2026-06-04T20:00:00Z",
        "statistics": {"total_samples": 4},
        "holdout_sources": [],
        "splits": {
            "train": [
                {
                    "sha256": "a" * 64,
                    "file_size": 123,
                    "label": "malware",
                    "file_type": "pe",
                    "family": "transition_probe_malware",
                    "tags": ["transition-probe"],
                    "detection_rate": 0.9,
                },
                {
                    "sha256": "b" * 64,
                    "file_size": 456,
                    "label": "goodware",
                    "file_type": "pe",
                    "is_signed": True,
                },
            ],
            "val": [
                {
                    "sha256": "c" * 64,
                    "file_size": 789,
                    "label": "malware",
                    "file_type": "pe",
                    "family": "transition_probe_loader",
                }
            ],
            "test": [
                {
                    "sha256": "d" * 64,
                    "file_size": 321,
                    "label": "goodware",
                    "file_type": "pe",
                }
            ],
        },
    }


def write_synthetic_manifest(simulation_root: Path, *, overwrite: bool) -> Path:
    if inside_repo(simulation_root):
        raise ValueError("simulation root must be outside the Git checkout")
    manifest_path = simulation_root.expanduser().resolve() / "production" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() and not overwrite:
        return manifest_path
    manifest_path.write_text(json.dumps(synthetic_production_manifest(), indent=2), encoding="utf-8")
    return manifest_path


def run_powershell(command: str, *, environ: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    process_env = None
    if environ is not None:
        process_env = {**dict(os.environ), **environ}
    return subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
        env=process_env,
    )


def build_probe_report(
    *,
    report_id: str,
    simulation_root: Path,
    source_manifest: Path,
    status_path: Path,
    next_action_run_path: Path,
    status: dict[str, Any],
    next_action_report: dict[str, Any],
) -> dict[str, Any]:
    action = (status.get("next_actions") or [{}])[0]
    checks = [
        {
            "name": "simulation_root_outside_repo",
            "passed": not inside_repo(simulation_root),
            "detail": str(simulation_root.expanduser().resolve()),
        },
        {
            "name": "synthetic_external_manifest_exists",
            "passed": source_manifest.exists(),
            "detail": str(source_manifest),
        },
        {
            "name": "next_action_is_post_acquisition_refresh",
            "passed": action.get("action_type") == "refresh_post_acquisition_receipts",
            "detail": str(action.get("action_type", "missing")),
        },
        {
            "name": "refresh_has_no_execute_guard",
            "passed": action.get("execute_guard_env") is None,
            "detail": str(action.get("execute_guard_env", "missing")),
        },
        {
            "name": "validation_only_refreshed_without_publish",
            "passed": (
                next_action_report.get("returncode") == 0
                and "Wave 1 lab run intake is not ready" in str(next_action_report.get("stdout", ""))
            ),
            "detail": f"returncode={next_action_report.get('returncode')}",
        },
    ]
    passed = all(check["passed"] for check in checks)
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "simulation_root_outside_repo": check_by_name["simulation_root_outside_repo"]["passed"] is True,
        "synthetic_external_manifest_exists": check_by_name["synthetic_external_manifest_exists"]["passed"] is True,
        "next_action_is_post_acquisition_refresh": check_by_name["next_action_is_post_acquisition_refresh"]["passed"] is True,
        "refresh_has_no_execute_guard": check_by_name["refresh_has_no_execute_guard"]["passed"] is True,
        "validation_only_refreshed_without_publish": check_by_name["validation_only_refreshed_without_publish"]["passed"] is True,
        "selected_action_type": str(action.get("action_type", "missing")),
        "selected_package_id": str(action.get("package_id", "missing")),
        "selected_wave": int(action.get("wave", 0) or 0),
        "selected_priority": int(action.get("priority", 0) or 0),
        "selected_execute_guard_env": action.get("execute_guard_env"),
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "passed": passed,
    }
    return {
        "api_version": "tamandua.io/ml-manifest-publish-transition-probe/v1",
        "kind": "MLManifestPublishTransitionProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-manifest-publish-transition-probe",
            "claim_boundary": (
                "No-execution transition proof only. Uses a synthetic external manifest and does not "
                "download malware, collect goodware, publish the canonical repo manifest, train models, "
                "run inference, or contact live services."
            ),
        },
        "source_status_summary": source_status_summary,
        "configuration": {
            "simulation_root": str(simulation_root.expanduser().resolve()),
            "source_manifest": str(source_manifest),
            "status_ref": str(status_path),
            "next_action_run_ref": str(next_action_run_path),
        },
        "passed": passed,
        "checks": checks,
        "selected_action": action,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Manifest Publish Transition Probe",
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
        "## Checks",
        "",
    ])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    lines.extend(
        [
            "",
            "## Selected Action",
            "",
            f"- Type: `{report['selected_action'].get('action_type', 'missing')}`",
            f"- Package: `{report['selected_action'].get('package_id', 'missing')}`",
            f"- Guard: `{report['selected_action'].get('execute_guard_env', 'missing')}`",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-root", type=Path, default=DEFAULT_SIMULATION_ROOT)
    parser.add_argument("--handoff-dir", type=Path, default=DEFAULT_HANDOFF_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-manifest-publish-transition-probe.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-manifest-publish-transition-probe.md")
    parser.add_argument("--status-output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-manifest-publish-transition-status.json")
    parser.add_argument("--status-markdown-output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-manifest-publish-transition-status.md")
    parser.add_argument("--next-action-output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-manifest-publish-transition-next-action.run.json")
    parser.add_argument("--report-id", default="20260604T_ml_manifest_publish_transition_probe")
    parser.add_argument("--overwrite-synthetic-manifest", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        source_manifest = write_synthetic_manifest(
            args.simulation_root,
            overwrite=args.overwrite_synthetic_manifest,
        )
        status = build_status(
            handoff_dir=args.handoff_dir,
            environ={"TAMANDUA_ML_DATA_ROOT": str(args.simulation_root.expanduser().resolve())},
            report_id=f"{args.report_id}_status",
        )
        validate_execution_status(status, args.status_output)
        args.status_output.parent.mkdir(parents=True, exist_ok=True)
        args.status_output.write_text(json.dumps(status, indent=2), encoding="utf-8")
        args.status_markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.status_markdown_output.write_text(render_status_markdown(status), encoding="utf-8")
        action = select_action(status)
        environ = {"TAMANDUA_ML_DATA_ROOT": str(args.simulation_root.expanduser().resolve())}
        command = command_for_action(action, execute=False, environ=environ)
        completed = run_powershell(command, environ=environ)
        next_action_report = build_next_action_report(
            status_path=args.status_output,
            action=action,
            command=command,
            env_snapshot_data=env_snapshot(status, action, environ),
            execute=False,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        validate_next_action_run(next_action_report, args.next_action_output)
        report = build_probe_report(
            report_id=args.report_id,
            simulation_root=args.simulation_root,
            source_manifest=source_manifest,
            status_path=args.status_output,
            next_action_run_path=args.next_action_output,
            status=status,
            next_action_report=next_action_report,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.next_action_output.parent.mkdir(parents=True, exist_ok=True)
    args.next_action_output.write_text(json.dumps(next_action_report, indent=2), encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"manifest_publish_transition={'ok' if report['passed'] else 'fail'} json={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
