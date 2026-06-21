#!/usr/bin/env python3
"""Probe that Wave 1 validation-only launcher refuses a pre-enabled real guard."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
sys.path.insert(0, str(ROOT / "apps" / "tamandua_ml" / "scripts"))

from ml_goal_snapshot import goal_snapshot  # noqa: E402

DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_LAUNCHER = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff/wave_1_real_acquisition_launcher.ps1"
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260604T-ml-wave1-validation-only-guard-drift-probe.json"
DEFAULT_MARKDOWN = DEFAULT_RUNS / "20260604T-ml-wave1-validation-only-guard-drift-probe.md"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def build_report(*, report_id: str, launcher_path: Path) -> dict[str, Any]:
    current_goal_snapshot = goal_snapshot()
    env = os.environ.copy()
    env["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] = "1"
    command = ["powershell", "-NoProfile", "-File", str(launcher_path)]
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    combined_output = f"{result.stdout}\n{result.stderr}"
    checks = [
        {
            "name": "validation_only_launcher_invoked_without_execute",
            "passed": "-Execute" not in command,
            "detail": " ".join(command),
        },
        {
            "name": "real_acquisition_guard_was_pre_enabled_for_probe",
            "passed": env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1",
            "detail": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
        },
        {
            "name": "launcher_rejected_guard_drift",
            "passed": result.returncode != 0,
            "detail": f"returncode={result.returncode}",
        },
        {
            "name": "real_acquisition_not_started",
            "passed": "Starting real governed ML acquisition" not in combined_output,
            "detail": "start marker absent",
        },
        {
            "name": "would_run_command_not_printed",
            "passed": "Command that would run after -Execute" not in combined_output,
            "detail": "would-run marker absent",
        },
        {
            "name": "validation_only_guard_drift_marker",
            "passed": "Validation-only mode requires TAMANDUA_ALLOW_ML_REAL_ACQUISITION to be unset" in combined_output
            or "Fresh Wave 1 pre-authorization environment preflight failed" in combined_output
            or "ml_wave1_execution_environment_preflight=blocked" in combined_output,
            "detail": "validation-only guard drift rejection marker",
        },
    ]
    passed = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave1-validation-only-guard-drift-probe/v1",
        "kind": "MLWave1ValidationOnlyGuardDriftProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-validation-only-guard-drift-probe",
            "claim_boundary": (
                "No-execution guard drift probe only. It invokes the Wave 1 launcher without -Execute in a "
                "subprocess with the real acquisition guard pre-enabled, and does not acquire samples, publish "
                "manifests, train models, run inference, run benchmarks, or contact live services."
            ),
        },
        "probe": {
            "launcher": str(launcher_path),
            "command": command,
            "forced_guard_env": {"TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1"},
            "returncode": result.returncode,
            "stdout_sha256": sha256_text(result.stdout),
            "stderr_sha256": sha256_text(result.stderr),
            "stdout_preview": result.stdout[-2000:],
            "stderr_preview": result.stderr[-2000:],
        },
        "source_status_summary": {
            "passed": passed,
            "goal_complete": bool(current_goal_snapshot["goal_complete"]),
            "next_unproven_requirement_id": str(current_goal_snapshot["next_unproven_requirement_id"]),
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "guard_drift_rejected": result.returncode != 0,
            "real_acquisition_not_started": "Starting real governed ML acquisition" not in combined_output,
            "would_run_command_not_printed": "Command that would run after -Execute" not in combined_output,
        },
        "passed": passed,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Validation-Only Guard Drift Probe",
        "",
        f"Passed: `{report['passed']}`",
        f"Return code: `{report['probe']['returncode']}`",
        f"Guard drift rejected: `{report['source_status_summary']['guard_drift_rejected']}`",
        "",
        "## Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}`")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260604T_ml_wave1_validation_only_guard_drift_probe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(report_id=args.report_id, launcher_path=args.launcher)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "pass" if report["passed"] else "fail"
    print(f"ml_wave1_validation_only_guard_drift_probe={status} json={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
