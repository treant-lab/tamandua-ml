#!/usr/bin/env python3
"""Probe that guarded Wave 1 preflight rejects extra enabled ML guards."""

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
DEFAULT_PREFLIGHT_SCRIPT = ROOT / "apps/tamandua_ml/scripts/ml_wave1_execution_environment_preflight.py"
DEFAULT_CHECKLIST = DEFAULT_RUNS / "20260604T-ml-wave1-pre-execution-checklist.json"
DEFAULT_OUTPUT = DEFAULT_RUNS / "20260604T-ml-wave1-guarded-extra-guard-drift-probe.json"
DEFAULT_MARKDOWN = DEFAULT_RUNS / "20260604T-ml-wave1-guarded-extra-guard-drift-probe.md"
PROHIBITED_GUARD = "TAMANDUA_ALLOW_ML_TRAINING"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def build_report(*, report_id: str, preflight_script: Path, checklist_path: Path) -> dict[str, Any]:
    current_goal_snapshot = goal_snapshot()
    env = os.environ.copy()
    env["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] = "1"
    env[PROHIBITED_GUARD] = "1"
    command = [
        "python",
        str(preflight_script),
        "--pre-execution-checklist",
        str(checklist_path),
        "--mode",
        "guarded_execution",
        "--output",
        str(DEFAULT_RUNS / "20260604T-ml-wave1-execution-environment-preflight.extra-guard-probe.json"),
        "--markdown-output",
        str(DEFAULT_RUNS / "20260604T-ml-wave1-execution-environment-preflight.extra-guard-probe.md"),
        "--report-id",
        "20260604T_ml_wave1_execution_environment_preflight_extra_guard_probe",
    ]
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    combined_output = f"{result.stdout}\n{result.stderr}"
    checks = [
        {
            "name": "guarded_preflight_invoked_without_launcher_execute",
            "passed": "wave_1_real_acquisition_launcher.ps1" not in " ".join(command),
            "detail": " ".join(command),
        },
        {
            "name": "real_acquisition_guard_enabled_for_guarded_mode",
            "passed": env.get("TAMANDUA_ALLOW_ML_REAL_ACQUISITION") == "1",
            "detail": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
        },
        {
            "name": "extra_guard_enabled_for_probe",
            "passed": env.get(PROHIBITED_GUARD) == "1",
            "detail": f"{PROHIBITED_GUARD}=1",
        },
        {
            "name": "guarded_preflight_rejected_extra_guard",
            "passed": result.returncode != 0,
            "detail": f"returncode={result.returncode}",
        },
        {
            "name": "real_acquisition_not_started",
            "passed": "Starting real governed ML acquisition" not in combined_output,
            "detail": "start marker absent",
        },
        {
            "name": "preflight_reported_blocked",
            "passed": "ml_wave1_execution_environment_preflight=blocked" in combined_output,
            "detail": "blocked marker expected",
        },
    ]
    passed = all(bool(check["passed"]) for check in checks)
    return {
        "api_version": "tamandua.io/ml-wave1-guarded-extra-guard-drift-probe/v1",
        "kind": "MLWave1GuardedExtraGuardDriftProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-guarded-extra-guard-drift-probe",
            "claim_boundary": (
                "No-execution guarded extra-guard drift probe only. It invokes the Wave 1 environment "
                "preflight in guarded_execution mode with an extra ML guard enabled, and does not invoke "
                "the acquisition launcher, acquire samples, publish manifests, train models, run inference, "
                "run benchmarks, or contact live services."
            ),
        },
        "probe": {
            "preflight_script": str(preflight_script),
            "command": command,
            "forced_guard_env": {
                "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
                PROHIBITED_GUARD: "1",
            },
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
            "extra_guard_drift_rejected": result.returncode != 0,
            "real_acquisition_not_started": "Starting real governed ML acquisition" not in combined_output,
            "preflight_reported_blocked": "ml_wave1_execution_environment_preflight=blocked" in combined_output,
        },
        "passed": passed,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Guarded Extra Guard Drift Probe",
        "",
        f"Passed: `{report['passed']}`",
        f"Return code: `{report['probe']['returncode']}`",
        f"Extra guard drift rejected: `{report['source_status_summary']['extra_guard_drift_rejected']}`",
        "",
        "## Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}`")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-script", type=Path, default=DEFAULT_PREFLIGHT_SCRIPT)
    parser.add_argument("--pre-execution-checklist", type=Path, default=DEFAULT_CHECKLIST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260604T_ml_wave1_guarded_extra_guard_drift_probe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        report_id=args.report_id,
        preflight_script=args.preflight_script,
        checklist_path=args.pre_execution_checklist,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "pass" if report["passed"] else "fail"
    print(f"ml_wave1_guarded_extra_guard_drift_probe={status} json={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
