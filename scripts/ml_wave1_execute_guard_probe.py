#!/usr/bin/env python3
"""
Probe that Wave 1 real acquisition refuses -Execute without the allow env.

The probe intentionally removes TAMANDUA_ALLOW_ML_REAL_ACQUISITION from the
subprocess environment, invokes the guarded launcher with -Execute, and expects
the launcher to fail before acquisition. It does not download malware, collect
goodware, publish manifests, train models, run inference, or contact live
services.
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
sys.path.insert(0, str(ROOT / "apps" / "tamandua_ml" / "scripts"))

from ml_goal_snapshot import goal_snapshot  # noqa: E402

DEFAULT_RUNS = ROOT / "docs/benchmarks/runs"
DEFAULT_LAUNCHER = DEFAULT_RUNS / "20260604T-ml-execution-plan.handoff" / "wave_1_real_acquisition_launcher.ps1"
DEFAULT_DATA_ROOT = Path(os.environ.get("TAMANDUA_ML_DATA_ROOT", str(ROOT.parent / "tamandua_ml_lab_data")))
DEFAULT_CANONICAL_MANIFEST = DEFAULT_RUNS / "ml-prod-candidate-v1-dataset-manifest.json"
DEFAULT_DIRECT_CLI = ROOT / "apps/tamandua_ml/scripts/download_production_dataset.py"


def run_launcher_without_guard(launcher: Path, data_root: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", None)
    env["TAMANDUA_ML_DATA_ROOT"] = str(data_root)
    return subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher), "-Execute"],
        cwd=ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )


def run_direct_cli_without_guard(cli: Path, data_root: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", None)
    return subprocess.run(
        [
            "python",
            str(cli),
            "--output",
            str(data_root / "production"),
            "--samples-per-class",
            "1",
            "--skip-vt-validation",
            "--yes",
        ],
        cwd=ROOT,
        env=env,
        check=False,
        text=True,
        capture_output=True,
    )


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": passed, "detail": detail})


def acquisition_guard_prompt_present(output: str) -> bool:
    return (
        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in output
        and "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'" in output
    )


def direct_cli_guard_message_present(output: str) -> bool:
    return "Refusing real acquisition" in output and "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in output


def build_report(
    *,
    report_id: str,
    launcher: Path,
    direct_cli: Path,
    data_root: Path,
    canonical_manifest: Path,
    completed: subprocess.CompletedProcess[str],
    direct_completed: subprocess.CompletedProcess[str],
) -> dict[str, Any]:
    production_manifest = data_root / "production" / "manifest.json"
    combined_output = f"{completed.stdout}\n{completed.stderr}"
    direct_combined_output = f"{direct_completed.stdout}\n{direct_completed.stderr}"
    guard_prompt_present = acquisition_guard_prompt_present(combined_output)
    direct_guard_present = direct_cli_guard_message_present(direct_combined_output)
    checks: list[dict[str, Any]] = []
    add_check(checks, "launcher_exists", launcher.exists(), str(launcher))
    add_check(checks, "direct_cli_exists", direct_cli.exists(), str(direct_cli))
    add_check(
        checks,
        "execute_rejected_without_guard",
        completed.returncode != 0 and guard_prompt_present,
        f"returncode={completed.returncode}",
    )
    add_check(
        checks,
        "direct_cli_rejected_without_guard",
        direct_completed.returncode != 0 and direct_guard_present,
        f"returncode={direct_completed.returncode}",
    )
    add_check(
        checks,
        "production_manifest_absent_after_rejection",
        not production_manifest.exists(),
        str(production_manifest),
    )
    add_check(
        checks,
        "canonical_dataset_manifest_absent_after_rejection",
        not canonical_manifest.exists(),
        str(canonical_manifest),
    )
    passed = all(check["passed"] for check in checks)
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        **goal_snapshot(),
        "launcher_exists": check_by_name["launcher_exists"]["passed"] is True,
        "direct_cli_exists": check_by_name["direct_cli_exists"]["passed"] is True,
        "execute_rejected_without_guard": check_by_name["execute_rejected_without_guard"]["passed"] is True,
        "direct_cli_rejected_without_guard": check_by_name["direct_cli_rejected_without_guard"]["passed"] is True,
        "production_manifest_absent_after_rejection": check_by_name["production_manifest_absent_after_rejection"]["passed"] is True,
        "canonical_dataset_manifest_absent_after_rejection": check_by_name["canonical_dataset_manifest_absent_after_rejection"]["passed"] is True,
        "guard_env_removed": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "returncode": completed.returncode,
        "returncode_nonzero": completed.returncode != 0,
        "guard_message_present": guard_prompt_present,
        "direct_cli_returncode": direct_completed.returncode,
        "direct_cli_returncode_nonzero": direct_completed.returncode != 0,
        "direct_cli_guard_message_present": direct_guard_present,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "passed": passed,
    }
    return {
        "api_version": "tamandua.io/ml-wave1-execute-guard-probe/v1",
        "kind": "MLWave1ExecuteGuardProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-wave1-execute-guard-probe",
            "claim_boundary": (
                "No-execution guard probe only. Verifies -Execute is rejected without "
                "the explicit TAMANDUA_ALLOW_ML_REAL_ACQUISITION guard and does not download malware, collect goodware, "
                "publish manifests, train models, run inference, or contact live services."
            ),
        },
        "source_status_summary": source_status_summary,
        "configuration": {
            "launcher": str(launcher),
            "direct_cli": str(direct_cli),
            "data_root": str(data_root),
            "production_manifest": str(production_manifest),
            "canonical_dataset_manifest": str(canonical_manifest),
            "guard_env_removed": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        },
        "passed": passed,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "direct_cli_returncode": direct_completed.returncode,
        "direct_cli_stdout": direct_completed.stdout,
        "direct_cli_stderr": direct_completed.stderr,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Wave 1 Execute Guard Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Passed: `{report['passed']}`",
        f"Return code: `{report['returncode']}`",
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
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--canonical-manifest", type=Path, default=DEFAULT_CANONICAL_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-execute-guard-probe.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_RUNS / "20260604T-ml-wave1-execute-guard-probe.md")
    parser.add_argument("--report-id", default="20260604T_ml_wave1_execute_guard_probe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    completed = run_launcher_without_guard(args.launcher, args.data_root)
    direct_completed = run_direct_cli_without_guard(DEFAULT_DIRECT_CLI, args.data_root)
    report = build_report(
        report_id=args.report_id,
        launcher=args.launcher,
        direct_cli=DEFAULT_DIRECT_CLI,
        data_root=args.data_root,
        canonical_manifest=args.canonical_manifest,
        completed=completed,
        direct_completed=direct_completed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"wave1_execute_guard={'ok' if report['passed'] else 'fail'} json={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
