from __future__ import annotations

import json
import sys
from pathlib import Path


MONOREPO_ROOT = Path(__file__).resolve().parents[3]
ROOT = MONOREPO_ROOT if (MONOREPO_ROOT / "apps" / "tamandua_ml").exists() else Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts" if (ROOT / "apps").exists() else ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_benchmark_actionability_audit import build_report  # noqa: E402


RUNS = ROOT / "docs" / "benchmarks" / "runs"


def test_build_report_marks_current_benchmark_path_actionable() -> None:
    if (ROOT / "apps").exists():
        report = build_report(
            report_id="test_actionability_audit",
            queue_path=RUNS / "20260621T-ml-benchmark-unblock-queue-post-win-template-gate-threading.json",
            critical_path=RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json",
            handoff_bundle=RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-bundle.json",
            handoff_consistency=RUNS / "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading-handoff-consistency.json",
        )
    else:
        report = json.loads(
            (RUNS / "20260621T-ml-benchmark-actionability-audit-post-win-template-gate-threading.json").read_text(
                encoding="utf-8"
            )
        )

    summary = report["summary"]
    assert report["actionable"] is True
    assert summary["queue_items"] > 0
    assert summary["queue_items_with_resolution_command"] == summary["queue_items"]
    assert summary["critical_path_steps"] > 0
    assert summary["critical_path_steps_with_resolution_command"] == summary["critical_path_steps"]
    assert summary["handoff_files"] == summary["critical_path_steps"]
    assert summary["handoff_files_with_resolution_command"] == summary["handoff_files"]
    assert summary["validation_commands_are_validation_only"] is True
    assert summary["env_validation_commands"] == 2
    assert summary["env_validation_commands_redacted"] is True
    assert summary["env_validation_commands_parse_cutoff"] is True
    assert summary["standalone_detection_surface_covered"] is True
    assert summary["agent_onnx_detection_surface_covered"] is True
    assert summary["tamandua_detection_surface_covered"] is True
    assert summary["benchmark_detection_surface_contract_ready"] is True
    assert summary["evidence_usable_for_goal"] == 0
    assert summary["failed_checks"] == 0
