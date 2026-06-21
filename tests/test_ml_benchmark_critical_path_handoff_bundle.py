from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_critical_path_handoff_bundle as bundle  # noqa: E402


GOAL_SUMMARY = {
    "goal_complete": False,
    "completion_state": "incomplete",
    "goal_missing_requirements": 1,
    "goal_required_evidence_total": 1,
    "goal_present_required_evidence": 0,
    "goal_usable_required_evidence": 0,
    "goal_missing_required_evidence": 1,
    "goal_unusable_present_required_evidence": 0,
    "goal_ready": False,
    "next_unproven_requirement_id": "wave1_governed_acquisition",
    "next_unproven_requirement_phase": "01-wave1-manifest-publication",
    "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
    "missing_requirement_ids": ["wave1_governed_acquisition"],
    "evidence_status_summary": {"missing": 1},
    "next_unproven_requirement": {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "phase_state": "ready_validation_only",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "pending_targets": ["manifest_publish_receipt_incomplete"],
        "required_evidence": ["docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"],
        "missing_or_unusable_evidence": ["docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"],
    },
}


def test_build_bundle_writes_one_handoff_per_critical_step(tmp_path: Path, monkeypatch) -> None:
    critical_path = tmp_path / "20260604T-ml-benchmark-critical-path.json"
    output_dir = tmp_path / "20260604T-ml-benchmark-critical-path.handoff"
    critical_path.write_text(
        json.dumps(
            {
                "critical_path": [
                    {
                        "step": 1,
                        "phase": "01-wave1-manifest-publication",
                        "category": "dependency",
                        "target": "manifest_publish_receipt_incomplete",
                        "pending_item_ids": ["ml-benchmark-unblock-001"],
                        "impacted_lanes": ["ML-1"],
                        "evidence_paths": ["docs/benchmarks/runs/receipt.json"],
                        "why_now": "first",
                    },
                    {
                        "step": 2,
                        "phase": "02-ml1-candidate-quality",
                        "category": "env",
                        "target": "missing_env:TAMANDUA_ML_API_KEY",
                        "pending_item_ids": ["ml-benchmark-unblock-020"],
                        "impacted_lanes": ["ML-4"],
                        "evidence_paths": [],
                        "why_now": "auth",
                    },
                ],
                "source": {"source_status_summary": GOAL_SUMMARY},
                "summary": {
                    **GOAL_SUMMARY,
                    "pending_by_category": {"dependency": 1, "artifact": 0, "env": 1, "other": 0},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(bundle, "validate_contract", lambda *args: "jsonschema+built-in")
    output_dir.mkdir()
    stale_handoff = output_dir / "14-99-manual-review-stale.md"
    stale_handoff.write_text("old handoff", encoding="utf-8")

    manifest = bundle.build_bundle(report_id="test", critical_path=critical_path, output_dir=output_dir)

    assert not stale_handoff.exists()
    assert manifest["summary"]["total_handoff_files"] == 2
    assert manifest["summary"]["pending_items_covered"] == 2
    assert manifest["summary"]["pending_by_category"] == {"dependency": 1, "artifact": 0, "env": 1, "other": 0}
    assert manifest["summary"]["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert manifest["summary"]["upstream_ready_validation_only"] == 1
    assert manifest["summary"]["upstream_blocked"] == 5
    assert (output_dir / "README.md").exists()
    readme = (output_dir / "README.md").read_text(encoding="utf-8")
    assert "`upstream_ready_validation_only`: `1`" in readme
    assert "`upstream_blocked`: `5`" in readme
    source_summary = manifest["source"]["source_critical_path_summary"]
    assert source_summary["benchmark_critical_path_validated"] is True
    assert source_summary["handoff_files"] == 2
    assert source_summary["readme_written"] is True
    assert source_summary["handoff_pending_item_ids"] == ["ml-benchmark-unblock-001", "ml-benchmark-unblock-020"]
    assert source_summary["pending_by_category"] == {"dependency": 1, "artifact": 0, "env": 1, "other": 0}
    assert source_summary["resolved_by_category"] == {"dependency": 0, "artifact": 0, "env": 0, "other": 0}
    assert source_summary["upstream_ready_validation_only"] == 1
    assert source_summary["upstream_blocked"] == 5
    assert source_summary["lanes_impacted"] == 2
    assert source_summary["validation_command_count"] == 2
    assert source_summary["validation_commands_are_validation_only"] is True
    assert all("-Execute" not in item["validation_command"] for item in manifest["handoff_files"])
    command = manifest["handoff_files"][0]["validation_command"]
    command_sha = hashlib.sha256(command.encode("utf-8")).hexdigest()
    assert manifest["handoff_files"][0]["validation_command_sha256"] == command_sha
    assert command_sha in (output_dir / "01-01-wave1-manifest-publication-manifest-publish-receipt-incomplete.md").read_text(
        encoding="utf-8"
    )
    assert command.index("ml_benchmark_lane_rollup.py") < command.index("ml_benchmark_critical_path.py")
    assert command.count("if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }") == 2
    assert "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json" in command
    assert "20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json" in command
    assert "contract-packets" not in command


def test_toolchain_critical_step_has_concrete_rustc_validation(tmp_path: Path, monkeypatch) -> None:
    critical_path = tmp_path / "20260604T-ml-benchmark-critical-path.json"
    output_dir = tmp_path / "20260604T-ml-benchmark-critical-path.handoff"
    critical_path.write_text(
        json.dumps(
            {
                "critical_path": [
                    {
                        "step": 1,
                        "phase": "03-onnx-agent-parity",
                        "category": "other",
                        "target": "rustc_below_minimum_for_agent_onnx_parity",
                        "pending_item_ids": ["ml-benchmark-unblock-022"],
                        "impacted_lanes": ["ML-2", "ML-3"],
                        "evidence_paths": [],
                        "why_now": "Upgrade Rust.",
                    },
                ],
                "source": {"source_status_summary": GOAL_SUMMARY},
                "summary": {
                    **GOAL_SUMMARY,
                    "pending_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 1},
                    "resolved_by_category": {"dependency": 0, "artifact": 0, "env": 0, "other": 0},
                    "upstream_ready_validation_only": 1,
                    "upstream_blocked": 5,
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(bundle, "validate_contract", lambda *args: "jsonschema+built-in")

    manifest = bundle.build_bundle(report_id="test", critical_path=critical_path, output_dir=output_dir)

    item = manifest["handoff_files"][0]
    assert "rustc --version" in item["validation_command"]
    assert "rustc >= 1.88.0" in item["validation_command"]
    assert "ml_wave2_ml2_ml3_readiness_probe.py" in item["validation_command"]
    assert "ml_benchmark_lane_rollup.py" in item["validation_command"]
    assert "ml_benchmark_critical_path.py" in item["validation_command"]
    assert "20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json" in item["validation_command"]
    assert "20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json" in item["validation_command"]
    assert "contract-packets" not in item["validation_command"]
    assert "rustc_meets_minimum_for_agent_onnx_parity" in item["expected_evidence"]
    assert "-Execute" not in item["validation_command"]
    assert item["validation_command_sha256"] == hashlib.sha256(item["validation_command"].encode("utf-8")).hexdigest()
    rendered = (output_dir / "01-03-onnx-agent-parity-rustc-below-minimum-for-agent-onnx-parity.md").read_text(
        encoding="utf-8"
    )
    assert "rustc --version" in rendered
