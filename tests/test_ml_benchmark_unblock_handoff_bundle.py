from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_benchmark_unblock_handoff_bundle as bundle  # noqa: E402


def source_status_summary() -> dict:
    return {
        "goal_complete": False,
        "completion_state": "partial_evidence",
        "goal_snapshot_anchor_check_passed": True,
        "goal_missing_requirements": 9,
        "goal_required_evidence_total": 16,
        "goal_present_required_evidence": 4,
        "goal_usable_required_evidence": 1,
        "goal_missing_required_evidence": 12,
        "goal_unusable_present_required_evidence": 3,
        "next_unproven_requirement_id": "wave1_governed_acquisition",
        "next_unproven_requirement_phase": "01-wave1-manifest-publication",
        "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "missing_requirement_ids": ["wave1_governed_acquisition"],
        "evidence_status_summary": {"usable": 1},
        "next_unproven_requirement": {"id": "wave1_governed_acquisition"},
    }


def test_build_bundle_writes_one_handoff_per_benchmark_unblock_item(tmp_path: Path, monkeypatch) -> None:
    queue_path = tmp_path / "20260604T-ml-benchmark-unblock-queue.json"
    output_dir = tmp_path / "20260604T-ml-benchmark-unblock-queue.handoff"
    queue = {
        "source": {"source_status_summary": source_status_summary()},
        "summary": {
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "items_with_resolution_command_exposure": 1,
            "items_without_resolution_command_exposure": 1,
        },
        "items": [
            {
                "unblock_id": "ml-benchmark-unblock-001",
                "priority": 1,
                "lane_id": "ML-1",
                "scope": "isolated_model",
                "parallel_group": "model-quality",
                "category": "artifact",
                "target": "missing_canonical_dataset_manifest",
                "blocker": "missing_canonical_dataset_manifest",
                "handoff_ref": "ml-1.md",
                "description": "Produce manifest.",
                "resolution_plan": {
                    "kind": "wave1_governed_acquisition",
                    "command_available": True,
                    "validation_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1",
                    "execute_command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    "operator_note": "Run Wave 1 validation-only first.",
                },
            },
            {
                "unblock_id": "ml-benchmark-unblock-002",
                "priority": 2,
                "lane_id": "ML-4",
                "scope": "service_api",
                "parallel_group": "service",
                "category": "env",
                "target": "TAMANDUA_ML_API_KEY",
                "blocker": "missing_env:TAMANDUA_ML_API_KEY",
                "handoff_ref": "ml-4.md",
                "description": "Set API key.",
                "resolution_plan": {
                    "kind": "env",
                    "command_available": False,
                    "validation_command": None,
                    "execute_command": None,
                    "execute_guard_env": None,
                    "operator_note": "Set API key.",
                },
            },
        ]
    }
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    monkeypatch.setattr(bundle, "validate_contract", lambda *args: "jsonschema+built-in")
    output_dir.mkdir()
    stale_handoff = output_dir / "ml-benchmark-unblock-022-ml-1-other-stale.md"
    stale_handoff.write_text("old handoff", encoding="utf-8")

    manifest = bundle.build_bundle(report_id="test", queue_path=queue_path, output_dir=output_dir)

    assert not stale_handoff.exists()
    assert manifest["summary"]["total_handoff_files"] == 2
    assert manifest["summary"]["artifact"] == 1
    assert manifest["summary"]["env"] == 1
    assert manifest["source"]["source_status_summary"]["source_queue_items"] == 2
    assert manifest["source"]["source_status_summary"]["handoff_files_written"] == 2
    assert manifest["source"]["source_status_summary"]["validation_only_commands"] == 2
    assert manifest["source"]["source_status_summary"]["wave1_evidence_items"] == 1
    assert manifest["source"]["source_status_summary"]["upstream_ready_validation_only"] == 1
    assert manifest["source"]["source_status_summary"]["upstream_blocked"] == 5
    assert manifest["source"]["source_status_summary"]["items_with_resolution_command_exposure"] == 1
    assert manifest["source"]["source_status_summary"]["items_without_resolution_command_exposure"] == 1
    assert manifest["summary"]["upstream_ready_validation_only"] == 1
    assert manifest["summary"]["upstream_blocked"] == 5
    assert manifest["summary"]["items_with_resolution_command_exposure"] == 1
    assert manifest["summary"]["items_without_resolution_command_exposure"] == 1
    assert manifest["summary"]["validation_command_count"] == 2
    assert manifest["summary"]["validation_only_commands"] == 2
    assert (output_dir / "README.md").exists()
    assert "upstream_ready_validation_only" in (output_dir / "README.md").read_text(encoding="utf-8")
    assert all((ROOT / item["path"]).exists() or (output_dir / Path(item["path"]).name).exists() for item in manifest["handoff_files"])
    assert all("-Execute" not in item["validation_command"] for item in manifest["handoff_files"])
    artifact_command = manifest["handoff_files"][0]["validation_command"]
    artifact_sha = hashlib.sha256(artifact_command.encode("utf-8")).hexdigest()
    assert manifest["handoff_files"][0]["validation_command_sha256"] == artifact_sha
    assert artifact_sha in (output_dir / Path(manifest["handoff_files"][0]["path"]).name).read_text(encoding="utf-8")
    assert artifact_command.count("if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }") == 3
    artifact_markdown = (output_dir / Path(manifest["handoff_files"][0]["path"]).name).read_text(encoding="utf-8")
    assert "## Resolution Plan" in artifact_markdown
    assert "wave_1_real_acquisition_launcher.ps1" in artifact_markdown
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in artifact_markdown
    assert "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json" in manifest["handoff_files"][0]["readiness_evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json" in manifest["handoff_files"][0]["expected_evidence"]
    assert "StartsWith('<')" in manifest["handoff_files"][1]["validation_command"]


def test_toolchain_blocker_handoff_has_concrete_rustc_validation(tmp_path: Path, monkeypatch) -> None:
    queue_path = tmp_path / "20260604T-ml-benchmark-unblock-queue.json"
    output_dir = tmp_path / "20260604T-ml-benchmark-unblock-queue.handoff"
    queue = {
        "source": {"source_status_summary": source_status_summary()},
        "summary": {
            "upstream_ready_validation_only": 1,
            "upstream_blocked": 5,
            "items_with_resolution_command_exposure": 0,
            "items_without_resolution_command_exposure": 1,
        },
        "items": [
            {
                "unblock_id": "ml-benchmark-unblock-022",
                "priority": 1,
                "lane_id": "ML-2",
                "scope": "onnx_parity",
                "parallel_group": "parity",
                "category": "other",
                "target": "rustc_below_minimum_for_agent_onnx_parity",
                "blocker": "rustc_below_minimum_for_agent_onnx_parity",
                "handoff_ref": "ml-2.md",
                "description": "Upgrade Rust toolchain.",
                "resolution_plan": {
                    "kind": "other",
                    "command_available": False,
                    "validation_command": None,
                    "execute_command": None,
                    "execute_guard_env": None,
                    "operator_note": "Upgrade Rust toolchain.",
                },
            },
        ],
    }
    queue_path.write_text(json.dumps(queue), encoding="utf-8")
    monkeypatch.setattr(bundle, "validate_contract", lambda *args: "jsonschema+built-in")

    manifest = bundle.build_bundle(report_id="test", queue_path=queue_path, output_dir=output_dir)

    item = manifest["handoff_files"][0]
    assert "rustc --version" in item["validation_command"]
    assert "rustc >= 1.88.0" in item["validation_command"]
    assert "ml_wave2_ml2_ml3_readiness_probe.py" in item["validation_command"]
    assert "--wave2-ml2-ml3-readiness" in item["validation_command"]
    assert "rustc_meets_minimum_for_agent_onnx_parity" in item["expected_evidence"]
    assert "-Execute" not in item["validation_command"]
    assert item["validation_command_sha256"] == hashlib.sha256(item["validation_command"].encode("utf-8")).hexdigest()
