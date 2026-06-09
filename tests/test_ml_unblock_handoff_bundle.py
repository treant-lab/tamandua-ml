import sys
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import ml_unblock_handoff_bundle as bundle  # noqa: E402
import ml_unblock_queue  # noqa: E402


def test_build_bundle_writes_one_handoff_per_unblock_item(tmp_path: Path) -> None:
    dispatch = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-parallel-work-packages.json"
    queue_path = tmp_path / "20260604T-ml-unblock-queue.json"
    queue = ml_unblock_queue.build_report(report_id="test_queue", dispatch_path=dispatch)
    queue_path.write_text(__import__("json").dumps(queue), encoding="utf-8")

    output_dir = tmp_path / "20260604T-ml-unblock-queue.handoff"
    output_dir.mkdir()
    stale_handoff = output_dir / "ml-unblock-999-stale.md"
    stale_handoff.write_text("old unblock", encoding="utf-8")
    manifest = bundle.build_bundle(report_id="test_bundle", queue_path=queue_path, output_dir=output_dir)

    assert not stale_handoff.exists()
    assert manifest["api_version"] == "tamandua.io/ml-unblock-handoff-bundle/v1"
    assert manifest["summary"]["total_handoff_files"] == queue["summary"]["total_items"]
    assert manifest["summary"]["upstream_ready_validation_only"] == queue["summary"]["upstream_ready_validation_only"]
    assert manifest["summary"]["upstream_blocked"] == queue["summary"]["upstream_blocked"]
    assert manifest["summary"]["dependency"] == 6
    assert manifest["summary"]["artifact"] == 5
    assert manifest["summary"]["env"] == 2
    assert manifest["summary"]["items_from_blocked_claims"] == queue["summary"]["total_items"]
    assert manifest["summary"]["items_without_command_exposure"] == queue["summary"]["total_items"]
    assert manifest["summary"]["items_with_resolution_command_exposure"] == queue["summary"]["items_with_resolution_command_exposure"]
    assert manifest["summary"]["items_without_resolution_command_exposure"] == queue["summary"]["items_without_resolution_command_exposure"]
    source_summary = manifest["source"]["source_queue_summary"]
    assert source_summary["unblock_queue_validated"] is True
    assert source_summary["source_queue_items"] == queue["summary"]["total_items"]
    assert source_summary["pending_items"] == queue["source"]["source_status_summary"]["pending_items"]
    assert source_summary["upstream_ready_validation_only"] == queue["summary"]["upstream_ready_validation_only"]
    assert source_summary["upstream_blocked"] == queue["summary"]["upstream_blocked"]
    assert source_summary["items_from_blocked_claims"] == queue["summary"]["total_items"]
    assert source_summary["items_without_command_exposure"] == queue["summary"]["total_items"]
    assert source_summary["items_with_resolution_command_exposure"] == queue["summary"]["items_with_resolution_command_exposure"]
    assert source_summary["items_without_resolution_command_exposure"] == queue["summary"]["items_without_resolution_command_exposure"]
    assert source_summary["handoff_files"] == queue["summary"]["total_items"]
    assert source_summary["readme_written"] is True
    assert source_summary["priority_sequence_valid"] is True
    assert (output_dir / "README.md").exists()
    for item in manifest["handoff_files"]:
        assert (ROOT / item["path"]).exists() or (tmp_path / Path(item["path"]).name).exists() or (output_dir / Path(item["path"]).name).exists()
        assert "-Execute" not in item["validation_command"]
        expected_sha = hashlib.sha256(item["validation_command"].encode("utf-8")).hexdigest()
        assert item["validation_command_sha256"] == expected_sha
        assert expected_sha in (output_dir / Path(item["path"]).name).read_text(encoding="utf-8")
    dependency_command = next(item["validation_command"] for item in manifest["handoff_files"] if item["category"] == "dependency")
    assert dependency_command.count("if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }") == 2
    ml1_dependency = next(item for item in manifest["handoff_files"] if item["unblock_id"] == "ml-unblock-001")
    assert "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json" in ml1_dependency["readiness_evidence_paths"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json" in ml1_dependency["expected_evidence"]
    env_command = next(item["validation_command"] for item in manifest["handoff_files"] if item["category"] == "env")
    assert "StartsWith('<')" in env_command


def test_handoff_expected_evidence_mentions_target() -> None:
    item = {
        "category": "artifact",
        "target": "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
        "blocker": "missing_required_artifact:docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
    }

    evidence = bundle.expected_evidence(item)

    assert item["target"] in evidence
