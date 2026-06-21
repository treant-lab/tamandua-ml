from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_platform_readiness_audit as audit  # noqa: E402


FINAL_ARTIFACT_NAMES = [
    "wave1_acquisition_transcript",
    "wave1_acquisition_receipt",
    "wave1_manifest_publish_receipt",
    "wave1_acceptance_checklist",
    "dataset_manifest",
    "ml1_report",
    "model_contract",
    "model_card",
    "onnx_model",
    "ml2_report",
    "ml3_agent_parity_report",
    "ml4_service_report",
    "ml5_pipeline_report",
    "ml6_holdout_report",
]


def artifact_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "wave1_acquisition_transcript": tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json",
        "wave1_acquisition_receipt": tmp_path / "20260604T-ml-wave1-acquisition-receipt.json",
        "wave1_manifest_publish_receipt": tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json",
        "wave1_acceptance_checklist": tmp_path / "20260604T-ml-wave1-acceptance-checklist.json",
        "dataset_manifest": tmp_path / "ml-prod-candidate-v1-dataset-manifest.json",
        "ml1_report": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "model_contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "model_card": tmp_path / "ml-prod-candidate-v1-model-card.md",
        "onnx_model": tmp_path / "ml-prod-candidate-v1-artifacts" / "malware_smell.onnx",
        "ml2_report": tmp_path / "ml-prod-candidate-v1-ml2-parity.json",
        "ml3_agent_parity_report": tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        "ml4_service_report": tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        "ml5_pipeline_report": tmp_path / "ml-prod-candidate-v1-ml5-pipeline.json",
        "ml6_holdout_report": tmp_path / "ml-prod-candidate-v1-ml6-holdout.json",
    }


def build_report(tmp_path: Path, paths: dict[str, Path], artifacts: dict[str, Path]) -> dict:
    return audit.build_report(
        report_id="test",
        wave1_go_no_go=paths["wave1_go_no_go"],
        wave2_ml1_readiness=paths["wave2_ml1_readiness"],
        wave2_ml2_ml3_readiness=paths["wave2_ml2_ml3_readiness"],
        wave2_ml4_readiness=paths["wave2_ml4_readiness"],
        wave3_ml5_readiness=paths["wave3_ml5_readiness"],
        wave3_ml6_readiness=paths["wave3_ml6_readiness"],
        wave1_acquisition_transcript=artifacts["wave1_acquisition_transcript"],
        wave1_acquisition_receipt=artifacts["wave1_acquisition_receipt"],
        wave1_manifest_publish_receipt=artifacts["wave1_manifest_publish_receipt"],
        wave1_acceptance_checklist=artifacts["wave1_acceptance_checklist"],
        dataset_manifest=artifacts["dataset_manifest"],
        ml1_report=artifacts["ml1_report"],
        model_contract=artifacts["model_contract"],
        model_card=artifacts["model_card"],
        onnx_model=artifacts["onnx_model"],
        ml2_report=artifacts["ml2_report"],
        ml3_agent_parity_report=artifacts["ml3_agent_parity_report"],
        ml4_service_report=artifacts["ml4_service_report"],
        ml5_pipeline_report=artifacts["ml5_pipeline_report"],
        ml6_holdout_report=artifacts["ml6_holdout_report"],
    )


def test_build_report_blocks_on_unready_waves_and_missing_artifacts(tmp_path: Path, monkeypatch) -> None:
    paths = {}
    for spec in audit.READINESS_INPUTS:
        path = tmp_path / f"{spec['name']}.json"
        path.write_text("{}", encoding="utf-8")
        paths[spec["path_arg"]] = path

    def fake_validate_ref(path, schema, validator):
        payload = {
            "go_for_guarded_real_acquisition": True,
            "ready_for_ml1_candidate": False,
            "ready_for_ml2_ml3_parity": False,
            "ready_for_ml4_service_benchmark": False,
            "ready_for_ml5_pipeline_replay": False,
            "ready_for_ml6_holdout": False,
            "blockers": ["missing_dependency"],
        }
        return True, f"{path} valid", payload

    monkeypatch.setattr(audit, "validate_ref", fake_validate_ref)
    artifacts = artifact_paths(tmp_path)

    report = build_report(tmp_path, paths, artifacts)

    assert report["production_candidate_ready"] is False
    assert "ml1_candidate_not_ready" in report["blockers"]
    for name in FINAL_ARTIFACT_NAMES:
        assert f"missing_artifact:{name}" in report["blockers"]
    assert report["completion_summary"]["total_requirements"] == 10
    assert report["completion_summary"]["goal_ready"] is False


def test_wave1_requirement_title_tracks_current_source_route(tmp_path: Path, monkeypatch) -> None:
    paths = {}
    for spec in audit.READINESS_INPUTS:
        path = tmp_path / f"{spec['name']}.json"
        path.write_text("{}", encoding="utf-8")
        paths[spec["path_arg"]] = path

    def fake_validate_ref(path, schema, validator):
        payload = {
            "go_for_guarded_real_acquisition": False,
            "ready_for_ml1_candidate": False,
            "ready_for_ml2_ml3_parity": False,
            "ready_for_ml4_service_benchmark": False,
            "ready_for_ml5_pipeline_replay": False,
            "ready_for_ml6_holdout": False,
            "blockers": ["missing_dependency"],
        }
        return True, f"{path} valid", payload

    monkeypatch.setattr(audit, "validate_ref", fake_validate_ref)
    artifacts = artifact_paths(tmp_path)

    report = build_report(tmp_path, paths, artifacts)
    wave1 = next(
        item
        for item in report["completion_requirements"]
        if item["requirement_id"] == "wave1_governed_acquisition"
    )

    assert wave1["title"] == "Current governed source acquisition completed in isolated lab"
    assert "MalwareBazaar" not in wave1["title"]


def test_build_report_namespaces_lane_blockers(tmp_path: Path, monkeypatch) -> None:
    paths = {}
    for spec in audit.READINESS_INPUTS:
        path = tmp_path / f"{spec['name']}.json"
        path.write_text("{}", encoding="utf-8")
        paths[spec["path_arg"]] = path

    def fake_validate_ref(path, schema, validator):
        if path.name == "ml2_ml3_parity.json":
            return True, f"{path} valid", {"ready_for_ml2_ml3_parity": False, "blockers": ["wave2_ml1_readiness_blocked"]}
        if path.name == "ml5_pipeline_replay.json":
            return True, f"{path} valid", {"ready_for_ml5_pipeline_replay": False, "blockers": ["wave2_ml4_readiness_blocked"]}
        payload = {
            "go_for_guarded_real_acquisition": True,
            "ready_for_ml1_candidate": True,
            "ready_for_ml2_ml3_parity": True,
            "ready_for_ml4_service_benchmark": True,
            "ready_for_ml5_pipeline_replay": True,
            "ready_for_ml6_holdout": True,
            "blockers": [],
        }
        return True, f"{path} valid", payload

    monkeypatch.setattr(audit, "validate_ref", fake_validate_ref)
    artifacts = artifact_paths(tmp_path)

    report = build_report(tmp_path, paths, artifacts)

    assert "ml2_ml3_parity:wave2_ml1_readiness_blocked" in report["blockers"]
    assert "ml5_pipeline_replay:wave2_ml4_readiness_blocked" in report["blockers"]


def test_build_report_ready_when_all_lanes_and_artifacts_are_ready(tmp_path: Path, monkeypatch) -> None:
    paths = {}
    for spec in audit.READINESS_INPUTS:
        path = tmp_path / f"{spec['name']}.json"
        path.write_text("{}", encoding="utf-8")
        paths[spec["path_arg"]] = path

    def fake_validate_ref(path, schema, validator):
        payload = {
            "go_for_guarded_real_acquisition": True,
            "ready_for_ml1_candidate": True,
            "ready_for_ml2_ml3_parity": True,
            "ready_for_ml4_service_benchmark": True,
            "ready_for_ml5_pipeline_replay": True,
            "ready_for_ml6_holdout": True,
            "blockers": [],
        }
        return True, f"{path} valid", payload

    monkeypatch.setattr(audit, "validate_ref", fake_validate_ref)
    monkeypatch.setattr(
        audit,
        "artifact_state",
        lambda path, artifact_name="": {
            "path": str(path),
            "exists": True,
            "usable": True,
            "status": "usable",
        },
    )
    artifacts = artifact_paths(tmp_path)
    for path in artifacts.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    report = build_report(tmp_path, paths, artifacts)

    assert report["production_candidate_ready"] is True
    assert report["blockers"] == []
    assert {
        key: report["completion_summary"][key]
        for key in ("total_requirements", "proven", "incomplete", "missing", "goal_ready")
    } == {
        "total_requirements": 10,
        "proven": 10,
        "incomplete": 0,
        "missing": 0,
        "goal_ready": True,
    }
