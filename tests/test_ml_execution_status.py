from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ml_execution_plan import build_plan, write_handoff
import ml_execution_status as status_module
from ml_execution_status import build_status, render_markdown, write_status


def test_status_blocks_wave_1_without_data_root(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)

    status = build_status(handoff_dir=tmp_path, environ={})

    wave_1 = next(wave for wave in status["waves"] if wave["wave"] == 1)
    assert wave_1["launch_ready"] is False
    assert any("missing_env:TAMANDUA_ML_DATA_ROOT" in blocker for blocker in wave_1["blockers"])
    assert status["metadata"]["claim_boundary"].startswith("No-execution readiness status only")
    json.dumps(status)


def test_status_accepts_external_data_root_for_wave_1(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)
    external_root = tmp_path / "external-ml-data"

    status = build_status(
        handoff_dir=tmp_path,
        environ={"TAMANDUA_ML_DATA_ROOT": str(external_root), "TAMANDUA_MALWAREBAZAAR_AUTH_KEY": "redacted-test-key"},
    )

    wave_1 = next(wave for wave in status["waves"] if wave["wave"] == 1)
    assert wave_1["launch_ready"] is True
    env_state = next(item for item in status["required_env"] if item["name"] == "TAMANDUA_ML_DATA_ROOT")
    assert env_state["outside_repo"] is True


def test_status_emits_next_actions_for_ready_package_and_missing_env(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)
    external_root = tmp_path / "external-ml-data"

    status = build_status(
        handoff_dir=tmp_path,
        environ={"TAMANDUA_ML_DATA_ROOT": str(external_root), "TAMANDUA_MALWAREBAZAAR_AUTH_KEY": "redacted-test-key"},
    )

    launch_action = next(action for action in status["next_actions"] if action["action_type"] == "launch_package")
    ml1_wait_action = next(
        action
        for action in status["next_actions"]
        if action["action_type"] == "wait_for_dependency_evidence"
        and action["package_id"] == "ml1_train_candidate_and_model_card"
    )
    cutoff_action = next(
        action
        for action in status["next_actions"]
        if action["action_type"] == "set_required_env" and action["env"] == "TAMANDUA_ML_TRAINING_CUTOFF"
    )
    acquisition_package = next(package for package in status["packages"] if package["package_id"] == "ml_data_governed_acquisition")

    assert launch_action["package_id"] == "ml_data_governed_acquisition"
    assert launch_action["execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert "wave_1_real_acquisition_launcher.ps1" in launch_action["validation_command"]
    assert acquisition_package["status"] == "ready"
    assert acquisition_package["evidence_state"] == "ready_validation_only"
    assert ml1_wait_action["dependency_status"] == "ready"
    assert ml1_wait_action["dependency_evidence_state"] == "ready_validation_only"
    assert cutoff_action["placeholder"] == "<candidate-training-cutoff-iso8601>"


def test_status_applies_virusshare_source_decision_to_wave1_next_action(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)
    external_root = tmp_path / "external-ml-data"
    source_decision = tmp_path / "source-decision.json"
    source_decision.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-wave1-source-decision/v1",
                "kind": "MLWave1SourceDecision",
                "source": {
                    "virusshare_fallback_readiness": (
                        "docs/benchmarks/runs/20260620T-ml-virusshare-fallback-readiness-secret-hardened.json"
                    )
                },
                "source_status_summary": {
                    "selected_route": "virusshare_fallback",
                    "decision_status": "waiting_for_usable_virusshare_secret",
                },
            }
        ),
        encoding="utf-8",
    )

    status = build_status(
        handoff_dir=tmp_path,
        environ={
            "TAMANDUA_ML_DATA_ROOT": str(external_root),
            "TAMANDUA_MALWAREBAZAAR_AUTH_KEY": "redacted-test-key",
        },
        source_decision_path=source_decision,
    )

    launch_action = next(action for action in status["next_actions"] if action["action_type"] == "launch_package")
    virusshare_env = next(item for item in status["required_env"] if item["name"] == "VIRUSSHARE_API_KEY")

    assert status["source_plan"]["source_decision_route"] == "virusshare_fallback"
    assert launch_action["package_id"] == "ml_data_virusshare_fallback"
    assert launch_action["source_decision_status"] == "waiting_for_usable_virusshare_secret"
    assert "wave_1_virusshare_fallback_readiness_launcher.ps1" in launch_action["validation_command"]
    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute" in launch_action["execute_command"]
    assert launch_action["required_env"] == ["TAMANDUA_ML_DATA_ROOT", "VIRUSSHARE_API_KEY"]
    assert virusshare_env["present"] is False
    assert "wave_1_real_acquisition_launcher.ps1" not in launch_action["validation_command"]


def test_status_uses_virusshare_acquisition_validation_when_source_decision_ready(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)
    source_decision = tmp_path / "source-decision.json"
    source_decision.write_text(
        json.dumps(
            {
                "api_version": "tamandua.io/ml-wave1-source-decision/v1",
                "kind": "MLWave1SourceDecision",
                "source_status_summary": {
                    "selected_route": "virusshare_fallback",
                    "decision_status": "ready_for_guarded_virusshare_fallback",
                },
            }
        ),
        encoding="utf-8",
    )

    status = build_status(
        handoff_dir=tmp_path,
        environ={
            "TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"),
            "TAMANDUA_MALWAREBAZAAR_AUTH_KEY": "redacted-test-key",
        },
        source_decision_path=source_decision,
    )

    launch_action = next(action for action in status["next_actions"] if action["action_type"] == "launch_package")

    assert launch_action["package_id"] == "ml_data_virusshare_fallback"
    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1" in launch_action["validation_command"]


def test_status_emits_post_acquisition_refresh_before_manifest_publish_when_receipt_not_ready(tmp_path: Path, monkeypatch) -> None:
    published_manifest = tmp_path / "published" / "ml-prod-candidate-v1-dataset-manifest.json"
    monkeypatch.setattr(status_module, "DATASET_MANIFEST_ARTIFACT", str(published_manifest))
    write_handoff(build_plan(environ={}), tmp_path)
    external_root = tmp_path / "external-ml-data"
    production_manifest = external_root / "production" / "manifest.json"
    production_manifest.parent.mkdir(parents=True)
    production_manifest.write_text(json.dumps({"splits": {"train": []}}), encoding="utf-8")

    status = build_status(
        handoff_dir=tmp_path,
        environ={"TAMANDUA_ML_DATA_ROOT": str(external_root)},
    )

    action = status["next_actions"][0]

    assert action["action_type"] == "refresh_post_acquisition_receipts"
    assert action["package_id"] == "ml_data_governed_acquisition"
    assert action["source_artifact"] == str(production_manifest.resolve())
    assert action["execute_guard_env"] is None
    assert "wave_1_post_acquisition_refresh_launcher.ps1" in action["validation_command"]


def test_status_emits_manifest_publish_action_after_receipt_ready(tmp_path: Path, monkeypatch) -> None:
    published_manifest = tmp_path / "published" / "ml-prod-candidate-v1-dataset-manifest.json"
    monkeypatch.setattr(status_module, "DATASET_MANIFEST_ARTIFACT", str(published_manifest))
    monkeypatch.setattr(status_module, "acquisition_receipt_ready", lambda: True)
    write_handoff(build_plan(environ={}), tmp_path)
    external_root = tmp_path / "external-ml-data"
    production_manifest = external_root / "production" / "manifest.json"
    production_manifest.parent.mkdir(parents=True)
    production_manifest.write_text(json.dumps({"splits": {"train": []}}), encoding="utf-8")

    status = build_status(
        handoff_dir=tmp_path,
        environ={"TAMANDUA_ML_DATA_ROOT": str(external_root)},
    )

    action = status["next_actions"][0]

    assert action["action_type"] == "publish_dataset_manifest"
    assert action["package_id"] == "ml_data_governed_acquisition"
    assert action["artifact"] == str(published_manifest)
    assert action["source_artifact"] == str(production_manifest.resolve())
    assert action["execute_guard_env"] == "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
    assert "Sanitized dataset manifest was not published" in action["validation_command"]
    assert "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = ''1''" in action["validation_command"]
    assert "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue" in action["validation_command"]
    assert "wave_1_manifest_publish_launcher.ps1" in action["execute_command"]
    assert "publish_dataset_manifest.py" not in action["execute_command"]


def test_status_lists_required_launchers_per_wave(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)

    status = build_status(
        handoff_dir=tmp_path,
        environ={"TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"), "TAMANDUA_MALWAREBAZAAR_AUTH_KEY": "redacted-test-key"},
    )

    wave_1 = next(wave for wave in status["waves"] if wave["wave"] == 1)
    wave_2 = next(wave for wave in status["waves"] if wave["wave"] == 2)
    wave_1_launcher_names = {launcher["name"] for launcher in wave_1["handoff"]["required_launchers"]}
    launcher_names = {launcher["name"] for launcher in wave_2["handoff"]["required_launchers"]}

    assert "wave_1_real_acquisition_launcher.ps1" in wave_1_launcher_names
    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1" in wave_1_launcher_names
    assert "wave_1_virusshare_fallback_readiness_launcher.ps1" in wave_1_launcher_names
    assert "wave_2_ml1_candidate_launcher.ps1" in launcher_names
    assert "wave_2_ml2_ml3_parity_launcher.ps1" in launcher_names
    assert "wave_2_ml4_service_launcher.ps1" in launcher_names


def test_status_lists_global_readiness_refresh_launcher(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)

    status = build_status(handoff_dir=tmp_path, environ={})

    launcher = next(item for item in status["global_launchers"] if item["name"] == "ml_readiness_refresh_launcher.ps1")
    assert launcher["exists"] is True
    assert "No-execution refresh only" in launcher["claim_boundary"]
    benchmark_launcher = next(item for item in status["global_launchers"] if item["name"] == "ml_benchmark_refresh_launcher.ps1")
    assert benchmark_launcher["exists"] is True
    assert "No-execution benchmark refresh only" in benchmark_launcher["claim_boundary"]
    prelab_launcher = next(item for item in status["global_launchers"] if item["name"] == "ml_prelab_validation_launcher.ps1")
    assert prelab_launcher["exists"] is True
    assert "No-execution pre-lab validation only" in prelab_launcher["claim_boundary"]


def test_status_tracks_ml6_training_cutoff_env(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)

    status = build_status(
        handoff_dir=tmp_path,
        environ={
            "TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data"),
            "TAMANDUA_ML_TRAINING_CUTOFF": "<candidate-training-cutoff-iso8601>",
        },
    )

    cutoff_state = next(item for item in status["required_env"] if item["name"] == "TAMANDUA_ML_TRAINING_CUTOFF")
    ml6 = next(package for package in status["packages"] if package["package_id"] == "ml6_cross_time_holdout")

    assert cutoff_state["present"] is False
    assert cutoff_state["placeholder"] is True
    assert "missing_env:TAMANDUA_ML_TRAINING_CUTOFF" in ml6["blockers"]


def test_status_blocks_wave_when_required_launcher_missing(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)
    (tmp_path / "wave_2_ml4_service_launcher.ps1").unlink()

    status = build_status(
        handoff_dir=tmp_path,
        environ={"TAMANDUA_ML_DATA_ROOT": str(tmp_path / "external-ml-data")},
    )

    wave_2 = next(wave for wave in status["waves"] if wave["wave"] == 2)

    assert wave_2["launch_ready"] is False
    assert "missing_launcher:wave_2_ml4_service_launcher.ps1" in wave_2["blockers"]


def test_status_rejects_data_root_inside_repo(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)
    inside_repo = ROOT / "apps" / "tamandua_ml" / "data"

    status = build_status(
        handoff_dir=tmp_path,
        environ={"TAMANDUA_ML_DATA_ROOT": str(inside_repo)},
    )

    wave_1 = next(wave for wave in status["waves"] if wave["wave"] == 1)
    assert wave_1["launch_ready"] is False
    assert any("TAMANDUA_ML_DATA_ROOT_not_outside_repo" in blocker for blocker in wave_1["blockers"])


def test_markdown_lists_wave_blockers(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path)
    status = build_status(handoff_dir=tmp_path, environ={})

    markdown = render_markdown(status)

    assert "# ML Execution Status" in markdown
    assert "missing_env:TAMANDUA_ML_DATA_ROOT" in markdown
    assert "Evidence state" in markdown
    assert "## Next Actions" in markdown
    assert "wave_1_real_acquisition_launcher.ps1" in markdown
    assert "No-execution readiness status only" in markdown


def test_write_status_materializes_json_and_markdown(tmp_path: Path) -> None:
    write_handoff(build_plan(environ={}), tmp_path / "handoff")
    status = build_status(handoff_dir=tmp_path / "handoff", environ={})

    write_status(status, tmp_path / "status.json", tmp_path / "status.md")

    assert (tmp_path / "status.json").exists()
    assert (tmp_path / "status.md").exists()
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))["kind"] == "MLExecutionStatus"
