from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_operator_launch_brief as brief  # noqa: E402


def test_build_report_marks_ready_and_emits_guarded_operator_sequence(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    publish_launcher = tmp_path / "wave_1_manifest_publish_launcher.ps1"
    publish_launcher.write_text("Write-Host publish", encoding="utf-8")
    refresh_launcher = tmp_path / "wave_1_post_acquisition_refresh_launcher.ps1"
    refresh_launcher.write_text("Write-Host refresh", encoding="utf-8")
    prelab_launcher = tmp_path / "ml_prelab_validation_launcher.ps1"
    prelab_launcher.write_text("Write-Host prelab", encoding="utf-8")
    transcript_template = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
    transcript_template.write_text("{}", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    canonical_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"

    monkeypatch.setattr(brief, "validate_artifact", lambda *args: (True, f"{args[0]} valid"))

    def fake_load_json(path: Path) -> dict:
        name = path.name
        if "next-action" in name:
            return {
                "mode": "validation_only",
                "returncode": 0,
                "action": {"package_id": "ml_data_governed_acquisition", "wave": 1},
                "validation_scope": {"scope_type": "selected_action_only", "full_platform_sweep": False},
                "safety_assertions": {
                    "command_validation_only": True,
                    "execute_guard_absent": True,
                    "selected_action_only": True,
                    "no_success_stderr": True,
                    "no_real_operation_evidence": True,
                    "guarded_command_printed": True,
                    "no_real_acquisition_evidence": True,
                    "guarded_would_run_command_printed": True,
                    "data_root_outside_repo": True,
                },
            }
        if "status" in name:
            return {
                "next_actions": [
                    {
                        "priority": 1,
                        "package_id": "ml_data_governed_acquisition",
                        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    }
                ]
            }
        if "lab-standby" in name:
            return {
                "configuration": {
                    "required_unset_guard_env": [
                        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                        "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
                        "TAMANDUA_ALLOW_ML_TRAINING",
                        "TAMANDUA_ALLOW_ML_PARITY",
                        "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
                        "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
                        "TAMANDUA_ALLOW_ML_HOLDOUT",
                        "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                    ]
                },
                "source_status_summary": {"ml_execution_guards_unset": True},
                "checks": [
                    {
                        "name": "ml_execution_guards_unset",
                        "passed": True,
                        "detail": "enabled_guards=[]",
                        "enabled_guards": [],
                    }
                ],
            }
        if "go" in name:
            return {"go_for_guarded_real_acquisition": True}
        return {"passed": True, "returncode": 1}

    monkeypatch.setattr(brief, "load_json", fake_load_json)

    report = brief.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        readiness_path=tmp_path / "readiness.json",
        dry_run_path=tmp_path / "dry-run.json",
        go_no_go_path=tmp_path / "go-no-go.json",
        execute_guard_path=tmp_path / "execute-guard.json",
        next_action_run_path=tmp_path / "next-action.run.json",
        lab_standby_readiness_path=tmp_path / "lab-standby.json",
        local_training_readiness_path=tmp_path / "local-training.json",
        launcher=launcher,
        data_root=data_root,
        canonical_manifest=canonical_manifest,
        transcript_template=transcript_template,
    )

    assert report["ready_for_operator"] is True
    assert report["source_status_summary"]["ready_for_operator"] is True
    assert report["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source_status_summary"]["operator_sequence_modes"][:5] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "post_acquisition_refresh",
        "post_acquisition_publish",
    ]
    assert report["source_status_summary"]["operator_sequence_modes_sha256"] == brief.stable_sha256(
        report["source_status_summary"]["operator_sequence_modes"]
    )
    assert report["source_status_summary"]["operator_command_modes"] == [
        "execute",
        "post_acquisition_publish",
        "post_acquisition_refresh",
        "prelab_validation",
        "validation_only",
    ]
    assert report["source_status_summary"]["operator_commands_by_mode"]["execute"] == report["operator_sequence"][2]["command"]
    assert report["source_status_summary"]["operator_commands_by_mode_sha256"] == brief.stable_sha256(
        report["source_status_summary"]["operator_commands_by_mode"]
    )
    assert report["source_status_summary"]["validation_only_command_count"] == 3
    assert report["source_status_summary"]["guarded_execute_command_count"] == 2
    assert report["source_status_summary"]["guarded_required_env_count"] == 2
    assert report["source_status_summary"]["command_guard_boundary_preserved"] is True
    assert report["source_status_summary"]["ml_lab_standby_guards_unset"] is True
    assert report["source_status_summary"]["ml_lab_standby_enabled_guards"] == []
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in report["source_status_summary"]["ml_lab_standby_required_unset_guard_env"]
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_present"] is False
    assert report["vx_policy"]["vx_download_authorized_by_this_brief"] is False
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_allowed_in_training_splits"] is False
    assert report["source_status_summary"]["vx_download_authorized_by_operator_brief"] is False
    assert report["source_status_summary"]["vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["vx_samples_allowed_in_training_splits"] is False
    vx_check = next(check for check in report["checks"] if check["name"] == "vx_policy_metadata_only_boundary")
    assert vx_check["passed"] is True
    assert report["source_status_summary"]["configuration_paths"]["data_root"] == str(data_root)
    assert report["source_status_summary"]["configuration_paths"]["lab_transcript_template"] == str(transcript_template)
    assert report["configuration"]["prelab_validation_launcher"].endswith("ml_prelab_validation_launcher.ps1")
    assert report["configuration"]["lab_transcript_template"].endswith(
        "ml-wave1-real-acquisition-transcript.template.json"
    )
    assert report["operator_sequence"][0]["mode"] == "prelab_validation"
    assert report["operator_sequence"][0]["required_env"]["TAMANDUA_ML_DATA_ROOT"] == str(data_root)
    assert "ml_prelab_validation_launcher.ps1" in report["operator_sequence"][0]["command"]
    assert "-Execute" not in report["operator_sequence"][0]["command"]
    assert report["operator_sequence"][1]["mode"] == "validation_only"
    assert "-Execute" not in report["operator_sequence"][1]["command"]
    assert report["operator_sequence"][2]["required_env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
    assert report["operator_sequence"][2]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'"
    assert (
        report["operator_sequence"][2]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue"
    )
    assert "-Execute" in report["operator_sequence"][2]["command"]
    assert "transcript" in report["operator_sequence"][2]["claim_boundary"]
    assert report["operator_sequence"][3]["mode"] == "post_acquisition_refresh"
    assert report["operator_sequence"][3]["required_env"]["TAMANDUA_ML_DATA_ROOT"] == str(data_root)
    assert "wave_1_post_acquisition_refresh_launcher.ps1" in report["operator_sequence"][3]["command"]
    assert "-Execute" not in report["operator_sequence"][3]["command"]
    assert "transcript" in report["operator_sequence"][3]["claim_boundary"]
    assert report["operator_sequence"][4]["required_env"]["TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"] == "1"
    assert report["operator_sequence"][4]["required_env"]["TAMANDUA_ML_DATA_ROOT"] == str(data_root)
    assert report["operator_sequence"][4]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'"
    assert (
        report["operator_sequence"][4]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue"
    )
    assert "wave_1_manifest_publish_launcher.ps1" in report["operator_sequence"][4]["validation_command"]
    assert "wave_1_manifest_publish_launcher.ps1" in report["operator_sequence"][4]["command"]
    assert "publish_dataset_manifest.py" not in report["operator_sequence"][4]["command"]


def test_build_report_blocks_when_manifest_already_exists(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    publish_launcher = tmp_path / "wave_1_manifest_publish_launcher.ps1"
    publish_launcher.write_text("Write-Host publish", encoding="utf-8")
    refresh_launcher = tmp_path / "wave_1_post_acquisition_refresh_launcher.ps1"
    refresh_launcher.write_text("Write-Host refresh", encoding="utf-8")
    prelab_launcher = tmp_path / "ml_prelab_validation_launcher.ps1"
    prelab_launcher.write_text("Write-Host prelab", encoding="utf-8")
    transcript_template = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.template.json"
    transcript_template.write_text("{}", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    production_manifest = data_root / "production" / "manifest.json"
    production_manifest.parent.mkdir(parents=True)
    production_manifest.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(brief, "validate_artifact", lambda *args: (True, f"{args[0]} valid"))
    def fake_load_json(path: Path) -> dict:
        if "next-action" in path.name:
            return {
                "mode": "validation_only",
                "returncode": 0,
                "action": {"package_id": "ml_data_governed_acquisition", "wave": 1},
                "validation_scope": {"scope_type": "selected_action_only", "full_platform_sweep": False},
                "safety_assertions": {
                    "command_validation_only": True,
                    "execute_guard_absent": True,
                    "selected_action_only": True,
                    "no_success_stderr": True,
                    "no_real_operation_evidence": True,
                    "guarded_command_printed": True,
                    "no_real_acquisition_evidence": True,
                    "guarded_would_run_command_printed": True,
                    "data_root_outside_repo": True,
                },
            }
        return {
            "next_actions": [
                {
                    "priority": 1,
                    "package_id": "ml_data_governed_acquisition",
                    "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                }
            ],
            "go_for_guarded_real_acquisition": True,
            "passed": True,
            "returncode": 1,
            "configuration": {
                "required_unset_guard_env": [
                    "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                    "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
                    "TAMANDUA_ALLOW_ML_TRAINING",
                    "TAMANDUA_ALLOW_ML_PARITY",
                    "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
                    "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
                    "TAMANDUA_ALLOW_ML_HOLDOUT",
                    "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                ]
            },
            "source_status_summary": {"ml_execution_guards_unset": True},
            "checks": [{"name": "ml_execution_guards_unset", "passed": True, "detail": "enabled_guards=[]", "enabled_guards": []}],
        }

    monkeypatch.setattr(brief, "load_json", fake_load_json)

    report = brief.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        readiness_path=tmp_path / "readiness.json",
        dry_run_path=tmp_path / "dry-run.json",
        go_no_go_path=tmp_path / "go-no-go.json",
        execute_guard_path=tmp_path / "execute-guard.json",
        next_action_run_path=tmp_path / "next-action.run.json",
        lab_standby_readiness_path=tmp_path / "lab-standby.json",
        local_training_readiness_path=tmp_path / "local-training.json",
        launcher=launcher,
        data_root=data_root,
        canonical_manifest=tmp_path / "ml-prod-candidate-v1-dataset-manifest.json",
        transcript_template=transcript_template,
    )

    assert report["ready_for_operator"] is False
    assert report["source_status_summary"]["ready_for_operator"] is False
    assert report["source_status_summary"]["production_manifest_absent"] is False
    manifest_check = next(
        check for check in report["checks"] if check["name"] == "production_manifest_absent_before_operator_run"
    )
    assert manifest_check["passed"] is False
