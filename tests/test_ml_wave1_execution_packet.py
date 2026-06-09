import sys
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_execution_packet as packet  # noqa: E402


def test_build_packet_from_canonical_brief_is_safe_handoff() -> None:
    brief = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-wave1-operator-launch-brief.json"

    report = packet.build_packet(report_id="test", brief_path=brief)

    assert report["safe_to_hand_to_operator"] is True
    assert report["blockers"] == []
    assert report["source"]["source_operator_launch_brief_summary"]["ready_for_operator"] is True
    assert report["source"]["source_operator_launch_brief_summary"]["checks"] == len(
        set(report["source"]["source_operator_launch_brief_summary"]["check_names"])
    )
    assert report["source"]["source_operator_launch_brief_summary"]["next_action_safety_assertions_passed"] is True
    assert report["source"]["source_operator_launch_brief_summary"]["next_action_safety_assertions"]["data_root_outside_repo"] is True
    assert report["source"]["source_operator_launch_brief_summary"]["ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_operator_launch_brief_summary"]["ml_lab_standby_enabled_guards"] == []
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in report["source"]["source_operator_launch_brief_summary"]["ml_lab_standby_required_unset_guard_env"]
    assert report["source"]["lab_transcript_template"].endswith("20260604T-ml-wave1-real-acquisition-transcript.template.json")
    assert report["authorized_acquisition"]["transcript_template"] == report["source"]["lab_transcript_template"]
    acquisition_command = report["authorized_acquisition"]["acquisition_command"]
    assert "download_production_dataset.py" in acquisition_command
    assert "--resume" in acquisition_command
    assert "--yes" in acquisition_command
    assert "--vx-inventory" in acquisition_command
    assert report["authorized_acquisition"]["acquisition_command_sha256"] == hashlib.sha256(
        acquisition_command.encode("utf-8")
    ).hexdigest()
    assert report["source"]["source_operator_launch_brief_summary"]["operator_sequence_modes"][:5] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "post_acquisition_refresh",
        "post_acquisition_publish",
    ]
    assert [step["mode"] for step in report["operator_sequence"][:5]] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "post_acquisition_refresh",
        "post_acquisition_publish",
    ]
    assert report["operator_sequence"][2]["command"] == report["commands"]["execute"]["command"]
    assert report["operator_sequence"][2]["required_env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
    source_summary = report["source"]["source_operator_launch_brief_summary"]
    assert source_summary["operator_sequence_modes_sha256"] == packet.stable_sha256(
        source_summary["operator_sequence_modes"]
    )
    assert source_summary["operator_commands_by_mode_sha256"] == packet.stable_sha256(
        {mode: report["commands"][mode]["command"] for mode in source_summary["operator_sequence_modes"]}
    )
    assert source_summary["validation_only_command_count"] == 3
    assert source_summary["guarded_execute_command_count"] == 2
    assert source_summary["guarded_required_env_count"] == 2
    assert source_summary["command_guard_boundary_preserved"] is True
    assert report["commands"]["prelab_validation"]["required_env"]["TAMANDUA_ML_DATA_ROOT"]
    assert "ml_prelab_validation_launcher.ps1" in report["commands"]["prelab_validation"]["command"]
    assert "-Execute" not in report["commands"]["prelab_validation"]["command"]
    assert report["commands"]["execute"]["required_env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
    assert "-Execute" in report["commands"]["execute"]["command"]
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1" not in report["commands"]["execute"]["command"]
    assert report["commands"]["post_acquisition_refresh"]["required_env"]["TAMANDUA_ML_DATA_ROOT"]
    assert "wave_1_post_acquisition_refresh_launcher.ps1" in report["commands"]["post_acquisition_refresh"]["command"]
    assert "-Execute" not in report["commands"]["post_acquisition_refresh"]["command"]
    assert report["commands"]["post_acquisition_publish"]["required_env"]["TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"] == "1"
    assert "wave_1_manifest_publish_launcher.ps1" in report["commands"]["post_acquisition_publish"]["command"]
    assert "publish_dataset_manifest.py" not in report["commands"]["post_acquisition_publish"]["command"]
    assert any("ml_prelab_validation_launcher.ps1" in item for item in report["operator_checklist"])
    assert any("ml-lab-standby-readiness" in item and "ml-local-training-readiness" in item for item in report["operator_checklist"])
    assert any(item["scope"] == "external_lab_only" for item in report["artifact_expectations"])
    assert any(item["scope"] == "repo_no_execution_receipt" for item in report["artifact_expectations"])
    assert any(item["scope"] == "repo_hash_only_manifest" for item in report["artifact_expectations"])


def test_render_markdown_lists_forbidden_actions() -> None:
    brief = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-wave1-operator-launch-brief.json"
    report = packet.build_packet(report_id="test", brief_path=brief)

    markdown = packet.render_markdown(report)

    assert "Forbidden Actions" in markdown
    assert "Operator Sequence" in markdown
    assert "Authorized Acquisition Command" in markdown
    assert report["authorized_acquisition"]["acquisition_command_sha256"] in markdown
    assert "Do not copy raw samples into the repository." in markdown
