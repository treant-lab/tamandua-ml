from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_next_operator_packet as packet  # noqa: E402


def test_operator_packet_holds_ml_publication_and_redacts_secret(monkeypatch, tmp_path: Path) -> None:
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text("{}", encoding="utf-8")

    def fake_load_json(path: Path) -> dict:
        assert path == authorization_path
        return {
            "kind": "MLNextGateAuthorizationPacket",
            "authorized_for_guarded_execution": False,
            "authorization": {
                "package_id": "ml_data_virusshare_fallback",
                "validation_command": ".\\handoff\\wave_1_virusshare_fallback_readiness_launcher.ps1",
                "execute_command": ".\\handoff\\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute",
                "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            },
            "source_status_summary": {
                "virusshare_fallback_blockers": [
                    "virusshare_api_key_present",
                    "virusshare_api_key_not_placeholder",
                ],
                "virusshare_fallback_readiness_ready": False,
                "source_decision_selected_route": "virusshare_fallback",
                "virusshare_api_key_required": True,
                "benchmark_standalone_detection_surface_covered": True,
                "benchmark_agent_onnx_detection_surface_covered": True,
                "benchmark_tamandua_detection_surface_covered": True,
                "benchmark_detection_surface_contract_ready": True,
                "next_unproven_requirement_id": "wave1_governed_acquisition",
                "goal_missing_requirements": 40,
                "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
                "wave1_pre_execution_transcript_contract_valid_before_run": False,
                "wave1_pre_execution_transcript_contract_missing_before_run": True,
                "wave1_acceptance_intake_transcript_contract_validation": "failed",
                "wave1_acceptance_intake_transcript_contract_valid": False,
                "wave1_transcript_contract_valid_for_manifest_publish": False,
            },
            "operator_sequence": [
                {"mode": "validation_only", "command": ".\\handoff\\wave_1_virusshare_fallback_readiness_launcher.ps1"},
                {
                    "mode": "guarded_execute",
                    "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
                    "command": ".\\handoff\\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute",
                    "required_env": {
                        "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
                        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
                        "VIRUSSHARE_API_KEY": "<from isolated lab secret store>",
                    },
                    "guard_cleanup_command": (
                        "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue; "
                        "Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue"
                    ),
                },
            ],
            "post_execution_sequence": [
                {"mode": "post_acquisition_refresh", "command": ".\\handoff\\wave_1_post_acquisition_refresh_launcher.ps1"},
                {
                    "mode": "guarded_manifest_publish",
                    "guard_set_command": "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'",
                    "command": ".\\handoff\\wave_1_manifest_publish_launcher.ps1 -Execute",
                    "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue",
                },
                {"mode": "post_manifest_refresh", "command": ".\\handoff\\wave_1_post_acquisition_refresh_launcher.ps1"},
            ],
            "vx_policy": {
                "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                "vx_download_authorized_by_this_packet": False,
                "vx_inventory_metadata_only": True,
                "vx_samples_allowed_in_training_splits": False,
            },
            "checks": [{"name": "virusshare_fallback_readiness_ready", "passed": False}],
        }

    monkeypatch.setattr(packet, "load_json", fake_load_json)

    report = packet.build_report(report_id="test", authorization_packet_path=authorization_path)

    assert report["operator_decision"]["ready_for_guarded_execution"] is False
    assert report["operator_decision"]["publication_decision"] == "hold_do_not_push"
    assert report["operator_decision"]["blockers"] == [
        "virusshare_api_key_present",
        "virusshare_api_key_not_placeholder",
    ]
    assert report["commands"]["guarded_execute"]["required_env"]["VIRUSSHARE_API_KEY"] == (
        "<redacted: isolated lab secret store>"
    )
    assert report["safety_invariants"]["vx_download_authorized_by_this_packet"] is False
    assert report["safety_invariants"]["raw_samples_allowed_in_git"] is False
    assert report["source_auth"] == {
        "selected_route": "virusshare_fallback",
        "env": "VIRUSSHARE_API_KEY",
        "required_for_selected_route": True,
        "present": False,
        "value_redacted": "absent",
        "operator_note": report["source_auth"]["operator_note"],
    }
    assert "secret store" in report["source_auth"]["operator_note"]
    assert report["pre_run_transcript_state"]["acceptance_intake_contract_validation"] == "failed"
    assert report["pre_run_transcript_state"]["valid_for_manifest_publish"] is False
    assert "fresh guarded acquisition transcript" in report["pre_run_transcript_state"]["operator_note"]
    assert report["downstream_benchmark_surfaces"] == {
        "standalone_model_detection": True,
        "agent_onnx_detection": True,
        "tamandua_platform_replay_detection": True,
        "detection_surface_contract_ready": True,
        "next_unproven_requirement": "wave1_governed_acquisition",
        "pending_requirement_count": 40,
    }
    assert report["source_status_summary"]["failed_checks"] == 0
    assert all(check["passed"] for check in report["checks"])

    markdown = packet.render_markdown(report)
    assert "ML mirror publication decision: `hold_do_not_push`" in markdown
    assert "$env:VIRUSSHARE_API_KEY = '<redacted: isolated lab secret store>'" in markdown
    assert "## Source Auth" in markdown
    assert "## Pre-Run Transcript" in markdown
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in markdown
    assert "20260604T-ml-wave1-real-acquisition-transcript.json" in markdown


def test_operator_packet_for_env_remediation_has_no_guarded_commands(monkeypatch, tmp_path: Path) -> None:
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text("{}", encoding="utf-8")

    def fake_load_json(path: Path) -> dict:
        assert path == authorization_path
        return {
            "kind": "MLNextGateAuthorizationPacket",
            "authorized_for_guarded_execution": False,
            "authorization": {
                "package_id": "ml_data_governed_acquisition",
                "action_type": "set_required_env",
                "validation_command": None,
                "execute_command": None,
                "execute_guard_env": None,
            },
            "source_status_summary": {
                "virusshare_fallback_blockers": [
                    "virusshare_api_key_present",
                    "virusshare_api_key_not_placeholder",
                ],
                "virusshare_fallback_readiness_ready": False,
                "source_decision_selected_route": "virusshare_fallback",
                "benchmark_standalone_detection_surface_covered": True,
                "benchmark_agent_onnx_detection_surface_covered": True,
                "benchmark_tamandua_detection_surface_covered": True,
                "benchmark_detection_surface_contract_ready": True,
                "next_unproven_requirement_id": "wave1_governed_acquisition",
                "goal_missing_requirements": 40,
                "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
                "wave1_pre_execution_transcript_contract_valid_before_run": False,
                "wave1_pre_execution_transcript_contract_missing_before_run": True,
                "wave1_acceptance_intake_transcript_contract_validation": "failed",
                "wave1_acceptance_intake_transcript_contract_valid": False,
                "wave1_transcript_contract_valid_for_manifest_publish": False,
            },
            "operator_sequence": [],
            "post_execution_sequence": [],
            "vx_policy": {
                "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                "vx_download_authorized_by_this_packet": False,
                "vx_inventory_metadata_only": True,
                "vx_samples_allowed_in_training_splits": False,
            },
            "checks": [{"name": "next_gate_is_wave1_governed_acquisition", "passed": False}],
        }

    monkeypatch.setattr(packet, "load_json", fake_load_json)

    report = packet.build_report(report_id="test", authorization_packet_path=authorization_path)
    markdown = packet.render_markdown(report)

    assert report["operator_decision"]["ready_for_guarded_execution"] is False
    assert report["operator_decision"]["blockers"] == [
        "virusshare_api_key_present",
        "virusshare_api_key_not_placeholder",
        "missing_env:TAMANDUA_ML_DATA_ROOT",
        "missing_env:VIRUSSHARE_API_KEY",
    ]
    assert set(report["commands"]) == {"env_remediation"}
    assert report["source_auth"]["present"] is False
    assert report["source_auth"]["value_redacted"] == "absent"
    assert report["pre_run_transcript_state"]["valid_for_manifest_publish"] is False
    assert report["commands"]["env_remediation"]["required_env"]["VIRUSSHARE_API_KEY"] == (
        "<redacted: isolated lab secret store>"
    )
    assert "No guarded execution is authorized by this packet." in markdown
    assert "-Execute" not in markdown
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'" not in markdown


def test_operator_packet_governed_acquisition_does_not_require_virusshare(monkeypatch, tmp_path: Path) -> None:
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text("{}", encoding="utf-8")

    def fake_load_json(path: Path) -> dict:
        assert path == authorization_path
        return {
            "kind": "MLNextGateAuthorizationPacket",
            "authorized_for_guarded_execution": True,
            "authorization": {
                "package_id": "ml_data_governed_acquisition",
                "action_type": "launch_package",
                "validation_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                "execute_command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            },
            "source_status_summary": {
                "effective_source_route": "malwarebazaar_governed_acquisition",
                "effective_source_auth_env": "TAMANDUA_MALWAREBAZAAR_AUTH_KEY",
                "malwarebazaar_auth_key_required": True,
                "malwarebazaar_auth_key_present": True,
                "virusshare_fallback_blockers": [
                    "virusshare_api_key_present",
                    "virusshare_api_key_not_placeholder",
                ],
                "virusshare_fallback_readiness_ready": False,
                "source_decision_selected_route": "virusshare_fallback",
                "benchmark_standalone_detection_surface_covered": True,
                "benchmark_agent_onnx_detection_surface_covered": True,
                "benchmark_tamandua_detection_surface_covered": True,
                "benchmark_detection_surface_contract_ready": True,
                "next_unproven_requirement_id": "wave1_governed_acquisition",
                "goal_missing_requirements": 9,
                "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
                "wave1_pre_execution_transcript_contract_valid_before_run": False,
                "wave1_pre_execution_transcript_contract_missing_before_run": True,
                "wave1_acceptance_intake_transcript_contract_validation": "missing",
                "wave1_acceptance_intake_transcript_contract_valid": False,
                "wave1_transcript_contract_valid_for_manifest_publish": False,
            },
            "operator_sequence": [
                {"mode": "validation_only", "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1"},
                {
                    "mode": "guarded_execute",
                    "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
                    "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                    "required_env": {
                        "TAMANDUA_ML_DATA_ROOT": "D:\\tamandua_ml_lab",
                        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1",
                    },
                    "guard_cleanup_command": (
                        "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue"
                    ),
                },
            ],
            "post_execution_sequence": [
                {"mode": "post_acquisition_refresh", "command": ".\\handoff\\wave_1_post_acquisition_refresh_launcher.ps1"},
                {
                    "mode": "guarded_manifest_publish",
                    "guard_set_command": "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'",
                    "command": ".\\handoff\\wave_1_manifest_publish_launcher.ps1 -Execute",
                    "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue",
                },
                {"mode": "post_manifest_refresh", "command": ".\\handoff\\wave_1_post_acquisition_refresh_launcher.ps1"},
            ],
            "vx_policy": {
                "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
                "vx_download_authorized_by_this_packet": False,
                "vx_inventory_metadata_only": True,
                "vx_samples_allowed_in_training_splits": False,
            },
            "checks": [{"name": "next_action_validation_run_ready", "passed": True}],
        }

    monkeypatch.setattr(packet, "load_json", fake_load_json)

    report = packet.build_report(report_id="test", authorization_packet_path=authorization_path)
    markdown = packet.render_markdown(report)

    assert report["operator_decision"]["ready_for_guarded_execution"] is True
    assert report["operator_decision"]["publication_decision"] == "hold_do_not_push"
    assert report["operator_decision"]["blockers"] == []
    assert report["source_auth"]["selected_route"] == "malwarebazaar_governed_acquisition"
    assert report["source_auth"]["env"] == "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
    assert report["source_auth"]["present"] is True
    assert report["source_status_summary"]["blocker_count"] == 0
    assert "VIRUSSHARE_API_KEY" not in markdown
    assert "wave_1_real_acquisition_launcher.ps1 -Execute" in markdown
