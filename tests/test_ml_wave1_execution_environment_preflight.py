from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_execution_environment_preflight as preflight  # noqa: E402


def _fake_checklist() -> dict:
    missing_requirement_ids = ["wave1_governed_acquisition", "wave1_sanitized_manifest"]
    evidence_status_summary = {
        "total_required_evidence": 16,
        "present_required_evidence": 4,
        "usable_required_evidence": 1,
        "missing_required_evidence": 12,
        "unusable_present_required_evidence": 3,
        "by_status": {"blocked_artifact": 3, "missing": 12, "usable": 1},
    }
    next_unproven_requirement = {
        "id": "wave1_governed_acquisition",
        "phase": "01-wave1-manifest-publication",
        "phase_state": "ready_validation_only",
        "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
        "pending_targets": ["manifest_publish_receipt_incomplete"],
        "required_evidence": ["docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"],
        "missing_or_unusable_evidence": ["docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"],
    }
    return {
        "operator_sequence": [
            {
                "step": 1,
                "mode": "validation_only",
                "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1",
                "required_env": {},
                "claim_boundary": "Validation-only; does not set guards or execute acquisition.",
            },
            {
                "step": 2,
                "mode": "guarded_execute",
                "guard_set_command": "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'",
                "command": ".\\handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
                "required_env": {"TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1"},
                "guard_cleanup_command": "Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue",
                "claim_boundary": "Guarded execution in the isolated malware lab only.",
            },
        ],
        "vx_policy": {
            "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "vx_archive_download_guard_present": False,
            "vx_download_authorized_by_this_packet": False,
            "vx_inventory_metadata_only": True,
            "vx_samples_allowed_in_training_splits": False,
            "vx_guard_must_remain_unset_for_wave1_acquisition": True,
        },
        "source_status_summary": {
            "operator_sequence_ready": True,
            "goal_snapshot_anchor_check_passed": True,
            "transcript_contract_validation_before_run": "missing",
            "transcript_contract_valid_before_run": False,
            "transcript_contract_missing_before_run": True,
            "wave1_pre_execution_transcript_contract_validation_before_run": "missing",
            "wave1_pre_execution_transcript_contract_valid_before_run": False,
            "wave1_pre_execution_transcript_contract_missing_before_run": True,
            "wave1_acceptance_intake_transcript_contract_validation": "missing",
            "wave1_acceptance_intake_transcript_contract_valid": False,
            "wave1_transcript_contract_valid_for_manifest_publish": False,
            "goal_complete": False,
            "completion_state": "partial_evidence",
            "goal_missing_requirements": 2,
            "goal_required_evidence_total": 16,
            "goal_present_required_evidence": 4,
            "goal_usable_required_evidence": 1,
            "goal_missing_required_evidence": 12,
            "goal_unusable_present_required_evidence": 3,
            "next_unproven_requirement_id": "wave1_governed_acquisition",
            "next_unproven_requirement_phase": "01-wave1-manifest-publication",
            "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "missing_requirement_ids": missing_requirement_ids,
            "evidence_status_summary": evidence_status_summary,
            "next_unproven_requirement": next_unproven_requirement,
        },
        "guard_preconditions": {
            "guard_to_set": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "required_unset_guard_env": [
                "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH",
                "TAMANDUA_ALLOW_ML_TRAINING",
                "TAMANDUA_ALLOW_ML_PARITY",
                "TAMANDUA_ALLOW_ML_SERVICE_BENCH",
                "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY",
                "TAMANDUA_ALLOW_ML_HOLDOUT",
                "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            ],
        },
    }


def _fake_source_decision(route: str = "virusshare_fallback") -> dict:
    return {
        "source_status_summary": {
            "selected_route": route,
            "decision_status": "waiting_for_usable_virusshare_secret",
        }
    }


def _fake_loader(path: Path) -> dict:
    if str(path).endswith("20260620T-ml-wave1-source-decision-secret-hardened.json"):
        return _fake_source_decision()
    return _fake_checklist()


def test_build_report_marks_pre_authorization_ready(monkeypatch, tmp_path: Path) -> None:
    checklist_path = tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json"
    checklist_path.write_text("{}", encoding="utf-8")
    source_decision_path = tmp_path / "20260620T-ml-wave1-source-decision-secret-hardened.json"
    source_decision_path.write_text("{}", encoding="utf-8")
    data_root = tmp_path / "external-data"
    data_root.mkdir()
    monkeypatch.setenv("TAMANDUA_ML_DATA_ROOT", str(data_root))
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "redacted-test-key")
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD", raising=False)
    monkeypatch.setattr(preflight, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(preflight, "load_json", _fake_loader)
    monkeypatch.setattr(preflight, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(preflight, "_free_bytes", lambda path: 10 * 1024 * 1024 * 1024)

    report = preflight.build_report(
        report_id="test",
        checklist_path=checklist_path,
        source_decision_path=source_decision_path,
        mode="pre_authorization",
    )

    assert report["ready"] is True
    assert report["data_root"]["outside_repo"] is True
    assert report["data_root"]["capacity_sufficient_for_guarded_execution"] is False
    assert report["source_status_summary"]["data_root_free_bytes"] == 10 * 1024 * 1024 * 1024
    assert report["source_status_summary"]["data_root_required_free_bytes_for_guarded_execution"] == 50 * 1024 * 1024 * 1024
    assert report["source_status_summary"]["data_root_capacity_sufficient_for_guarded_execution"] is False
    assert report["source_status_summary"]["operator_sequence_steps"] == 2
    assert report["source_status_summary"]["operator_sequence_ready"] is True
    assert report["source_status_summary"]["goal_snapshot_anchor_check_passed"] is True
    assert report["source_status_summary"]["transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_validation_before_run"] == "missing"
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_valid_before_run"] is False
    assert report["source_status_summary"]["wave1_pre_execution_transcript_contract_missing_before_run"] is True
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_validation"] == "missing"
    assert report["source_status_summary"]["wave1_acceptance_intake_transcript_contract_valid"] is False
    assert report["source_status_summary"]["wave1_transcript_contract_valid_for_manifest_publish"] is False
    assert report["source_status_summary"]["goal_missing_requirements"] == 2
    assert report["source_status_summary"]["goal_required_evidence_total"] == 16
    assert report["source_status_summary"]["goal_usable_required_evidence"] == 1
    assert report["source_status_summary"]["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert report["source_status_summary"]["next_unproven_execute_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["operator_sequence"][0]["mode"] == "validation_only"
    assert report["runtime_operator_sequence"][0] == report["operator_sequence"][0]
    assert report["runtime_operator_sequence"][1]["command"] == report["operator_sequence"][1]["command"]
    assert report["runtime_operator_sequence"][1]["required_env"]["TAMANDUA_ML_DATA_ROOT"] == str(data_root)
    assert report["runtime_operator_sequence"][1]["required_env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
    markdown = preflight.render_markdown(report)
    assert "## Runtime Operator Sequence" in markdown
    assert f"TAMANDUA_ML_DATA_ROOT={data_root}" in markdown
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1" in markdown
    assert report["guard_policy"]["enabled_guard_env"] == []
    assert report["guard_policy"]["expected_enabled_guard_env"] == []
    assert report["guard_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["guard_policy"]["vx_archive_download_guard_enabled"] is False
    assert report["vx_policy"]["vx_archive_download_guard_present"] is False
    assert report["source_status_summary"]["vx_archive_download_guard_absent"] is True
    assert report["source_status_summary"]["vx_download_authorized_by_preflight"] is False
    assert report["source_status_summary"]["vx_inventory_metadata_only"] is True
    assert report["source_status_summary"]["vx_samples_allowed_in_training_splits"] is False
    assert report["source"]["selected_route_input"] == "source_decision"
    assert report["source"]["selected_route_effective"] == "virusshare_fallback"
    assert report["source_auth"]["selected_route"] == "virusshare_fallback"
    assert report["source_auth"]["env"] == "VIRUSSHARE_API_KEY"
    assert report["source_auth"]["present"] is True
    assert report["source_status_summary"]["source_auth_present"] is True
    assert any(
        check["name"] == "wave1_transcript_contract_blocks_manifest_publish_before_real_evidence"
        and check["passed"] is True
        for check in report["checks"]
    )
    assert any(
        check["name"] == "goal_snapshot_anchor_preserved_before_guard" and check["passed"] is True
        for check in report["checks"]
    )


def test_build_report_marks_guarded_execution_ready(monkeypatch, tmp_path: Path) -> None:
    checklist_path = tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json"
    checklist_path.write_text("{}", encoding="utf-8")
    source_decision_path = tmp_path / "20260620T-ml-wave1-source-decision-secret-hardened.json"
    source_decision_path.write_text("{}", encoding="utf-8")
    data_root = tmp_path / "external-data"
    data_root.mkdir()
    monkeypatch.setenv("TAMANDUA_ML_DATA_ROOT", str(data_root))
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "redacted-test-key")
    monkeypatch.setenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", "1")
    monkeypatch.delenv("TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD", raising=False)
    monkeypatch.setattr(preflight, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(preflight, "load_json", _fake_loader)
    monkeypatch.setattr(preflight, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(preflight, "_free_bytes", lambda path: 60 * 1024 * 1024 * 1024)

    report = preflight.build_report(
        report_id="test",
        checklist_path=checklist_path,
        source_decision_path=source_decision_path,
        mode="guarded_execution",
    )

    assert report["ready"] is True
    assert report["data_root"]["capacity_sufficient_for_guarded_execution"] is True
    assert report["guard_policy"]["acquisition_guard_enabled"] is True
    assert report["guard_policy"]["prohibited_enabled_guard_env"] == []
    assert report["guard_policy"]["expected_enabled_guard_env"] == ["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"]
    assert report["guard_policy"]["vx_archive_download_guard_enabled"] is False
    assert report["source_status_summary"]["next_unproven_requirement"]["id"] == "wave1_governed_acquisition"


def test_build_report_blocks_guarded_execution_without_required_capacity(monkeypatch, tmp_path: Path) -> None:
    checklist_path = tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json"
    checklist_path.write_text("{}", encoding="utf-8")
    source_decision_path = tmp_path / "20260620T-ml-wave1-source-decision-secret-hardened.json"
    source_decision_path.write_text("{}", encoding="utf-8")
    data_root = tmp_path / "external-data"
    data_root.mkdir()
    monkeypatch.setenv("TAMANDUA_ML_DATA_ROOT", str(data_root))
    monkeypatch.setenv("VIRUSSHARE_API_KEY", "redacted-test-key")
    monkeypatch.setenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", "1")
    monkeypatch.delenv("TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD", raising=False)
    monkeypatch.setattr(preflight, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(preflight, "load_json", _fake_loader)
    monkeypatch.setattr(preflight, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(preflight, "_free_bytes", lambda path: 49 * 1024 * 1024 * 1024)

    report = preflight.build_report(
        report_id="test",
        checklist_path=checklist_path,
        source_decision_path=source_decision_path,
        mode="guarded_execution",
    )

    assert report["ready"] is False
    assert report["data_root"]["capacity_sufficient_for_guarded_execution"] is False
    capacity_check = {
        check["name"]: check["passed"]
        for check in report["checks"]
    }["data_root_capacity_sufficient_for_guarded_execution"]
    assert capacity_check is False


def test_build_report_blocks_selected_source_without_virusshare_secret(monkeypatch, tmp_path: Path) -> None:
    checklist_path = tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json"
    checklist_path.write_text("{}", encoding="utf-8")
    source_decision_path = tmp_path / "20260620T-ml-wave1-source-decision-secret-hardened.json"
    source_decision_path.write_text("{}", encoding="utf-8")
    data_root = tmp_path / "external-data"
    data_root.mkdir()
    monkeypatch.setenv("TAMANDUA_ML_DATA_ROOT", str(data_root))
    monkeypatch.delenv("VIRUSSHARE_API_KEY", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD", raising=False)
    monkeypatch.setattr(preflight, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(preflight, "load_json", _fake_loader)
    monkeypatch.setattr(preflight, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(preflight, "_free_bytes", lambda path: 60 * 1024 * 1024 * 1024)

    report = preflight.build_report(
        report_id="test",
        checklist_path=checklist_path,
        source_decision_path=source_decision_path,
        mode="pre_authorization",
    )

    assert report["ready"] is False
    assert report["source_auth"]["env"] == "VIRUSSHARE_API_KEY"
    assert report["source_auth"]["present"] is False
    assert {
        check["name"]: check["passed"]
        for check in report["checks"]
    }["source_auth_present_for_selected_route"] is False


def test_build_report_accepts_governed_malwarebazaar_route_override(monkeypatch, tmp_path: Path) -> None:
    checklist_path = tmp_path / "20260604T-ml-wave1-pre-execution-checklist.json"
    checklist_path.write_text("{}", encoding="utf-8")
    source_decision_path = tmp_path / "20260620T-ml-wave1-source-decision-secret-hardened.json"
    source_decision_path.write_text("{}", encoding="utf-8")
    data_root = tmp_path / "external-data"
    data_root.mkdir()
    monkeypatch.setenv("TAMANDUA_ML_DATA_ROOT", str(data_root))
    monkeypatch.setenv("TAMANDUA_MALWAREBAZAAR_AUTH_KEY", "redacted-test-key")
    monkeypatch.delenv("VIRUSSHARE_API_KEY", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_REAL_ACQUISITION", raising=False)
    monkeypatch.delenv("TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD", raising=False)
    monkeypatch.setattr(preflight, "validate_contract", lambda *args: "built-in")
    monkeypatch.setattr(preflight, "load_json", _fake_loader)
    monkeypatch.setattr(preflight, "ROOT", tmp_path / "repo")
    monkeypatch.setattr(preflight, "_free_bytes", lambda path: 60 * 1024 * 1024 * 1024)

    report = preflight.build_report(
        report_id="test",
        checklist_path=checklist_path,
        source_decision_path=source_decision_path,
        mode="pre_authorization",
        selected_route="malwarebazaar_primary",
    )

    assert report["ready"] is True
    assert report["source"]["selected_route_input"] == "malwarebazaar_primary"
    assert report["source"]["selected_route_effective"] == "malwarebazaar_primary"
    assert report["source_auth"]["selected_route"] == "malwarebazaar_primary"
    assert report["source_auth"]["env"] == "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
    assert report["source_auth"]["required_for_selected_route"] is True
    assert report["source_auth"]["present"] is True
    assert report["source_status_summary"]["source_selected_route"] == "malwarebazaar_primary"
    assert report["source_status_summary"]["source_auth_env"] == "TAMANDUA_MALWAREBAZAAR_AUTH_KEY"
    assert {
        check["name"]: check["passed"]
        for check in report["checks"]
    }["source_auth_present_for_selected_route"] is True
