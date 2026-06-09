import copy
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_execution_packet_consistency as consistency  # noqa: E402


def test_build_report_passes_for_canonical_packet() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = consistency.build_report(
        report_id="test",
        packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        brief_path=runs / "20260604T-ml-wave1-operator-launch-brief.json",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is True
    assert report["blockers"] == []
    assert report["summary"]["packet_safe_to_operator"] is True
    assert report["summary"]["command_mismatches"] == 0
    assert report["summary"]["hash_mismatches"] == 0
    assert report["summary"]["authorized_acquisition_mismatches"] == 0
    assert report["summary"]["lab_standby_guard_proof_mismatches"] == 0
    assert report["summary"]["ml_lab_standby_guards_unset"] is True
    assert report["summary"]["path_mismatches"] == 0
    assert report["summary"]["guard_mismatches"] == 0
    assert report["summary"]["artifact_state_mismatches"] == 0
    assert report["source"]["wave1_execution_packet_validation"] == "jsonschema+built-in"
    assert report["source"]["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source"]["source_status_summary"]["passed_checks"] == len(report["checks"])
    assert report["source"]["source_status_summary"]["failed_checks"] == 0
    assert report["source"]["source_status_summary"]["operator_sequence_exact"] is True
    assert report["source"]["source_status_summary"]["operator_sequence_step_count"] == 5
    assert report["summary"]["operator_sequence_steps"] == 5
    assert report["source"]["source_status_summary"]["blocker_count"] == 0
    assert report["source"]["source_status_summary"]["command_mismatch_count"] == report["summary"]["command_mismatches"]
    assert report["source"]["source_status_summary"]["hash_mismatch_count"] == report["summary"]["hash_mismatches"]
    assert report["source"]["source_status_summary"]["authorized_acquisition_mismatch_count"] == report["summary"]["authorized_acquisition_mismatches"]
    assert report["source"]["source_status_summary"]["authorized_acquisition_command_sha256"]
    assert report["source"]["source_status_summary"]["lab_standby_guard_proof_mismatch_count"] == report["summary"]["lab_standby_guard_proof_mismatches"]
    assert report["source"]["source_status_summary"]["ml_lab_standby_enabled_guards"] == []
    assert report["source"]["source_status_summary"]["operator_sequence_modes_sha256"]
    assert report["source"]["source_status_summary"]["operator_commands_by_mode_sha256"]
    assert report["source"]["source_status_summary"]["execution_packet_operator_sequence_modes"] == report["source"]["source_status_summary"]["operator_sequence_modes"]
    assert report["source"]["source_status_summary"]["execution_packet_operator_sequence_step_count"] == 5
    assert report["source"]["source_status_summary"]["execution_packet_operator_sequence_modes_sha256"]
    assert report["source"]["source_status_summary"]["execution_packet_operator_sequence_preserved"] is True
    assert report["source"]["source_status_summary"]["path_mismatch_count"] == report["summary"]["path_mismatches"]
    assert report["source"]["source_status_summary"]["guard_mismatch_count"] == report["summary"]["guard_mismatches"]
    assert report["source"]["source_status_summary"]["artifact_state_mismatch_count"] == report["summary"]["artifact_state_mismatches"]
    assert report["summary"]["validation_only_command_count"] == 3
    assert report["summary"]["guarded_execute_command_count"] == 2
    assert report["summary"]["guarded_required_env_count"] == 2
    assert report["summary"]["command_guard_boundary_preserved"] is True
    assert report["source"]["source_status_summary"]["command_guard_boundary_preserved"] is True
    assert report["source"]["source_status_summary"]["operator_sequence_modes"][:5] == [
        "prelab_validation",
        "validation_only",
        "execute",
        "post_acquisition_refresh",
        "post_acquisition_publish",
    ]


def test_build_report_fails_when_packet_command_drift_is_detected(tmp_path: Path) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_path = runs / "20260604T-ml-wave1-execution-packet.json"
    drifted_packet = copy.deepcopy(json.loads(packet_path.read_text(encoding="utf-8")))
    drifted_packet["commands"]["execute"]["command"] = "Write-Host drifted"
    drifted_packet["source"]["source_operator_launch_brief_summary"]["operator_commands_by_mode_sha256"] = consistency.stable_sha256(
        {
            mode: drifted_packet["commands"][mode]["command"]
            for mode in drifted_packet["source"]["source_operator_launch_brief_summary"]["operator_sequence_modes"]
        }
    )
    drifted_path = tmp_path / "20260604T-ml-wave1-execution-packet.json"
    drifted_path.write_text(json.dumps(drifted_packet), encoding="utf-8")

    report = consistency.build_report(
        report_id="test",
        packet_path=drifted_path,
        brief_path=runs / "20260604T-ml-wave1-operator-launch-brief.json",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is False
    assert "packet_command_mismatch" in report["blockers"]
    assert report["summary"]["command_mismatches"] >= 1
    assert "execute:command" in report["source"]["source_status_summary"]["command_mismatch_fields"]
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]


def test_build_report_fails_when_packet_hash_drift_is_detected(tmp_path: Path, monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_path = runs / "20260604T-ml-wave1-execution-packet.json"
    drifted_packet = copy.deepcopy(json.loads(packet_path.read_text(encoding="utf-8")))
    drifted_packet["source"]["source_operator_launch_brief_summary"]["operator_commands_by_mode_sha256"] = "0" * 64
    drifted_path = tmp_path / "20260604T-ml-wave1-execution-packet.json"
    drifted_path.write_text(json.dumps(drifted_packet), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        packet_path=drifted_path,
        brief_path=runs / "20260604T-ml-wave1-operator-launch-brief.json",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is False
    assert "packet_operator_hash_mismatch" in report["blockers"]
    assert report["summary"]["hash_mismatches"] >= 1
    assert "operator_commands_by_mode_sha256:packet_vs_brief" in report["source"]["source_status_summary"]["hash_mismatch_fields"]


def test_build_report_fails_when_authorized_acquisition_drifts_from_template(tmp_path: Path, monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_path = runs / "20260604T-ml-wave1-execution-packet.json"
    drifted_packet = copy.deepcopy(json.loads(packet_path.read_text(encoding="utf-8")))
    drifted_packet["authorized_acquisition"]["acquisition_command"] += " --unexpected"
    drifted_path = tmp_path / "20260604T-ml-wave1-execution-packet.json"
    drifted_path.write_text(json.dumps(drifted_packet), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        packet_path=drifted_path,
        brief_path=runs / "20260604T-ml-wave1-operator-launch-brief.json",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is False
    assert "packet_authorized_acquisition_mismatch" in report["blockers"]
    assert report["summary"]["authorized_acquisition_mismatches"] >= 1
    assert "acquisition_command" in report["source"]["source_status_summary"]["authorized_acquisition_mismatch_fields"]


def test_build_report_fails_when_operator_sequence_has_extra_step(tmp_path: Path, monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    brief_path = runs / "20260604T-ml-wave1-operator-launch-brief.json"
    drifted_brief = copy.deepcopy(json.loads(brief_path.read_text(encoding="utf-8")))
    extra_step = copy.deepcopy(drifted_brief["operator_sequence"][-1])
    extra_step["step"] = 6
    extra_step["mode"] = "unexpected_extra_step"
    drifted_brief["operator_sequence"].append(extra_step)
    drifted_path = tmp_path / "20260604T-ml-wave1-operator-launch-brief.json"
    drifted_path.write_text(json.dumps(drifted_brief), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        brief_path=drifted_path,
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is False
    assert "operator_sequence_modes_mismatch" in report["blockers"]
    assert report["source"]["source_status_summary"]["operator_sequence_exact"] is False
    assert report["summary"]["operator_sequence_steps"] == 6


def test_build_report_fails_when_packet_top_level_operator_sequence_drifts(tmp_path: Path, monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_path = runs / "20260604T-ml-wave1-execution-packet.json"
    drifted_packet = copy.deepcopy(json.loads(packet_path.read_text(encoding="utf-8")))
    drifted_packet["operator_sequence"][2]["command"] = "Write-Host drifted"
    drifted_path = tmp_path / "20260604T-ml-wave1-execution-packet.json"
    drifted_path.write_text(json.dumps(drifted_packet), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        packet_path=drifted_path,
        brief_path=runs / "20260604T-ml-wave1-operator-launch-brief.json",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is False
    assert "execution_packet_operator_sequence_mismatch" in report["blockers"]
    assert report["source"]["source_status_summary"]["execution_packet_operator_sequence_preserved"] is False


def test_build_report_fails_when_packet_drops_guard_boundary_proof(tmp_path: Path, monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_path = runs / "20260604T-ml-wave1-execution-packet.json"
    drifted_packet = copy.deepcopy(json.loads(packet_path.read_text(encoding="utf-8")))
    drifted_packet["source"]["source_operator_launch_brief_summary"]["command_guard_boundary_preserved"] = False
    drifted_path = tmp_path / "20260604T-ml-wave1-execution-packet.json"
    drifted_path.write_text(json.dumps(drifted_packet), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        packet_path=drifted_path,
        brief_path=runs / "20260604T-ml-wave1-operator-launch-brief.json",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is False
    assert "packet_command_guard_boundary_mismatch" in report["blockers"]
    assert report["source"]["source_status_summary"]["command_guard_boundary_preserved"] is False


def test_build_report_fails_when_packet_drops_lab_standby_guard_proof(tmp_path: Path, monkeypatch) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    packet_path = runs / "20260604T-ml-wave1-execution-packet.json"
    drifted_packet = copy.deepcopy(json.loads(packet_path.read_text(encoding="utf-8")))
    drifted_packet["source"]["source_operator_launch_brief_summary"]["ml_lab_standby_enabled_guards"] = [
        "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    ]
    drifted_path = tmp_path / "20260604T-ml-wave1-execution-packet.json"
    drifted_path.write_text(json.dumps(drifted_packet), encoding="utf-8")
    monkeypatch.setattr(consistency, "validate_contract", lambda *args: "jsonschema+built-in")

    report = consistency.build_report(
        report_id="test",
        packet_path=drifted_path,
        brief_path=runs / "20260604T-ml-wave1-operator-launch-brief.json",
        go_no_go_path=runs / "20260604T-ml-wave1-go-no-go.json",
        execute_guard_path=runs / "20260604T-ml-wave1-execute-guard-probe.json",
        readiness_path=runs / "20260604T-ml-acquisition-readiness.json",
    )

    assert report["consistent"] is False
    assert "packet_lab_standby_guard_proof_mismatch" in report["blockers"]
    assert report["summary"]["lab_standby_guard_proof_mismatches"] >= 1
