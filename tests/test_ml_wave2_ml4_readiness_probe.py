from __future__ import annotations

import sys
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave2_ml4_readiness_probe as probe  # noqa: E402


def candidate_ml1_report() -> dict:
    return {
        "lane": "ML-1",
        "dataset": {
            "dataset_id": "ml-prod-candidate-v1",
            "manifest_ref": "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json",
            "sample_counts": {"total": 2, "malware": 1, "goodware": 1, "unknown": 0},
        },
        "quality_gate": {"status": "pass"},
    }


def write_ml1_readiness(path: Path, *, ready: bool = True, mismatch_count: int = 0, guards_unset: bool = True) -> None:
    path.write_text(
        json.dumps(
            {
                "ready_for_ml1_candidate": ready,
                "blockers": [] if ready else ["blocked"],
                "source": {
                    "source_status_summary": {
                        "ml_execution_master_handoff_lab_guard_proof_mismatch_count": mismatch_count,
                        "ml_execution_master_handoff_ml_lab_standby_guards_unset": guards_unset,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def write_model_contract_and_card(tmp_path: Path) -> tuple[Path, Path]:
    model_contract = tmp_path / "ml-prod-candidate-v1-model-contract.json"
    model_card = tmp_path / "ml-prod-candidate-v1-model-card.md"
    model_contract.write_text(
        json.dumps({"artifact": {"sha256": "0" * 64, "size_bytes": 4}, "quality_gates": {"status": "pass"}}),
        encoding="utf-8",
    )
    model_card.write_text(
        "Readiness: `production_candidate`\nModel contract: ml-prod-candidate-v1-model-contract.json\n",
        encoding="utf-8",
    )
    return model_contract, model_card


def test_build_report_blocks_on_missing_ml1_and_api_key(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_readiness = tmp_path / "ml1-readiness.json"
    model_contract, model_card = write_model_contract_and_card(tmp_path)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=tmp_path / "ml-prod-candidate-v1-ml1.json",
        model_contract=model_contract,
        model_card=model_card,
        launcher=launcher,
        base_url="http://127.0.0.1:8000",
        environ={},
    )

    assert report["ready_for_ml4_service_benchmark"] is False
    assert "wave2_ml1_readiness_blocked" in report["blockers"]
    assert "missing_ml1_benchmark_report" in report["blockers"]
    assert "missing_env:TAMANDUA_ML_API_KEY" in report["blockers"]
    assert report["source"]["ml1_report_validation"] == "missing"
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert next(check for check in report["checks"] if check["name"] == "ml1_report_quality_gate_passed")["passed"] is False
    assert report["operator_sequence"][1]["required_env"]["TAMANDUA_ALLOW_ML_SERVICE_BENCH"] == "1"
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_SERVICE_BENCH = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_SERVICE_BENCH -ErrorAction SilentlyContinue"
    )


def test_build_report_ready_when_ml1_and_api_key_exist(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    model_contract, model_card = write_model_contract_and_card(tmp_path)
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        model_card=model_card,
        launcher=launcher,
        base_url="http://127.0.0.1:8000",
        environ={"TAMANDUA_ML_API_KEY": "secret"},
    )

    assert report["ready_for_ml4_service_benchmark"] is True
    assert report["blockers"] == []
    assert report["source"]["source_status_summary"]["api_key_present"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_present"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_valid"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_status"] == "pass"
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_passed"] is True
    assert report["source"]["source_status_summary"]["ml1_model_card_references_contract"] is True
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness"] == "production_candidate"
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness_production_candidate"] is True
    assert report["source"]["source_status_summary"]["base_url_valid_http"] is True
    assert report["source"]["source_status_summary"]["base_url_no_credentials"] is True
    assert report["source"]["source_status_summary"]["benchmark_endpoint_count"] == 4
    assert report["source"]["source_status_summary"]["wave2_ml1_lab_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["wave2_ml1_ml_lab_standby_guards_unset"] is True
    assert "-Execute" not in report["operator_sequence"][0]["command"]
    assert "-Execute" in report["operator_sequence"][1]["command"]
    assert "$env:TAMANDUA_ALLOW_ML_SERVICE_BENCH" not in report["operator_sequence"][1]["command"]


def test_build_report_blocks_base_url_with_credentials(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    model_contract, model_card = write_model_contract_and_card(tmp_path)
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        model_card=model_card,
        launcher=launcher,
        base_url="http://user:pass@127.0.0.1:8000",
        environ={"TAMANDUA_ML_API_KEY": "secret"},
    )

    assert report["ready_for_ml4_service_benchmark"] is False
    assert "base_url_contains_credentials" in report["blockers"]
    assert report["source"]["source_status_summary"]["base_url_no_credentials"] is False


def test_build_report_blocks_when_ml1_lab_guard_proof_mismatches(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    model_contract, model_card = write_model_contract_and_card(tmp_path)
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_ml1_readiness(ml1_readiness, mismatch_count=1)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        model_card=model_card,
        launcher=launcher,
        base_url="http://127.0.0.1:8000",
        environ={"TAMANDUA_ML_API_KEY": "secret"},
    )

    assert report["ready_for_ml4_service_benchmark"] is False
    assert "wave2_ml1_lab_guard_proof_mismatch" in report["blockers"]


def test_build_report_blocks_when_ml1_lab_guards_are_set(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    model_contract, model_card = write_model_contract_and_card(tmp_path)
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_ml1_readiness(ml1_readiness, guards_unset=False)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        model_card=model_card,
        launcher=launcher,
        base_url="http://127.0.0.1:8000",
        environ={"TAMANDUA_ML_API_KEY": "secret"},
    )

    assert report["ready_for_ml4_service_benchmark"] is False
    assert "wave2_ml1_lab_execution_guards_set" in report["blockers"]


def test_build_report_blocks_when_model_contract_or_card_is_missing(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=tmp_path / "ml-prod-candidate-v1-model-contract.json",
        model_card=tmp_path / "ml-prod-candidate-v1-model-card.md",
        launcher=launcher,
        base_url="http://127.0.0.1:8000",
        environ={"TAMANDUA_ML_API_KEY": "secret"},
    )

    assert report["ready_for_ml4_service_benchmark"] is False
    assert "missing_ml1_model_contract" in report["blockers"]
    assert "missing_ml1_model_card" in report["blockers"]


def test_build_report_blocks_when_model_contract_quality_gate_not_pass(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    model_contract, model_card = write_model_contract_and_card(tmp_path)
    model_contract.write_text(
        json.dumps({"artifact": {"sha256": "0" * 64, "size_bytes": 4}, "quality_gates": {"status": "fail"}}),
        encoding="utf-8",
    )
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        model_card=model_card,
        launcher=launcher,
        base_url="http://127.0.0.1:8000",
        environ={"TAMANDUA_ML_API_KEY": "secret"},
    )

    assert report["ready_for_ml4_service_benchmark"] is False
    assert "ml1_model_contract_quality_gate_not_pass" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_status"] == "fail"
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_passed"] is False


def test_build_report_blocks_when_model_card_not_production_candidate(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    ml1_report = tmp_path / "ml-prod-candidate-v1-ml1.json"
    ml1_readiness = tmp_path / "ml1-readiness.json"
    model_contract, model_card = write_model_contract_and_card(tmp_path)
    model_card.write_text(
        "Readiness: `not_production_ready`\nModel contract: ml-prod-candidate-v1-model-contract.json\n",
        encoding="utf-8",
    )
    ml1_report.write_text(json.dumps(candidate_ml1_report()), encoding="utf-8")
    write_ml1_readiness(ml1_readiness)

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / "ml4_api_benchmark.py"])
    probe.REQUIRED_INPUTS[0].write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml1_readiness_path=ml1_readiness,
        ml1_report=ml1_report,
        model_contract=model_contract,
        model_card=model_card,
        launcher=launcher,
        base_url="http://127.0.0.1:8000",
        environ={"TAMANDUA_ML_API_KEY": "secret"},
    )

    assert report["ready_for_ml4_service_benchmark"] is False
    assert "ml1_model_card_not_production_candidate" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness"] == "not_production_ready"
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness_production_candidate"] is False
