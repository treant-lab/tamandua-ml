from __future__ import annotations

import sys
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave3_ml5_readiness_probe as probe  # noqa: E402


def benchmark_report(lane: str) -> dict:
    dataset = {
        "dataset_id": "ml-prod-candidate-v1" if lane == "ML-1" else f"test-{lane.lower()}",
        "manifest_ref": "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json" if lane == "ML-1" else "fixture://test",
        "sample_counts": {"total": 2, "malware": 1, "goodware": 1, "unknown": 0},
    }
    return {
        "lane": lane,
        "dataset": dataset,
        "quality_gate": {"status": "pass"},
    }


def agent_side_ml3_report() -> dict:
    report = benchmark_report("ML-3")
    report["dataset"]["sample_counts"] = {"total": 6, "malware": 0, "goodware": 0, "unknown": 6}
    report["quality_gate"]["checks"] = [{"name": "win_template_ml_probe", "status": "pass", "details": "attached"}]
    return report


def replay_outcomes() -> dict:
    return {
        "samples": [
            {
                "sample_id": "mal-1",
                "label": "malware",
                "expected_malicious": True,
                "deterministic_detected": False,
                "ml_detected": True,
                "latency_ms": 12.0,
                "alert_created": True,
            },
            {
                "sample_id": "good-1",
                "label": "goodware",
                "expected_malicious": False,
                "deterministic_detected": False,
                "ml_detected": False,
                "latency_ms": 8.0,
                "alert_created": False,
            },
        ]
    }


def write_candidate_model_artifacts(contract: Path, card: Path, *, contract_status: str = "pass", readiness: str = "production_candidate") -> None:
    contract.write_text(
        json.dumps({"artifact": {"sha256": "0" * 64, "size_bytes": 4}, "quality_gates": {"status": contract_status}}),
        encoding="utf-8",
    )
    card.write_text(
        f"Readiness: `{readiness}`\nModel contract: ml-prod-candidate-v1-model-contract.json\n",
        encoding="utf-8",
    )


def write_wave2_readiness(
    path: Path,
    *,
    ready_field: str,
    ready: bool = True,
    mismatch_count: int = 0,
    guards_unset: bool = True,
) -> None:
    path.write_text(
        json.dumps(
            {
                ready_field: ready,
                "blockers": [] if ready else ["blocked"],
                "source": {
                    "source_status_summary": {
                        "wave2_ml1_lab_guard_proof_mismatch_count": mismatch_count,
                        "wave2_ml1_ml_lab_standby_guards_unset": guards_unset,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_build_report_blocks_on_missing_replay_dependencies(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml5_pipeline_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    parity_readiness = tmp_path / "parity-readiness.json"
    service_readiness = tmp_path / "service-readiness.json"

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml2_ml3_readiness_path=parity_readiness,
        ml4_readiness_path=service_readiness,
        ml1_report=tmp_path / "ml-prod-candidate-v1-ml1.json",
        model_contract=tmp_path / "ml-prod-candidate-v1-model-contract.json",
        model_card=tmp_path / "ml-prod-candidate-v1-model-card.md",
        ml3_report=tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        ml3_agent_side_evidence=tmp_path / "20260620T-ml3-agent-parity-with-win-template.json",
        ml4_report=tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        replay_outcomes=tmp_path / "ml-prod-candidate-v1-ml5-replay-outcomes.json",
        launcher=launcher,
    )

    assert report["ready_for_ml5_pipeline_replay"] is False
    assert "wave2_ml2_ml3_readiness_blocked" in report["blockers"]
    assert "wave2_ml4_readiness_blocked" in report["blockers"]
    assert "missing_ml1_benchmark_report" in report["blockers"]
    assert "missing_ml1_model_contract" in report["blockers"]
    assert "missing_ml1_model_card" in report["blockers"]
    assert "missing_ml3_agent_parity_report" in report["blockers"]
    assert "missing_ml4_service_report" in report["blockers"]
    assert "missing_ml5_replay_outcomes" in report["blockers"]
    assert report["source"]["ml1_report_validation"] == "missing"
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert report["source"]["source_status_summary"]["ml3_agent_side_evidence_present"] is False
    assert next(check for check in report["checks"] if check["name"] == "ml1_benchmark_report_candidate_passed")["passed"] is False
    assert report["operator_sequence"][1]["required_env"]["TAMANDUA_ALLOW_ML_PIPELINE_REPLAY"] == "1"
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_PIPELINE_REPLAY = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_PIPELINE_REPLAY -ErrorAction SilentlyContinue"
    )


def test_build_report_ready_when_replay_dependencies_exist(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml5_pipeline_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    parity_readiness = tmp_path / "parity-readiness.json"
    service_readiness = tmp_path / "service-readiness.json"
    write_wave2_readiness(parity_readiness, ready_field="ready_for_ml2_ml3_parity")
    write_wave2_readiness(service_readiness, ready_field="ready_for_ml4_service_benchmark")
    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "ml3": tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        "ml3_agent_side": tmp_path / "20260620T-ml3-agent-parity-with-win-template.json",
        "ml4": tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml5-replay-outcomes.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
    }
    paths["ml1"].write_text(json.dumps(benchmark_report("ML-1")), encoding="utf-8")
    paths["ml3"].write_text(json.dumps(benchmark_report("ML-3")), encoding="utf-8")
    paths["ml3_agent_side"].write_text(json.dumps(agent_side_ml3_report()), encoding="utf-8")
    paths["ml4"].write_text(json.dumps(benchmark_report("ML-4")), encoding="utf-8")
    paths["outcomes"].write_text(json.dumps(replay_outcomes()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml2_ml3_readiness_path=parity_readiness,
        ml4_readiness_path=service_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        ml3_report=paths["ml3"],
        ml3_agent_side_evidence=paths["ml3_agent_side"],
        ml4_report=paths["ml4"],
        replay_outcomes=paths["outcomes"],
        launcher=launcher,
    )

    assert report["ready_for_ml5_pipeline_replay"] is True
    assert report["blockers"] == []
    assert report["source"]["source_status_summary"]["wave2_ml2_ml3_lab_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["wave2_ml2_ml3_ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_status_summary"]["wave2_ml4_lab_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["wave2_ml4_ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_status_summary"]["ml5_replay_outcome_sample_count"] == 2
    assert report["source"]["source_status_summary"]["ml5_replay_outcomes_have_malicious"] is True
    assert report["source"]["source_status_summary"]["ml5_replay_outcomes_have_benign"] is True
    assert report["source"]["source_status_summary"]["ml5_replay_outcomes_no_raw_samples"] is True
    assert report["source"]["source_status_summary"]["ml5_replay_outcomes_have_pipeline_verdicts"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_present"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_valid"] is True
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_status"] == "pass"
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_passed"] is True
    assert report["source"]["source_status_summary"]["ml1_model_card_references_contract"] is True
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness"] == "production_candidate"
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness_production_candidate"] is True
    assert report["source"]["source_status_summary"]["ml3_agent_side_evidence_quality_gate_passed"] is True
    assert report["source"]["source_status_summary"]["ml3_agent_side_evidence_win_template_attached"] is True
    assert report["source"]["source_status_summary"]["required_inputs_present"] == 3
    assert "-Execute" not in report["operator_sequence"][0]["command"]
    assert "-Execute" in report["operator_sequence"][1]["command"]
    assert "$env:TAMANDUA_ALLOW_ML_PIPELINE_REPLAY" not in report["operator_sequence"][1]["command"]


def test_build_report_blocks_when_wave2_parity_guard_proof_mismatches(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml5_pipeline_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    parity_readiness = tmp_path / "parity-readiness.json"
    service_readiness = tmp_path / "service-readiness.json"
    write_wave2_readiness(parity_readiness, ready_field="ready_for_ml2_ml3_parity", mismatch_count=1)
    write_wave2_readiness(service_readiness, ready_field="ready_for_ml4_service_benchmark")

    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "ml3": tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        "ml3_agent_side": tmp_path / "20260620T-ml3-agent-parity-with-win-template.json",
        "ml4": tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml5-replay-outcomes.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
    }
    for lane, key in [("ML-1", "ml1"), ("ML-3", "ml3"), ("ML-4", "ml4")]:
        paths[key].write_text(json.dumps(benchmark_report(lane)), encoding="utf-8")
    paths["ml3_agent_side"].write_text(json.dumps(agent_side_ml3_report()), encoding="utf-8")
    paths["outcomes"].write_text(json.dumps(replay_outcomes()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml2_ml3_readiness_path=parity_readiness,
        ml4_readiness_path=service_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        ml3_report=paths["ml3"],
        ml3_agent_side_evidence=paths["ml3_agent_side"],
        ml4_report=paths["ml4"],
        replay_outcomes=paths["outcomes"],
        launcher=launcher,
    )

    assert report["ready_for_ml5_pipeline_replay"] is False
    assert "wave2_ml2_ml3_lab_guard_proof_mismatch" in report["blockers"]


def test_build_report_blocks_when_wave2_service_guards_are_set(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml5_pipeline_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    parity_readiness = tmp_path / "parity-readiness.json"
    service_readiness = tmp_path / "service-readiness.json"
    write_wave2_readiness(parity_readiness, ready_field="ready_for_ml2_ml3_parity")
    write_wave2_readiness(service_readiness, ready_field="ready_for_ml4_service_benchmark", guards_unset=False)

    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "ml3": tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        "ml3_agent_side": tmp_path / "20260620T-ml3-agent-parity-with-win-template.json",
        "ml4": tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml5-replay-outcomes.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
    }
    for lane, key in [("ML-1", "ml1"), ("ML-3", "ml3"), ("ML-4", "ml4")]:
        paths[key].write_text(json.dumps(benchmark_report(lane)), encoding="utf-8")
    paths["ml3_agent_side"].write_text(json.dumps(agent_side_ml3_report()), encoding="utf-8")
    paths["outcomes"].write_text(json.dumps(replay_outcomes()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml2_ml3_readiness_path=parity_readiness,
        ml4_readiness_path=service_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        ml3_report=paths["ml3"],
        ml3_agent_side_evidence=paths["ml3_agent_side"],
        ml4_report=paths["ml4"],
        replay_outcomes=paths["outcomes"],
        launcher=launcher,
    )

    assert report["ready_for_ml5_pipeline_replay"] is False
    assert "wave2_ml4_lab_execution_guards_set" in report["blockers"]


def test_build_report_blocks_replay_outcomes_with_raw_samples(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml5_pipeline_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    parity_readiness = tmp_path / "parity-readiness.json"
    service_readiness = tmp_path / "service-readiness.json"
    write_wave2_readiness(parity_readiness, ready_field="ready_for_ml2_ml3_parity")
    write_wave2_readiness(service_readiness, ready_field="ready_for_ml4_service_benchmark")

    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "ml3": tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        "ml3_agent_side": tmp_path / "20260620T-ml3-agent-parity-with-win-template.json",
        "ml4": tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml5-replay-outcomes.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
    }
    for lane, key in [("ML-1", "ml1"), ("ML-3", "ml3"), ("ML-4", "ml4")]:
        paths[key].write_text(json.dumps(benchmark_report(lane)), encoding="utf-8")
    paths["ml3_agent_side"].write_text(json.dumps(agent_side_ml3_report()), encoding="utf-8")
    outcomes = replay_outcomes()
    outcomes["samples"][0]["binary_content"] = "base64-raw-sample"
    paths["outcomes"].write_text(json.dumps(outcomes), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"])

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml2_ml3_readiness_path=parity_readiness,
        ml4_readiness_path=service_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        ml3_report=paths["ml3"],
        ml3_agent_side_evidence=paths["ml3_agent_side"],
        ml4_report=paths["ml4"],
        replay_outcomes=paths["outcomes"],
        launcher=launcher,
    )

    assert report["ready_for_ml5_pipeline_replay"] is False
    assert "ml5_replay_outcomes_contain_raw_samples" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml5_replay_outcomes_no_raw_samples"] is False


def test_build_report_blocks_when_model_contract_quality_gate_not_pass(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml5_pipeline_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    parity_readiness = tmp_path / "parity-readiness.json"
    service_readiness = tmp_path / "service-readiness.json"
    write_wave2_readiness(parity_readiness, ready_field="ready_for_ml2_ml3_parity")
    write_wave2_readiness(service_readiness, ready_field="ready_for_ml4_service_benchmark")

    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "ml3": tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        "ml3_agent_side": tmp_path / "20260620T-ml3-agent-parity-with-win-template.json",
        "ml4": tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml5-replay-outcomes.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
    }
    for lane, key in [("ML-1", "ml1"), ("ML-3", "ml3"), ("ML-4", "ml4")]:
        paths[key].write_text(json.dumps(benchmark_report(lane)), encoding="utf-8")
    paths["ml3_agent_side"].write_text(json.dumps(agent_side_ml3_report()), encoding="utf-8")
    paths["outcomes"].write_text(json.dumps(replay_outcomes()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"], contract_status="fail")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml2_ml3_readiness_path=parity_readiness,
        ml4_readiness_path=service_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        ml3_report=paths["ml3"],
        ml3_agent_side_evidence=paths["ml3_agent_side"],
        ml4_report=paths["ml4"],
        replay_outcomes=paths["outcomes"],
        launcher=launcher,
    )

    assert report["ready_for_ml5_pipeline_replay"] is False
    assert "ml1_model_contract_quality_gate_not_pass" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml1_model_contract_quality_gate_status"] == "fail"


def test_build_report_blocks_when_model_card_not_production_candidate(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_3_ml5_pipeline_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    parity_readiness = tmp_path / "parity-readiness.json"
    service_readiness = tmp_path / "service-readiness.json"
    write_wave2_readiness(parity_readiness, ready_field="ready_for_ml2_ml3_parity")
    write_wave2_readiness(service_readiness, ready_field="ready_for_ml4_service_benchmark")

    paths = {
        "ml1": tmp_path / "ml-prod-candidate-v1-ml1.json",
        "ml3": tmp_path / "ml-prod-candidate-v1-ml3-agent-parity.json",
        "ml3_agent_side": tmp_path / "20260620T-ml3-agent-parity-with-win-template.json",
        "ml4": tmp_path / "ml-prod-candidate-v1-ml4-api.json",
        "outcomes": tmp_path / "ml-prod-candidate-v1-ml5-replay-outcomes.json",
        "contract": tmp_path / "ml-prod-candidate-v1-model-contract.json",
        "card": tmp_path / "ml-prod-candidate-v1-model-card.md",
    }
    for lane, key in [("ML-1", "ml1"), ("ML-3", "ml3"), ("ML-4", "ml4")]:
        paths[key].write_text(json.dumps(benchmark_report(lane)), encoding="utf-8")
    paths["ml3_agent_side"].write_text(json.dumps(agent_side_ml3_report()), encoding="utf-8")
    paths["outcomes"].write_text(json.dumps(replay_outcomes()), encoding="utf-8")
    write_candidate_model_artifacts(paths["contract"], paths["card"], readiness="not_production_ready")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(3)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        ml2_ml3_readiness_path=parity_readiness,
        ml4_readiness_path=service_readiness,
        ml1_report=paths["ml1"],
        model_contract=paths["contract"],
        model_card=paths["card"],
        ml3_report=paths["ml3"],
        ml3_agent_side_evidence=paths["ml3_agent_side"],
        ml4_report=paths["ml4"],
        replay_outcomes=paths["outcomes"],
        launcher=launcher,
    )

    assert report["ready_for_ml5_pipeline_replay"] is False
    assert "ml1_model_card_not_production_candidate" in report["blockers"]
    assert report["source"]["source_status_summary"]["ml1_model_card_readiness"] == "not_production_ready"
