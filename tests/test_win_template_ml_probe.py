from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = next(
    candidate
    for candidate in (
        Path(__file__).resolve().parents[1] / "scripts",
        ROOT / "apps" / "tamandua_ml" / "scripts",
    )
    if (candidate / "win_template_ml_probe.py").is_file()
)
sys.path.insert(0, str(SCRIPTS))

import win_template_ml_probe as probe


def test_win_template_probe_default_is_metadata_only(tmp_path: Path) -> None:
    report = probe.build_probe_report(
        model_dir=tmp_path / "models",
        agent_id="agent-123",
        server_host="192.0.2.10",
        run_local_model=False,
    )

    assert report["api_version"] == "tamandua.io/ml-win-template-probe/v1"
    assert report["win_template_target"]["hostname"] == "WIN-TEMPLATE"
    assert report["win_template_target"]["endpoint_contacted"] is False
    assert report["inference"]["status"] == "not_run"
    assert report["safe_fixture_behavior_summary"]["local_inference_completed"] is False
    assert report["safe_fixture_behavior_summary"]["false_positive_candidate_sample_ids"] == []
    assert report["safe_fixture_behavior_summary"]["production_gate_impact"] == "no_go_for_detection_claims"
    assert report["model"]["checkpoint_present"] is False
    assert len(report["fixtures"]) >= 4
    for fixture in report["fixtures"]:
        assert fixture["source"].startswith("synthetic://tamandua/win-template/ml-probe/")
        assert len(fixture["sha256"]) == 64
        assert "bytes_data" not in fixture


def test_win_template_default_agent_id_tracks_current_lab_record() -> None:
    assert probe.DEFAULT_AGENT_ID == "fa7d2282-e896-4937-aedf-57b0c7454080"


def test_win_template_probe_can_record_mocked_local_predictions(monkeypatch, tmp_path: Path) -> None:
    def fake_inference(model_dir: Path, fixtures: list[probe.ProbeFixture]) -> dict:
        return {
            "status": "completed",
            "reason": "mocked",
            "prediction_summary": {"total": len(fixtures), "malicious": 1, "benign": len(fixtures) - 1, "other": 0},
            "predictions": [
                {
                    "sample_id": fixture.sample_id,
                    "sha256": probe.sha256_bytes(fixture.bytes_data),
                    "prediction": "malicious" if index == 0 else "benign",
                    "confidence": 0.5,
                }
                for index, fixture in enumerate(fixtures)
            ],
        }

    monkeypatch.setattr(probe, "run_local_inference", fake_inference)
    report = probe.build_probe_report(
        model_dir=tmp_path / "models",
        agent_id="agent-123",
        server_host="192.0.2.10",
        run_local_model=True,
    )

    assert report["inference"]["status"] == "completed"
    assert report["inference"]["prediction_summary"]["malicious"] == 1
    assert len(report["inference"]["predictions"]) == len(report["fixtures"])
    assert report["safe_fixture_behavior_summary"]["local_inference_completed"] is True
    assert report["safe_fixture_behavior_summary"]["false_positive_candidate_sample_ids"] == [
        "win_template_pe_minimal_benign"
    ]
    assert "not malware detection evidence" in report["safe_fixture_behavior_summary"]["claim_boundary"]


def test_win_template_probe_cli_writes_report_without_loading_model(tmp_path: Path) -> None:
    output_path = tmp_path / "win-template-ml-probe.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "win_template_ml_probe.py"),
            "--model-dir",
            str(tmp_path / "missing-model"),
            "--output",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "WIN-TEMPLATE ML probe saved to:" in completed.stdout
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["inference"]["status"] == "not_run"
    assert report["safe_fixture_behavior_summary"]["local_inference_completed"] is False
    assert report["model"]["checkpoint_present"] is False
