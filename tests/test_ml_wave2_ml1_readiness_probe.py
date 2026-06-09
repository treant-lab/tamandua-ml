from __future__ import annotations

import sys
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave2_ml1_readiness_probe as probe  # noqa: E402


def write_ready_master_handoff(path: Path, *, mismatch_count: int = 0, guards_unset: bool = True) -> None:
    path.write_text(
        json.dumps(
            {
                "ready_for_lab_operator": True,
                "source": {
                    "source_status_summary": {
                        "wave1_packet_consistency_lab_standby_guard_proof_mismatch_count": mismatch_count,
                        "wave1_packet_consistency_ml_lab_standby_guards_unset": guards_unset,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def write_candidate_dataset_manifest(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "metadata": {"dataset_id": "ml-prod-candidate-v1", "purpose": "training"},
                "storage": {"raw_sample_storage": "external://tamandua-ml-production/ml-prod-candidate-v1"},
                "samples": [
                    {"label": "malware"},
                    {"label": "goodware"},
                ],
            }
        ),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_complete_manifest_publish_receipt(path: Path, dataset_manifest: Path, *, sha256: str | None = None) -> None:
    path.write_text(
        json.dumps(
            {
                "manifest_publish_complete": True,
                "blockers": [],
                "source_status_summary": {
                    "canonical_dataset_manifest_sha256": sha256 if sha256 is not None else file_sha256(dataset_manifest)
                },
            }
        ),
        encoding="utf-8",
    )


def test_build_report_blocks_on_missing_canonical_manifest(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": True}), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is False
    assert "missing_canonical_dataset_manifest" in report["blockers"]
    assert report["source"]["dataset_manifest_validation"] == "missing"
    assert report["source"]["source_status_summary"]["ml_execution_master_handoff_ready"] is True
    assert report["source"]["source_status_summary"]["ml_execution_master_handoff_lab_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["ml_execution_master_handoff_ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_status_summary"]["ml_local_training_readiness_ready"] is True
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert report["operator_sequence"][1]["required_env"]["TAMANDUA_ALLOW_ML_TRAINING"] == "1"
    assert report["operator_sequence"][1]["guard_set_command"] == "$env:TAMANDUA_ALLOW_ML_TRAINING = '1'"
    assert (
        report["operator_sequence"][1]["guard_cleanup_command"]
        == "Remove-Item Env:TAMANDUA_ALLOW_ML_TRAINING -ErrorAction SilentlyContinue"
    )


def test_build_report_ready_when_manifest_and_inputs_exist(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    write_candidate_dataset_manifest(dataset_manifest)
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    write_complete_manifest_publish_receipt(manifest_publish_receipt, dataset_manifest)
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": True}), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is True
    assert report["blockers"] == []
    assert report["source"]["source_status_summary"]["ml_execution_master_handoff_lab_guard_proof_mismatch_count"] == 0
    assert report["source"]["source_status_summary"]["ml_execution_master_handoff_ml_lab_standby_guards_unset"] is True
    assert report["source"]["source_status_summary"]["required_inputs_present"] == 6
    assert "-Execute" not in report["operator_sequence"][0]["command"]
    assert "-Execute" in report["operator_sequence"][1]["command"]
    assert "$env:TAMANDUA_ALLOW_ML_TRAINING" not in report["operator_sequence"][1]["command"]


def test_build_report_blocks_non_candidate_training_manifest(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    dataset_manifest.write_text(
        json.dumps(
            {
                "metadata": {"dataset_id": "smoke-v1", "purpose": "smoke"},
                "storage": {"raw_sample_storage": "external://tamandua-ml-production/smoke-v1"},
                "samples": [{"label": "malware"}, {"label": "unknown"}],
            }
        ),
        encoding="utf-8",
    )
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    write_complete_manifest_publish_receipt(manifest_publish_receipt, dataset_manifest)
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": True}), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is False
    assert "canonical_dataset_manifest_wrong_dataset_id" in report["blockers"]
    assert "canonical_dataset_manifest_not_training_purpose" in report["blockers"]
    assert "canonical_dataset_manifest_unresolved_labels" in report["blockers"]
    assert report["source"]["source_status_summary"]["canonical_dataset_manifest_dataset_id"] == "smoke-v1"
    assert report["source"]["source_status_summary"]["canonical_dataset_manifest_purpose"] == "smoke"
    assert report["source"]["source_status_summary"]["canonical_dataset_manifest_unresolved_label_count"] == 1


def test_build_report_does_not_trust_invalid_complete_manifest_receipt(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    write_candidate_dataset_manifest(dataset_manifest)
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    write_complete_manifest_publish_receipt(manifest_publish_receipt, dataset_manifest)
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": True}), encoding="utf-8")

    def fake_validate_artifact(path: Path, *_args):
        if path == manifest_publish_receipt:
            return False, "receipt failed built-in validation", "failed"
        return True, f"{path} valid", "jsonschema+built-in"

    monkeypatch.setattr(probe, "validate_artifact", fake_validate_artifact)
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is False
    assert "wave1_manifest_publish_receipt_valid" in report["blockers"]
    assert "manifest_publish_receipt_incomplete" in report["blockers"]
    complete_check = next(check for check in report["checks"] if check["name"] == "manifest_publish_receipt_complete")
    assert complete_check["passed"] is False


def test_build_report_blocks_manifest_sha_mismatch_with_publish_receipt(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    write_candidate_dataset_manifest(dataset_manifest)
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    write_complete_manifest_publish_receipt(manifest_publish_receipt, dataset_manifest, sha256="0" * 64)
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": True}), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is False
    assert "canonical_dataset_manifest_sha256_mismatch" in report["blockers"]
    assert report["source"]["source_status_summary"]["canonical_dataset_manifest_sha256_matches_publish_receipt"] is False


def test_build_report_blocks_when_local_training_readiness_is_not_green(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    write_candidate_dataset_manifest(dataset_manifest)
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    write_complete_manifest_publish_receipt(manifest_publish_receipt, dataset_manifest)
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": False}), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is False
    assert "ml_local_training_readiness_not_ready" in report["blockers"]


def test_build_report_blocks_when_master_lab_guard_proof_mismatches(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    write_candidate_dataset_manifest(dataset_manifest)
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    write_complete_manifest_publish_receipt(manifest_publish_receipt, dataset_manifest)
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff, mismatch_count=1)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": True}), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is False
    assert "ml_execution_master_handoff_lab_guard_proof_mismatch" in report["blockers"]


def test_build_report_blocks_when_master_lab_guards_are_set(tmp_path: Path, monkeypatch) -> None:
    launcher = tmp_path / "wave_2_ml1_candidate_launcher.ps1"
    launcher.write_text("Write-Host validation", encoding="utf-8")
    data_root = tmp_path / "external_lab"
    dataset_manifest = tmp_path / "ml-prod-candidate-v1-dataset-manifest.json"
    write_candidate_dataset_manifest(dataset_manifest)
    manifest_publish_receipt = tmp_path / "20260604T-ml-wave1-manifest-publish-receipt.json"
    write_complete_manifest_publish_receipt(manifest_publish_receipt, dataset_manifest)
    master_handoff = tmp_path / "20260604T-ml-execution-master-handoff.json"
    write_ready_master_handoff(master_handoff, guards_unset=False)
    local_training = tmp_path / "20260604T-ml-local-training-readiness.json"
    local_training.write_text(json.dumps({"passed": True}), encoding="utf-8")

    monkeypatch.setattr(probe, "validate_artifact", lambda *args: (True, f"{args[0]} valid", "jsonschema+built-in"))
    monkeypatch.setattr(probe, "REQUIRED_INPUTS", [tmp_path / f"input_{index}.txt" for index in range(6)])
    for required in probe.REQUIRED_INPUTS:
        required.write_text("ok", encoding="utf-8")

    report = probe.build_report(
        report_id="test",
        status_path=tmp_path / "status.json",
        master_handoff_path=master_handoff,
        local_training_readiness_path=local_training,
        wave1_brief_path=tmp_path / "brief.json",
        manifest_publish_receipt_path=manifest_publish_receipt,
        dataset_manifest=dataset_manifest,
        launcher=launcher,
        data_root=data_root,
    )

    assert report["ready_for_ml1_candidate"] is False
    assert "ml_execution_master_handoff_lab_execution_guards_set" in report["blockers"]
