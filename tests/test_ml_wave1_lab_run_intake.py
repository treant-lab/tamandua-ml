import json
import sys
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

import ml_wave1_lab_run_intake as intake  # noqa: E402
from validate_ml_contracts import validate_wave1_acquisition_transcript  # noqa: E402


GUARDED_RUN_PACKET = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-wave1-guarded-run-command-packet.json"
FALLBACK_PACKET = ROOT / "docs" / "benchmarks" / "runs" / "20260618T-ml-virusshare-fallback-command-packet.json"
LAUNCHER = ROOT / "docs" / "benchmarks" / "runs" / "20260604T-ml-execution-plan.handoff" / "wave_1_real_acquisition_launcher.ps1"
FALLBACK_LAUNCHER = (
    ROOT
    / "docs"
    / "benchmarks"
    / "runs"
    / "20260604T-ml-execution-plan.handoff"
    / "wave_1_virusshare_fallback_acquisition_launcher.ps1"
)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def valid_transcript(**overrides: object) -> dict:
    acquisition_command = (
        "python apps\\tamandua_ml\\scripts\\download_production_dataset.py "
        "--output $env:TAMANDUA_ML_DATA_ROOT\\production --samples-per-class 10000 "
        "--skip-vt-validation --vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json --resume --yes"
    )
    transcript = {
        "api_version": "tamandua.io/ml-wave1-acquisition-transcript/v1",
        "kind": "MLWave1AcquisitionTranscript",
        "metadata": {
            "report_id": "test",
            "created_by": "wave_1_real_acquisition_launcher.ps1",
            "claim_boundary": "Real Wave 1 acquisition transcript from isolated lab. Raw malware remains outside Git.",
        },
        "command": ".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1 -Execute",
        "launcher_ref": str(LAUNCHER),
        "launcher_sha256": sha256_file(LAUNCHER),
        "acquisition_command": acquisition_command,
        "acquisition_command_sha256": sha256_text(acquisition_command),
        "guarded_run_command_packet_ref": str(GUARDED_RUN_PACKET),
        "guarded_run_command_packet_sha256": sha256_file(GUARDED_RUN_PACKET),
        "started_at": "2026-06-05T00:00:00Z",
        "finished_at": "2026-06-05T00:01:00Z",
        "returncode": 0,
        "stdout_ref": "",
        "stdout_sha256": "",
        "stderr_ref": "",
        "stderr_sha256": "",
        "published_logs_are_sanitized": True,
        "hashes_cover_published_sanitized_logs": True,
        "sanitization_rules_sha256": intake.sanitization_rules_sha256(),
        "operator": "lab-operator",
        "lab_host": "isolated-lab",
        "data_root_ref": "external://tamandua-ml-production/ml-prod-candidate-v1",
        "data_root_outside_repo": True,
        "guard_env": {"TAMANDUA_ALLOW_ML_REAL_ACQUISITION": "1"},
        "vx_policy": {
            "vx_inventory_ref": "docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json",
            "vx_inventory_metadata_only": True,
            "vx_samples_in_training_splits": False,
            "vx_archive_download_guard_env": "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD",
            "vx_archive_download_guard_must_be_unset": True,
            "operator_note": (
                "Wave 1 records the VX InTheWild inventory as metadata-only holdout context. "
                "It must not download VX archives or include VX samples in train/val/test splits."
            ),
        },
    }
    transcript.update(overrides)
    return transcript


def fallback_transcript(tmp_path: Path) -> dict:
    packet = json.loads(FALLBACK_PACKET.read_text(encoding="utf-8"))
    acquisition_command = packet["operator_commands"]["execute_command"]
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("fallback ok\n", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    return valid_transcript(
        metadata={
            "report_id": "test",
            "created_by": "wave_1_virusshare_fallback_acquisition_launcher",
            "claim_boundary": "Guarded VirusShare fallback acquisition transcript; raw malware remains in an external isolated lab data root.",
        },
        command=".\\docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute",
        launcher_ref=str(FALLBACK_LAUNCHER),
        launcher_sha256=sha256_file(FALLBACK_LAUNCHER),
        acquisition_command=acquisition_command,
        acquisition_command_sha256=sha256_text(acquisition_command),
        guarded_run_command_packet_ref=str(FALLBACK_PACKET),
        guarded_run_command_packet_sha256=sha256_file(FALLBACK_PACKET),
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
    )


def test_build_intake_blocks_without_operator_transcript(tmp_path: Path) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = intake.build_intake(
        report_id="test",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        packet_consistency_path=runs / "20260604T-ml-wave1-execution-packet-consistency.json",
        acceptance_checklist_path=runs / "20260604T-ml-wave1-acceptance-checklist.json",
        transcript_path=tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json",
    )

    assert report["ready_for_post_acquisition_refresh"] is False
    assert report["summary"]["transcript_present"] is False
    assert report["summary"]["transcript_contract_validation"] == "missing"
    assert report["summary"]["transcript_contract_valid"] is False
    assert report["summary"]["packet_consistent"] is False
    assert report["source"]["execution_packet_validation"] == "jsonschema+built-in"
    assert report["source"]["source_status_summary"]["transcript_present"] is False
    assert report["source"]["source_status_summary"]["transcript_contract_validation"] == "missing"
    assert report["source"]["source_status_summary"]["transcript_contract_valid"] is False
    assert report["source"]["source_status_summary"]["required_transcript_fields"] == len(intake.REQUIRED_TRANSCRIPT_FIELDS)
    assert report["required_transcript_fields_sha256"] == intake.transcript_fields_sha256()
    assert report["source"]["source_status_summary"]["required_transcript_fields_sha256"] == report["required_transcript_fields_sha256"]
    assert report["source"]["source_status_summary"]["ready_for_post_acquisition_refresh"] is False
    assert report["source"]["source_status_summary"]["check_count"] == len(report["checks"])
    assert report["source"]["source_status_summary"]["failed_checks"] > 0
    assert report["source"]["source_status_summary"]["blockers"] == report["blockers"]
    assert report["source"]["source_status_summary"]["next_required_action"] == report["next_required_action"]
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_must_be_unset"] is True
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["source"]["source_status_summary"]["expected_vx_inventory_metadata_only"] is True
    assert report["source"]["source_status_summary"]["expected_vx_samples_in_training_splits"] is False
    assert next(check for check in report["checks"] if check["name"] == "expected_vx_policy_metadata_only_boundary")["passed"] is True
    assert set(report["source_artifact_hashes"]) == {
        "execution_packet",
        "execution_packet_consistency",
        "transcript",
    }
    for name in ["execution_packet", "execution_packet_consistency"]:
        assert report["source_artifact_hashes"][name]["exists"] is True
        assert len(report["source_artifact_hashes"][name]["sha256"]) == 64
    assert report["source_artifact_hashes"]["transcript"]["exists"] is False
    assert report["source_artifact_hashes"]["transcript"]["sha256"] is None
    assert "missing_operator_transcript" in report["blockers"]
    assert "execution_packet_consistency_not_green" in report["blockers"]
    assert "missing_external_production_manifest" in report["blockers"]


def test_validate_transcript_rejects_missing_guard_env(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        guard_env={},
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "transcript_missing_acquisition_guard_env" in blockers


def test_validate_transcript_accepts_virusshare_fallback_packet(tmp_path: Path) -> None:
    validish = fallback_transcript(tmp_path)

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is True
    assert blockers == []
    assert returncode == 0


def test_contract_accepts_virusshare_fallback_packet(tmp_path: Path) -> None:
    validish = fallback_transcript(tmp_path)
    transcript_path = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json"
    transcript_path.write_text(json.dumps(validish), encoding="utf-8")

    validate_wave1_acquisition_transcript(validish, transcript_path)


def test_validate_transcript_rejects_vx_policy_drift(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    vx_policy = dict(valid_transcript()["vx_policy"])
    vx_policy["vx_archive_download_guard_must_be_unset"] = False
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        vx_policy=vx_policy,
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "transcript_vx_policy_guard_not_unset" in blockers


def test_validate_transcript_rejects_empty_log_refs() -> None:
    validish = valid_transcript(stdout_ref="", stderr_ref="")

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "missing_stdout_ref" in blockers
    assert "missing_stderr_ref" in blockers


def test_validate_transcript_rejects_missing_sanitized_log_policy(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        published_logs_are_sanitized=False,
        hashes_cover_published_sanitized_logs=False,
        sanitization_rules_sha256="0" * 64,
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "transcript_published_logs_not_marked_sanitized" in blockers
    assert "transcript_hashes_do_not_cover_published_sanitized_logs" in blockers
    assert "transcript_sanitization_rules_sha256_mismatch" in blockers


def test_validate_transcript_rejects_missing_log_files(tmp_path: Path) -> None:
    validish = valid_transcript(
        stdout_ref=str(tmp_path / "missing.stdout.txt"),
        stdout_sha256="0" * 64,
        stderr_ref=str(tmp_path / "missing.stderr.txt"),
        stderr_sha256="0" * 64,
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "missing_stdout_ref" in blockers
    assert "missing_stderr_ref" in blockers


def test_validate_transcript_rejects_log_hash_mismatch(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256="0" * 64,
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "stdout_sha256_mismatch" in blockers


def test_validate_transcript_rejects_guarded_run_packet_hash_mismatch(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        guarded_run_command_packet_sha256="0" * 64,
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "guarded_run_command_packet_sha256_mismatch" in blockers


def test_validate_transcript_rejects_non_resumable_acquisition_command(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        acquisition_command=valid_transcript()["acquisition_command"].replace(" --resume", ""),
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "transcript_acquisition_command_missing_resume" in blockers


def test_validate_transcript_rejects_interactive_acquisition_command(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        acquisition_command=valid_transcript()["acquisition_command"].replace(" --yes", ""),
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "transcript_acquisition_command_missing_noninteractive_confirmation" in blockers


def test_validate_transcript_rejects_raw_data_root_path(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        data_root="D:\\treant\\tamandua_ml_lab_data",
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "transcript_contains_raw_data_root_path" in blockers


def test_validate_transcript_rejects_unmarked_external_data_root(tmp_path: Path) -> None:
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    validish = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
        data_root_outside_repo=False,
    )

    passed, blockers, returncode = intake.validate_transcript(validish)

    assert passed is False
    assert returncode == 0
    assert "transcript_data_root_not_marked_outside_repo" in blockers


def test_build_intake_accepts_transcript_shape_but_waits_for_manifest(tmp_path: Path) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text("ok", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    transcript = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
    )
    transcript_path = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json"
    transcript_path.write_text(json.dumps(transcript), encoding="utf-8")

    report = intake.build_intake(
        report_id="test",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        packet_consistency_path=runs / "20260604T-ml-wave1-execution-packet-consistency.json",
        acceptance_checklist_path=runs / "20260604T-ml-wave1-acceptance-checklist.json",
        transcript_path=transcript_path,
    )

    assert report["summary"]["transcript_valid"] is False
    assert report["summary"]["transcript_contract_validation"] == "failed"
    assert report["summary"]["transcript_contract_valid"] is False
    assert report["summary"]["execute_succeeded"] is True
    assert report["ready_for_post_acquisition_refresh"] is False
    assert report["source"]["source_status_summary"]["transcript_valid"] is False
    assert report["source"]["source_status_summary"]["transcript_contract_valid"] is False
    assert report["source"]["source_status_summary"]["execute_succeeded"] is True
    assert "guarded_run_command_packet_not_ready" in report["blockers"]
    assert "execution_packet_consistency_not_green" in report["blockers"]
    assert "missing_external_production_manifest" in report["blockers"]


def test_build_intake_rejects_transcript_that_fails_canonical_contract(tmp_path: Path) -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    stdout_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stdout.txt"
    stderr_ref = tmp_path / "20260604T-ml-wave1-real-acquisition.stderr.txt"
    stdout_ref.write_text(r"leaked D:\lab\production\malware\sample.exe", encoding="utf-8")
    stderr_ref.write_text("", encoding="utf-8")
    transcript = valid_transcript(
        stdout_ref=str(stdout_ref),
        stdout_sha256=sha256_file(stdout_ref),
        stderr_ref=str(stderr_ref),
        stderr_sha256=sha256_file(stderr_ref),
    )
    transcript_path = tmp_path / "20260604T-ml-wave1-real-acquisition-transcript.json"
    transcript_path.write_text(json.dumps(transcript), encoding="utf-8")

    report = intake.build_intake(
        report_id="test",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        packet_consistency_path=runs / "20260604T-ml-wave1-execution-packet-consistency.json",
        acceptance_checklist_path=runs / "20260604T-ml-wave1-acceptance-checklist.json",
        transcript_path=transcript_path,
    )

    assert report["summary"]["transcript_contract_validation"] == "failed"
    assert report["summary"]["transcript_contract_valid"] is False
    assert report["summary"]["transcript_valid"] is False
    assert "wave1_acquisition_transcript_contract_invalid" in report["blockers"]
    assert next(check for check in report["checks"] if check["name"] == "operator_transcript_contract_valid")[
        "passed"
    ] is False
