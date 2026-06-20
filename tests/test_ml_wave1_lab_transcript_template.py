import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_wave1_lab_transcript_template as template  # noqa: E402


def test_build_template_uses_guarded_execute_command_and_placeholders() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"

    report = template.build_template(
        report_id="test",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        guarded_run_command_packet_path=runs / "20260604T-ml-wave1-guarded-run-command-packet.json",
        lab_run_intake_path=runs / "20260604T-ml-wave1-lab-run-intake.json",
    )

    assert report["template"]["command"].endswith("wave_1_real_acquisition_launcher.ps1' -Execute")
    assert "download_production_dataset.py" in report["template"]["acquisition_command"]
    assert "--vx-inventory" in report["template"]["acquisition_command"]
    assert "--resume" in report["template"]["acquisition_command"]
    assert "--yes" in report["template"]["acquisition_command"]
    assert report["template"]["launcher_ref"].endswith("wave_1_real_acquisition_launcher.ps1")
    assert report["template"]["launcher_sha256"].startswith("<sha256")
    assert report["template"]["acquisition_command_sha256"].startswith("<sha256")
    assert report["template"]["guarded_run_command_packet_ref"].endswith("20260604T-ml-wave1-guarded-run-command-packet.json")
    assert report["template"]["guarded_run_command_packet_sha256"].startswith("<sha256")
    assert report["template"]["stdout_sha256"].startswith("<sha256")
    assert report["template"]["stderr_sha256"].startswith("<sha256")
    assert report["log_policy"]["raw_log_root"].startswith("external://")
    assert report["log_policy"]["raw_stdout_ref"].endswith(".raw.stdout.txt")
    assert report["log_policy"]["raw_stderr_ref"].endswith(".raw.stderr.txt")
    assert report["log_policy"]["published_stdout_ref"] == report["template"]["stdout_ref"]
    assert report["log_policy"]["published_stderr_ref"] == report["template"]["stderr_ref"]
    assert report["log_policy"]["published_logs_are_sanitized"] is True
    assert report["log_policy"]["hashes_cover_published_sanitized_logs"] is True
    assert report["log_policy"]["sanitization_rules"] == template.SANITIZATION_RULES
    assert report["log_policy"]["sanitization_rules_sha256"] == template.sanitization_rules_sha256()
    assert "malware archive password" in report["log_policy"]["forbidden_published_log_content"]
    assert report["template"]["published_logs_are_sanitized"] is True
    assert report["template"]["hashes_cover_published_sanitized_logs"] is True
    assert report["template"]["sanitization_rules_sha256"] == template.sanitization_rules_sha256()
    assert report["template"]["guard_env"]["TAMANDUA_ALLOW_ML_REAL_ACQUISITION"] == "1"
    assert report["vx_policy"]["vx_inventory_metadata_only"] is True
    assert report["vx_policy"]["vx_samples_in_training_splits"] is False
    assert report["vx_policy"]["vx_archive_download_guard_env"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["vx_policy"]["vx_archive_download_guard_must_be_unset"] is True
    assert report["template"]["vx_policy"] == report["vx_policy"]
    assert "vx_policy" in report["required_fields"]
    assert report["template"]["data_root_ref"] == "external://tamandua-ml-production/ml-prod-candidate-v1"
    assert report["template"]["data_root_outside_repo"] is True
    assert "data_root" not in report["template"]
    assert report["template"]["returncode"] == "<integer process exit code>"
    assert report["output_path"].endswith("20260604T-ml-wave1-real-acquisition-transcript.json")
    assert ".template.json" not in report["output_path"]
    assert set(template.REQUIRED_FIELDS).issubset(set(report["required_fields"]))
    assert report["required_fields_sha256"] == template.fields_sha256(report["required_fields"])
    source_summary = report["source_validation"]["source_status_summary"]
    assert source_summary["execution_packet_safe_to_operator"] is True
    assert source_summary["guarded_run_command_packet_ready"] is False
    assert source_summary["guarded_run_command_packet_acquisition_command_matches_template"] is True
    assert source_summary["template_ready_for_operator_execution"] is False
    assert source_summary["execute_guard_env"] == "1"
    assert source_summary["required_transcript_fields"] == len(report["required_fields"])
    assert source_summary["required_transcript_fields_sha256"] == report["required_fields_sha256"]
    assert source_summary["intake_required_transcript_fields_sha256"] == report["required_fields_sha256"]
    assert source_summary["output_path"] == report["output_path"]
    assert source_summary["operator_instruction_count"] == len(report["operator_instructions"])
    assert source_summary["template_field_count"] == len(report["template"])
    assert set(source_summary["template_field_names"]) == set(report["template"])
    assert source_summary["template_fields_sha256"] == template.fields_sha256(list(report["template"]))
    assert source_summary["published_logs_are_sanitized"] is True
    assert source_summary["hashes_cover_published_sanitized_logs"] is True
    assert source_summary["sanitization_rules_sha256"] == template.sanitization_rules_sha256()
    assert source_summary["sanitization_rule_count"] == len(template.SANITIZATION_RULES)
    assert source_summary["forbidden_published_log_content_count"] == len(report["log_policy"]["forbidden_published_log_content"])
    assert report["capture_helper"]["shell"] == "powershell"
    assert report["capture_helper"]["requires_guard_env"] == "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
    assert report["capture_helper"]["requires_vx_download_guard_unset"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
    assert report["capture_helper"]["published_stdout_ref"] == report["log_policy"]["published_stdout_ref"]
    assert report["capture_helper"]["published_stderr_ref"] == report["log_policy"]["published_stderr_ref"]
    capture_commands = "\n".join(report["capture_helper"]["commands"])
    assert "real-acquisition-transcript.template.json" in capture_commands
    assert ").template" in capture_commands
    assert "launcher_sha256" in capture_commands
    assert "acquisition_command_sha256" in capture_commands
    assert "guarded_run_command_packet_sha256" in capture_commands
    assert "Remove-Item Env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in capture_commands
    assert "wave_1_real_acquisition_launcher.ps1" in capture_commands
    assert source_summary["capture_helper_command_count"] == len(report["capture_helper"]["commands"])
    assert source_summary["capture_helper_requires_vx_download_guard_unset"] == "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"


def test_render_markdown_includes_json_template() -> None:
    runs = ROOT / "docs" / "benchmarks" / "runs"
    report = template.build_template(
        report_id="test",
        execution_packet_path=runs / "20260604T-ml-wave1-execution-packet.json",
        guarded_run_command_packet_path=runs / "20260604T-ml-wave1-guarded-run-command-packet.json",
        lab_run_intake_path=runs / "20260604T-ml-wave1-lab-run-intake.json",
    )

    markdown = template.render_markdown(report)

    assert "```json" in markdown
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in markdown
    assert "guarded_run_command_packet_ref" in markdown
    assert "guarded_run_command_packet_ready" in markdown
    assert "## Log Policy" in markdown
    assert "## Capture Helper" in markdown
    assert "published_logs_are_sanitized" in markdown
    assert "sanitization_rules_sha256" in markdown
    assert "## VX Policy" in markdown
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in markdown
    assert "Do not place raw malware samples" in markdown
