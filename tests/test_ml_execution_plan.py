from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

from ml_execution_plan import (
    MlPackage,
    apply_dependency_statuses,
    build_plan,
    package_status,
    render_ml_benchmark_refresh_launcher,
    render_ml_readiness_refresh_launcher,
    render_ml_prelab_validation_launcher,
    render_env_template,
    render_markdown,
    render_wave_1_manifest_publish_launcher,
    render_wave_1_post_acquisition_refresh_launcher,
    render_wave_1_real_acquisition_launcher,
    render_wave_1_virusshare_fallback_acquisition_launcher,
    render_wave_1_virusshare_fallback_readiness_launcher,
    render_wave_1_virusshare_secret_ready_launcher,
    render_wave_2_ml1_candidate_launcher,
    render_wave_2_ml2_ml3_parity_launcher,
    render_wave_2_ml4_service_launcher,
    render_wave_3_ml5_pipeline_launcher,
    render_wave_3_ml6_holdout_launcher,
    render_wave_preflight,
    render_wave_handoff,
    write_handoff,
)
from validate_ml_contracts import ContractError, validate_execution_plan


def assert_launcher_prints_guard_set_and_cleanup(launcher: str, guard_env: str) -> None:
    assert "Guard set command for the isolated lab shell:" in launcher
    assert f"$env:{guard_env} = ''1''" in launcher
    assert "Guard cleanup command after the run:" in launcher
    assert f"Remove-Item Env:{guard_env} -ErrorAction SilentlyContinue" in launcher
    assert f"Set {guard_env} with $env:{guard_env} = ''1''" in launcher


def test_package_status_prefers_existing_evidence() -> None:
    status = package_status(
        required_env=["MISSING_ENV"],
        required_artifacts=["missing-required"],
        expected_artifacts=["docs/apps/tamandua_ml/ML_BENCHMARK_VALIDATION_PLAN.md"],
        environ={},
    )

    assert status == "evidence_exists"


def test_package_status_blocks_missing_artifacts_before_env() -> None:
    status = package_status(
        required_env=["MISSING_ENV"],
        required_artifacts=["missing-required"],
        expected_artifacts=["missing-expected"],
        environ={},
    )

    assert status == "blocked_missing_artifact"


def test_build_plan_contains_parallel_ml_waves() -> None:
    plan = build_plan(environ={"TAMANDUA_ML_DATA_ROOT": "D:/ml-data", "TAMANDUA_ML_API_KEY": "secret"})

    package_ids = {package["package_id"] for package in plan["packages"]}
    assert "ml_data_governed_acquisition" in package_ids
    assert "ml5_full_pipeline_replay" in package_ids
    assert "ml6_cross_time_holdout" in package_ids
    ml0 = next(package for package in plan["packages"] if package["package_id"] == "ml0_contracts_and_smoke_refresh")
    assert "schemas/ml_goal_snapshot_v1.schema.json" in ml0["required_artifacts"]
    assert "schemas/ml_unblock_validation_status_consistency_v1.schema.json" in ml0["required_artifacts"]
    assert any("ml_unblock_validation_status_consistency.py" in command for command in ml0["safe_commands"])
    assert any("--ml-unblock-validation-status-consistency" in command for command in ml0["safe_commands"])
    assert any("--ml-goal-snapshot" in command for command in ml0["safe_commands"])
    ml_data = next(package for package in plan["packages"] if package["package_id"] == "ml_data_governed_acquisition")
    assert "docs/benchmarks/runs/20260604T-ml-acquisition-readiness.json" in ml_data["required_artifacts"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-go-no-go.json" in ml_data["required_artifacts"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json" in ml_data["required_artifacts"]
    assert "docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json" in ml_data["required_artifacts"]
    assert "docs/benchmarks/runs/20260621T-ml-wave1-guarded-run-command-packet-post-lab-root.json" in ml_data["required_artifacts"]
    assert "docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/wave_1_real_acquisition_launcher.ps1" in ml_data[
        "required_artifacts"
    ]
    assert "docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/wave_1_virusshare_fallback_acquisition_launcher.ps1" not in ml_data[
        "required_artifacts"
    ]
    assert "docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/wave_1_virusshare_fallback_readiness_launcher.ps1" not in ml_data[
        "required_artifacts"
    ]
    assert "docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/wave_1_post_acquisition_refresh_launcher.ps1" in ml_data["required_artifacts"]
    assert any("wave_1_post_acquisition_refresh_launcher.ps1" in command for command in ml_data["safe_commands"])
    assert any("wave_1_real_acquisition_launcher.ps1" in command for command in ml_data["safe_commands"])
    assert not any("wave_1_virusshare_fallback_acquisition_launcher.ps1" in command for command in ml_data["safe_commands"])
    assert not any("wave_1_virusshare_fallback_readiness_launcher.ps1" in command for command in ml_data["safe_commands"])
    assert any("--dry-run-plan" in command and "--resume" in command for command in ml_data["safe_commands"])
    assert not any("download_production_dataset.py" in command and "--dry-run-plan" not in command for command in ml_data["safe_commands"])
    assert len(ml_data["safe_command_fingerprints"]) == len(ml_data["safe_commands"])
    for index, command in enumerate(ml_data["safe_commands"]):
        assert ml_data["safe_command_fingerprints"][index] == {
            "index": index,
            "command_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest(),
        }
    ml6 = next(package for package in plan["packages"] if package["package_id"] == "ml6_cross_time_holdout")
    assert ml6["required_env"] == ["TAMANDUA_ML_TRAINING_CUTOFF"]
    assert isinstance(plan["status_counts"]["ready"], int)
    assert set(plan["status_counts"]) == {
        "evidence_exists",
        "ready",
        "blocked_missing_artifact",
        "blocked_missing_env",
        "blocked_dependency",
    }
    assert any(wave["parallel"] for wave in plan["waves"])
    json.dumps(plan)


def test_build_plan_satisfies_execution_plan_validator() -> None:
    plan = build_plan(environ={})

    validate_execution_plan(plan, Path("memory://ml-execution-plan.json"))


def test_execution_plan_validator_rejects_stale_status_counts() -> None:
    plan = build_plan(environ={})
    plan["status_counts"]["blocked_dependency"] = 0

    try:
        validate_execution_plan(plan, Path("memory://ml-execution-plan.json"))
    except ContractError as exc:
        assert "status_counts.blocked_dependency" in str(exc)
    else:
        raise AssertionError("expected stale status_counts to fail validation")


def test_execution_plan_validator_rejects_safe_command_hash_drift() -> None:
    plan = build_plan(environ={})
    package = next(item for item in plan["packages"] if item["package_id"] == "ml1_train_candidate_and_model_card")
    package["safe_command_fingerprints"][0]["command_sha256"] = "0" * 64

    try:
        validate_execution_plan(plan, Path("memory://ml-execution-plan.json"))
    except ContractError as exc:
        assert "safe_command_fingerprints" in str(exc)
    else:
        raise AssertionError("expected stale safe command hash to fail validation")


def test_execution_plan_validator_rejects_governed_acquisition_missing_handoff_artifact() -> None:
    plan = build_plan(environ={})
    package = next(item for item in plan["packages"] if item["package_id"] == "ml_data_governed_acquisition")
    package["required_artifacts"].remove("docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json")

    try:
        validate_execution_plan(plan, Path("memory://ml-execution-plan.json"))
    except ContractError as exc:
        assert "wave1-operator-handoff-index" in str(exc)
    else:
        raise AssertionError("expected missing Wave 1 operator handoff index to fail validation")


def test_execution_plan_validator_rejects_direct_governed_acquisition_safe_command() -> None:
    plan = build_plan(environ={})
    package = next(item for item in plan["packages"] if item["package_id"] == "ml_data_governed_acquisition")
    direct_command = (
        "python apps/tamandua_ml/scripts/download_production_dataset.py "
        "--output $env:TAMANDUA_ML_DATA_ROOT/production "
        "--samples-per-class 10000 --skip-vt-validation "
        "--vx-inventory docs/benchmarks/runs/ml-vx-inthewild-inventory.json "
        "--resume --yes"
    )
    package["safe_commands"].append(direct_command)
    package["safe_command_fingerprints"].append(
        {
            "index": len(package["safe_commands"]) - 1,
            "command_sha256": hashlib.sha256(direct_command.encode("utf-8")).hexdigest(),
        }
    )

    try:
        validate_execution_plan(plan, Path("memory://ml-execution-plan.json"))
    except ContractError as exc:
        assert "direct command must be dry-run only" in str(exc)
    else:
        raise AssertionError("expected direct governed acquisition safe command to fail validation")


def test_ml1_package_tracks_onnx_metadata_sidecar() -> None:
    plan = build_plan(environ={})
    package = next(item for item in plan["packages"] if item["package_id"] == "ml1_train_candidate_and_model_card")

    assert "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json" in package["expected_artifacts"]


def test_ml2_ml3_package_requires_onnx_metadata_sidecar() -> None:
    plan = build_plan(environ={})
    package = next(item for item in plan["packages"] if item["package_id"] == "ml2_ml3_onnx_agent_parity")

    assert "docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json" in package["required_artifacts"]
    assert "docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json" in package["required_artifacts"]
    assert "docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity-fixture.json" in package["expected_artifacts"]


def test_execution_plan_validator_rejects_launcher_missing_guard(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_2_ml4_service_launcher.ps1"
    launcher.write_text(
        launcher.read_text(encoding="utf-8").replace("ready_for_ml4_service_benchmark", "ready_removed"),
        encoding="utf-8",
    )

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "ready_for_ml4_service_benchmark" in str(exc)
    else:
        raise AssertionError("expected launcher guard regression to fail validation")


def test_execution_plan_validator_rejects_incomplete_prelab_launcher(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "ml_prelab_validation_launcher.ps1"
    launcher.write_text(
        launcher.read_text(encoding="utf-8").replace(
            "--ml-benchmark-unblock-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-benchmark-unblock-handoff-consistency.json",
            "--removed-ml-benchmark-unblock-handoff-consistency",
        ),
        encoding="utf-8",
    )

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "--ml-benchmark-unblock-handoff-consistency" in str(exc)
    else:
        raise AssertionError("expected incomplete pre-lab launcher to fail validation")


def test_execution_plan_validator_checks_canonical_handoff_dir(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "20260604T-ml-execution-plan.json"
    handoff_dir = tmp_path / "20260604T-ml-execution-plan.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "ml_prelab_validation_launcher.ps1"
    launcher.write_text(
        launcher.read_text(encoding="utf-8").replace(
            "--agent-parity-fixture docs\\benchmarks\\runs\\20260604T174850Z-ml-agent-parity-fixture.json",
            "--removed-agent-parity-fixture",
        ),
        encoding="utf-8",
    )

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "--agent-parity-fixture" in str(exc)
    else:
        raise AssertionError("expected canonical handoff launcher regression to fail validation")


def test_execution_plan_validator_rejects_non_resumable_acquisition_launcher(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text(
        launcher.read_text(encoding="utf-8").replace(" --resume", ""),
        encoding="utf-8",
    )

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "--resume" in str(exc)
    else:
        raise AssertionError("expected non-resumable acquisition launcher to fail validation")


def test_execution_plan_validator_rejects_interactive_acquisition_launcher(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    launcher.write_text(
        launcher.read_text(encoding="utf-8").replace(" --yes", ""),
        encoding="utf-8",
    )

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "--yes" in str(exc)
    else:
        raise AssertionError("expected interactive acquisition launcher to fail validation")


def test_execution_plan_validator_rejects_acquisition_launcher_missing_transcript_hashes(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    original = launcher.read_text(encoding="utf-8")

    required_snippets = (
        "launcher_ref = $launcherRef",
        "launcher_sha256 = $launcherSha256",
        "acquisition_command_sha256 = $acquisitionCommandSha256",
        "guarded_run_command_packet_ref = $guardedRunPacketRef",
        "guarded_run_command_packet_sha256 = $guardedRunPacketSha256",
        "stdout_sha256 = $stdoutSha256",
        "stderr_sha256 = $stderrSha256",
    )
    for required_snippet in required_snippets:
        launcher.write_text(original.replace(required_snippet, "removed_transcript_hash_field = $null"), encoding="utf-8")
        try:
            validate_execution_plan(plan, plan_path)
        except ContractError as exc:
            assert "missing required launcher guard snippet" in str(exc)
        else:
            raise AssertionError(f"expected missing {required_snippet} to fail validation")
        launcher.write_text(original, encoding="utf-8")


def test_execution_plan_validator_rejects_acquisition_launcher_missing_sanitized_log_capture(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    original = launcher.read_text(encoding="utf-8")

    required_snippets = (
        "Write-SanitizedLog -Source $rawStdoutPath -Destination $stdoutPath",
        "Write-SanitizedLog -Source $rawStderrPath -Destination $stderrPath",
        "$content = $content.Replace($resolvedDataRoot, '<TAMANDUA_ML_DATA_ROOT>')",
        "$content = $content.Replace($dataRoot, '<TAMANDUA_ML_DATA_ROOT>')",
        "password\\s*[:=]\\s*)infected",
        "(?i)(-p)infected\\b",
    )
    for required_snippet in required_snippets:
        launcher.write_text(original.replace(required_snippet, "removed_sanitized_log_capture"), encoding="utf-8")
        try:
            validate_execution_plan(plan, plan_path)
        except ContractError as exc:
            assert "missing required launcher guard snippet" in str(exc)
        else:
            raise AssertionError(f"expected missing {required_snippet} to fail validation")
        launcher.write_text(original, encoding="utf-8")


def test_execution_plan_validator_rejects_acquisition_launcher_missing_raw_external_logs(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    original = launcher.read_text(encoding="utf-8")

    required_snippets = (
        "$rawLogRoot = Join-Path $resolvedDataRoot 'logs\\wave1'",
        "20260604T-ml-wave1-real-acquisition.raw.stdout.txt",
        "20260604T-ml-wave1-real-acquisition.raw.stderr.txt",
        "$acquisitionProcess = Start-Process -FilePath 'powershell' -ArgumentList @('-NoProfile', '-Command', $command) -RedirectStandardOutput $rawStdoutPath -RedirectStandardError $rawStderrPath -Wait -PassThru",
        "$returnCode = [int]$acquisitionProcess.ExitCode",
    )
    for required_snippet in required_snippets:
        launcher.write_text(original.replace(required_snippet, "removed_raw_external_log_capture"), encoding="utf-8")
        try:
            validate_execution_plan(plan, plan_path)
        except ContractError as exc:
            assert "missing required launcher guard snippet" in str(exc)
        else:
            raise AssertionError(f"expected missing {required_snippet} to fail validation")
        launcher.write_text(original, encoding="utf-8")


def test_execution_plan_validator_rejects_acquisition_launcher_missing_guarded_run_packet(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    original = launcher.read_text(encoding="utf-8")
    required_snippet = "--wave1-guarded-run-command-packet docs\\benchmarks\\runs\\20260621T-ml-wave1-guarded-run-command-packet-post-lab-root.json"
    launcher.write_text(original.replace(required_snippet, "--removed-guarded-run-command-packet"), encoding="utf-8")

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "wave1-guarded-run-command-packet" in str(exc)
    else:
        raise AssertionError("expected missing guarded-run command packet validation to fail validation")


def test_execution_plan_validator_rejects_prelab_missing_virusshare_packet_check(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "ml_prelab_validation_launcher.ps1"
    original = launcher.read_text(encoding="utf-8")
    required_snippet = "ml_virusshare_fallback_command_packet_check.py"
    launcher.write_text(original.replace(required_snippet, "removed_virusshare_packet_check.py"), encoding="utf-8")

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "ml_virusshare_fallback_command_packet_check.py" in str(exc)
    else:
        raise AssertionError("expected missing VirusShare fallback command packet check to fail validation")


def test_execution_plan_validator_rejects_acquisition_launcher_missing_packet_command_match(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    original = launcher.read_text(encoding="utf-8")
    required_snippet = "Wave 1 guarded-run command packet acquisition command does not match launcher command."
    launcher.write_text(original.replace(required_snippet, "removed_packet_command_match"), encoding="utf-8")

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "acquisition command does not match launcher command" in str(exc)
    else:
        raise AssertionError("expected missing guarded-run packet acquisition command check to fail validation")


def test_execution_plan_validator_rejects_acquisition_launcher_missing_transcript_vx_policy(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    launcher = handoff_dir / "wave_1_real_acquisition_launcher.ps1"
    original = launcher.read_text(encoding="utf-8")
    launcher.write_text(
        original.replace(
            "$transcript.vx_policy = $transcriptTemplateReport.template.vx_policy",
            "$transcript.vx_policy_removed = $transcriptTemplateReport.template.vx_policy",
        ),
        encoding="utf-8",
    )

    try:
        validate_execution_plan(plan, plan_path)
    except ContractError as exc:
        assert "$transcript.vx_policy = $transcriptTemplateReport.template.vx_policy" in str(exc)
    else:
        raise AssertionError("expected missing transcript vx_policy to fail validation")


def test_execution_plan_validator_rejects_missing_guarded_benchmark_launcher_decisions(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    regressions = {
        "wave_2_ml4_service_launcher.ps1": "go_for_guarded_ml4_service_benchmark",
        "wave_3_ml5_pipeline_launcher.ps1": "go_for_guarded_ml5_pipeline_replay",
        "wave_3_ml6_holdout_launcher.ps1": "go_for_guarded_ml6_holdout",
    }

    for launcher_name, required_decision in regressions.items():
        launcher = handoff_dir / launcher_name
        original = launcher.read_text(encoding="utf-8")
        launcher.write_text(original.replace(required_decision, "removed_guarded_decision"), encoding="utf-8")
        try:
            validate_execution_plan(plan, plan_path)
        except ContractError as exc:
            assert required_decision in str(exc)
        else:
            raise AssertionError(f"expected missing {required_decision} to fail validation")
        launcher.write_text(original, encoding="utf-8")


def test_execution_plan_validator_rejects_missing_guarded_benchmark_report_validation(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    regressions = {
        "wave_2_ml4_service_launcher.ps1": "ML-4 service benchmark report validation failed.",
        "wave_3_ml5_pipeline_launcher.ps1": "ML-5 pipeline benchmark report validation failed.",
        "wave_3_ml6_holdout_launcher.ps1": "ML-6 holdout benchmark report validation failed.",
    }

    for launcher_name, required_validation in regressions.items():
        launcher = handoff_dir / launcher_name
        original = launcher.read_text(encoding="utf-8")
        launcher.write_text(original.replace(required_validation, "removed_report_validation"), encoding="utf-8")
        try:
            validate_execution_plan(plan, plan_path)
        except ContractError as exc:
            assert required_validation in str(exc)
        else:
            raise AssertionError(f"expected missing {required_validation} to fail validation")
        launcher.write_text(original, encoding="utf-8")


def test_execution_plan_validator_rejects_wave_preflight_storage_gate_regression(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    plan_path = tmp_path / "ml-execution-plan.json"
    handoff_dir = tmp_path / "ml-execution-plan.json.handoff"
    write_handoff(plan, handoff_dir)
    regressions = {
        "wave_1_preflight.ps1": (
            "env:TAMANDUA_ML_DATA_ROOT_writable",
            "env:TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD_unset",
            "env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION_ready_for_execute",
            "$dataRootFreeSpaceGb -ge 50",
        ),
        "wave_2_preflight.ps1": (
            "env:TAMANDUA_ML_DATA_ROOT_writable",
            "$dataRootFreeSpaceGb -ge 50",
        ),
    }

    for preflight_name, required_snippets in regressions.items():
        preflight = handoff_dir / preflight_name
        original = preflight.read_text(encoding="utf-8")
        for required_snippet in required_snippets:
            preflight.write_text(original.replace(required_snippet, "removed_preflight_gate"), encoding="utf-8")
            try:
                validate_execution_plan(plan, plan_path)
            except ContractError as exc:
                assert required_snippet in str(exc)
            else:
                raise AssertionError(f"expected missing {required_snippet} to fail validation")
            preflight.write_text(original, encoding="utf-8")


def test_dependency_status_blocks_ready_child_until_parent_evidence_exists() -> None:
    packages = apply_dependency_statuses(
        [
            MlPackage(
                package_id="parent",
                wave=1,
                title="parent",
                owner_role="owner",
                parallel_group="group",
                status="blocked_missing_env",
                dependencies=[],
                required_env=[],
                required_artifacts=[],
                expected_artifacts=[],
                safe_commands=[],
                claim_boundary="boundary",
                next_action="next",
            ),
            MlPackage(
                package_id="child",
                wave=2,
                title="child",
                owner_role="owner",
                parallel_group="group",
                status="ready",
                dependencies=["parent"],
                required_env=[],
                required_artifacts=[],
                expected_artifacts=[],
                safe_commands=[],
                claim_boundary="boundary",
                next_action="next",
            ),
        ]
    )

    assert packages[1].status == "blocked_dependency"


def test_dependency_status_takes_precedence_over_missing_env() -> None:
    packages = apply_dependency_statuses(
        [
            MlPackage(
                package_id="parent",
                wave=1,
                title="parent",
                owner_role="owner",
                parallel_group="group",
                status="blocked_missing_artifact",
                dependencies=[],
                required_env=[],
                required_artifacts=[],
                expected_artifacts=[],
                safe_commands=[],
                claim_boundary="boundary",
                next_action="next",
            ),
            MlPackage(
                package_id="child",
                wave=2,
                title="child",
                owner_role="owner",
                parallel_group="group",
                status="blocked_missing_env",
                dependencies=["parent"],
                required_env=["MISSING_ENV"],
                required_artifacts=[],
                expected_artifacts=[],
                safe_commands=[],
                claim_boundary="boundary",
                next_action="next",
            ),
        ]
    )

    assert packages[1].status == "blocked_dependency"


def test_render_markdown_includes_safe_commands_and_claim_boundary() -> None:
    plan = build_plan(environ={})
    markdown = render_markdown(plan)

    assert "# ML Execution Work Packages" in markdown
    assert "Coordination plan only" in markdown
    assert "production validation pending" in markdown
    assert "ml_vx_inventory_holdout" in markdown
    assert "python apps/tamandua_ml/scripts/acquire_vx_underground.py" in markdown


def test_render_env_template_redacts_values() -> None:
    plan = build_plan(environ={"TAMANDUA_ML_DATA_ROOT": "D:/secret-lab-data"})
    template = render_env_template(plan)

    assert "$env:TAMANDUA_ML_DATA_ROOT" in template
    assert "$env:TAMANDUA_ML_TRAINING_CUTOFF" in template
    assert "<external-isolated-malware-lab-data-root>" in template
    assert "<candidate-training-cutoff-iso8601>" in template
    assert "D:/secret-lab-data" not in template


def test_wave_1_handoff_keeps_vx_inventory_only() -> None:
    plan = build_plan(environ={})
    handoff = render_wave_handoff(plan, 1)

    assert "Malware Handling Boundary" in handoff
    assert "Status Source" in handoff
    assert "20260604T-ml-execution-status.json" in handoff
    assert "wave-specific go/no-go summary" in handoff
    assert "TAMANDUA_ML_DATA_ROOT" in handoff
    assert "Approved launcher path:" in handoff
    assert "wave_1_real_acquisition_launcher.ps1" in handoff
    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute" not in handoff
    assert "wave_1_manifest_publish_launcher.ps1 -Execute" in handoff
    assert handoff.count("wave_1_post_acquisition_refresh_launcher.ps1") >= 2
    assert "Underlying commands for lab debugging only:" in handoff
    assert "--dry-run-plan" in handoff
    assert "publish_dataset_manifest.py" in handoff
    assert "python apps/tamandua_ml/scripts/acquire_vx_underground.py" in handoff
    assert "--inventory-out" in handoff
    assert "does not download, extract, execute, classify" in handoff
    assert "train/validation/test splits" in handoff
    assert "--download" not in handoff


def test_wave_2_and_3_handoffs_prefer_guarded_launchers() -> None:
    plan = build_plan(environ={})
    wave2 = render_wave_handoff(plan, 2)
    wave3 = render_wave_handoff(plan, 3)

    assert "wave_2_ml1_candidate_launcher.ps1 -Execute" in wave2
    assert "wave_2_ml2_ml3_parity_launcher.ps1 -Execute" in wave2
    assert "wave_2_ml4_service_launcher.ps1 -Execute" in wave2
    assert "wave_3_ml5_pipeline_launcher.ps1 -Execute" in wave3
    assert "wave_3_ml6_holdout_launcher.ps1 -Execute" in wave3
    assert wave2.count("Underlying commands for lab debugging only:") == 3
    assert wave3.count("Underlying commands for lab debugging only:") == 2


def test_write_handoff_materializes_wave_files(tmp_path: Path) -> None:
    plan = build_plan(environ={})
    stale_wave = tmp_path / "wave_9_handoff.md"
    stale_launcher = tmp_path / "ml_stale_launcher.ps1"
    stale_wave.write_text("old wave", encoding="utf-8")
    stale_launcher.write_text("old launcher", encoding="utf-8")

    write_handoff(plan, tmp_path)

    assert not stale_wave.exists()
    assert not stale_launcher.exists()
    assert (tmp_path / "README.md").exists()
    assert (tmp_path / "env_template.ps1").exists()
    assert (tmp_path / "wave_0_handoff.md").exists()
    assert (tmp_path / "wave_0_preflight.ps1").exists()
    assert (tmp_path / "wave_1_handoff.md").exists()
    assert (tmp_path / "wave_1_preflight.ps1").exists()
    assert (tmp_path / "wave_1_real_acquisition_launcher.ps1").exists()
    assert (tmp_path / "wave_1_virusshare_fallback_acquisition_launcher.ps1").exists()
    assert (tmp_path / "wave_1_virusshare_fallback_readiness_launcher.ps1").exists()
    assert (tmp_path / "wave_1_virusshare_secret_ready_launcher.ps1").exists()
    assert (tmp_path / "wave_1_post_acquisition_refresh_launcher.ps1").exists()
    assert (tmp_path / "wave_1_manifest_publish_launcher.ps1").exists()
    assert (tmp_path / "wave_2_ml1_candidate_launcher.ps1").exists()
    assert (tmp_path / "wave_2_ml2_ml3_parity_launcher.ps1").exists()
    assert (tmp_path / "wave_2_ml4_service_launcher.ps1").exists()
    assert (tmp_path / "wave_3_ml5_pipeline_launcher.ps1").exists()
    assert (tmp_path / "wave_3_ml6_holdout_launcher.ps1").exists()
    assert (tmp_path / "ml_readiness_refresh_launcher.ps1").exists()
    assert (tmp_path / "ml_benchmark_refresh_launcher.ps1").exists()
    assert (tmp_path / "ml_prelab_validation_launcher.ps1").exists()
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "Coordination plan only" in readme
    assert "production validation pending" in readme
    assert "Wave 1 Operator Sequence" in readme
    assert "20260621T-ml-wave1-guarded-run-command-packet-post-lab-root.json" in readme
    assert "wave_1_virusshare_fallback_acquisition_launcher.ps1" in readme
    assert "wave_1_virusshare_fallback_readiness_launcher.ps1" in readme
    assert "wave_1_virusshare_secret_ready_launcher.ps1" in readme
    assert "$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'" in readme
    assert "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = '1'" in readme
    assert "wave_1_post_acquisition_refresh_launcher.ps1" in readme
    assert "wave_1_manifest_publish_launcher.ps1 -Execute" in readme
    assert "ml_benchmark_refresh_launcher.ps1" in readme
    assert "ml_prelab_validation_launcher.ps1" in readme


def test_wave_1_preflight_is_no_execution_and_checks_data_root() -> None:
    plan = build_plan(environ={})
    preflight = render_wave_preflight(plan, 1)

    assert "TAMANDUA_ML_DATA_ROOT_outside_repo" in preflight
    assert "TAMANDUA_ML_DATA_ROOT_exists" in preflight
    assert "TAMANDUA_ML_DATA_ROOT_writable" in preflight
    assert "TAMANDUA_ML_DATA_ROOT_free_space_gb" in preflight
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD_unset" in preflight
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION_ready_for_execute" in preflight
    assert "vx_inventory_only" in preflight
    assert "missing_or_placeholder" in preflight
    assert "$repoPrefix = $resolvedRepoRoot + [System.IO.Path]::DirectorySeparatorChar" in preflight
    assert "download_production_dataset.py --output" not in preflight
    assert "acquire_vx_underground.py --output" not in preflight


def test_wave_1_real_acquisition_launcher_writes_transcript() -> None:
    launcher = render_wave_1_real_acquisition_launcher()

    assert "--wave1-lab-run-intake" in launcher
    assert "--wave1-pre-execution-checklist" in launcher
    assert "--wave1-execution-environment-preflight" in launcher
    assert "--wave1-operator-go-no-go-summary docs\\benchmarks\\runs\\20260621T-ml-wave1-operator-go-no-go-summary-post-lab-root.json" in launcher
    assert "--wave1-lab-transcript-template" in launcher
    assert "--wave1-operator-launch-brief" not in launcher
    assert "20260604T-ml-wave1-real-acquisition.stdout.txt" in launcher
    assert "20260604T-ml-wave1-real-acquisition.stderr.txt" in launcher
    assert "$rawLogRoot = Join-Path $resolvedDataRoot 'logs\\wave1'" in launcher
    assert "20260604T-ml-wave1-real-acquisition.raw.stdout.txt" in launcher
    assert "20260604T-ml-wave1-real-acquisition.raw.stderr.txt" in launcher
    assert "$acquisitionProcess = Start-Process -FilePath 'powershell' -ArgumentList @('-NoProfile', '-Command', $command) -RedirectStandardOutput $rawStdoutPath -RedirectStandardError $rawStderrPath -Wait -PassThru" in launcher
    assert "$returnCode = [int]$acquisitionProcess.ExitCode" in launcher
    assert "Write-SanitizedLog -Source $rawStdoutPath -Destination $stdoutPath" in launcher
    assert "Write-SanitizedLog -Source $rawStderrPath -Destination $stderrPath" in launcher
    assert "$content = $content.Replace($resolvedDataRoot, '<TAMANDUA_ML_DATA_ROOT>')" in launcher
    assert "$content = $content.Replace($dataRoot, '<TAMANDUA_ML_DATA_ROOT>')" in launcher
    assert "password\\s*[:=]\\s*)infected" in launcher
    assert "20260604T-ml-wave1-real-acquisition-transcript.json" in launcher
    assert "$transcriptTemplateRef = 'docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.template.json'" in launcher
    assert "$transcriptTemplateReport = Get-Content -Raw -LiteralPath $transcriptTemplatePath | ConvertFrom-Json" in launcher
    assert "$transcript = $transcriptTemplateReport.template" in launcher
    assert "Wave 1 transcript template acquisition command does not match launcher command." in launcher
    assert "20260621T-ml-wave1-guarded-run-command-packet-post-lab-root.json" in launcher
    assert "$transcript.returncode = [int]$returnCode" in launcher
    assert "api_version = 'tamandua.io/ml-wave1-acquisition-transcript/v1'" not in launcher
    assert "kind = 'MLWave1AcquisitionTranscript'" not in launcher
    assert "$transcript.acquisition_command = $command" in launcher
    assert "$launcherRef = 'docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_real_acquisition_launcher.ps1'" in launcher
    assert "$launcherSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $launcherPath).Hash.ToLowerInvariant()" in launcher
    assert "$transcript.launcher_ref = $launcherRef" in launcher
    assert "$transcript.launcher_sha256 = $launcherSha256" in launcher
    assert "$acquisitionCommandSha256 = [System.BitConverter]::ToString($sha256.ComputeHash" in launcher
    assert "$transcript.acquisition_command_sha256 = $acquisitionCommandSha256" in launcher
    assert "$guardedRunPacketSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $guardedRunPacketPath).Hash.ToLowerInvariant()" in launcher
    assert "$transcript.guarded_run_command_packet_ref = $guardedRunPacketRef" in launcher
    assert "$transcript.guarded_run_command_packet_sha256 = $guardedRunPacketSha256" in launcher
    assert "$stdoutSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $stdoutPath).Hash.ToLowerInvariant()" in launcher
    assert launcher.index("Write-SanitizedLog -Source $rawStdoutPath -Destination $stdoutPath") < launcher.index("$stdoutSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $stdoutPath).Hash.ToLowerInvariant()")
    assert "$transcript.stdout_sha256 = $stdoutSha256" in launcher
    assert "$stderrSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $stderrPath).Hash.ToLowerInvariant()" in launcher
    assert launcher.index("Write-SanitizedLog -Source $rawStderrPath -Destination $stderrPath") < launcher.index("$stderrSha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $stderrPath).Hash.ToLowerInvariant()")
    assert "$transcript.stderr_sha256 = $stderrSha256" in launcher
    assert "$transcript.published_logs_are_sanitized = $true" in launcher
    assert "$transcript.hashes_cover_published_sanitized_logs = $true" in launcher
    assert "$transcript.sanitization_rules_sha256 = [string]$transcriptTemplateReport.log_policy.sanitization_rules_sha256" in launcher
    assert "$dataRootRef = 'external://tamandua-ml-production/ml-prod-candidate-v1'" in launcher
    assert "$transcript.data_root_ref = $dataRootRef" in launcher
    assert "$transcript.data_root_outside_repo = $true" in launcher
    assert "data_root = $env:TAMANDUA_ML_DATA_ROOT" not in launcher
    assert "$transcript.guard_env.TAMANDUA_ALLOW_ML_REAL_ACQUISITION = $env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in launcher
    assert "$transcript.vx_policy = $transcriptTemplateReport.template.vx_policy" in launcher
    assert "vx_policy = [ordered]@{" not in launcher
    assert "vx_inventory_ref = 'docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json'" not in launcher
    assert "New-Object System.Text.UTF8Encoding -ArgumentList $false" in launcher
    assert "[System.IO.File]::WriteAllText($transcriptPath" in launcher
    assert "ConvertTo-Json -Depth 20" in launcher
    assert "--wave1-acquisition-transcript $transcriptRef" in launcher


def test_wave_1_virusshare_fallback_readiness_launcher_is_no_execution() -> None:
    launcher = render_wave_1_virusshare_fallback_readiness_launcher()

    assert "VirusShare fallback readiness launcher is no-execution" in launcher
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in launcher
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in launcher
    assert "TAMANDUA_ALLOW_ML_METADATA_PROBE" in launcher
    assert "ml_virusshare_fallback_readiness_probe.py" in launcher
    assert "ml_virusshare_fallback_command_packet_check.py" in launcher
    assert "ml_virusshare_fallback_transition_audit.py" in launcher
    assert "20260618T-ml-virusshare-fallback-command-packet.json" in launcher
    assert "20260618T-ml-virusshare-fallback-command-packet-check.json" in launcher
    assert "20260618T-ml-virusshare-fallback-transition-audit.json" in launcher
    assert "ready_for_guarded_virusshare_fallback=" in launcher
    assert "ready_for_manifest_publish_after_fallback=" in launcher
    assert "transition_blockers=" in launcher
    assert "Operator commands from packet:" in launcher
    assert "Start-Process" not in launcher
    assert "download_production_dataset.py --output" not in launcher


def test_wave_1_virusshare_secret_ready_launcher_is_no_execution_post_secret_refresh() -> None:
    launcher = render_wave_1_virusshare_secret_ready_launcher()

    assert "VirusShare secret-ready launcher is no-execution" in launcher
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in launcher
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in launcher
    assert "TAMANDUA_ALLOW_ML_METADATA_PROBE" in launcher
    assert "TAMANDUA_ML_DATA_ROOT must point outside the Git checkout" in launcher
    assert "Set a real non-placeholder VIRUSSHARE_API_KEY" in launcher
    assert "wave_1_virusshare_fallback_readiness_launcher.ps1" in launcher
    assert "ml_execution_status.py" in launcher
    assert "run_ml_next_action.py" in launcher
    assert "--print-only" in launcher
    assert "ml_next_gate_authorization_packet.py" in launcher
    assert "ml_next_operator_packet.py" in launcher
    assert "20260621T-ml-next-action-post-malwarebazaar-403-virusshare-lab-root.run.json" in launcher
    assert "20260621T-ml-next-gate-authorization-post-malwarebazaar-403-virusshare-lab-root.json" in launcher
    assert "20260621T-ml-next-operator-post-malwarebazaar-403-virusshare-lab-root-packet.json" in launcher
    assert "--ml-next-operator-packet docs\\benchmarks\\runs\\20260621T-ml-next-operator-post-malwarebazaar-403-virusshare-lab-root-packet.json" in launcher
    assert "source_auth.env=" in launcher
    assert "Start-Process" not in launcher
    assert "-Execute" not in launcher
    assert "download_production_dataset.py --output" not in launcher
    assert "publish_dataset_manifest.py" not in launcher


def test_wave_1_virusshare_fallback_acquisition_launcher_is_guarded_and_writes_transcript() -> None:
    launcher = render_wave_1_virusshare_fallback_acquisition_launcher()

    assert "Validation-only mode. Real VirusShare fallback acquisition was not executed." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_REAL_ACQUISITION")
    assert "VIRUSSHARE_API_KEY" in launcher
    assert "Do not pass it on the command line." in launcher
    assert "--virusshare-api-key" in launcher
    assert "VirusShare fallback command must not inline VIRUSSHARE_API_KEY" in launcher
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD" in launcher
    assert "TAMANDUA_ALLOW_ML_METADATA_PROBE" in launcher
    assert "20260618T-ml-virusshare-fallback-command-packet.json" in launcher
    assert "$command = [string]$packet.operator_commands.execute_command" in launcher
    assert "--use-virusshare-fallback" in launcher
    assert "--virusshare-archive-range 00400 00410" in launcher
    assert "--virusshare-count-per-archive 1000" in launcher
    assert "--vx-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json" in launcher
    assert "$packet.execution_policy.requires_real_acquisition_guard" in launcher
    assert "$packet.execution_policy.requires_vx_download_guard_unset" in launcher
    assert "$packet.execution_policy.raw_malware_must_remain_outside_git" in launcher
    assert "ml_virusshare_fallback_readiness_probe.py" in launcher
    assert "ml_virusshare_fallback_command_packet_check.py" in launcher
    assert "$readiness.source_status_summary.ready_for_guarded_virusshare_fallback" in launcher
    assert "$readiness.source_status_summary.blockers" in launcher
    assert "$packetCheck.source_status_summary.passed" in launcher
    assert "$readiness.ready_for_guarded_virusshare_fallback" not in launcher
    assert "$packetCheck.passed" not in launcher
    assert "VirusShare fallback readiness is not green; refusing real fallback acquisition." in launcher
    assert "VirusShare fallback command packet check is not passed; refusing real fallback acquisition." in launcher
    assert "$rawLogRoot = Join-Path $resolvedDataRoot 'logs\\wave1-virusshare'" in launcher
    assert "20260604T-ml-wave1-virusshare-fallback.raw.stdout.txt" in launcher
    assert "20260604T-ml-wave1-virusshare-fallback.raw.stderr.txt" in launcher
    assert "$acquisitionProcess = Start-Process -FilePath 'powershell' -ArgumentList @('-NoProfile', '-Command', $command) -RedirectStandardOutput $rawStdoutPath -RedirectStandardError $rawStderrPath -Wait -PassThru" in launcher
    assert "20260604T-ml-wave1-real-acquisition.stdout.txt" in launcher
    assert "20260604T-ml-wave1-real-acquisition.stderr.txt" in launcher
    assert "20260604T-ml-wave1-real-acquisition-transcript.json" in launcher
    assert "$launcherRef = 'docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_1_virusshare_fallback_acquisition_launcher.ps1'" in launcher
    assert "$transcript.guarded_run_command_packet_ref = $fallbackPacketRef" not in launcher
    assert "guarded_run_command_packet_ref = $fallbackPacketRef" in launcher
    assert "guarded_run_command_packet_sha256 = $fallbackPacketSha256" in launcher
    assert "created_by = 'wave_1_virusshare_fallback_acquisition_launcher'" in launcher
    assert "sanitization_rules_sha256 = $sanitizationRulesSha256" in launcher
    assert "vx_inventory_metadata_only = $true" in launcher
    assert "vx_samples_in_training_splits = $false" in launcher
    assert "--wave1-acquisition-transcript $transcriptRef" in launcher


def test_wave_2_preflight_checks_dependency_evidence() -> None:
    plan = build_plan(environ={})
    preflight = render_wave_preflight(plan, 2)

    assert "dependency_evidence:docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json" in preflight
    assert "dependency_evidence:docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json" in preflight


def test_wave_3_preflight_checks_training_cutoff_env() -> None:
    plan = build_plan(environ={})
    preflight = render_wave_preflight(plan, 3)

    assert "env:TAMANDUA_ML_TRAINING_CUTOFF" in preflight
    assert "<candidate-training-cutoff-iso8601>" in preflight


def test_wave_1_real_acquisition_launcher_is_guarded() -> None:
    launcher = render_wave_1_real_acquisition_launcher()

    assert "Validation-only mode. Real acquisition was not executed." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_REAL_ACQUISITION")
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in launcher
    assert "Wave 1 acquisition keeps VX metadata-only; unset TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD before this launcher." in launcher
    assert "VX archive download guard must remain unset for Wave 1 metadata-only VX inventory." in launcher
    assert "--resume" in launcher
    assert "TAMANDUA_MALWAREBAZAAR_AUTH_KEY" in launcher
    assert "Do not pass it on the command line." in launcher
    assert "Set TAMANDUA_ML_DATA_ROOT to the external isolated malware lab data root before real acquisition." in launcher
    assert "TAMANDUA_ML_DATA_ROOT must point outside the Git checkout before real acquisition." in launcher
    assert "$resolvedDataRoot.StartsWith($repoPrefix, [System.StringComparison]::OrdinalIgnoreCase)" in launcher
    assert "Run ml_prelab_validation_launcher.ps1 before guarded real acquisition." in launcher
    assert "--next-action-run docs\\benchmarks\\runs\\20260621T-ml-next-action-post-lab-root-governed.run.json" in launcher
    assert "--wave1-pre-execution-checklist docs\\benchmarks\\runs\\20260621T-ml-wave1-pre-execution-checklist-post-lab-root.json" in launcher
    assert (
        "--wave1-execution-environment-preflight "
        "docs\\benchmarks\\runs\\20260621T-ml-wave1-execution-environment-preflight-post-lab-root-guarded.json"
    ) in launcher
    assert "20260621T-ml-wave1-operator-go-no-go-summary-post-lab-root.json" in launcher
    assert "if (-not $wave1GoNoGo.operator_decision.ready_for_operator_go_no_go)" in launcher
    assert "Wave 1 operator go/no-go summary is not green; refusing real acquisition." in launcher
    assert "if ($wave1GoNoGo.operator_decision.execute_guard_env -ne 'TAMANDUA_ALLOW_ML_REAL_ACQUISITION')" in launcher
    assert "if ($wave1GoNoGo.operator_decision.decision -ne 'go_for_guarded_wave1_acquisition')" in launcher
    assert "--mode guarded_execution" in launcher
    assert "Guarded Wave 1 execution environment preflight failed" in launcher
    assert launcher.index("Validation-only mode. Real acquisition was not executed.") < launcher.index("ML contract validation failed; refusing real acquisition.")
    assert launcher.index("TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ne '1'") < launcher.index("--next-action-run docs\\benchmarks\\runs\\20260621T-ml-next-action-post-lab-root-governed.run.json")
    assert launcher.index("Wave 1 operator go/no-go summary is not green; refusing real acquisition.") < launcher.index("--next-action-run docs\\benchmarks\\runs\\20260621T-ml-next-action-post-lab-root-governed.run.json")
    assert launcher.index("TAMANDUA_ML_DATA_ROOT must point outside the Git checkout before real acquisition.") < launcher.index("--next-action-run docs\\benchmarks\\runs\\20260621T-ml-next-action-post-lab-root-governed.run.json")
    assert launcher.index("--next-action-run docs\\benchmarks\\runs\\20260621T-ml-next-action-post-lab-root-governed.run.json") < launcher.index("Starting real governed ML acquisition")
    assert launcher.index("--wave1-pre-execution-checklist docs\\benchmarks\\runs\\20260621T-ml-wave1-pre-execution-checklist-post-lab-root.json") < launcher.index("Starting real governed ML acquisition")
    assert launcher.index("--mode guarded_execution") < launcher.index("Starting real governed ML acquisition")


def test_wave_1_post_acquisition_refresh_launcher_is_no_execution() -> None:
    launcher = render_wave_1_post_acquisition_refresh_launcher()

    assert "ml_wave1_lab_run_intake.py" in launcher
    assert "ml_wave1_acquisition_receipt.py" in launcher
    assert "ml_wave1_manifest_publish_receipt.py" in launcher
    assert "ml_wave1_post_acquisition_go_no_go_summary.py" in launcher
    assert "ml_wave2_ml1_readiness_probe.py" in launcher
    assert "ml_wave1_closure_gate.py" in launcher
    assert "$env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH = ''1''" in launcher
    assert "Remove-Item Env:TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ErrorAction SilentlyContinue" in launcher
    assert "download_production_dataset.py --output" not in launcher
    assert "publish_dataset_manifest.py --production-manifest" not in launcher
    assert "--wave1-execution-packet docs\\benchmarks\\runs\\20260604T-ml-wave1-execution-packet.json" in launcher
    assert "--wave1-lab-run-intake docs\\benchmarks\\runs\\20260604T-ml-wave1-lab-run-intake.json" in launcher
    assert "--wave1-acquisition-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json" in launcher
    assert "--wave1-manifest-publish-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-manifest-publish-receipt.json" in launcher
    assert "--wave1-acquisition-transcript docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.json" in launcher
    assert "--wave2-ml1-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--wave1-closure-gate docs\\benchmarks\\runs\\20260604T-ml-wave1-closure-gate.json" in launcher
    assert "'docs\\benchmarks\\runs\\20260604T-ml-acquisition-readiness.json'" in launcher
    assert "'docs\\benchmarks\\runs\\20260604T-ml-wave1-execution-packet.json'" in launcher
    assert "if (-not $intake.ready_for_post_acquisition_refresh)" in launcher
    assert launcher.index("ml_wave1_lab_run_intake.py") < launcher.index("ml_wave1_acquisition_receipt.py")
    assert launcher.index("ml_wave1_acquisition_receipt.py") < launcher.index("ml_wave1_manifest_publish_receipt.py")
    assert launcher.index("ml_wave1_manifest_publish_receipt.py") < launcher.index("if (-not $intake.ready_for_post_acquisition_refresh)")
    assert "Wave 1 lab run intake is not ready. Run guarded acquisition first, then rerun this refresh launcher." in launcher
    assert "transcript_contract_valid" in launcher
    assert (
        "Wave 1 acquisition transcript failed canonical contract validation. Fix sanitized logs, hashes, guarded packet references, and VX metadata-only policy, then rerun this refresh launcher."
        in launcher
    )
    assert "Wave 1 acquisition receipt is not ready. Run guarded acquisition first, then rerun this refresh launcher." in launcher
    assert launcher.index("if (-not $intake.ready_for_post_acquisition_refresh)") < launcher.index("--wave1-acquisition-transcript docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.json")
    assert "ml_wave1_acquisition_receipt.py `\n    --wave1-lab-run-intake docs\\benchmarks\\runs\\20260604T-ml-wave1-lab-run-intake.json" in launcher
    assert "$productionManifest = Join-Path $dataRoot 'production\\manifest.json'" in launcher
    assert "--acquisition-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json" in launcher
    assert "--production-manifest $productionManifest" in launcher
    assert "--canonical-manifest docs\\benchmarks\\runs\\ml-prod-candidate-v1-dataset-manifest.json" in launcher
    assert "--dataset-manifest docs\\benchmarks\\runs\\ml-prod-candidate-v1-dataset-manifest.json" in launcher
    assert "--launcher docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1" in launcher
    assert "--post-acquisition-go-no-go docs\\benchmarks\\runs\\20260604T-ml-wave1-post-acquisition-go-no-go-summary.json" in launcher


def test_wave_1_manifest_publish_launcher_is_guarded() -> None:
    launcher = render_wave_1_manifest_publish_launcher()

    assert "Validation-only mode. Sanitized dataset manifest was not published." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH")
    assert "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH" in launcher
    assert "ready_for_manifest_publish" in launcher
    assert "Set TAMANDUA_ML_DATA_ROOT to the external lab data root before manifest publication." in launcher
    assert "TAMANDUA_ML_DATA_ROOT must point outside the Git checkout before manifest publication." in launcher
    assert "$resolvedDataRoot.StartsWith($repoPrefix, [System.StringComparison]::OrdinalIgnoreCase)" in launcher
    assert "--wave1-execution-packet docs\\benchmarks\\runs\\20260604T-ml-wave1-execution-packet.json" in launcher
    assert "--wave1-lab-run-intake docs\\benchmarks\\runs\\20260604T-ml-wave1-lab-run-intake.json" in launcher
    assert "--wave1-acquisition-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json" in launcher
    assert "--manifest-publish-transition docs\\benchmarks\\runs\\20260604T-ml-manifest-publish-transition-probe.json" in launcher
    assert "--dataset-manifest-publish-probe docs\\benchmarks\\runs\\20260604T-ml-dataset-manifest-publish-probe.json" in launcher
    assert "'docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json'" in launcher
    assert "if ($postAcqSummary.operator_decision.decision -ne 'go_for_guarded_manifest_publish')" in launcher
    assert "Wave 1 post-acquisition go/no-go summary decision is not go_for_guarded_manifest_publish." in launcher
    assert "publish_dataset_manifest.py" in launcher
    assert "ml_wave1_manifest_publish_receipt.py" in launcher
    assert "ml_wave2_ml1_readiness_probe.py" in launcher
    assert "ml_wave1_closure_gate.py" in launcher
    assert "ml_wave1_acceptance_checklist.py" in launcher
    assert "Wave 1 manifest publish receipt refresh failed." in launcher
    assert "Wave 2 ML-1 readiness refresh after manifest publish failed." in launcher
    assert "Wave 1 closure gate refresh after manifest publish failed." in launcher
    assert "Wave 1 acceptance checklist refresh after manifest publish failed." in launcher
    assert "--production-manifest $productionManifest" in launcher
    assert "--canonical-manifest docs\\benchmarks\\runs\\ml-prod-candidate-v1-dataset-manifest.json" in launcher
    assert "--dataset-manifest docs\\benchmarks\\runs\\ml-prod-candidate-v1-dataset-manifest.json" in launcher
    assert "--launcher docs\\benchmarks\\runs\\20260604T-ml-execution-plan.handoff\\wave_2_ml1_candidate_launcher.ps1" in launcher
    assert "--post-acquisition-go-no-go docs\\benchmarks\\runs\\20260604T-ml-wave1-post-acquisition-go-no-go-summary.json" in launcher
    assert "ml_wave1_acceptance_checklist.py `\n    --execution-packet-consistency docs\\benchmarks\\runs\\20260604T-ml-wave1-execution-packet-consistency.json" in launcher
    assert "--wave1-lab-transcript-template docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.template.json" in launcher
    assert "--closure-gate docs\\benchmarks\\runs\\20260604T-ml-wave1-closure-gate.json" in launcher
    assert launcher.count("--wave1-execution-packet docs\\benchmarks\\runs\\20260604T-ml-wave1-execution-packet.json") == 2
    assert launcher.index("python tools\\detection_validation\\validate_ml_contracts.py `\n    --wave1-execution-packet docs\\benchmarks\\runs\\20260604T-ml-wave1-execution-packet.json `\n    --wave1-lab-run-intake docs\\benchmarks\\runs\\20260604T-ml-wave1-lab-run-intake.json `\n    --wave1-manifest-publish-receipt") > launcher.index("ml_wave1_acceptance_checklist.py")
    assert "--wave1-acceptance-checklist docs\\benchmarks\\runs\\20260604T-ml-wave1-acceptance-checklist.json" in launcher
    assert "Sanitized manifest published and Wave 1 post-publish receipts refreshed." in launcher
    assert launcher.index("TAMANDUA_ML_DATA_ROOT must point outside the Git checkout before manifest publication.") < launcher.index("Missing external production manifest")
    assert launcher.index("Missing external production manifest") < launcher.index("TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH -ne '1'")
    assert "ml-prod-candidate-v1-dataset-manifest.json" in launcher
    assert "download_production_dataset.py" not in launcher
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" not in launcher


def test_wave_2_ml1_candidate_launcher_is_guarded_and_scoped_to_ml1() -> None:
    launcher = render_wave_2_ml1_candidate_launcher()

    assert "Validation-only mode. ML-1 candidate training/export/benchmark was not executed." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_TRAINING")
    assert "TAMANDUA_ALLOW_ML_TRAINING" in launcher
    assert "ml-prod-candidate-v1-dataset-manifest.json" in launcher
    assert "20260604T-ml-execution-master-handoff.json" in launcher
    assert "20260604T-ml-local-training-readiness.json" in launcher
    assert "--ml-execution-master-handoff docs\\benchmarks\\runs\\20260604T-ml-execution-master-handoff.json" in launcher
    assert "--ml-local-training-readiness docs\\benchmarks\\runs\\20260604T-ml-local-training-readiness.json" in launcher
    assert "20260604T-ml-wave1-manifest-publish-receipt.json" in launcher
    assert "--wave1-manifest-publish-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-manifest-publish-receipt.json" in launcher
    assert "20260604T-ml-wave1-acceptance-checklist.json" in launcher
    assert "--wave1-acceptance-checklist docs\\benchmarks\\runs\\20260604T-ml-wave1-acceptance-checklist.json" in launcher
    assert "if (-not $acceptance.accepted_for_ml1)" in launcher
    assert "Wave 1 acceptance checklist is not accepted for ML-1; refusing candidate training." in launcher
    assert "if ($ml1GoNoGo.operator_decision.decision -ne 'go_for_guarded_ml1_candidate')" in launcher
    assert "Wave 2 ML-1 operator go/no-go summary decision is not go_for_guarded_ml1_candidate." in launcher
    assert "20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--wave2-ml1-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "apps\\tamandua_ml\\train.py" in launcher
    assert "ml1_model_benchmark.py" in launcher
    assert "generate_model_contract.py" in launcher
    assert "generate_model_card.py" in launcher
    assert "--execution-status docs\\benchmarks\\runs\\20260604T-ml-execution-status.json" in launcher
    assert "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml1.json" in launcher
    assert "--verify --contract-ref docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json" in launcher
    assert "--model-contract docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json" in launcher
    assert "--model-contract docs\\apps\\tamandua_ml\\examples\\ml_model_contract_malware_smell_onnx_v1.json" not in launcher
    assert "ML-1 candidate benchmark/model contract validation failed." in launcher
    assert "ml-prod-candidate-v1-artifacts\\malware_smell.json" in launcher
    assert "$onnxMetadata.contract_ref -ne 'docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json'" in launcher
    assert "$onnxMetadata.model_contract_type -ne 'malware_smell_onnx'" in launcher
    assert "$modelContract = Get-Content 'docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json' -Raw | ConvertFrom-Json" in launcher
    assert "$onnxMetadataHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $onnxMetadataPath).Hash.ToLowerInvariant()" in launcher
    assert "$modelContract.artifact.metadata_sha256 -ne $onnxMetadataHash" in launcher
    assert "$modelContract.artifact.metadata_size_bytes -ne [int64]$onnxMetadataSize" in launcher
    assert "$onnxMetadata.input_name -ne 'input' -or $onnxMetadata.output_name -ne 'output'" in launcher
    assert "$onnxMetadata.image_size -ne 64 -or $onnxMetadata.preprocessing_version -ne 'binary_to_image_64_rgb_v1'" in launcher
    assert "$modelContract = Get-Content 'docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json' -Raw | ConvertFrom-Json" in launcher
    assert "$onnxHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $onnxPath).Hash.ToLowerInvariant()" in launcher
    assert "$onnxMetadataHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $onnxMetadataPath).Hash.ToLowerInvariant()" in launcher
    assert "$modelContract.artifact.sha256 -ne $onnxHash" in launcher
    assert "$modelContract.artifact.size_bytes -ne [int64]$onnxSize" in launcher
    assert "$modelContract.artifact.metadata_sha256 -ne $onnxMetadataHash" in launcher
    assert "$modelContract.artifact.metadata_size_bytes -ne [int64]$onnxMetadataSize" in launcher
    assert "TAMANDUA_ML_API_KEY" not in launcher
    assert "wave_2_preflight.ps1" not in launcher


def test_ml_readiness_refresh_launcher_is_no_execution_refresh_only() -> None:
    launcher = render_ml_readiness_refresh_launcher()

    assert "Refreshing ML readiness/status evidence without acquisition, training, inference, benchmarks, or live services." in launcher
    assert "ml_execution_status.py" in launcher
    assert "ml_lab_standby_readiness.py" in launcher
    assert "ml_local_training_readiness.py" in launcher
    assert "ml_wave2_ml1_readiness_probe.py" in launcher
    assert "ml_wave2_ml2_ml3_readiness_probe.py" in launcher
    assert "ml_wave2_ml4_readiness_probe.py" in launcher
    assert "ml_wave3_ml5_readiness_probe.py" in launcher
    assert "ml_wave3_ml6_readiness_probe.py" in launcher
    assert "ml_platform_readiness_audit.py" in launcher
    assert "ml_wave1_operator_handoff_index.py" in launcher
    assert "ml_execution_master_handoff.py" in launcher
    assert "ml_parallel_work_packages.py" in launcher
    assert "ml_parallel_handoff_bundle.py" in launcher
    assert "ml_parallel_handoff_consistency.py" in launcher
    assert "ml_unblock_queue.py" in launcher
    assert "ml_unblock_queue_consistency.py" in launcher
    assert "ml_unblock_handoff_bundle.py" in launcher
    assert "ml_unblock_handoff_consistency.py" in launcher
    assert "--ml-parallel-work-packages docs\\benchmarks\\runs\\20260604T-ml-parallel-work-packages.json" in launcher
    assert "--ml-parallel-handoff-bundle docs\\benchmarks\\runs\\20260604T-ml-parallel-handoff-bundle.json" in launcher
    assert "--ml-parallel-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-parallel-handoff-consistency.json" in launcher
    assert "--ml-unblock-queue docs\\benchmarks\\runs\\20260604T-ml-unblock-queue.json" in launcher
    assert "--ml-unblock-queue-consistency docs\\benchmarks\\runs\\20260604T-ml-unblock-queue-consistency.json" in launcher
    assert "--ml-unblock-handoff-bundle docs\\benchmarks\\runs\\20260604T-ml-unblock-handoff-bundle.json" in launcher
    assert "--ml-unblock-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-unblock-handoff-consistency.json" in launcher
    assert "--ml-unblock-validation-status-consistency" in launcher
    assert "--ml-lab-standby-readiness docs\\benchmarks\\runs\\20260604T-ml-lab-standby-readiness.json" in launcher
    assert "--ml-local-training-readiness docs\\benchmarks\\runs\\20260604T-ml-local-training-readiness.json" in launcher
    assert launcher.index("ml_execution_status.py") < launcher.index("ml_parallel_work_packages.py")
    assert launcher.index("ml_platform_readiness_audit.py") < launcher.index("ml_wave1_operator_handoff_index.py")
    assert launcher.index("ml_wave1_operator_handoff_index.py") < launcher.index("ml_execution_master_handoff.py")
    assert launcher.index("ml_platform_readiness_audit.py") < launcher.index("ml_execution_master_handoff.py")
    assert launcher.index("ml_execution_master_handoff.py") < launcher.index("ml_parallel_work_packages.py")
    assert launcher.index("ml_parallel_work_packages.py") < launcher.index("ml_parallel_handoff_bundle.py")
    assert launcher.index("ml_parallel_handoff_bundle.py") < launcher.index("ml_parallel_handoff_consistency.py")
    assert launcher.index("ml_parallel_handoff_consistency.py") < launcher.index("ml_unblock_queue.py")
    assert launcher.index("ml_unblock_queue.py") < launcher.index("ml_unblock_queue_consistency.py")
    assert launcher.index("ml_unblock_queue_consistency.py") < launcher.index("ml_unblock_handoff_bundle.py")
    assert launcher.index("ml_unblock_handoff_bundle.py") < launcher.index("ml_unblock_handoff_consistency.py")
    assert launcher.index("ml_unblock_handoff_consistency.py") < launcher.index("ml_unblock_validation_status.py")
    assert "-Execute" not in launcher
    assert "TAMANDUA_ALLOW_ML_TRAINING" not in launcher
    assert "download_production_dataset.py" not in launcher
    assert "ml1_model_benchmark.py" not in launcher
    assert "onnx_parity.py" not in launcher
    assert "ml4_api_benchmark.py" not in launcher


def test_ml_benchmark_refresh_launcher_is_no_execution_coordination_refresh_only() -> None:
    launcher = render_ml_benchmark_refresh_launcher()

    assert "Refreshing ML benchmark coordination evidence without acquisition, publication, training, inference, benchmarks, or mirror push." in launcher
    assert "ml_benchmark_execution_matrix.py" in launcher
    assert "ml_benchmark_handoff_bundle.py" in launcher
    assert "ml_benchmark_unblock_validation_status.py" in launcher
    assert "ml_benchmark_lane_rollup.py" in launcher
    assert "ml_benchmark_critical_path.py" in launcher
    assert "ml_mirror_publication_audit.py" in launcher
    assert "server_frontend_publication_audit.py" in launcher
    assert "--ml-benchmark-critical-path-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-benchmark-critical-path-handoff-consistency.json" in launcher
    assert "--ml-mirror-publication-audit docs\\benchmarks\\runs\\20260620T-ml-mirror-publication-audit.json" in launcher
    assert "--server-frontend-publication-audit docs\\benchmarks\\runs\\20260620T-server-frontend-publication-audit.json" in launcher
    assert "-Execute" not in launcher
    assert "TAMANDUA_ALLOW_ML_TRAINING" not in launcher
    assert "download_production_dataset.py" not in launcher
    assert "publish_dataset_manifest.py --production-manifest" not in launcher
    assert "ml1_model_benchmark.py --model-dir" not in launcher
    assert "onnx_parity.py --onnx-model" not in launcher
    assert "ml4_api_benchmark.py" not in launcher
    assert "ml5_pipeline_benchmark.py" not in launcher
    assert "ml6_holdout_robustness_benchmark.py" not in launcher


def test_ml_prelab_validation_launcher_runs_only_no_execution_sweeps() -> None:
    launcher = render_ml_prelab_validation_launcher()

    assert "Running ML pre-lab validation without acquisition, publication, training, inference, benchmarks, or live services." in launcher
    assert "ml_readiness_refresh_launcher.ps1" in launcher
    assert "ml_benchmark_refresh_launcher.ps1" in launcher
    assert "ml_wave1_operator_launch_brief.py" in launcher
    assert "ml_wave1_execution_packet.py" in launcher
    assert "ml_wave1_execution_packet_consistency.py" in launcher
    assert launcher.count("ml_wave1_lab_transcript_template.py") == 3
    assert "Wave 1 lab transcript template pre-refresh failed." in launcher
    assert "--lab-transcript-template docs\\benchmarks\\runs\\20260604T-ml-wave1-real-acquisition-transcript.template.json" in launcher
    assert "ml_wave1_lab_run_intake.py" in launcher
    assert "ml_wave1_acquisition_receipt.py" in launcher
    assert "ml_wave1_manifest_publish_receipt.py" in launcher
    assert "ml_wave1_closure_gate.py" in launcher
    assert "ml_wave1_acceptance_checklist.py" in launcher
    assert "ml_wave1_operator_handoff_index.py" in launcher
    assert "ml_execution_master_handoff.py" in launcher
    assert "ml_goal_snapshot.py" in launcher
    assert "ml_next_gate_authorization_packet.py" in launcher
    assert "ml_wave1_pre_execution_checklist.py" in launcher
    assert "ml_wave1_operator_go_no_go_summary.py" in launcher
    assert "ml_wave3_ml6_operator_go_no_go_summary.py" in launcher
    assert "ml_prelab_contract_coverage.py" in launcher
    assert "ml_mirror_publication_audit.py" in launcher
    assert "server_frontend_publication_audit.py" in launcher
    assert "run_ml_next_action.py" in launcher
    assert "tools\\detection_validation\\ml_public_claims_guard.py" in launcher
    assert "20260604T-ml-prelab-next-action-validation.run.json" in launcher
    assert "--next-action-run docs\\benchmarks\\runs\\20260604T-ml-prelab-next-action-validation.run.json" in launcher
    assert "--ml-execution-master-handoff docs\\benchmarks\\runs\\20260604T-ml-execution-master-handoff.json" in launcher
    assert "--ml-lab-standby-readiness docs\\benchmarks\\runs\\20260604T-ml-lab-standby-readiness.json" in launcher
    assert "--ml-local-training-readiness docs\\benchmarks\\runs\\20260604T-ml-local-training-readiness.json" in launcher
    assert "--agent-parity-fixture docs\\benchmarks\\runs\\20260604T174850Z-ml-agent-parity-fixture.json" in launcher
    assert "--acquisition-dry-run docs\\benchmarks\\runs\\ml-prod-candidate-v1-acquisition-dry-run.json" in launcher
    assert "--vx-underground-inventory docs\\benchmarks\\runs\\ml-vx-inthewild-inventory.json" in launcher
    assert "--ml-prelab-contract-coverage docs\\benchmarks\\runs\\20260604T-ml-prelab-contract-coverage.json" in launcher
    assert "--ml-mirror-publication-audit docs\\benchmarks\\runs\\20260620T-ml-mirror-publication-audit.json" in launcher
    assert "--server-frontend-publication-audit docs\\benchmarks\\runs\\20260620T-server-frontend-publication-audit.json" in launcher
    assert "--ml-goal-snapshot docs\\benchmarks\\runs\\20260604T-ml-goal-snapshot.json" in launcher
    assert "--ml-next-gate-authorization-packet docs\\benchmarks\\runs\\20260621T-ml-next-gate-authorization-post-win-template-gate-threading-governed.json" in launcher
    assert "--dataset-manifest-publish-probe docs\\benchmarks\\runs\\20260604T-ml-dataset-manifest-publish-probe.json" in launcher
    assert "--manifest-publish-transition docs\\benchmarks\\runs\\20260604T-ml-manifest-publish-transition-probe.json" in launcher
    assert "--wave1-go-no-go docs\\benchmarks\\runs\\20260604T-ml-wave1-go-no-go.json" in launcher
    assert "--wave1-execute-guard docs\\benchmarks\\runs\\20260604T-ml-wave1-execute-guard-probe.json" in launcher
    assert "--wave1-operator-launch-brief docs\\benchmarks\\runs\\20260604T-ml-wave1-operator-launch-brief.json" in launcher
    assert "--wave1-operator-go-no-go-summary docs\\benchmarks\\runs\\20260621T-ml-wave1-operator-go-no-go-summary-post-lab-root.json" in launcher
    assert "--wave1-post-acquisition-go-no-go-summary docs\\benchmarks\\runs\\20260604T-ml-wave1-post-acquisition-go-no-go-summary.json" in launcher
    assert "--wave1-execution-packet-consistency docs\\benchmarks\\runs\\20260604T-ml-wave1-execution-packet-consistency.json" in launcher
    assert "--wave1-lab-run-intake docs\\benchmarks\\runs\\20260604T-ml-wave1-lab-run-intake.json" in launcher
    assert "--wave1-acquisition-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json" in launcher
    assert "--wave1-manifest-publish-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-manifest-publish-receipt.json" in launcher
    assert "--wave1-closure-gate docs\\benchmarks\\runs\\20260604T-ml-wave1-closure-gate.json" in launcher
    assert "--wave1-operator-handoff-index docs\\benchmarks\\runs\\20260604T-ml-wave1-operator-handoff-index.json" in launcher
    assert "--wave1-acceptance-checklist docs\\benchmarks\\runs\\20260604T-ml-wave1-acceptance-checklist.json" in launcher
    assert "--wave3-ml6-operator-go-no-go-summary docs\\benchmarks\\runs\\20260620T2145Z-ml-wave3-ml6-readiness-ml5-packets-go-no-go.json" in launcher
    pre_template_index = launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_lab_transcript_template.py")
    execution_packet_index = launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_execution_packet.py")
    assert launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_operator_launch_brief.py") < pre_template_index
    assert pre_template_index < execution_packet_index
    assert launcher.index("ml_wave1_execution_packet_consistency.py") < launcher.index("ml_wave1_lab_run_intake.py")
    assert launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_lab_run_intake.py") < launcher.rindex("python apps\\tamandua_ml\\scripts\\ml_wave1_lab_transcript_template.py")
    assert launcher.index("ml_wave1_lab_run_intake.py") < launcher.index("ml_wave1_acquisition_receipt.py")
    assert launcher.index("ml_wave1_acquisition_receipt.py") < launcher.index("ml_wave1_manifest_publish_receipt.py")
    assert launcher.index("ml_wave1_manifest_publish_receipt.py") < launcher.index("ml_wave1_post_acquisition_go_no_go_summary.py")
    assert launcher.index("ml_wave1_post_acquisition_go_no_go_summary.py") < launcher.index("ml_wave1_closure_gate.py")
    assert launcher.index("ml_wave1_manifest_publish_receipt.py") < launcher.index("ml_wave1_closure_gate.py")
    assert launcher.index("ml_wave1_closure_gate.py") < launcher.index("ml_wave1_acceptance_checklist.py")
    next_action_index = launcher.index("python apps\\tamandua_ml\\scripts\\run_ml_next_action.py")
    operator_brief_index = launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_operator_launch_brief.py")
    operator_handoff_index = launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_operator_handoff_index.py")
    coverage_index = launcher.index("python apps\\tamandua_ml\\scripts\\ml_prelab_contract_coverage.py")
    final_master_index = launcher.rindex("python apps\\tamandua_ml\\scripts\\ml_execution_master_handoff.py")
    goal_snapshot_index = launcher.rindex("python apps\\tamandua_ml\\scripts\\ml_goal_snapshot.py")
    final_authorization_index = launcher.rindex("python apps\\tamandua_ml\\scripts\\ml_next_gate_authorization_packet.py")
    final_checklist_index = launcher.rindex("python apps\\tamandua_ml\\scripts\\ml_wave1_pre_execution_checklist.py")
    probe_preflight_index = launcher.index(
        "python apps\\tamandua_ml\\scripts\\ml_wave1_execution_environment_preflight.py",
        final_checklist_index,
    )
    final_preflight_index = launcher.rindex("python apps\\tamandua_ml\\scripts\\ml_wave1_execution_environment_preflight.py")
    assert next_action_index < operator_brief_index
    assert launcher.index("ml_wave1_acceptance_checklist.py") < operator_handoff_index
    assert operator_handoff_index < coverage_index
    assert coverage_index < final_master_index
    assert final_master_index < goal_snapshot_index
    assert goal_snapshot_index < final_authorization_index
    assert final_authorization_index < final_checklist_index
    assert final_checklist_index < probe_preflight_index
    assert probe_preflight_index < launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_validation_only_guard_drift_probe.py")
    assert launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_guarded_extra_guard_drift_probe.py") < final_preflight_index
    assert final_preflight_index < launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_operator_go_no_go_summary.py")
    assert launcher.index("python apps\\tamandua_ml\\scripts\\ml_prelab_contract_coverage.py") < launcher.rindex(
        "python apps\\tamandua_ml\\scripts\\ml_execution_master_handoff.py"
    )
    assert launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_guarded_extra_guard_drift_probe.py") < launcher.index(
        "python apps\\tamandua_ml\\scripts\\ml_wave1_operator_go_no_go_summary.py"
    )
    assert launcher.index("python apps\\tamandua_ml\\scripts\\ml_wave1_operator_go_no_go_summary.py") < launcher.index(
        "python tools\\detection_validation\\ml_public_claims_guard.py"
    )
    assert launcher.index("python tools\\detection_validation\\ml_public_claims_guard.py") < launcher.index(
        "python tools\\detection_validation\\validate_ml_contracts.py"
    )
    assert "--acquisition-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-acquisition-receipt.json" in launcher
    assert "--manifest-publish-receipt docs\\benchmarks\\runs\\20260604T-ml-wave1-manifest-publish-receipt.json" in launcher
    assert "--closure-gate docs\\benchmarks\\runs\\20260604T-ml-wave1-closure-gate.json" in launcher
    assert "--ml1-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--ml-parallel-work-packages docs\\benchmarks\\runs\\20260604T-ml-parallel-work-packages.json" in launcher
    assert "--ml-parallel-handoff-bundle docs\\benchmarks\\runs\\20260604T-ml-parallel-handoff-bundle.json" in launcher
    assert "--ml-parallel-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-parallel-handoff-consistency.json" in launcher
    assert "--ml-unblock-queue docs\\benchmarks\\runs\\20260604T-ml-unblock-queue.json" in launcher
    assert "--ml-unblock-queue-consistency docs\\benchmarks\\runs\\20260604T-ml-unblock-queue-consistency.json" in launcher
    assert "--ml-unblock-handoff-bundle docs\\benchmarks\\runs\\20260604T-ml-unblock-handoff-bundle.json" in launcher
    assert "--ml-unblock-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-unblock-handoff-consistency.json" in launcher
    assert "--ml-benchmark-handoff-bundle docs\\benchmarks\\runs\\20260604T-ml-benchmark-handoff-bundle.json" in launcher
    assert "--ml-benchmark-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-benchmark-handoff-consistency.json" in launcher
    assert "--ml-benchmark-unblock-queue docs\\benchmarks\\runs\\20260604T-ml-benchmark-unblock-queue.json" in launcher
    assert "--ml-benchmark-unblock-handoff-bundle docs\\benchmarks\\runs\\20260604T-ml-benchmark-unblock-handoff-bundle.json" in launcher
    assert "--ml-benchmark-unblock-handoff-consistency docs\\benchmarks\\runs\\20260604T-ml-benchmark-unblock-handoff-consistency.json" in launcher
    assert "--ml-benchmark-critical-path-handoff-bundle docs\\benchmarks\\runs\\20260604T-ml-benchmark-critical-path-handoff-bundle.json" in launcher
    assert "--ml5-pipeline-fixture docs\\benchmarks\\runs\\20260604T-ml5-pipeline-fixture.json" in launcher
    assert "--ml6-holdout-fixture docs\\benchmarks\\runs\\20260604T-ml6-holdout-fixture.json" in launcher
    assert "'docs\\benchmarks\\runs\\20260604T174850Z-ml-agent-parity-fixture.json'" in launcher
    assert "'docs\\benchmarks\\runs\\20260604T-ml5-pipeline-fixture.json'" in launcher
    assert "'docs\\benchmarks\\runs\\20260604T-ml6-holdout-fixture.json'" in launcher
    assert "-Execute" not in launcher
    assert "TAMANDUA_ALLOW_ML_REAL_ACQUISITION=1" not in launcher
    assert "download_production_dataset.py --output" not in launcher
    assert "publish_dataset_manifest.py --production-manifest" not in launcher
    assert "ml1_model_benchmark.py --model-dir" not in launcher
    assert "onnx_parity.py --onnx-model" not in launcher
    assert "ml4_api_benchmark.py" not in launcher
    assert "ml5_pipeline_benchmark.py" not in launcher
    assert "ml6_holdout_robustness_benchmark.py" not in launcher


def test_wave_2_ml2_ml3_parity_launcher_is_guarded_and_scoped_to_parity() -> None:
    launcher = render_wave_2_ml2_ml3_parity_launcher()

    assert "Validation-only mode. ML-2 ONNX parity and ML-3 agent fixture checks were not executed." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_PARITY")
    assert "TAMANDUA_ALLOW_ML_PARITY" in launcher
    assert "onnx_parity.py" in launcher
    assert "build_agent_parity_fixture.py" in launcher
    assert "--model-contract docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json" in launcher
    assert "--model-contract-ref docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json" in launcher
    assert "ml-prod-candidate-v1-artifacts\\malware_smell.json" in launcher
    assert "$onnxMetadata.contract_ref -ne 'docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json'" in launcher
    assert "$onnxMetadata.model_contract_type -ne 'malware_smell_onnx'" in launcher
    assert "ml3_agent_parity_report.py" in launcher
    assert "20260604T-ml-wave2-ml2-ml3-readiness-probe.json" in launcher
    assert "20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--wave2-ml1-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--wave2-ml2-ml3-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml2-ml3-readiness-probe.json" in launcher
    assert "if ($ml2Ml3GoNoGo.operator_decision.decision -ne 'go_for_guarded_ml2_ml3_parity')" in launcher
    assert "Wave 2 ML-2/ML-3 operator go/no-go summary decision is not go_for_guarded_ml2_ml3_parity." in launcher
    assert "if (-not $readiness.ready_for_ml2_ml3_parity)" in launcher
    assert "Wave 2 ML-2/ML-3 readiness is not green; refusing ONNX parity and agent fixture checks." in launcher
    assert "if ($ml1.lane -ne 'ML-1')" in launcher
    assert "if ($ml1.subject.version -ne 'ml-prod-candidate-v1')" in launcher
    assert "if ($ml1.quality_gate.status -ne 'pass')" in launcher
    assert "Candidate ML-1 report must include malware and goodware samples before ML-2/ML-3 parity." in launcher
    assert "--agent-parity-fixture docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml3-agent-parity-fixture.json" in launcher
    assert "--output docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml3-agent-parity.json" in launcher
    assert "--markdown-output docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml3-agent-parity.md" in launcher
    assert "ml_agent_onnx_parity" in launcher
    assert "--features onnx" in launcher
    assert "--agent-results docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml3-agent-parity-results.json" in launcher
    assert "--require-cargo-fixture-validation" in launcher
    assert "--quality-status partial" not in launcher
    assert "ml-prod-candidate-v1-ml3-agent-parity.log" in launcher
    assert "ml_agent_parity_fixture_contract" in launcher
    assert "not the final Rust ONNX parity evidence" in launcher
    assert "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml2-onnx-parity.json" in launcher
    assert "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml3-agent-parity.json" in launcher
    assert "ML-3 agent parity report validation failed." in launcher
    assert "if ($ml3.quality_gate.status -ne 'pass')" in launcher
    assert "ML-3 agent parity report is not pass; Rust ONNX parity is not proven." in launcher
    assert "ML-2/ML-3 parity report or agent fixture validation failed." in launcher
    assert "--execution-status docs\\benchmarks\\runs\\20260604T-ml-execution-status.json" in launcher
    assert "TAMANDUA_ML_API_KEY" not in launcher
    assert "ml4_api_benchmark.py" not in launcher


def test_wave_2_ml4_service_launcher_is_guarded_and_scoped_to_service() -> None:
    launcher = render_wave_2_ml4_service_launcher()

    assert "Validation-only mode. ML-4 live service benchmark was not executed." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_SERVICE_BENCH")
    assert "TAMANDUA_ALLOW_ML_SERVICE_BENCH" in launcher
    assert "TAMANDUA_ML_API_KEY" in launcher
    assert "TAMANDUA_ML_BASE_URL" in launcher
    assert "ml4_api_benchmark.py" in launcher
    assert "ml-prod-candidate-v1-ml1.json" in launcher
    assert "ml-prod-candidate-v1-model-contract.json" in launcher
    assert "ml-prod-candidate-v1-model-card.md" in launcher
    assert "--model-contract docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json" in launcher
    assert "Candidate ML-1 model card does not reference generated model contract." in launcher
    assert "20260604T-ml-wave2-ml4-readiness-probe.json" in launcher
    assert "20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--wave2-ml1-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--wave2-ml4-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml4-readiness-probe.json" in launcher
    assert "if ($ml4GoNoGo.operator_decision.decision -ne 'go_for_guarded_ml4_service_benchmark')" in launcher
    assert "Wave 2 ML-4 operator go/no-go summary decision is not go_for_guarded_ml4_service_benchmark." in launcher
    assert "if (-not $readiness.ready_for_ml4_service_benchmark)" in launcher
    assert "Wave 2 ML-4 readiness is not green; refusing live service benchmark." in launcher
    assert "if ($ml1.lane -ne 'ML-1')" in launcher
    assert "if ($ml1.quality_gate.status -ne 'pass')" in launcher
    assert "Candidate ML-1 report must include malware and goodware samples before ML-4 service benchmark." in launcher
    assert "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml4-api.json" in launcher
    assert "ML-4 service benchmark report validation failed." in launcher
    assert "--execution-status docs\\benchmarks\\runs\\20260604T-ml-execution-status.json" in launcher
    assert "train.py" not in launcher
    assert "onnx_parity.py" not in launcher
    assert "build_agent_parity_fixture.py" not in launcher


def test_wave_3_ml5_pipeline_launcher_is_guarded_and_scoped_to_replay() -> None:
    launcher = render_wave_3_ml5_pipeline_launcher()

    assert "Validation-only mode. ML-5 full pipeline replay was not executed." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY")
    assert "TAMANDUA_ALLOW_ML_PIPELINE_REPLAY" in launcher
    assert "build_ml5_pipeline_fixture.py" in launcher
    assert "ml5_pipeline_benchmark.py" in launcher
    assert "--ml5-pipeline-fixture docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml5-pipeline-fixture.json" in launcher
    assert "ml-prod-candidate-v1-ml4-api.json" in launcher
    assert "ml-prod-candidate-v1-model-contract.json" in launcher
    assert "ml-prod-candidate-v1-model-card.md" in launcher
    assert "--model-contract docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json" in launcher
    assert "20260620T2125Z-ml-wave3-ml5-readiness-ml2-ml3-packets.json" in launcher
    assert "20260604T-ml-wave2-ml2-ml3-readiness-probe.json" in launcher
    assert "20260604T-ml-wave2-ml4-readiness-probe.json" in launcher
    assert "--wave2-ml2-ml3-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml2-ml3-readiness-probe.json" in launcher
    assert "--wave2-ml4-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml4-readiness-probe.json" in launcher
    assert "--wave3-ml5-readiness docs\\benchmarks\\runs\\20260620T2125Z-ml-wave3-ml5-readiness-ml2-ml3-packets.json" in launcher
    assert "if ($ml5GoNoGo.operator_decision.decision -ne 'go_for_guarded_ml5_pipeline_replay')" in launcher
    assert "Wave 3 ML-5 operator go/no-go summary decision is not go_for_guarded_ml5_pipeline_replay." in launcher
    assert "if (-not $readiness.ready_for_ml5_pipeline_replay)" in launcher
    assert "Wave 3 ML-5 readiness is not green; refusing full pipeline replay." in launcher
    assert "if ($ml1.lane -ne 'ML-1')" in launcher
    assert "if ($ml3.lane -ne 'ML-3')" in launcher
    assert "if ($ml4.lane -ne 'ML-4')" in launcher
    assert "if ($ml1.quality_gate.status -ne 'pass')" in launcher
    assert "if ($ml3.quality_gate.status -ne 'pass')" in launcher
    assert "if ($ml4.quality_gate.status -ne 'pass')" in launcher
    assert "Candidate ML-3 and ML-4 reports must include evaluated samples before ML-5 replay." in launcher
    assert "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml5-pipeline.json" in launcher
    assert "ML-5 pipeline benchmark report validation failed." in launcher
    assert "--execution-status docs\\benchmarks\\runs\\20260604T-ml-execution-status.json" in launcher
    assert "TAMANDUA_ML_API_KEY" not in launcher
    assert "train.py" not in launcher


def test_wave_3_ml6_holdout_launcher_is_guarded_and_scoped_to_holdout() -> None:
    launcher = render_wave_3_ml6_holdout_launcher()

    assert "Validation-only mode. ML-6 holdout robustness benchmark was not executed." in launcher
    assert_launcher_prints_guard_set_and_cleanup(launcher, "TAMANDUA_ALLOW_ML_HOLDOUT")
    assert "TAMANDUA_ALLOW_ML_HOLDOUT" in launcher
    assert "TAMANDUA_ML_TRAINING_CUTOFF" in launcher
    assert "build_ml6_holdout_fixture.py" in launcher
    assert "ml6_holdout_robustness_benchmark.py" in launcher
    assert "--ml6-holdout-fixture docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml6-holdout-predictions.json" in launcher
    assert "ml-vx-inthewild-inventory.json" in launcher
    assert "ml-prod-candidate-v1-model-contract.json" in launcher
    assert "ml-prod-candidate-v1-model-card.md" in launcher
    assert "20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "20260620T2135Z-ml-wave3-ml6-readiness-ml5-packets.json" in launcher
    assert "20260620T2145Z-ml-wave3-ml6-readiness-ml5-packets-go-no-go.json" in launcher
    assert "--wave2-ml1-readiness docs\\benchmarks\\runs\\20260604T-ml-wave2-ml1-readiness-probe.json" in launcher
    assert "--model-contract docs\\benchmarks\\runs\\ml-prod-candidate-v1-model-contract.json" in launcher
    assert "--wave3-ml6-readiness docs\\benchmarks\\runs\\20260620T2135Z-ml-wave3-ml6-readiness-ml5-packets.json" in launcher
    assert "--wave3-ml6-operator-go-no-go-summary docs\\benchmarks\\runs\\20260620T2145Z-ml-wave3-ml6-readiness-ml5-packets-go-no-go.json" in launcher
    assert "if (-not $ml6GoNoGo.operator_decision.ready_for_ml6_holdout_go_no_go)" in launcher
    assert "Wave 3 ML-6 operator go/no-go summary is not green; refusing holdout benchmark." in launcher
    assert "if ($ml6GoNoGo.operator_decision.decision -ne 'go_for_guarded_ml6_holdout')" in launcher
    assert "Wave 3 ML-6 operator go/no-go summary decision is not go_for_guarded_ml6_holdout." in launcher
    assert "if ($ml6GoNoGo.operator_decision.execute_guard_env -ne 'TAMANDUA_ALLOW_ML_HOLDOUT')" in launcher
    assert "if ($ml6GoNoGo.operator_decision.required_cutoff_env -ne 'TAMANDUA_ML_TRAINING_CUTOFF')" in launcher
    assert "if (-not $readiness.ready_for_ml6_holdout)" in launcher
    assert "Wave 3 ML-6 readiness is not green; refusing holdout benchmark." in launcher
    assert "if ($ml1.lane -ne 'ML-1')" in launcher
    assert "if ($ml1.quality_gate.status -ne 'pass')" in launcher
    assert "Candidate ML-1 report must include malware and goodware samples before ML-6 holdout." in launcher
    assert "TAMANDUA_ML_TRAINING_CUTOFF must be an ISO-8601 timestamp before ML-6 holdout." in launcher
    assert "--benchmark-report docs\\benchmarks\\runs\\ml-prod-candidate-v1-ml6-holdout.json" in launcher
    assert "ML-6 holdout benchmark report validation failed." in launcher
    assert "--execution-status docs\\benchmarks\\runs\\20260604T-ml-execution-status.json" in launcher
    assert "TAMANDUA_ML_API_KEY" not in launcher
    assert "ml4_api_benchmark.py" not in launcher
