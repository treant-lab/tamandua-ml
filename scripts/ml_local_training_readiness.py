#!/usr/bin/env python3
"""
No-execution readiness probe for the local-first ML training stack.

The probe reads local Docker, Git LFS, Git ignore/index, lifecycle, and
verifier files only. It does not build Docker images, run containers, run the
host verifier, train models, export ONNX, run inference, benchmarks, or live
services.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_DOCKERFILE = ROOT / "docker/training-lab/Dockerfile"
DEFAULT_COMPOSE = ROOT / "docker/training-lab/docker-compose.yml"
DEFAULT_GITATTRIBUTES = ROOT / ".gitattributes"
DEFAULT_GITIGNORE = ROOT / ".gitignore"
DEFAULT_VERIFIER = ROOT / "scripts/local-training/verify_environment.py"
DEFAULT_MODEL_LIFECYCLE = ROOT / "docs/MODEL_LIFECYCLE.md"
DEFAULT_ADR = ROOT / "docs/architecture/adr/ADR-0001-local-first-ml-development.md"
DEFAULT_CI_WORKFLOW = ROOT / ".github/workflows/ml-training-lab-smoke.yml"
DEFAULT_OUTPUT = ROOT / "docs/benchmarks/runs/20260604T-ml-local-training-readiness.json"
DEFAULT_MARKDOWN = ROOT / "docs/benchmarks/runs/20260604T-ml-local-training-readiness.md"

LFS_PATTERNS = ["*.onnx", "*.pt", "*.safetensors", "*.pkl", "*.gguf", "*.tflite", "*.mlmodel"]
ARTIFACT_IGNORE_PATTERNS = [
    "docs/benchmarks/runs/*-artifacts/*.pt",
    "docs/benchmarks/runs/*-artifacts/*.pth",
    "docs/benchmarks/runs/*-artifacts/*.pkl",
    "docs/benchmarks/runs/*-artifacts/*.npz",
    "docs/benchmarks/runs/*-artifacts/*.onnx",
]


def inspect_tracked_artifact_binaries(repo_root: Path) -> tuple[bool, list[str], str]:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, [], str(exc)
    tracked: list[str] = []
    for raw_line in result.stdout.splitlines():
        normalized = raw_line.replace("\\", "/")
        if any(fnmatch.fnmatch(normalized, pattern) for pattern in ARTIFACT_IGNORE_PATTERNS):
            tracked.append(normalized)
    return True, sorted(tracked), ""


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str, **extra: Any) -> None:
    check = {"name": name, "passed": passed, "detail": detail}
    check.update(extra)
    checks.append(check)


def build_report(
    *,
    dockerfile_path: Path,
    compose_path: Path,
    gitattributes_path: Path,
    gitignore_path: Path,
    verifier_path: Path,
    model_lifecycle_path: Path,
    adr_path: Path,
    ci_workflow_path: Path,
    report_id: str,
    tracked_artifacts: list[str] | None = None,
    git_index_available: bool | None = None,
    git_index_error: str = "",
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    dockerfile = read_text(dockerfile_path)
    compose = read_text(compose_path)
    gitattributes = read_text(gitattributes_path)
    gitignore = read_text(gitignore_path)
    verifier = read_text(verifier_path)
    model_lifecycle = read_text(model_lifecycle_path)
    adr = read_text(adr_path)
    ci_workflow = read_text(ci_workflow_path)

    missing_lfs = [pattern for pattern in LFS_PATTERNS if pattern not in gitattributes or "filter=lfs" not in gitattributes]
    missing_artifact_ignores = [pattern for pattern in ARTIFACT_IGNORE_PATTERNS if pattern not in gitignore]
    if tracked_artifacts is None:
        git_index_available, tracked_artifacts, git_index_error = inspect_tracked_artifact_binaries(ROOT)
    else:
        git_index_available = True if git_index_available is None else git_index_available
        tracked_artifacts = sorted(tracked_artifacts)

    add_check(checks, "dockerfile_exists", dockerfile_path.exists(), display_path(dockerfile_path))
    add_check(checks, "compose_exists", compose_path.exists(), display_path(compose_path))
    add_check(checks, "gitattributes_exists", gitattributes_path.exists(), display_path(gitattributes_path))
    add_check(checks, "gitignore_exists", gitignore_path.exists(), display_path(gitignore_path))
    add_check(checks, "verifier_exists", verifier_path.exists(), display_path(verifier_path))
    add_check(checks, "model_lifecycle_exists", model_lifecycle_path.exists(), display_path(model_lifecycle_path))
    add_check(checks, "adr_local_first_accepted", adr_path.exists() and "local-first" in adr.lower(), display_path(adr_path))
    add_check(checks, "ci_workflow_exists", ci_workflow_path.exists(), display_path(ci_workflow_path))
    add_check(
        checks,
        "dockerfile_cuda_pytorch_onnx_uv",
        "nvidia/cuda:" in dockerfile
        and "torch" in dockerfile
        and "onnxruntime-gpu" in dockerfile
        and '"uv>=' in dockerfile,
        "Dockerfile contains CUDA base, PyTorch, ONNX Runtime GPU, and uv",
    )
    add_check(
        checks,
        "dockerfile_non_root_trainer",
        "useradd" in dockerfile and "USER trainer" in dockerfile,
        "Dockerfile creates and switches to trainer user",
    )
    add_check(
        checks,
        "compose_trainer_network_disabled",
        "network_mode: none" in compose,
        "trainer service must not have network egress",
    )
    add_check(
        checks,
        "compose_gpu_passthrough_declared",
        "capabilities: [gpu]" in compose and "NVIDIA_VISIBLE_DEVICES: all" in compose,
        "compose declares NVIDIA GPU passthrough",
    )
    add_check(
        checks,
        "compose_dataset_read_only",
        "target: /workspace/datasets" in compose and "read_only: true" in compose,
        "dataset mount is read-only",
    )
    add_check(
        checks,
        "compose_source_read_only",
        "target: /workspace/apps/tamandua_ml" in compose and "read_only: true" in compose,
        "source mount is read-only",
    )
    add_check(
        checks,
        "gitattributes_lfs_patterns_present",
        not missing_lfs,
        f"missing_lfs={missing_lfs}",
        missing_lfs=missing_lfs,
    )
    add_check(
        checks,
        "gitignore_artifact_binaries_ignored",
        not missing_artifact_ignores,
        f"missing_artifact_ignores={missing_artifact_ignores}",
        missing_artifact_ignores=missing_artifact_ignores,
    )
    add_check(
        checks,
        "git_index_artifact_binaries_untracked",
        bool(git_index_available) and not tracked_artifacts,
        f"tracked_artifact_binaries={tracked_artifacts}",
        tracked_artifact_binaries=tracked_artifacts,
        git_index_available=bool(git_index_available),
        git_index_error=git_index_error,
    )
    add_check(
        checks,
        "verifier_checks_gpu_docker_lfs",
        "docker_nvidia_runtime" in verifier
        and "gpu_vram_sufficient" in verifier
        and "git_lfs_installed" in verifier
        and "overall_passed" in verifier,
        "verify_environment.py checks Docker/NVIDIA/GPU/LFS readiness",
    )
    add_check(
        checks,
        "model_lifecycle_documents_training_and_lfs",
        "docker compose -f docker/training-lab/docker-compose.yml" in model_lifecycle
        and "git lfs" in model_lifecycle.lower()
        and "network_mode: none" in model_lifecycle,
        "MODEL_LIFECYCLE documents container training, LFS, and network isolation",
    )
    add_check(
        checks,
        "model_lifecycle_references_wave1_dataset_manifest",
        "datasets/manifest.json" in model_lifecycle
        and "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" in model_lifecycle,
        "MODEL_LIFECYCLE ties training input to Wave 1 governed dataset manifest",
    )
    add_check(
        checks,
        "ci_workflow_builds_training_dockerfile",
        "docker/build-push-action" in ci_workflow
        and "file: docker/training-lab/Dockerfile" in ci_workflow
        and "push: false" in ci_workflow,
        "CI workflow builds training Dockerfile without pushing an image",
    )
    add_check(
        checks,
        "ci_workflow_does_not_train",
        "train.py" not in ci_workflow
        and "TAMANDUA_ALLOW_ML_TRAINING" not in ci_workflow
        and "TAMANDUA_ALLOW_ML_REAL_ACQUISITION" not in ci_workflow,
        "CI workflow must not train or enable guarded acquisition/training",
    )
    add_check(
        checks,
        "no_execution_claim_boundary_documented",
        "does not build Docker images" in __doc__ and "does not" in __doc__,
        "probe is source-readiness only",
    )

    passed = all(check["passed"] for check in checks)
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "dockerfile_exists": check_by_name["dockerfile_exists"]["passed"] is True,
        "compose_exists": check_by_name["compose_exists"]["passed"] is True,
        "gitattributes_exists": check_by_name["gitattributes_exists"]["passed"] is True,
        "gitignore_exists": check_by_name["gitignore_exists"]["passed"] is True,
        "verifier_exists": check_by_name["verifier_exists"]["passed"] is True,
        "model_lifecycle_exists": check_by_name["model_lifecycle_exists"]["passed"] is True,
        "adr_local_first_accepted": check_by_name["adr_local_first_accepted"]["passed"] is True,
        "ci_workflow_exists": check_by_name["ci_workflow_exists"]["passed"] is True,
        "dockerfile_cuda_pytorch_onnx_uv": check_by_name["dockerfile_cuda_pytorch_onnx_uv"]["passed"] is True,
        "dockerfile_non_root_trainer": check_by_name["dockerfile_non_root_trainer"]["passed"] is True,
        "compose_trainer_network_disabled": check_by_name["compose_trainer_network_disabled"]["passed"] is True,
        "compose_gpu_passthrough_declared": check_by_name["compose_gpu_passthrough_declared"]["passed"] is True,
        "compose_dataset_read_only": check_by_name["compose_dataset_read_only"]["passed"] is True,
        "compose_source_read_only": check_by_name["compose_source_read_only"]["passed"] is True,
        "gitattributes_lfs_patterns_present": check_by_name["gitattributes_lfs_patterns_present"]["passed"] is True,
        "gitignore_artifact_binaries_ignored": check_by_name["gitignore_artifact_binaries_ignored"]["passed"] is True,
        "git_index_artifact_binaries_untracked": check_by_name["git_index_artifact_binaries_untracked"]["passed"] is True,
        "verifier_checks_gpu_docker_lfs": check_by_name["verifier_checks_gpu_docker_lfs"]["passed"] is True,
        "model_lifecycle_documents_training_and_lfs": (
            check_by_name["model_lifecycle_documents_training_and_lfs"]["passed"] is True
        ),
        "model_lifecycle_references_wave1_dataset_manifest": (
            check_by_name["model_lifecycle_references_wave1_dataset_manifest"]["passed"] is True
        ),
        "ci_workflow_builds_training_dockerfile": check_by_name["ci_workflow_builds_training_dockerfile"]["passed"] is True,
        "ci_workflow_does_not_train": check_by_name["ci_workflow_does_not_train"]["passed"] is True,
        "no_execution_claim_boundary_documented": check_by_name["no_execution_claim_boundary_documented"]["passed"] is True,
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "passed": passed,
    }
    return {
        "api_version": "tamandua.io/ml-local-training-readiness/v1",
        "kind": "MLLocalTrainingReadiness",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-local-training-readiness",
            "claim_boundary": (
                "No-execution ML local training readiness only. It reads local Docker, Git LFS, "
                "Git ignore/index, lifecycle, and verifier files, and does not build Docker images, "
                "run containers, run the host verifier, train models, export ONNX, run inference, benchmarks, "
                "or live services."
            ),
        },
        "configuration": {
            "dockerfile": display_path(dockerfile_path),
            "compose": display_path(compose_path),
            "gitattributes": display_path(gitattributes_path),
            "gitignore": display_path(gitignore_path),
            "verifier": display_path(verifier_path),
            "model_lifecycle": display_path(model_lifecycle_path),
            "adr": display_path(adr_path),
            "ci_workflow": display_path(ci_workflow_path),
            "required_lfs_patterns": list(LFS_PATTERNS),
            "required_artifact_ignore_patterns": list(ARTIFACT_IGNORE_PATTERNS),
        },
        "source_status_summary": source_status_summary,
        "passed": passed,
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Local Training Readiness",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Passed: `{report['passed']}`",
        "",
        "## Claim Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Source Status Summary",
        "",
    ]
    for key, value in report["source_status_summary"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Checks", ""])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dockerfile", type=Path, default=DEFAULT_DOCKERFILE)
    parser.add_argument("--compose", type=Path, default=DEFAULT_COMPOSE)
    parser.add_argument("--gitattributes", type=Path, default=DEFAULT_GITATTRIBUTES)
    parser.add_argument("--gitignore", type=Path, default=DEFAULT_GITIGNORE)
    parser.add_argument("--verifier", type=Path, default=DEFAULT_VERIFIER)
    parser.add_argument("--model-lifecycle", type=Path, default=DEFAULT_MODEL_LIFECYCLE)
    parser.add_argument("--adr", type=Path, default=DEFAULT_ADR)
    parser.add_argument("--ci-workflow", type=Path, default=DEFAULT_CI_WORKFLOW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260604T_ml_local_training_readiness")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        dockerfile_path=args.dockerfile,
        compose_path=args.compose,
        gitattributes_path=args.gitattributes,
        gitignore_path=args.gitignore,
        verifier_path=args.verifier,
        model_lifecycle_path=args.model_lifecycle,
        adr_path=args.adr,
        ci_workflow_path=args.ci_workflow,
        report_id=args.report_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"ml_local_training_readiness={'pass' if report['passed'] else 'fail'} json={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
