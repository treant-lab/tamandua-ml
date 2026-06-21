#!/usr/bin/env python3
"""No-execution readiness probe for governed VirusShare fallback acquisition."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
DEFAULT_DATA_ROOT = Path(os.environ.get("TAMANDUA_ML_DATA_ROOT", ""))
DEFAULT_DRY_RUN = ROOT / "docs/benchmarks/runs/20260618T-ml-virusshare-fallback-dry-run.json"
DEFAULT_HASHLIST_PROBE = ROOT / "docs/benchmarks/runs/20260618T-ml-virusshare-metadata-probe.json"
DEFAULT_REAL_ACQUISITION_TRANSCRIPT = ROOT / "docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json"
DEFAULT_CANONICAL_DATASET_MANIFEST = ROOT / "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"
REAL_ACQUISITION_GUARD_ENV = "TAMANDUA_ALLOW_ML_REAL_ACQUISITION"
MANIFEST_PUBLISH_GUARD_ENV = "TAMANDUA_ALLOW_ML_MANIFEST_PUBLISH"
VX_ARCHIVE_DOWNLOAD_GUARD_ENV = "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD"
METADATA_PROBE_GUARD_ENV = "TAMANDUA_ALLOW_ML_METADATA_PROBE"
VIRUSSHARE_API_KEY_ENV = "VIRUSSHARE_API_KEY"
MIN_FREE_GIB = 50
PLACEHOLDER_SECRET_TOKENS = ("<", ">", "your_key", "from isolated lab secret store", "placeholder", "changeme")


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def inside_repo(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(ROOT.resolve())
        return True
    except ValueError:
        return False


def write_probe_file(directory: Path) -> bool:
    probe = directory / ".tamandua_ml_virusshare_probe"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, detail: str, **extra: Any) -> None:
    item = {"name": name, "passed": passed, "detail": detail}
    item.update(extra)
    checks.append(item)


def usable_secret_env_value(name: str) -> bool:
    value = os.environ.get(name, "")
    normalized = value.strip().lower()
    return bool(normalized) and not any(token in normalized for token in PLACEHOLDER_SECRET_TOKENS)


def build_report(
    *,
    data_root: Path,
    dry_run_path: Path,
    hashlist_probe_path: Path,
    real_acquisition_transcript_path: Path,
    canonical_dataset_manifest_path: Path,
    min_free_gib: int,
    report_id: str,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    data_root_present = bool(str(data_root))
    data_root_resolved = data_root.expanduser().resolve() if data_root_present else data_root
    production_dir = data_root_resolved / "production" if data_root_present else data_root / "production"

    add_check(checks, "data_root_set", data_root_present, str(data_root))
    add_check(
        checks,
        "data_root_outside_repo",
        data_root_present and not inside_repo(data_root_resolved),
        str(data_root_resolved) if data_root_present else "missing",
    )
    add_check(checks, "production_dir_writeable", data_root_present and write_probe_file(production_dir), str(production_dir))

    if data_root_present:
        usage_path = data_root_resolved if data_root_resolved.exists() else data_root_resolved.parent
        free_gib = shutil.disk_usage(usage_path).free / (1024**3)
    else:
        free_gib = 0.0
    add_check(
        checks,
        "free_space_gib",
        free_gib >= min_free_gib,
        f"{free_gib:.2f} GiB free; required >= {min_free_gib} GiB",
        free_gib=round(free_gib, 2),
    )

    dry_run = load_json(dry_run_path)
    dry_config = dry_run.get("configuration", {}) if dry_run else {}
    dry_phases = dry_run.get("planned_phases", []) if dry_run else []
    virusshare_phase = next(
        (phase for phase in dry_phases if isinstance(phase, dict) and phase.get("name") == "virusshare_fallback_acquisition"),
        {},
    )
    add_check(checks, "virusshare_dry_run_exists", dry_run is not None, str(dry_run_path))
    add_check(
        checks,
        "virusshare_dry_run_configured",
        bool(dry_config.get("use_virusshare_fallback"))
        and dry_config.get("virusshare_archive_range") is not None
        and virusshare_phase.get("enabled") is True
        and virusshare_phase.get("executed_in_dry_run") is False,
        json.dumps(
            {
                "use_virusshare_fallback": dry_config.get("use_virusshare_fallback"),
                "virusshare_archive_range": dry_config.get("virusshare_archive_range"),
                "phase_enabled": virusshare_phase.get("enabled"),
                "executed_in_dry_run": virusshare_phase.get("executed_in_dry_run"),
            },
            sort_keys=True,
        ),
    )
    configured_output = Path(str(dry_config.get("output_dir", ""))).expanduser() if dry_config else Path("")
    add_check(
        checks,
        "dry_run_output_matches_data_root",
        dry_run is not None and configured_output.resolve() == production_dir.resolve(),
        f"dry_run={configured_output}; expected={production_dir}",
    )

    hashlist_probe = load_json(hashlist_probe_path)
    hash_summary = hashlist_probe.get("source_status_summary", {}) if hashlist_probe else {}
    add_check(checks, "virusshare_hashlist_probe_exists", hashlist_probe is not None, str(hashlist_probe_path))
    add_check(
        checks,
        "virusshare_hashlist_ready",
        hash_summary.get("ready_for_wave1_virusshare_hashlist") is True
        and hash_summary.get("metadata_api_status_code") == 200
        and int(hash_summary.get("hash_count") or 0) > 0
        and hash_summary.get("downloads_samples") is False
        and hash_summary.get("uses_file_download_api") is False,
        json.dumps(hash_summary, sort_keys=True),
    )

    add_check(
        checks,
        "virusshare_api_key_present",
        bool(os.environ.get(VIRUSSHARE_API_KEY_ENV)),
        f"{VIRUSSHARE_API_KEY_ENV}=<redacted-present-or-absent>",
    )
    add_check(
        checks,
        "virusshare_api_key_not_placeholder",
        usable_secret_env_value(VIRUSSHARE_API_KEY_ENV),
        f"{VIRUSSHARE_API_KEY_ENV}=<redacted-placeholder-check>",
    )
    add_check(checks, "real_acquisition_guard_absent", not bool(os.environ.get(REAL_ACQUISITION_GUARD_ENV)), REAL_ACQUISITION_GUARD_ENV)
    add_check(checks, "manifest_publish_guard_absent", not bool(os.environ.get(MANIFEST_PUBLISH_GUARD_ENV)), MANIFEST_PUBLISH_GUARD_ENV)
    add_check(checks, "metadata_probe_guard_absent", not bool(os.environ.get(METADATA_PROBE_GUARD_ENV)), METADATA_PROBE_GUARD_ENV)
    add_check(checks, "vx_archive_download_guard_absent", not bool(os.environ.get(VX_ARCHIVE_DOWNLOAD_GUARD_ENV)), VX_ARCHIVE_DOWNLOAD_GUARD_ENV)
    add_check(
        checks,
        "production_manifest_absent_before_real_run",
        not (production_dir / "manifest.json").exists(),
        str(production_dir / "manifest.json"),
    )
    prior_transcript = load_json(real_acquisition_transcript_path)
    prior_transcript_returncode = prior_transcript.get("returncode") if prior_transcript else None
    transcript_clear_for_retry = not real_acquisition_transcript_path.exists() or (
        prior_transcript is not None and prior_transcript_returncode not in (0, "0")
    )
    add_check(
        checks,
        "real_acquisition_transcript_clear_for_retry",
        transcript_clear_for_retry,
        json.dumps(
            {
                "path": str(real_acquisition_transcript_path),
                "exists": real_acquisition_transcript_path.exists(),
                "returncode": prior_transcript_returncode,
                "accepted_states": ["absent", "present_failed_to_be_superseded"],
            },
            sort_keys=True,
        ),
    )
    add_check(
        checks,
        "canonical_dataset_manifest_absent_before_retry",
        not canonical_dataset_manifest_path.exists(),
        str(canonical_dataset_manifest_path),
    )

    passed = all(check["passed"] for check in checks)
    by_name = {check["name"]: check for check in checks}
    return {
        "api_version": "tamandua.io/ml-virusshare-fallback-readiness/v1",
        "kind": "MLVirusShareFallbackReadiness",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-virusshare-fallback-readiness-probe",
            "claim_boundary": (
                "No-execution VirusShare fallback readiness only. It reads local artifacts, paths, and "
                "environment variable presence, and does not contact services, download malware, publish "
                "manifests, train models, run inference, or benchmark."
            ),
        },
        "configuration": {
            "data_root": str(data_root),
            "production_dir": str(production_dir),
            "dry_run_ref": str(dry_run_path),
            "hashlist_probe_ref": str(hashlist_probe_path),
            "virusshare_api_key_env": VIRUSSHARE_API_KEY_ENV,
            "real_acquisition_guard_env": REAL_ACQUISITION_GUARD_ENV,
            "manifest_publish_guard_env": MANIFEST_PUBLISH_GUARD_ENV,
            "metadata_probe_guard_env": METADATA_PROBE_GUARD_ENV,
            "vx_archive_download_guard_env": VX_ARCHIVE_DOWNLOAD_GUARD_ENV,
            "min_free_gib": min_free_gib,
        },
        "source_status_summary": {
            "passed": passed,
            "ready_for_guarded_virusshare_fallback": passed,
            "data_root_outside_repo": by_name["data_root_outside_repo"]["passed"],
            "virusshare_dry_run_configured": by_name["virusshare_dry_run_configured"]["passed"],
            "virusshare_hashlist_ready": by_name["virusshare_hashlist_ready"]["passed"],
            "virusshare_api_key_present": by_name["virusshare_api_key_present"]["passed"],
            "virusshare_api_key_not_placeholder": by_name["virusshare_api_key_not_placeholder"]["passed"],
            "all_guards_absent": all(
                by_name[name]["passed"]
                for name in [
                    "real_acquisition_guard_absent",
                    "manifest_publish_guard_absent",
                    "metadata_probe_guard_absent",
                    "vx_archive_download_guard_absent",
                ]
            ),
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
            "blockers": [check["name"] for check in checks if not check["passed"]],
            "prior_transcript_returncode": prior_transcript_returncode,
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML VirusShare Fallback Readiness",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Passed: `{report['source_status_summary']['passed']}`",
        f"Ready for guarded fallback: `{report['source_status_summary']['ready_for_guarded_virusshare_fallback']}`",
        "",
        "## Summary",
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
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--dry-run", type=Path, default=DEFAULT_DRY_RUN)
    parser.add_argument("--hashlist-probe", type=Path, default=DEFAULT_HASHLIST_PROBE)
    parser.add_argument("--real-acquisition-transcript", type=Path, default=DEFAULT_REAL_ACQUISITION_TRANSCRIPT)
    parser.add_argument("--canonical-dataset-manifest", type=Path, default=DEFAULT_CANONICAL_DATASET_MANIFEST)
    parser.add_argument("--min-free-gib", type=int, default=MIN_FREE_GIB)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, default=None)
    parser.add_argument("--report-id", default="20260620T_ml_virusshare_fallback_readiness_secret_hardened")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(
        data_root=args.data_root,
        dry_run_path=args.dry_run,
        hashlist_probe_path=args.hashlist_probe,
        real_acquisition_transcript_path=args.real_acquisition_transcript,
        canonical_dataset_manifest_path=args.canonical_dataset_manifest,
        min_free_gib=args.min_free_gib,
        report_id=args.report_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "ready" if report["source_status_summary"]["passed"] else "blocked"
    print(f"ml_virusshare_fallback_readiness={status} json={args.output}")
    return 0 if report["source_status_summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
