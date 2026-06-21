#!/usr/bin/env python3
"""
Validate sanitized dataset manifest publication to a non-canonical output.

This probe uses a synthetic external production manifest outside the Git
checkout and writes a sanitized dataset manifest to a probe-only output path.
It does not download malware, collect goodware, publish the canonical
ml-prod-candidate-v1 dataset manifest, train models, run inference, or contact
live services.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
SCRIPT_DIR = Path(__file__).resolve().parent
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(TOOLS))

from ml_manifest_publish_transition_probe import inside_repo, synthetic_production_manifest  # noqa: E402
from publish_dataset_manifest import build_contract_manifest, load_json  # noqa: E402
from validate_ml_contracts import validate_dataset_manifest  # noqa: E402


DEFAULT_OUTPUT_DIR = ROOT / "docs/benchmarks/runs"
DEFAULT_SIMULATION_ROOT = ROOT.parent / "tamandua_ml_lab_data" / "publish_probe"
CANONICAL_MANIFEST = ROOT / "docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json"


def write_synthetic_source(simulation_root: Path, *, overwrite: bool) -> Path:
    if inside_repo(simulation_root):
        raise ValueError("simulation root must be outside the Git checkout")
    source_path = simulation_root.expanduser().resolve() / "production" / "manifest.json"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path.exists() and not overwrite:
        return source_path
    source_path.write_text(json.dumps(synthetic_production_manifest(), indent=2), encoding="utf-8")
    return source_path


def build_probe_report(
    *,
    report_id: str,
    source_path: Path,
    output_path: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    samples = manifest.get("samples", [])
    labels = {sample.get("label") for sample in samples if isinstance(sample, dict)}
    splits = {sample.get("split") for sample in samples if isinstance(sample, dict)}
    checks = [
        {
            "name": "source_manifest_outside_repo",
            "passed": not inside_repo(source_path),
            "detail": str(source_path),
        },
        {
            "name": "output_is_not_canonical_manifest",
            "passed": output_path.resolve() != CANONICAL_MANIFEST.resolve(),
            "detail": str(output_path),
        },
        {
            "name": "raw_samples_not_in_git",
            "passed": manifest.get("storage", {}).get("raw_samples_in_git") is False,
            "detail": str(manifest.get("storage", {}).get("raw_samples_in_git")),
        },
        {
            "name": "malware_and_goodware_present",
            "passed": {"malware", "goodware"}.issubset(labels),
            "detail": ",".join(sorted(str(label) for label in labels)),
        },
        {
            "name": "train_validation_test_splits_present",
            "passed": {"train", "validation", "test"}.issubset(splits),
            "detail": ",".join(sorted(str(split) for split in splits)),
        },
        {
            "name": "manifest_contract_validated",
            "passed": True,
            "detail": "validate_dataset_manifest passed",
        },
    ]
    passed = all(check["passed"] for check in checks)
    check_by_name = {str(check["name"]): check for check in checks}
    source_status_summary = {
        "source_manifest_outside_repo": check_by_name["source_manifest_outside_repo"]["passed"] is True,
        "output_is_not_canonical_manifest": check_by_name["output_is_not_canonical_manifest"]["passed"] is True,
        "raw_samples_not_in_git": check_by_name["raw_samples_not_in_git"]["passed"] is True,
        "malware_and_goodware_present": check_by_name["malware_and_goodware_present"]["passed"] is True,
        "train_validation_test_splits_present": check_by_name["train_validation_test_splits_present"]["passed"] is True,
        "manifest_contract_validated": check_by_name["manifest_contract_validated"]["passed"] is True,
        "dataset_id": str(manifest.get("metadata", {}).get("dataset_id", "")),
        "sample_count": len(samples) if isinstance(samples, list) else 0,
        "label_count": len(labels),
        "split_count": len(splits),
        "check_count": len(checks),
        "passed_checks": sum(1 for check in checks if check["passed"] is True),
        "failed_checks": sum(1 for check in checks if check["passed"] is not True),
        "passed": passed,
    }
    return {
        "api_version": "tamandua.io/ml-dataset-manifest-publish-probe/v1",
        "kind": "MLDatasetManifestPublishProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-dataset-manifest-publish-probe",
            "claim_boundary": (
                "Synthetic manifest publication proof only. Does not download malware, collect goodware, "
                "publish the canonical production candidate manifest, train models, run inference, or contact live services."
            ),
        },
        "source_status_summary": source_status_summary,
        "configuration": {
            "source_manifest": str(source_path),
            "output_manifest": str(output_path),
            "canonical_manifest_ref": str(CANONICAL_MANIFEST),
            "dataset_id": manifest.get("metadata", {}).get("dataset_id"),
        },
        "passed": passed,
        "checks": checks,
        "sample_count": len(samples) if isinstance(samples, list) else 0,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ML Dataset Manifest Publish Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Generated: `{report['metadata']['generated_at']}`",
        f"Passed: `{report['passed']}`",
        f"Samples: `{report['sample_count']}`",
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
    lines.extend([
        "",
        "## Checks",
        "",
    ])
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-root", type=Path, default=DEFAULT_SIMULATION_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-dataset-manifest-publish-probe.json")
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-dataset-manifest-publish-probe.md")
    parser.add_argument("--published-manifest-output", type=Path, default=DEFAULT_OUTPUT_DIR / "20260604T-ml-dataset-manifest-publish-probe-output.json")
    parser.add_argument("--report-id", default="20260604T_ml_dataset_manifest_publish_probe")
    parser.add_argument("--overwrite-synthetic-manifest", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        source_path = write_synthetic_source(args.simulation_root, overwrite=args.overwrite_synthetic_manifest)
        manifest = build_contract_manifest(
            load_json(source_path),
            source_manifest_path=source_path,
            output_path=args.published_manifest_output,
            dataset_id="ml-publish-probe-v1",
            git_commit="workspace",
            created_by="tamandua-ml-dataset-manifest-publish-probe",
        )
        validate_dataset_manifest(manifest, args.published_manifest_output)
        args.published_manifest_output.parent.mkdir(parents=True, exist_ok=True)
        args.published_manifest_output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        report = build_probe_report(
            report_id=args.report_id,
            source_path=source_path,
            output_path=args.published_manifest_output,
            manifest=manifest,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"dataset_manifest_publish_probe={'ok' if report['passed'] else 'fail'} json={args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
