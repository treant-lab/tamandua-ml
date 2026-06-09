from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
TOOLS = ROOT / "tools" / "detection_validation"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(TOOLS))

from ml_dataset_manifest_publish_probe import (  # noqa: E402
    CANONICAL_MANIFEST,
    build_probe_report,
    write_synthetic_source,
)
from publish_dataset_manifest import build_contract_manifest, load_json
from validate_ml_contracts import validate_dataset_manifest


def test_dataset_manifest_publish_probe_rejects_repo_root() -> None:
    try:
        write_synthetic_source(ROOT / "tmp-publish-probe", overwrite=True)
    except ValueError as exc:
        assert "outside the Git checkout" in str(exc)
    else:
        raise AssertionError("expected repo-local simulation root to fail")


def test_dataset_manifest_publish_probe_builds_valid_noncanonical_manifest(tmp_path: Path) -> None:
    source_path = write_synthetic_source(tmp_path / "external-publish-root", overwrite=True)
    output_path = tmp_path / "published-probe-output.json"
    manifest = build_contract_manifest(
        load_json(source_path),
        source_manifest_path=source_path,
        output_path=output_path,
        dataset_id="ml-publish-probe-v1",
        git_commit="workspace",
        created_by="test",
    )

    validate_dataset_manifest(manifest, output_path)
    report = build_probe_report(
        report_id="test_dataset_manifest_publish_probe",
        source_path=source_path,
        output_path=output_path,
        manifest=manifest,
    )

    assert output_path.resolve() != CANONICAL_MANIFEST.resolve()
    assert report["passed"] is True
    assert report["sample_count"] == 4
    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["sample_count"] == 4
    assert report["source_status_summary"]["dataset_id"] == "ml-publish-probe-v1"
    assert report["source_status_summary"]["output_is_not_canonical_manifest"] is True
