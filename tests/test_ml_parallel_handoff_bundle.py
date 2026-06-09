from __future__ import annotations

import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_parallel_handoff_bundle as bundle  # noqa: E402


def fingerprints(commands: list[str]) -> list[dict[str, object]]:
    return [
        {"index": index, "command_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest()}
        for index, command in enumerate(commands)
    ]


def test_build_bundle_writes_readme_and_claim_files(tmp_path: Path, monkeypatch) -> None:
    dispatch_path = tmp_path / "20260604T-ml-parallel-work-packages.json"
    dispatch_path.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "handoff"
    dispatch = {
        "source": {
            "source_status_summary": {
                "claim_count": 2,
                "evidence_exists": 0,
                "evidence_usable_for_goal": 0,
                "claims_with_validation_command": 1,
                "claims_with_execute_guard": 1,
                "blocked_by_category": {"dependency": 0, "artifact": 1, "env": 0, "other": 0},
                "by_status": {"ready_validation_only": 1, "blocked_artifact": 1},
            }
        },
        "summary": {
            "total_claims": 2,
            "ready_validation_only": 1,
            "blocked": 1,
            "evidence_usable_for_goal": 0,
            "blocked_by_category": {"dependency": 0, "artifact": 1, "env": 0, "other": 0},
            "by_wave": {"1": {"ready_validation_only": 1}, "2": {"blocked_artifact": 1}},
        },
        "claims": [
            {
                "claim_id": "ml-ml_data_governed_acquisition",
                "package_id": "ml_data_governed_acquisition",
                "wave": 1,
                "parallel_group": "dataset",
                "owner_role": "ml-data",
                "claim_status": "ready_validation_only",
                "evidence_status": "validation_only_not_evidence",
                "evidence_usable_for_goal": False,
                "dependencies": [],
                "required_env": ["TAMANDUA_ML_DATA_ROOT"],
                "required_artifacts": ["runbook.md"],
                "expected_artifacts": ["manifest.json"],
                "validation_command": ".\\wave_1.ps1",
                "execute_command": ".\\wave_1.ps1 -Execute",
                "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
                "safe_commands": ["validate"],
                "safe_command_fingerprints": fingerprints(["validate"]),
                "blockers": [],
                "claim_boundary": "Governed acquisition only.",
                "next_action": "Validate launcher.",
                "resolution_contract": [
                    "Use an external TAMANDUA_ML_DATA_ROOT outside the repository.",
                    "Publish docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json only after no unresolved labels.",
                ],
            },
            {
                "claim_id": "ml-ml1_train_candidate_and_model_card",
                "package_id": "ml1_train_candidate_and_model_card",
                "wave": 2,
                "parallel_group": "model-quality",
                "owner_role": "ml-training",
                "claim_status": "blocked_artifact",
                "evidence_status": "blocked_artifact",
                "evidence_usable_for_goal": False,
                "dependencies": ["ml_data_governed_acquisition"],
                "required_env": ["TAMANDUA_ML_DATA_ROOT"],
                "required_artifacts": ["dataset-manifest.json"],
                "expected_artifacts": ["ml1.json"],
                "validation_command": None,
                "execute_command": None,
                "execute_guard_env": None,
                "safe_commands": ["train"],
                "safe_command_fingerprints": fingerprints(["train"]),
                "blockers": ["missing_required_artifact:dataset-manifest.json"],
                "claim_boundary": "Standalone quality only.",
                "next_action": "Wait for manifest.",
                "resolution_contract": [
                    "Produce canonical malware_smell.onnx with recorded lowercase SHA-256 before downstream parity.",
                ],
            },
        ],
        "recommended_batches": [
            {
                "batch_id": "ml-validation-only-ready",
                "claim_ids": ["ml-ml_data_governed_acquisition"],
                "mode": "validation_only",
                "claim_boundary": "Runs validation-only checks only.",
            },
            {
                "batch_id": "ml-blocked-followups",
                "claim_ids": ["ml-ml1_train_candidate_and_model_card"],
                "mode": "dependency_followup",
                "claim_boundary": "Collect missing inputs.",
            },
        ],
    }

    monkeypatch.setattr(bundle, "validate_contract", lambda *args: "jsonschema+built-in")
    monkeypatch.setattr(bundle, "load_json", lambda path: dispatch)
    output_dir.mkdir()
    stale_handoff = output_dir / "ml-stale-claim.md"
    stale_handoff.write_text("old claim", encoding="utf-8")

    manifest = bundle.build_bundle(report_id="test", dispatch_path=dispatch_path, output_dir=output_dir)

    assert not stale_handoff.exists()
    assert manifest["summary"]["total_claim_files"] == 2
    assert manifest["summary"]["ready_validation_only"] == 1
    assert manifest["summary"]["blocked"] == 1
    assert manifest["summary"]["evidence_usable_for_goal"] == 0
    assert manifest["summary"]["blocked_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    source_summary = manifest["source"]["source_work_packages_summary"]
    assert source_summary["parallel_work_packages_validated"] is True
    assert source_summary["source_claim_count"] == 2
    assert source_summary["validation_only_batch_claims"] == 1
    assert source_summary["blocked_followup_batch_claims"] == 1
    assert source_summary["evidence_usable_for_goal"] == 0
    assert source_summary["blocked_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert source_summary["by_status"] == {"ready_validation_only": 1, "blocked_artifact": 1}
    assert (output_dir / "README.md").exists()
    for item in manifest["claim_files"]:
        assert item["evidence_usable_for_goal"] is False
        assert item["evidence_status"] in {"validation_only_not_evidence", "blocked_artifact"}
        assert item["safe_command_fingerprints"]
        assert (ROOT / item["path"]).exists() or (tmp_path / item["path"]).exists() or Path(item["path"]).exists()
        content = Path(item["path"]).read_text(encoding="utf-8")
        for fingerprint in item["safe_command_fingerprints"]:
            assert fingerprint["command_sha256"] in content
        if item["package_id"] == "ml_data_governed_acquisition":
            assert "ml-prod-candidate-v1-dataset-manifest.json" in content
