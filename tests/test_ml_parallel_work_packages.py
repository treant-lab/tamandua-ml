from __future__ import annotations

import hashlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_parallel_work_packages as packages  # noqa: E402


def fingerprints(commands: list[str]) -> list[dict[str, object]]:
    return [
        {"index": index, "command_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest()}
        for index, command in enumerate(commands)
    ]


def master_handoff() -> dict:
    return {
        "summary": {
            "goal_complete": False,
            "completion_state": "partial_evidence",
            "wave1_goal_snapshot_anchor_check_passed": True,
            "goal_missing_requirements": 9,
            "goal_required_evidence_total": 16,
            "goal_present_required_evidence": 7,
            "goal_usable_required_evidence": 1,
            "goal_missing_required_evidence": 9,
            "goal_unusable_present_required_evidence": 6,
            "next_unproven_requirement_id": "wave1_governed_acquisition",
            "next_unproven_requirement_phase": "01-wave1-manifest-publication",
            "next_unproven_execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            "missing_requirement_ids": ["wave1_governed_acquisition"],
            "evidence_status_summary": {"usable": 1},
        },
        "goal_completion_audit": {
            "evidence_status_summary": {"usable": 1},
            "next_unproven_requirement": {"id": "wave1_governed_acquisition"},
        },
    }


def test_build_report_splits_ready_and_blocked_claims(tmp_path: Path, monkeypatch) -> None:
    plan_path = tmp_path / "plan.json"
    status_path = tmp_path / "status.json"
    master_path = tmp_path / "20260604T-ml-execution-master-handoff.json"
    plan_path.write_text("{}", encoding="utf-8")
    status_path.write_text("{}", encoding="utf-8")
    master_path.write_text("{}", encoding="utf-8")

    plan = {
        "packages": [
            {
                "package_id": "ml_data_governed_acquisition",
                "wave": 1,
                "parallel_group": "dataset",
                "owner_role": "ml-data",
                "status": "ready",
                "dependencies": [],
                "required_env": ["TAMANDUA_ML_DATA_ROOT"],
                "required_artifacts": ["runbook.md"],
                "expected_artifacts": ["manifest.json"],
                "safe_commands": ["validate"],
                "safe_command_fingerprints": fingerprints(["validate"]),
                "claim_boundary": "Governed acquisition only.",
                "next_action": "Validate launcher.",
            },
            {
                "package_id": "ml1_train_candidate_and_model_card",
                "wave": 2,
                "parallel_group": "model-quality",
                "owner_role": "ml-training",
                "status": "blocked_dependency",
                "dependencies": ["ml_data_governed_acquisition"],
                "required_env": ["TAMANDUA_ML_DATA_ROOT"],
                "required_artifacts": ["dataset-manifest.json"],
                "expected_artifacts": ["ml1.json"],
                "safe_commands": ["train"],
                "safe_command_fingerprints": fingerprints(["train"]),
                "claim_boundary": "Standalone quality only.",
                "next_action": "Wait for manifest.",
            },
        ]
    }
    status = {
        "packages": [
            {
                "package_id": "ml_data_governed_acquisition",
                "evidence_state": "ready_validation_only",
                "blockers": [],
            },
            {
                "package_id": "ml1_train_candidate_and_model_card",
                "evidence_state": "blocked_missing_artifact",
                "blockers": ["missing_required_artifact:dataset-manifest.json"],
            },
        ],
        "next_actions": [
            {
                "action_type": "launch_package",
                "package_id": "ml_data_governed_acquisition",
                "validation_command": ".\\wave_1.ps1",
                "execute_command": ".\\wave_1.ps1 -Execute",
                "execute_guard_env": "TAMANDUA_ALLOW_ML_REAL_ACQUISITION",
            }
        ],
    }

    def fake_validate_ref(path: Path, *args):
        if path == plan_path:
            return "jsonschema+built-in", plan
        if path == status_path:
            return "jsonschema+built-in", status
        return "jsonschema+built-in", master_handoff()

    monkeypatch.setattr(packages, "validate_ref", fake_validate_ref)

    report = packages.build_report(
        report_id="test",
        plan_path=plan_path,
        status_path=status_path,
        master_handoff_path=master_path,
    )

    assert report["summary"]["total_claims"] == 2
    assert report["summary"]["ready_validation_only"] == 1
    assert report["summary"]["blocked"] == 1
    assert report["summary"]["evidence_usable_for_goal"] == 0
    assert report["summary"]["blocked_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert report["claims"][0]["claim_status"] == "ready_validation_only"
    assert report["claims"][0]["safe_command_fingerprints"] == fingerprints(["validate"])
    assert report["claims"][0]["evidence_state"] == "ready_validation_only"
    assert report["claims"][0]["evidence_status"] == "validation_only_not_evidence"
    assert report["claims"][0]["evidence_usable_for_goal"] is False
    assert "TAMANDUA_ML_DATA_ROOT" in " ".join(report["claims"][0]["resolution_contract"])
    assert "ml-prod-candidate-v1-dataset-manifest.json" in " ".join(report["claims"][0]["resolution_contract"])
    assert report["claims"][1]["claim_status"] == "blocked_artifact"
    assert report["claims"][1]["evidence_state"] == "blocked_missing_artifact"
    assert report["claims"][1]["evidence_status"] == "blocked_artifact"
    assert report["claims"][1]["evidence_usable_for_goal"] is False
    assert "malware_smell.onnx" in " ".join(report["claims"][1]["resolution_contract"])
    assert report["recommended_batches"][0]["claim_ids"] == ["ml-ml_data_governed_acquisition"]
    source_summary = report["source"]["source_status_summary"]
    assert source_summary["execution_plan_validated"] is True
    assert source_summary["execution_status_validated"] is True
    assert source_summary["master_handoff_validated"] is True
    assert source_summary["plan_packages"] == 2
    assert source_summary["status_packages"] == 2
    assert source_summary["status_package_ids_match_plan"] is True
    assert source_summary["claim_count"] == 2
    assert source_summary["ready_validation_only"] == 1
    assert source_summary["blocked_artifact"] == 1
    assert source_summary["evidence_usable_for_goal"] == 0
    assert source_summary["blocked_by_category"] == {"dependency": 0, "artifact": 1, "env": 0, "other": 0}
    assert source_summary["validation_only_batch_claims"] == 1
    assert source_summary["blocked_followup_batch_claims"] == 1
    assert source_summary["goal_complete"] is False
    assert source_summary["goal_snapshot_anchor_check_passed"] is True
    assert source_summary["next_unproven_requirement_id"] == "wave1_governed_acquisition"
    assert source_summary["by_status"] == {"ready_validation_only": 1, "blocked_artifact": 1}


def test_evidence_exists_claims_are_not_goal_proof(tmp_path: Path, monkeypatch) -> None:
    plan_path = tmp_path / "plan.json"
    status_path = tmp_path / "status.json"
    master_path = tmp_path / "20260604T-ml-execution-master-handoff.json"
    plan_path.write_text("{}", encoding="utf-8")
    status_path.write_text("{}", encoding="utf-8")
    master_path.write_text("{}", encoding="utf-8")
    plan = {
        "packages": [
            {
                "package_id": "ml_vx_inventory_holdout",
                "wave": 1,
                "parallel_group": "holdout",
                "owner_role": "ml-data",
                "status": "evidence_exists",
                "dependencies": [],
                "required_env": ["TAMANDUA_ML_DATA_ROOT"],
                "required_artifacts": ["acquire_vx_underground.py"],
                "expected_artifacts": ["ml-vx-inthewild-inventory.json"],
                "safe_commands": ["validate inventory"],
                "safe_command_fingerprints": fingerprints(["validate inventory"]),
                "claim_boundary": (
                    "Inventory metadata only; does not download, extract, execute, classify, "
                    "or train on VX samples, and VX samples are not included in "
                    "train/validation/test splits by default."
                ),
                "next_action": "Review holdout metadata.",
            }
        ]
    }
    status = {
        "packages": [
            {
                "package_id": "ml_vx_inventory_holdout",
                "evidence_state": "evidence_exists",
                "blockers": [],
            }
        ],
        "next_actions": [],
    }
    def fake_validate_ref(path: Path, *args):
        if path == plan_path:
            return "jsonschema+built-in", plan
        if path == status_path:
            return "jsonschema+built-in", status
        return "jsonschema+built-in", master_handoff()

    monkeypatch.setattr(packages, "validate_ref", fake_validate_ref)

    report = packages.build_report(
        report_id="test",
        plan_path=plan_path,
        status_path=status_path,
        master_handoff_path=master_path,
    )

    assert report["claims"][0]["claim_status"] == "evidence_exists"
    assert report["claims"][0]["evidence_status"] == "metadata_only"
    assert report["claims"][0]["evidence_usable_for_goal"] is False
    resolution_contract = " ".join(report["claims"][0]["resolution_contract"])
    assert "holdout_candidate" in resolution_contract
    assert "TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset" in resolution_contract
    assert "train/validation/test" in resolution_contract
    assert report["source"]["source_status_summary"]["evidence_usable_for_goal"] == 0
    assert report["source"]["source_status_summary"]["goal_complete"] is False
