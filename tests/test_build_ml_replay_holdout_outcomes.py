from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "apps" / "tamandua_ml" / "scripts"))
sys.path.insert(0, str(ROOT / "tools" / "detection_validation"))

from build_ml_replay_holdout_outcomes import build_ml5, build_ml6
from validate_ml_contracts import validate_ml5_replay_outcomes, validate_ml6_holdout_prediction_outcomes


class Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def base_args(tmp_path: Path, input_path: Path) -> Args:
    return Args(
        input=str(input_path),
        dataset_id="ml-prod-candidate-v1",
        produced_at="2026-06-06T00:00:00Z",
        model_report_ref="docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json",
        ml_service_report_ref="docs/benchmarks/runs/ml-prod-candidate-v1-ml4-api.json",
        agent_parity_report_ref="docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json",
        pipeline_trace_ref="external://tamandua-lab/ml5/replay.trace",
        training_cutoff="2026-06-01T00:00:00Z",
        holdout_source=[],
        output=str(tmp_path / "out.json"),
    )


def test_build_ml5_replay_outcomes_from_metadata_json(tmp_path: Path) -> None:
    input_path = tmp_path / "ml5-results.json"
    input_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sample_id": "mal-1",
                        "label": "malware",
                        "expected_malicious": True,
                        "deterministic_detected": False,
                        "ml_detected": True,
                        "trace_id": "trace-mal-1",
                    },
                    {
                        "sample_id": "ben-1",
                        "label": "benign",
                        "expected_malicious": False,
                        "deterministic_detected": False,
                        "ml_detected": False,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    artifact = build_ml5(base_args(tmp_path, input_path))

    validate_ml5_replay_outcomes(artifact, tmp_path / "ml5.json")
    assert artifact["raw_samples_in_artifact"] is False
    assert artifact["samples"][0]["trace_id"] == "trace-mal-1"


def test_build_ml6_holdout_outcomes_from_jsonl(tmp_path: Path) -> None:
    input_path = tmp_path / "ml6-results.jsonl"
    rows = [
        {
            "sample_id": "vx-mal-1",
            "label": "malware",
            "expected_malicious": True,
            "source": "vx-inthewild-2026-06",
            "collection_month": "2026-06",
            "predicted_malicious": True,
        },
        {
            "sample_id": "ben-1",
            "label": "benign",
            "expected_malicious": False,
            "source": "goodware-system-2026-06",
            "collection_month": "2026-06",
            "predicted_malicious": False,
        },
    ]
    input_path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    artifact = build_ml6(base_args(tmp_path, input_path))

    validate_ml6_holdout_prediction_outcomes(artifact, tmp_path / "ml6.json")
    by_source = {source["source_id"]: source for source in artifact["holdout_sources"]}
    assert by_source["vx-inthewild-2026-06"]["role"] == "holdout_candidate"
    assert by_source["goodware-system-2026-06"]["role"] == "holdout"


def test_result_templates_build_valid_outcomes(tmp_path: Path) -> None:
    ml5_args = base_args(tmp_path, ROOT / "docs" / "benchmarks" / "runs" / "ml-prod-candidate-v1-ml5-replay-results.template.json")
    ml6_args = base_args(tmp_path, ROOT / "docs" / "benchmarks" / "runs" / "ml-prod-candidate-v1-ml6-holdout-results.template.json")

    ml5 = build_ml5(ml5_args)
    ml6 = build_ml6(ml6_args)

    validate_ml5_replay_outcomes(ml5, tmp_path / "ml5-template-derived.json")
    validate_ml6_holdout_prediction_outcomes(ml6, tmp_path / "ml6-template-derived.json")
    assert ml5["samples"][0]["sample_id"].startswith("template-")
    assert ml6["samples"][0]["source"].startswith("vx-inthewild-template")


def test_build_ml5_rejects_placeholder_sample_id(tmp_path: Path) -> None:
    input_path = tmp_path / "ml5-results.json"
    input_path.write_text(
        json.dumps({"samples": [{"sample_id": "replace-with-malware", "label": "malware", "expected_malicious": True}]}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="placeholder"):
        build_ml5(base_args(tmp_path, input_path))


def test_build_ml6_rejects_missing_model_report_ref(tmp_path: Path) -> None:
    input_path = tmp_path / "ml6-results.json"
    input_path.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "sample_id": "vx-mal-1",
                        "label": "malware",
                        "expected_malicious": True,
                        "source": "vx-inthewild-2026-06",
                        "collection_month": "2026-06",
                    },
                    {
                        "sample_id": "ben-1",
                        "label": "benign",
                        "expected_malicious": False,
                        "source": "goodware-system-2026-06",
                        "collection_month": "2026-06",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    args = base_args(tmp_path, input_path)
    args.model_report_ref = None

    with pytest.raises(ValueError, match="model-report-ref"):
        build_ml6(args)
