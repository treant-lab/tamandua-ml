#!/usr/bin/env python3
"""Build a safe Windows-template ML detection probe report.

The default mode creates deterministic Windows-shaped fixtures and records the
exact command/target metadata needed to run local model inference later. It does
not contact the Windows host, acquire samples, or load PyTorch unless
--run-local-inference is explicitly passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
ML_ROOT = ROOT / "apps" / "tamandua_ml"
DEFAULT_MODEL_DIR = ML_ROOT / "models"
DEFAULT_OUTPUT = ROOT / "docs" / "benchmarks" / "runs" / "20260619T-win-template-ml-probe.json"
DEFAULT_AGENT_ID = os.environ.get(
    "TAMANDUA_WIN_TEMPLATE_AGENT_ID",
    "fa7d2282-e896-4937-aedf-57b0c7454080",
)
DEFAULT_SERVER_HOST = "192.168.12.146"


@dataclass(frozen=True)
class ProbeFixture:
    sample_id: str
    label: str
    fixture_type: str
    file_type: str
    source: str
    bytes_data: bytes


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def deterministic_bytes(seed: bytes, size: int) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < size:
        output.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(output[:size])


def build_minimal_pe_like_fixture(name: bytes, payload: bytes) -> bytes:
    dos = bytearray(b"MZ")
    dos.extend(b"\x90" * 58)
    dos.extend((0x80).to_bytes(4, "little"))
    body = bytearray(b"\x00" * (0x80 - len(dos)))
    body.extend(b"PE\x00\x00")
    body.extend(b"\x4c\x01")  # IMAGE_FILE_MACHINE_I386
    body.extend(b"\x01\x00")  # one section
    body.extend(b"\x00" * 16)
    body.extend(name[:8].ljust(8, b"\x00"))
    body.extend(payload)
    return bytes(dos + body)


def win_template_fixtures() -> list[ProbeFixture]:
    """Return deterministic, non-malware Windows-shaped probe fixtures."""
    return [
        ProbeFixture(
            sample_id="win_template_pe_minimal_benign",
            label="goodware_fixture",
            fixture_type="minimal_pe_like",
            file_type="pe",
            source="synthetic://tamandua/win-template/ml-probe/minimal-pe",
            bytes_data=build_minimal_pe_like_fixture(
                b".text",
                b"Tamandua Windows template benign PE-shaped fixture\n",
            ),
        ),
        ProbeFixture(
            sample_id="win_template_agent_service_config",
            label="goodware_fixture",
            fixture_type="service_config_text",
            file_type="text",
            source="synthetic://tamandua/win-template/ml-probe/service-config",
            bytes_data=(
                b"[service]\n"
                b"name=tamandua-agent\n"
                b"os=windows\n"
                b"template=WIN-TEMPLATE\n"
                b"mode=benign-fixture\n"
            ),
        ),
        ProbeFixture(
            sample_id="win_template_powershell_inventory",
            label="admin_script_fixture",
            fixture_type="powershell_inventory_script",
            file_type="script",
            source="synthetic://tamandua/win-template/ml-probe/powershell-inventory",
            bytes_data=(
                b"Get-CimInstance Win32_OperatingSystem | "
                b"Select-Object Caption,Version,BuildNumber\n"
            ),
        ),
        ProbeFixture(
            sample_id="win_template_seeded_high_entropy_control",
            label="control_fixture",
            fixture_type="seeded_high_entropy",
            file_type="unknown",
            source="synthetic://tamandua/win-template/ml-probe/high-entropy-control",
            bytes_data=deterministic_bytes(b"tamandua-win-template-ml-probe", 4096),
        ),
    ]


def fixture_metadata(fixture: ProbeFixture) -> dict[str, Any]:
    return {
        "sample_id": fixture.sample_id,
        "label": fixture.label,
        "fixture_type": fixture.fixture_type,
        "file_type": fixture.file_type,
        "source": fixture.source,
        "size_bytes": len(fixture.bytes_data),
        "sha256": sha256_bytes(fixture.bytes_data),
    }


def calculate_entropy(data: bytes) -> float:
    sys.path.insert(0, str(ML_ROOT))
    from src.preprocessing.binary_to_image import calculate_entropy as entropy

    return float(entropy(data))


def run_local_inference(model_dir: Path, fixtures: list[ProbeFixture]) -> dict[str, Any]:
    """Run local Malware-SMELL inference if dependencies and model are available."""
    started = time.time()
    sys.path.insert(0, str(ML_ROOT))
    try:
        from src.models.malware_smell import MalwareSMELLModel
    except Exception as exc:  # pragma: no cover - environment dependent
        return {
            "status": "failed",
            "reason": "model_import_failed",
            "error": str(exc),
            "predictions": [],
        }

    try:
        model = MalwareSMELLModel(model_path=str(model_dir), device="cpu")
        model.load()
        predictions = []
        for fixture in fixtures:
            result = model.predict(
                fixture.bytes_data,
                file_type=fixture.file_type,
                entropy=calculate_entropy(fixture.bytes_data),
            )
            predictions.append(
                {
                    "sample_id": fixture.sample_id,
                    "sha256": sha256_bytes(fixture.bytes_data),
                    "prediction": result.get("prediction"),
                    "confidence": result.get("confidence"),
                    "s_space_distance": result.get("s_space_distance"),
                    "similarity_score": result.get("similarity_score"),
                    "dissimilarity_score": result.get("dissimilarity_score"),
                    "malware_family": result.get("malware_family"),
                    "processing_time_ms": result.get("processing_time_ms"),
                }
            )
    except Exception as exc:  # pragma: no cover - environment dependent
        return {
            "status": "failed",
            "reason": "model_inference_failed",
            "error": str(exc),
            "predictions": [],
        }

    malicious = sum(1 for item in predictions if item.get("prediction") == "malicious")
    benign = sum(1 for item in predictions if item.get("prediction") == "benign")
    return {
        "status": "completed",
        "reason": "local_checkpoint_inference_completed",
        "duration_ms": round((time.time() - started) * 1000, 3),
        "prediction_summary": {
            "total": len(predictions),
            "malicious": malicious,
            "benign": benign,
            "other": len(predictions) - malicious - benign,
        },
        "predictions": predictions,
    }


def safe_fixture_behavior_summary(
    fixtures: list[ProbeFixture],
    inference: dict[str, Any],
) -> dict[str, Any]:
    """Summarize checkpoint behavior on deterministic non-malware fixtures."""
    safe_fixture_ids = [fixture.sample_id for fixture in fixtures]
    predictions = inference.get("predictions") if isinstance(inference.get("predictions"), list) else []
    malicious_predictions = [
        str(item.get("sample_id"))
        for item in predictions
        if str(item.get("prediction")) == "malicious"
    ]
    suspicious_predictions = [
        str(item.get("sample_id"))
        for item in predictions
        if str(item.get("prediction")) == "suspicious"
    ]
    completed = inference.get("status") == "completed"
    return {
        "scope": "safe_synthetic_win_template_fixtures",
        "all_fixtures_declared_non_malware": True,
        "fixture_count": len(fixtures),
        "local_inference_completed": completed,
        "malicious_prediction_count": len(malicious_predictions) if completed else 0,
        "suspicious_prediction_count": len(suspicious_predictions) if completed else 0,
        "false_positive_candidate_sample_ids": malicious_predictions if completed else [],
        "suspicious_candidate_sample_ids": suspicious_predictions if completed else [],
        "safe_fixture_ids": safe_fixture_ids,
        "claim_boundary": (
            "A malicious or suspicious verdict here is model behavior on non-malware synthetic fixtures. "
            "It is a false-positive candidate for investigation, not malware detection evidence."
        ),
        "production_gate_impact": "no_go_for_detection_claims",
    }


def build_probe_report(
    *,
    model_dir: Path,
    agent_id: str,
    server_host: str,
    run_local_model: bool,
) -> dict[str, Any]:
    fixtures = win_template_fixtures()
    inference = (
        run_local_inference(model_dir, fixtures)
        if run_local_model
        else {
            "status": "not_run",
            "reason": "Pass --run-local-inference to load the local checkpoint and score fixtures.",
            "predictions": [],
        }
    )
    behavior_summary = safe_fixture_behavior_summary(fixtures, inference)
    return {
        "api_version": "tamandua.io/ml-win-template-probe/v1",
        "kind": "MLWinTemplateProbe",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "apps/tamandua_ml/scripts/win_template_ml_probe.py",
            "claim_boundary": (
                "Safe Windows-template ML probe. Fixtures are deterministic and non-malware. "
                "Completed local inference may show model behavior on fixtures only; it is not "
                "a production detection benchmark, malware benchmark, or endpoint telemetry claim."
            ),
        },
        "win_template_target": {
            "hostname": "WIN-TEMPLATE",
            "agent_id": agent_id,
            "server_host": server_host,
            "transport": "local_fixture_probe",
            "endpoint_contacted": False,
            "requires_live_backend_for_agent_bound_run": True,
        },
        "model": {
            "model_dir": str(model_dir),
            "checkpoint_expected": str(model_dir / "encoder.pt"),
            "checkpoint_present": (model_dir / "encoder.pt").exists(),
            "reference_embeddings_present": (model_dir / "reference_embeddings.npz").exists(),
        },
        "fixtures": [fixture_metadata(fixture) for fixture in fixtures],
        "inference": inference,
        "safe_fixture_behavior_summary": behavior_summary,
        "next_agent_bound_command": (
            "python tools\\detection_validation\\tamandua_detection_validation.py "
            "--execute "
            "--profile tools\\detection_validation\\profiles\\windows_roadmap_p0_existing_sensor_contract.json "
            "--run-id exec-windows-ml-probe-win-template "
            f"--agent-id {agent_id} "
            "--execution-transport tamandua-ctl "
            f"--server-host {server_host} "
            "--benchmark-lane enterprise-eval "
            "--fail-on-gate"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a safe WIN-TEMPLATE ML probe report")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Local Malware-SMELL model directory")
    parser.add_argument("--agent-id", default=DEFAULT_AGENT_ID, help="Healthy WIN-TEMPLATE agent id")
    parser.add_argument("--server-host", default=DEFAULT_SERVER_HOST, help="Tamandua server host for later agent-bound run")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON report path")
    parser.add_argument(
        "--run-local-inference",
        action="store_true",
        help="Load the local checkpoint and run inference on safe deterministic fixtures",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_probe_report(
        model_dir=Path(args.model_dir),
        agent_id=args.agent_id,
        server_host=args.server_host,
        run_local_model=args.run_local_inference,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WIN-TEMPLATE ML probe saved to: {output_path}")
    return 0 if report["inference"]["status"] in {"not_run", "completed"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
