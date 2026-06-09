#!/usr/bin/env python3
"""
Lane ML-4 FastAPI service benchmark runner.

Exercises Tamandua ML service endpoints and emits
`tamandua.io/ml-benchmark-report/v1`.

Use `--dry-run-contract` to validate report shape without contacting a service.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    requests = None


@dataclass(frozen=True)
class ApiSample:
    sample_id: str
    label: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class EndpointResult:
    name: str
    method: str
    path: str
    status_code: int | None
    latency_ms: float | None
    ok: bool
    error: str | None = None


def make_synthetic_sample(sample_id: str, label: str, seed: bytes, size: int = 2048) -> ApiSample:
    data = synthetic_bytes(seed, size)
    return ApiSample(
        sample_id=sample_id,
        label=label,
        payload={
            "sha256": hashlib.sha256(data).hexdigest(),
            "binary_content": base64.b64encode(data).decode("ascii"),
            "file_type": "unknown",
            "entropy": 0.0,
            "metadata": {
                "sample_id": sample_id,
                "label": label,
                "source": "ml4-api-benchmark-synthetic",
            },
        },
    )


def synthetic_bytes(seed: bytes, size: int) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < size:
        output.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(output[:size])


def default_samples(count: int) -> list[ApiSample]:
    samples: list[ApiSample] = []
    for index in range(count):
        label = "malware" if index % 2 else "goodware"
        samples.append(make_synthetic_sample(f"synthetic-{index:04d}", label, f"ml4-{index}".encode()))
    return samples


def run_api_benchmark(base_url: str, api_key: str, samples: list[ApiSample], timeout: int) -> tuple[list[EndpointResult], dict[str, Any]]:
    if requests is None:
        raise RuntimeError("requests is required. Install with: pip install requests")

    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {api_key}"})
    base_url = base_url.rstrip("/")

    endpoint_results: list[EndpointResult] = []
    prediction_payloads: list[dict[str, Any]] = []

    endpoint_results.append(request_json(session, "GET", f"{base_url}/health", "/health", timeout=timeout))
    endpoint_results.append(request_json(session, "GET", f"{base_url}/ready", "/ready", timeout=timeout))

    for sample in samples:
        result, body = request_json(
            session,
            "POST",
            f"{base_url}/predict",
            "/predict",
            json_payload=sample.payload,
            timeout=timeout,
            return_body=True,
        )
        endpoint_results.append(result)
        if body is not None:
            prediction_payloads.append(body)

    batch_payload = {"samples": [sample.payload for sample in samples]}
    result, batch_body = request_json(
        session,
        "POST",
        f"{base_url}/predict/batch",
        "/predict/batch",
        json_payload=batch_payload,
        timeout=timeout,
        return_body=True,
    )
    endpoint_results.append(result)
    if isinstance(batch_body, dict):
        prediction_payloads.extend(batch_body.get("predictions", []))

    metrics = compute_endpoint_metrics(endpoint_results)
    metrics["prediction_responses"] = len(prediction_payloads)
    return endpoint_results, metrics


def request_json(
    session: Any,
    method: str,
    url: str,
    path: str,
    *,
    json_payload: dict[str, Any] | None = None,
    timeout: int,
    return_body: bool = False,
) -> EndpointResult | tuple[EndpointResult, dict[str, Any] | None]:
    start = time.perf_counter()
    body = None
    try:
        response = session.request(method, url, json=json_payload, timeout=timeout)
        latency_ms = (time.perf_counter() - start) * 1000
        ok = 200 <= response.status_code < 300
        if return_body and response.content:
            body = response.json()
        result = EndpointResult(
            name=f"{method} {path}",
            method=method,
            path=path,
            status_code=response.status_code,
            latency_ms=latency_ms,
            ok=ok,
            error=None if ok else response.text[:300],
        )
    except Exception as exc:
        result = EndpointResult(
            name=f"{method} {path}",
            method=method,
            path=path,
            status_code=None,
            latency_ms=None,
            ok=False,
            error=str(exc),
        )

    if return_body:
        return result, body
    return result


def compute_endpoint_metrics(results: list[EndpointResult]) -> dict[str, Any]:
    latencies = [result.latency_ms for result in results if result.latency_ms is not None]
    successful = sum(1 for result in results if result.ok)
    total = len(results)
    return {
        "endpoint_success_rate": successful / total if total else 0.0,
        "endpoint_successful": successful,
        "endpoint_total": total,
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
        "latency_ms_p99": percentile(latencies, 99),
        "throughput_per_second": 1000.0 / statistics.mean(latencies) if latencies else None,
    }


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values_sorted = sorted(values)
    if len(values_sorted) == 1:
        return float(values_sorted[0])
    index = (len(values_sorted) - 1) * q / 100
    lower = int(index)
    upper = min(lower + 1, len(values_sorted) - 1)
    fraction = index - lower
    return float(values_sorted[lower] * (1 - fraction) + values_sorted[upper] * fraction)


def benchmark_metrics_to_report_metrics(endpoint_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "accuracy": None,
        "precision": None,
        "recall": None,
        "f1": None,
        "false_positive_rate": None,
        "false_negative_rate": None,
        "roc_auc": None,
        "verdict_agreement": None,
        "confidence_delta_p95": None,
        "latency_ms_p50": endpoint_metrics.get("latency_ms_p50"),
        "latency_ms_p95": endpoint_metrics.get("latency_ms_p95"),
        "latency_ms_p99": endpoint_metrics.get("latency_ms_p99"),
        "throughput_per_second": endpoint_metrics.get("throughput_per_second"),
        "memory_mb_peak": None,
        "ml_contribution": {
            "ml_only": 0,
            "ml_assisted": 0,
            "deterministic_only": 0,
            "missed": 0,
        },
    }


def build_report(
    *,
    report_id: str,
    git_commit: str,
    command: str,
    base_url: str,
    sample_count: int,
    endpoint_results: list[EndpointResult],
    endpoint_metrics: dict[str, Any],
    status: str,
    checks: list[dict[str, str]],
    claim_boundary: str,
) -> dict[str, Any]:
    return {
        "api_version": "tamandua.io/ml-benchmark-report/v1",
        "kind": "MLBenchmarkReport",
        "metadata": {
            "report_id": report_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-ml4-api-benchmark",
            "git_commit": git_commit,
            "command": command,
        },
        "lane": "ML-4",
        "subject": {
            "type": "ml_service",
            "name": "tamandua-ml-fastapi",
            "version": "workspace",
            "artifact_hashes": {},
            "input_contract": {
                "name": "tamandua-ml-fastapi-v1",
                "input_name": "binary_content",
                "shape": ["base64-bytes"],
                "preprocessing": "POST /predict accepts base64 binary bytes plus SHA256 metadata.",
                "threshold": None,
            },
        },
        "dataset": {
            "dataset_id": "ml4-api-synthetic-smoke",
            "manifest_ref": "synthetic://tamandua/ml4-api-benchmark",
            "sample_counts": {
                "total": sample_count,
                "malware": sample_count // 2,
                "goodware": sample_count - sample_count // 2,
                "unknown": 0,
            },
        },
        "environment": {
            "os": os.name,
            "python_version": sys.version.split()[0],
            "rust_version": None,
            "onnxruntime_version": None,
            "agent_features": [],
            "base_url": base_url,
            "endpoint_success_rate": endpoint_metrics.get("endpoint_success_rate"),
        },
        "metrics": benchmark_metrics_to_report_metrics(endpoint_metrics),
        "quality_gate": {
            "status": status,
            "checks": checks,
        },
        "claim_boundary": claim_boundary,
        "artifacts": [
            {
                "name": "endpoint_results",
                "path": "inline:endpoint_results",
                "sha256": None,
            }
        ],
    }


def write_report(report: dict[str, Any], output: Path, markdown_output: Path | None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if markdown_output:
        markdown_output.parent.mkdir(parents=True, exist_ok=True)
        markdown_output.write_text(render_markdown(report), encoding="utf-8")


def render_markdown(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# ML-4 FastAPI Service Benchmark",
            "",
            f"Report: `{report['metadata']['report_id']}`",
            f"Status: `{report['quality_gate']['status']}`",
            f"Samples: `{report['dataset']['sample_counts']['total']}`",
            f"Endpoint success rate: `{report['environment'].get('endpoint_success_rate')}`",
            "",
            "## Endpoints",
            "",
            f"- Successful: `{report['environment'].get('endpoint_success_rate')}` success rate",
            f"- Total requests: `{report['quality_gate']['checks'][0].get('details')}`",
            "",
            "## Claim Boundary",
            "",
            report["claim_boundary"],
            "",
        ]
    )


def evaluate_status(endpoint_metrics: dict[str, Any], min_success_rate: float | None) -> tuple[str, list[dict[str, str]]]:
    success_rate = endpoint_metrics.get("endpoint_success_rate", 0.0)
    if min_success_rate is None:
        return "partial", [
            {
                "name": "api_success_threshold",
                "status": "warning",
                "details": "No ML-4 success threshold configured; endpoint metrics are evidence only.",
            }
        ]
    passed = success_rate >= min_success_rate
    return ("pass" if passed else "fail"), [
        {
            "name": "api_success_threshold",
            "status": "pass" if passed else "fail",
            "details": f"endpoint_success_rate={success_rate}; threshold min {min_success_rate}.",
        }
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Lane ML-4 FastAPI service benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--sample-count", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown-output", default=None)
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--git-commit", default="workspace")
    parser.add_argument("--dry-run-contract", action="store_true")
    parser.add_argument("--quality-gate-min-success-rate", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    samples = default_samples(args.sample_count)

    if args.dry_run_contract:
        endpoint_results: list[EndpointResult] = []
        endpoint_metrics = compute_endpoint_metrics(endpoint_results)
        status = "not_run"
        checks = [
            {
                "name": "api_execution",
                "status": "not_run",
                "details": "Dry-run contract mode does not contact the FastAPI service.",
            }
        ]
        claim_boundary = "ML-4 contract dry run only. Does not benchmark service behavior or model quality."
    else:
        api_key = args.api_key or os.environ.get("TAMANDUA_ML_API_KEY")
        if not api_key:
            raise SystemExit("--api-key or TAMANDUA_ML_API_KEY is required unless --dry-run-contract is set")
        endpoint_results, endpoint_metrics = run_api_benchmark(args.base_url, api_key, samples, args.timeout)
        status, checks = evaluate_status(endpoint_metrics, args.quality_gate_min_success_rate)
        checks.insert(
            0,
            {
                "name": "api_execution",
                "status": "pass" if endpoint_results else "fail",
                "details": f"Executed {len(endpoint_results)} endpoint request(s).",
            },
        )
        claim_boundary = "ML-4 FastAPI service benchmark only. Does not prove Rust agent parity or full Tamandua detection impact."

    report = build_report(
        report_id=args.report_id,
        git_commit=args.git_commit,
        command=" ".join(sys.argv),
        base_url=args.base_url,
        sample_count=args.sample_count,
        endpoint_results=endpoint_results,
        endpoint_metrics=endpoint_metrics,
        status=status,
        checks=checks,
        claim_boundary=claim_boundary,
    )
    write_report(report, Path(args.output), Path(args.markdown_output) if args.markdown_output else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
