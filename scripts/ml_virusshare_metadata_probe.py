#!/usr/bin/env python3
"""Metadata-only VirusShare hashlist probe for Wave 1 fallback.

This probe checks whether a VirusShare archive hash list is reachable before a
guarded Wave 1 fallback run. It does not call the VirusShare file download API,
does not require the API key, and does not download malware samples. Live
network contact is opt-in and requires both ``--live-probe`` and
``TAMANDUA_ALLOW_ML_METADATA_PROBE=1``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import requests
except ImportError:  # pragma: no cover - CLI environment only.
    requests = None  # type: ignore[assignment]


from ml_repo_root import resolve_root

ROOT = resolve_root(__file__)
METADATA_PROBE_GUARD_ENV = "TAMANDUA_ALLOW_ML_METADATA_PROBE"
VIRUSSHARE_HASHLIST_BASE = "https://virusshare.com/hashfiles"
DEFAULT_ARCHIVE = "00400"
DEFAULT_OUTPUT = ROOT / "docs/benchmarks/runs/20260618T-ml-virusshare-metadata-probe.json"
DEFAULT_MARKDOWN = ROOT / "docs/benchmarks/runs/20260618T-ml-virusshare-metadata-probe.md"
_MD5_RE = re.compile(r"^[a-fA-F0-9]{32}$")


def hashlist_url(archive: str) -> str:
    return f"{VIRUSSHARE_HASHLIST_BASE}/VirusShare_{archive}.md5"


def _make_session() -> Any:
    if requests is None:
        raise RuntimeError("requests is required for --live-probe")
    return requests.Session()


def parse_hashlist(text: str) -> list[str]:
    hashes: list[str] = []
    for line in text.splitlines():
        candidate = line.strip().lower()
        if candidate and not candidate.startswith("#") and _MD5_RE.fullmatch(candidate):
            hashes.append(candidate)
    return hashes


def run_live_metadata_probe(*, archive: str, timeout: int, session_factory: Callable[[], Any] = _make_session) -> dict[str, Any]:
    session = session_factory()
    url = hashlist_url(archive)
    response = session.get(url, timeout=timeout)
    status_code = int(getattr(response, "status_code", 0))
    content_type = str(getattr(response, "headers", {}).get("Content-Type", ""))
    hashes = parse_hashlist(getattr(response, "text", "")) if status_code == 200 else []
    return {
        "contacted": True,
        "method": "GET",
        "url": url,
        "archive": archive,
        "downloads_samples": False,
        "uses_file_download_api": False,
        "status_code": status_code,
        "content_type": content_type,
        "hash_count": len(hashes),
        "first_hashes_redacted_prefix": [value[:8] for value in hashes[:3]],
    }


def build_report(
    *,
    report_id: str,
    archive: str,
    live_probe: bool,
    timeout: int,
    session_factory: Callable[[], Any] = _make_session,
) -> dict[str, Any]:
    guard_enabled = os.environ.get(METADATA_PROBE_GUARD_ENV) == "1"
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "detail": detail})

    add_check("archive_format_valid", bool(re.fullmatch(r"\d{5}", archive)), archive)
    add_check(
        "live_probe_guard_matches_mode",
        guard_enabled if live_probe else not guard_enabled,
        json.dumps({"live_probe": live_probe, "guard_env": METADATA_PROBE_GUARD_ENV, "guard_enabled": guard_enabled}, sort_keys=True),
    )

    live_result: dict[str, Any] = {
        "contacted": False,
        "archive": archive,
        "downloads_samples": False,
        "uses_file_download_api": False,
        "status_code": None,
        "hash_count": 0,
    }
    if live_probe and guard_enabled:
        try:
            live_result = run_live_metadata_probe(
                archive=archive,
                timeout=timeout,
                session_factory=session_factory,
            )
            add_check("hashlist_status_ok", live_result["status_code"] == 200, f"status_code={live_result['status_code']}")
            add_check("hashlist_contains_hashes", int(live_result["hash_count"]) > 0, f"hash_count={live_result['hash_count']}")
        except Exception as exc:  # noqa: BLE001
            live_result = {
                "contacted": True,
                "archive": archive,
                "downloads_samples": False,
                "uses_file_download_api": False,
                "status_code": None,
                "hash_count": 0,
                "error": str(exc),
            }
            add_check("hashlist_request_completed", False, str(exc))
    else:
        add_check(
            "hashlist_not_contacted_without_explicit_guard",
            not live_probe or not guard_enabled,
            "live VirusShare hashlist contact requires --live-probe and TAMANDUA_ALLOW_ML_METADATA_PROBE=1",
        )

    passed = all(bool(check["passed"]) for check in checks)
    ready_for_live_metadata_probe = bool(re.fullmatch(r"\d{5}", archive)) and not live_probe and not guard_enabled and passed
    ready_for_wave1_virusshare_hashlist = (
        bool(re.fullmatch(r"\d{5}", archive))
        and live_probe
        and guard_enabled
        and live_result.get("status_code") == 200
        and int(live_result.get("hash_count") or 0) > 0
    )
    return {
        "api_version": "tamandua.io/ml-virusshare-metadata-probe/v1",
        "kind": "MLVirusShareMetadataProbe",
        "metadata": {
            "report_id": report_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "created_by": "tamandua-ml-virusshare-metadata-probe",
            "claim_boundary": (
                "Metadata-only VirusShare hashlist probe. It may fetch public archive hash lists only when "
                "explicitly guarded, but it never calls the file download API, downloads samples, publishes "
                "manifests, trains models, runs inference, or benchmarks."
            ),
        },
        "configuration": {
            "archive": archive,
            "hashlist_url": hashlist_url(archive),
            "metadata_probe_guard_env": METADATA_PROBE_GUARD_ENV,
            "metadata_probe_guard_enabled": guard_enabled,
            "live_probe_requested": live_probe,
            "timeout_seconds": timeout,
        },
        "live_result": live_result,
        "source_status_summary": {
            "passed": passed,
            "ready_for_live_metadata_probe": ready_for_live_metadata_probe,
            "ready_for_wave1_virusshare_hashlist": ready_for_wave1_virusshare_hashlist,
            "live_probe_requested": live_probe,
            "live_probe_guard_enabled": guard_enabled,
            "metadata_api_contacted": bool(live_result.get("contacted")),
            "metadata_api_status_code": live_result.get("status_code"),
            "hash_count": int(live_result.get("hash_count") or 0),
            "downloads_samples": False,
            "uses_file_download_api": False,
            "check_count": len(checks),
            "passed_checks": sum(1 for check in checks if check["passed"]),
            "failed_checks": sum(1 for check in checks if not check["passed"]),
        },
        "checks": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["source_status_summary"]
    lines = [
        "# ML VirusShare Metadata Probe",
        "",
        f"Report: `{report['metadata']['report_id']}`",
        f"Passed: `{summary['passed']}`",
        f"Ready for live metadata probe: `{summary['ready_for_live_metadata_probe']}`",
        f"Ready for Wave 1 VirusShare hashlist: `{summary['ready_for_wave1_virusshare_hashlist']}`",
        f"Live API contacted: `{summary['metadata_api_contacted']}`",
        f"Status code: `{summary['metadata_api_status_code']}`",
        f"Hash count: `{summary['hash_count']}`",
        "",
        "## Boundary",
        "",
        report["metadata"]["claim_boundary"],
        "",
        "## Checks",
        "",
    ]
    for check in report["checks"]:
        lines.append(f"- `{check['name']}`: `{check['passed']}` - {check['detail']}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=DEFAULT_ARCHIVE)
    parser.add_argument("--live-probe", action="store_true", help="Fetch the public VirusShare archive hashlist.")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--report-id", default="20260618T_ml_virusshare_metadata_probe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report(report_id=args.report_id, archive=args.archive, live_probe=args.live_probe, timeout=args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    status = "passed" if report["source_status_summary"]["passed"] else "blocked"
    print(f"ml_virusshare_metadata_probe={status} json={args.output}")
    return 0 if report["source_status_summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
