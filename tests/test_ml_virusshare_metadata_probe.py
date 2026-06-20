from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "apps" / "tamandua_ml" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import ml_virusshare_metadata_probe as probe  # noqa: E402


class FakeResponse:
    def __init__(self, status_code: int, text: str, content_type: str = "text/plain") -> None:
        self.status_code = status_code
        self.text = text
        self.headers = {"Content-Type": content_type}


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[dict] = []

    def get(self, url: str, timeout: int) -> FakeResponse:
        self.calls.append({"url": url, "timeout": timeout})
        return self.response


def test_parse_hashlist_ignores_comments_and_invalid_lines() -> None:
    parsed = probe.parse_hashlist("# comment\n" + "a" * 32 + "\ninvalid\n" + "B" * 32)

    assert parsed == ["a" * 32, "b" * 32]


def test_build_report_defaults_to_no_contact_plan(monkeypatch) -> None:
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_METADATA_PROBE", raising=False)

    report = probe.build_report(report_id="test", archive="00400", live_probe=False, timeout=3)

    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["metadata_api_contacted"] is False
    assert report["source_status_summary"]["ready_for_live_metadata_probe"] is True
    assert report["source_status_summary"]["ready_for_wave1_virusshare_hashlist"] is False


def test_build_report_blocks_live_probe_without_guard(monkeypatch) -> None:
    monkeypatch.delenv("TAMANDUA_ALLOW_ML_METADATA_PROBE", raising=False)

    report = probe.build_report(report_id="test", archive="00400", live_probe=True, timeout=3)

    assert report["source_status_summary"]["passed"] is False
    assert report["source_status_summary"]["metadata_api_contacted"] is False


def test_build_report_accepts_live_hashlist(monkeypatch) -> None:
    monkeypatch.setenv("TAMANDUA_ALLOW_ML_METADATA_PROBE", "1")
    fake_session = FakeSession(FakeResponse(200, "a" * 32 + "\n" + "b" * 32 + "\n"))

    report = probe.build_report(
        report_id="test",
        archive="00400",
        live_probe=True,
        timeout=3,
        session_factory=lambda: fake_session,
    )

    assert fake_session.calls == [{"url": probe.hashlist_url("00400"), "timeout": 3}]
    assert report["source_status_summary"]["passed"] is True
    assert report["source_status_summary"]["metadata_api_status_code"] == 200
    assert report["source_status_summary"]["hash_count"] == 2
    assert report["source_status_summary"]["downloads_samples"] is False
    assert report["source_status_summary"]["uses_file_download_api"] is False
    assert report["source_status_summary"]["ready_for_wave1_virusshare_hashlist"] is True


def test_build_report_records_404_as_blocker(monkeypatch) -> None:
    monkeypatch.setenv("TAMANDUA_ALLOW_ML_METADATA_PROBE", "1")
    fake_session = FakeSession(FakeResponse(404, ""))

    report = probe.build_report(
        report_id="test",
        archive="99999",
        live_probe=True,
        timeout=3,
        session_factory=lambda: fake_session,
    )

    assert report["source_status_summary"]["passed"] is False
    assert report["source_status_summary"]["metadata_api_status_code"] == 404
    assert report["source_status_summary"]["ready_for_wave1_virusshare_hashlist"] is False
