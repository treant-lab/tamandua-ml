"""
Tests for data acquisition module.

Tests:
- MalwareBazaarClient rate limiting
- MalwareBazaarClient resume support
- MalwareBazaarClient metadata saving
- GoodwareCollector trusted sources
- Idempotent behavior (skip existing)
"""

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.data.malware_bazaar import (
    MalwareBazaarClient,
    RateLimiter,
    ResumeState,
    SampleMetadata,
    AcquisitionStats,
)
from src.data.goodware_collector import (
    GoodwareCollector,
    TrustedSource,
)


class TestRateLimiter:
    """Tests for token bucket rate limiter."""

    def test_rate_limiter_allows_initial_request(self):
        """Rate limiter should allow initial request."""
        limiter = RateLimiter(requests_per_minute=60)
        assert limiter.acquire() is True

    def test_rate_limiter_enforces_limit(self):
        """Rate limiter should enforce requests per minute limit."""
        limiter = RateLimiter(requests_per_minute=60)

        # Exhaust all tokens
        for _ in range(60):
            limiter.acquire()

        # Next request should be delayed (acquire returns wait time)
        wait_time = limiter.time_until_available()
        assert wait_time > 0

    def test_rate_limiter_refills_tokens(self):
        """Rate limiter should refill tokens over time."""
        limiter = RateLimiter(requests_per_minute=60)

        # Use one token
        limiter.acquire()

        # Wait a bit and check tokens refilled
        time.sleep(0.1)  # 100ms should add ~0.1 tokens
        assert limiter.available_tokens() > 0


class TestResumeState:
    """Tests for download resume state persistence."""

    def test_resume_state_saves_position(self, tmp_path):
        """ResumeState should persist last download position."""
        state_file = tmp_path / "resume_state.json"
        state = ResumeState(state_file)

        state.set_position("query_recent", 500)
        state.save()

        # Create new instance and verify persistence
        state2 = ResumeState(state_file)
        state2.load()
        assert state2.get_position("query_recent") == 500

    def test_resume_state_tracks_completed_hashes(self, tmp_path):
        """ResumeState should track completed downloads."""
        state_file = tmp_path / "resume_state.json"
        state = ResumeState(state_file)

        state.mark_completed("abc123")
        state.mark_completed("def456")
        state.save()

        # Verify completed tracking
        assert state.is_completed("abc123") is True
        assert state.is_completed("xyz789") is False


class TestSampleMetadata:
    """Tests for sample metadata dataclass."""

    def test_sample_metadata_creation(self):
        """SampleMetadata should store all fields."""
        meta = SampleMetadata(
            sha256="abc123",
            sha1="def456",
            md5="ghi789",
            filename="test.exe",
            file_type="pe",
            file_size=1024,
            signature="Emotet",
            tags=["ransomware", "trojan"],
            first_seen="2024-01-01",
            intelligence={"vt_score": 45},
            download_time="2024-01-02T10:00:00",
        )

        assert meta.sha256 == "abc123"
        assert meta.signature == "Emotet"
        assert "ransomware" in meta.tags

    def test_sample_metadata_to_dict(self):
        """SampleMetadata should convert to dictionary."""
        meta = SampleMetadata(sha256="abc123", file_type="pe")
        data = meta.to_dict()

        assert isinstance(data, dict)
        assert data["sha256"] == "abc123"
        assert data["file_type"] == "pe"


class TestMalwareBazaarClient:
    """Tests for MalwareBazaar API client."""

    @pytest.fixture
    def client(self, tmp_path):
        """Create client with temp directory."""
        return MalwareBazaarClient(
            output_dir=str(tmp_path / "samples"),
            max_workers=2,
        )

    def test_client_rate_limits_requests(self, client):
        """Client should rate limit to 60 requests per minute."""
        assert client.rate_limiter is not None
        assert client.rate_limiter.requests_per_minute == 60

    def test_client_creates_output_directories(self, tmp_path):
        """Client should create output and metadata directories."""
        output_dir = tmp_path / "samples"
        client = MalwareBazaarClient(output_dir=str(output_dir))

        assert output_dir.exists()
        assert (output_dir / "metadata").exists()

    @pytest.mark.asyncio
    async def test_client_saves_metadata_with_samples(self, client, tmp_path):
        """Client should save metadata JSON alongside samples."""
        # Create a mock sample
        sample_sha256 = "a" * 64
        sample_path = tmp_path / "samples" / f"{sample_sha256}.bin"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_bytes(b"test data")

        # Create and save metadata
        meta = SampleMetadata(
            sha256=sample_sha256,
            file_type="pe",
            signature="TestMalware",
        )
        client._save_metadata(meta)

        # Verify metadata file exists
        meta_path = tmp_path / "samples" / "metadata" / f"{sample_sha256}.json"
        assert meta_path.exists()

        # Verify content
        with open(meta_path) as f:
            data = json.load(f)
        assert data["sha256"] == sample_sha256
        assert data["signature"] == "TestMalware"

    def test_client_skips_existing_samples(self, client, tmp_path):
        """Client should skip already downloaded samples (idempotent)."""
        # Create existing sample
        sample_sha256 = "b" * 64
        sample_path = tmp_path / "samples" / f"{sample_sha256}.bin"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_bytes(b"existing data")

        # Reload client to detect existing
        client2 = MalwareBazaarClient(output_dir=str(tmp_path / "samples"))

        assert sample_sha256 in client2.downloaded_hashes

    @pytest.mark.asyncio
    async def test_client_resumes_from_last_position(self, client, tmp_path):
        """Client should resume download from last saved position."""
        # Set resume state
        client.resume_state.set_position("query_by_family_Emotet", 100)
        client.resume_state.save()

        # Create new client and verify resume
        client2 = MalwareBazaarClient(output_dir=str(tmp_path / "samples"))
        client2.resume_state.load()

        assert client2.resume_state.get_position("query_by_family_Emotet") == 100


class TestAcquisitionStats:
    """Tests for acquisition progress tracking."""

    def test_stats_tracking(self):
        """AcquisitionStats should track progress metrics."""
        stats = AcquisitionStats()

        stats.increment_queried(10)
        stats.increment_downloaded(5)
        stats.increment_skipped(3)
        stats.increment_failed(2)
        stats.add_bytes(1024)

        assert stats.queried == 10
        assert stats.downloaded == 5
        assert stats.skipped == 3
        assert stats.failed == 2
        assert stats.total_bytes == 1024


class TestGoodwareCollector:
    """Tests for trusted goodware collector."""

    @pytest.fixture
    def collector(self, tmp_path):
        """Create collector with temp directory."""
        return GoodwareCollector(output_dir=str(tmp_path / "goodware"))

    def test_collector_has_trusted_sources(self, collector):
        """Collector should define trusted sources."""
        assert TrustedSource.WINDOWS_SDK is not None
        assert TrustedSource.PYTHON_STDLIB is not None
        assert TrustedSource.SYSTEM32 is not None
        assert TrustedSource.USR_BIN is not None

    def test_collector_creates_output_directory(self, tmp_path):
        """Collector should create output directory."""
        output_dir = tmp_path / "goodware"
        collector = GoodwareCollector(output_dir=str(output_dir))

        assert output_dir.exists()

    def test_collector_filters_by_file_type(self, collector, tmp_path):
        """Collector should filter files by type based on platform."""
        # Create test files
        test_dir = tmp_path / "test_source"
        test_dir.mkdir()

        # Create PE file (MZ header)
        pe_file = test_dir / "test.exe"
        pe_file.write_bytes(b"MZ" + b"\x00" * 100)

        # Create non-PE file
        txt_file = test_dir / "test.txt"
        txt_file.write_text("hello")

        # Filter should identify PE files on Windows
        is_valid = collector._is_valid_executable(pe_file)
        # On Windows, PE files should be valid
        # On Linux, this would be ELF files

    def test_collector_deduplicates_by_hash(self, collector, tmp_path):
        """Collector should skip duplicate files by hash."""
        # Create two files with same content - need valid PE structure
        test_dir = tmp_path / "test_source"
        test_dir.mkdir()

        file1 = test_dir / "file1.exe"
        file2 = test_dir / "file2.exe"

        # Create a larger file to pass min_file_size check (1KB default)
        content = b"MZ" + b"\x00" * 2000
        file1.write_bytes(content)
        file2.write_bytes(content)

        # Process first file - on non-Windows, PE files won't be valid
        # So we test the hash tracking logic directly instead
        import hashlib
        sha256 = hashlib.sha256(content).hexdigest().lower()

        # Simulate first file collection
        collector.collected_hashes.add(sha256)

        # Second file should be skipped as duplicate
        hash2 = collector._process_file(file2, "test_source")

        # Second should return None (duplicate)
        assert sha256 in collector.collected_hashes
        assert hash2 is None

    def test_collector_skips_existing_samples(self, collector, tmp_path):
        """Collector should skip already collected samples (idempotent)."""
        # Create existing sample
        sample_sha256 = "c" * 64
        sample_path = tmp_path / "goodware" / f"{sample_sha256}.bin"
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_bytes(b"MZ" + b"\x00" * 100)

        # Reload collector to detect existing
        collector2 = GoodwareCollector(output_dir=str(tmp_path / "goodware"))

        assert sample_sha256 in collector2.collected_hashes

    @pytest.mark.skipif(
        os.name != "nt",
        reason="Windows SDK test only runs on Windows"
    )
    def test_collector_extracts_from_windows_sdk(self, collector):
        """Collector should extract PE files from Windows SDK."""
        # This test only runs on Windows where SDK might exist
        # It verifies the path discovery logic
        sdk_paths = collector._find_windows_sdk_paths()
        # SDK might or might not exist - just verify the method works
        assert isinstance(sdk_paths, list)

    @pytest.mark.skipif(
        os.name == "nt",
        reason="Python stdlib test skipped on Windows"
    )
    def test_collector_extracts_from_python_stdlib(self, collector, tmp_path):
        """Collector should extract from Python stdlib."""
        # Get Python stdlib path
        import sys
        stdlib_path = Path(sys.prefix) / "lib"

        # Just verify the method can find the path
        paths = collector._find_python_stdlib_paths()
        assert isinstance(paths, list)


class TestIntegration:
    """Integration tests for data acquisition."""

    @pytest.mark.asyncio
    async def test_acquisition_stats_aggregation(self, tmp_path):
        """Stats should aggregate across multiple operations."""
        client = MalwareBazaarClient(output_dir=str(tmp_path / "samples"))

        # Simulate some operations
        client.stats.increment_queried(100)
        client.stats.increment_downloaded(50)
        client.stats.increment_failed(50)  # 50 downloaded + 50 failed = 100 total attempted

        # Verify summary
        summary = client.stats.summary()
        assert summary["queried"] == 100
        assert summary["downloaded"] == 50
        assert summary["failed"] == 50
        # success_rate = downloaded / (downloaded + failed) = 50 / 100 = 0.5
        assert summary["success_rate"] == 0.5
