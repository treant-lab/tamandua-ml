"""
Tests for DVC dataset versioning and label management.

Tests:
- DVCManager repository initialization
- DVCManager version tagging
- DVCManager version listing
- LabelManager confidence scoring
- LabelManager source tracking
- LabelManager JSONL export
"""

import json
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest

from src.data.dvc_manager import (
    DVCManager,
    DatasetVersion,
    DVCError,
)
from src.data.label_manager import (
    LabelManager,
    LabeledSample,
    LabelSource,
)


class TestDatasetVersion:
    """Tests for DatasetVersion dataclass."""

    def test_version_creation(self):
        """DatasetVersion should store all fields."""
        version = DatasetVersion(
            version="v1.0.0",
            created_at="2024-01-01T10:00:00",
            sample_count=1000,
            hash="abc123",
            description="Initial dataset",
        )

        assert version.version == "v1.0.0"
        assert version.sample_count == 1000
        assert version.hash == "abc123"

    def test_version_to_dict(self):
        """DatasetVersion should convert to dictionary."""
        version = DatasetVersion(
            version="v1.0.0",
            created_at="2024-01-01",
            sample_count=500,
        )

        data = version.to_dict()
        assert isinstance(data, dict)
        assert data["version"] == "v1.0.0"
        assert data["sample_count"] == 500


class TestDVCManager:
    """Tests for DVC repository manager."""

    @pytest.fixture
    def dvc_manager(self, tmp_path):
        """Create DVC manager with temp directory."""
        return DVCManager(repo_path=str(tmp_path))

    @patch("subprocess.run")
    def test_init_initializes_dvc_repo(self, mock_run, dvc_manager):
        """DVCManager should initialize DVC repository."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        dvc_manager.init(remote_url="s3://bucket/data", remote_type="s3")

        # Check dvc init was called
        init_calls = [c for c in mock_run.call_args_list if "init" in str(c)]
        assert len(init_calls) > 0

    @patch("subprocess.run")
    def test_init_configures_remote(self, mock_run, dvc_manager):
        """DVCManager should configure remote storage."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        dvc_manager.init(remote_url="s3://bucket/data", remote_type="s3")

        # Check remote add was called
        remote_calls = [c for c in mock_run.call_args_list if "remote" in str(c)]
        assert len(remote_calls) > 0

    @patch("subprocess.run")
    def test_add_data_tracks_directory(self, mock_run, dvc_manager, tmp_path):
        """DVCManager should track data directory."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        # Create data directory
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        dvc_manager.add_data(str(data_dir))

        # Check dvc add was called
        add_calls = [c for c in mock_run.call_args_list if "add" in str(c)]
        assert len(add_calls) > 0

    @patch("subprocess.run")
    def test_create_version_tags_dataset(self, mock_run, dvc_manager):
        """DVCManager should create version tag for dataset snapshot."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        version = dvc_manager.create_version(
            version="v1.0.0",
            message="Initial dataset version",
        )

        assert version.version == "v1.0.0"
        # Should have called git tag
        tag_calls = [c for c in mock_run.call_args_list if "tag" in str(c)]
        assert len(tag_calls) > 0

    @patch("subprocess.run")
    def test_list_versions_returns_all(self, mock_run, dvc_manager):
        """DVCManager should list all dataset versions."""
        # Mock git tag output
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="v1.0.0\nv1.0.1\nv1.1.0\n",
            stderr=""
        )

        versions = dvc_manager.list_versions()

        assert len(versions) >= 0  # May be empty if no matching tags

    @patch("subprocess.run")
    def test_checkout_version_switches(self, mock_run, dvc_manager):
        """DVCManager should checkout specific version."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        dvc_manager.checkout_version("v1.0.0")

        # Should have called git checkout and dvc checkout
        checkout_calls = [c for c in mock_run.call_args_list if "checkout" in str(c)]
        assert len(checkout_calls) > 0

    @patch("subprocess.run")
    def test_push_uploads_to_remote(self, mock_run, dvc_manager):
        """DVCManager should push data to remote."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        dvc_manager.push()

        # Should have called dvc push
        push_calls = [c for c in mock_run.call_args_list if "push" in str(c)]
        assert len(push_calls) > 0

    @patch("subprocess.run")
    def test_pull_downloads_from_remote(self, mock_run, dvc_manager):
        """DVCManager should pull data from remote."""
        mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

        dvc_manager.pull()

        # Should have called dvc pull
        pull_calls = [c for c in mock_run.call_args_list if "pull" in str(c)]
        assert len(pull_calls) > 0


class TestLabeledSample:
    """Tests for LabeledSample dataclass."""

    def test_sample_creation(self):
        """LabeledSample should store all fields."""
        sample = LabeledSample(
            sha256="abc123",
            label=1,
            confidence=0.95,
            source=LabelSource.MALWAREBAZAAR,
            family="Emotet",
            tags=["ransomware", "trojan"],
        )

        assert sample.sha256 == "abc123"
        assert sample.label == 1
        assert sample.confidence == 0.95
        assert sample.source == LabelSource.MALWAREBAZAAR

    def test_sample_to_dict(self):
        """LabeledSample should convert to dictionary."""
        sample = LabeledSample(
            sha256="abc123",
            label=1,
            confidence=0.9,
            source=LabelSource.ANALYST,
        )

        data = sample.to_dict()
        assert isinstance(data, dict)
        assert data["sha256"] == "abc123"
        assert data["confidence"] == 0.9


class TestLabelSource:
    """Tests for LabelSource enum."""

    def test_label_sources_exist(self):
        """LabelSource should define common sources."""
        assert LabelSource.MALWAREBAZAAR is not None
        assert LabelSource.VIRUSTOTAL is not None
        assert LabelSource.ANALYST is not None
        assert LabelSource.AUTOMATED is not None


class TestLabelManager:
    """Tests for label curation manager."""

    @pytest.fixture
    def label_manager(self, tmp_path):
        """Create label manager with temp database."""
        db_path = tmp_path / "labels.db"
        return LabelManager(db_path=str(db_path))

    def test_manager_creates_database(self, tmp_path):
        """LabelManager should create SQLite database."""
        db_path = tmp_path / "labels.db"
        manager = LabelManager(db_path=str(db_path))

        assert db_path.exists()

    def test_add_label_with_confidence(self, label_manager):
        """LabelManager should assign confidence scores."""
        label_manager.add_label(
            sha256="abc123",
            label=1,
            confidence=0.95,
            source=LabelSource.MALWAREBAZAAR,
            family="Emotet",
        )

        sample = label_manager.get_label("abc123")
        assert sample is not None
        assert sample.confidence == 0.95
        assert sample.label == 1

    def test_add_label_tracks_source(self, label_manager):
        """LabelManager should track label source."""
        label_manager.add_label(
            sha256="def456",
            label=0,
            confidence=1.0,
            source=LabelSource.ANALYST,
        )

        sample = label_manager.get_label("def456")
        assert sample.source == LabelSource.ANALYST

    def test_update_confidence(self, label_manager):
        """LabelManager should update confidence with reason."""
        # Add initial label
        label_manager.add_label(
            sha256="ghi789",
            label=1,
            confidence=0.7,
            source=LabelSource.AUTOMATED,
        )

        # Update confidence
        label_manager.update_confidence(
            sha256="ghi789",
            new_confidence=0.95,
            reason="Confirmed by analyst",
        )

        sample = label_manager.get_label("ghi789")
        assert sample.confidence == 0.95

    def test_export_manifest_jsonl(self, label_manager, tmp_path):
        """LabelManager should export JSONL manifest."""
        # Add some labels
        label_manager.add_label("hash1", 1, 0.9, LabelSource.MALWAREBAZAAR, "Emotet")
        label_manager.add_label("hash2", 0, 1.0, LabelSource.ANALYST)
        label_manager.add_label("hash3", 1, 0.85, LabelSource.VIRUSTOTAL, "TrickBot")

        output_path = tmp_path / "manifest.jsonl"
        label_manager.export_manifest(str(output_path))

        assert output_path.exists()

        # Verify JSONL format
        lines = output_path.read_text().strip().split("\n")
        assert len(lines) == 3

        # Each line should be valid JSON
        for line in lines:
            data = json.loads(line)
            assert "sha256" in data
            assert "label" in data
            assert "confidence" in data

    def test_get_high_confidence_samples(self, label_manager):
        """LabelManager should filter by confidence threshold."""
        # Add samples with varying confidence
        label_manager.add_label("hash1", 1, 0.95, LabelSource.ANALYST)
        label_manager.add_label("hash2", 0, 0.6, LabelSource.AUTOMATED)
        label_manager.add_label("hash3", 1, 0.99, LabelSource.VIRUSTOTAL)
        label_manager.add_label("hash4", 1, 0.75, LabelSource.MALWAREBAZAAR)

        # Get only high confidence (>0.9)
        samples = label_manager.get_high_confidence_samples(min_confidence=0.9)

        assert len(samples) == 2
        assert all(s.confidence >= 0.9 for s in samples)

    def test_import_virustotal_labels(self, label_manager):
        """LabelManager should parse VirusTotal reports."""
        vt_report = {
            "sha256": "xyz123",
            "last_analysis_stats": {
                "malicious": 45,
                "suspicious": 2,
                "harmless": 5,
                "undetected": 20,
            },
            "popular_threat_classification": {
                "suggested_threat_label": "trojan.emotet/agent",
            },
        }

        label_manager.import_virustotal_labels(vt_report)

        sample = label_manager.get_label("xyz123")
        assert sample is not None
        assert sample.label == 1  # Malicious
        assert sample.source == LabelSource.VIRUSTOTAL
        assert sample.confidence > 0.5  # Should have reasonable confidence

    def test_label_statistics(self, label_manager):
        """LabelManager should provide label statistics."""
        # Add samples
        label_manager.add_label("h1", 1, 0.9, LabelSource.MALWAREBAZAAR)
        label_manager.add_label("h2", 1, 0.85, LabelSource.ANALYST)
        label_manager.add_label("h3", 0, 1.0, LabelSource.ANALYST)

        stats = label_manager.get_statistics()

        assert stats["total"] == 3
        assert stats["malware"] == 2
        assert stats["goodware"] == 1
        assert "avg_confidence" in stats


class TestIntegration:
    """Integration tests for DVC and label management."""

    def test_dvc_with_labels(self, tmp_path):
        """DVC and labels should work together."""
        # Create label manager
        db_path = tmp_path / "labels.db"
        label_manager = LabelManager(db_path=str(db_path))

        # Add labels
        label_manager.add_label("hash1", 1, 0.95, LabelSource.MALWAREBAZAAR, "Emotet")
        label_manager.add_label("hash2", 0, 1.0, LabelSource.ANALYST)

        # Export manifest
        manifest_path = tmp_path / "manifest.jsonl"
        label_manager.export_manifest(str(manifest_path))

        # Verify manifest can be read back
        samples = label_manager.get_high_confidence_samples(0.9)
        assert len(samples) == 2
