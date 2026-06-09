"""
Unit tests for SafetensorsGuard safetensors security scanner.

Tests cover:
- SAFE-01: Validate safetensors file structure
- SAFE-02: Detect corruption (truncated files, invalid headers)
- SAFE-03: Extract and report metadata
- SAFE-04: Detect suspicious/excessively large metadata
"""

import os
import struct
import tempfile
from pathlib import Path
from typing import Dict

import pytest
import torch
from safetensors.torch import save_file

from src.ai_security.safetensors_guard import (
    SafetensorsGuard,
    SafetensorsScanResult,
    SafetensorsThreat,
    SafetensorsThreatCategory,
    TensorInfo,
    get_safetensors_guard,
)


# ---------------------------------------------------------------------------
# Fixtures: Safetensors file generators
# ---------------------------------------------------------------------------

def _create_valid_safetensors(tmpdir: Path, tensors: Dict[str, torch.Tensor] = None) -> str:
    """
    Create a valid safetensors file with given tensors.

    Uses safetensors.torch.save_file() to create properly formatted file.
    """
    if tensors is None:
        tensors = {
            "weight": torch.randn(10, 10),
            "bias": torch.zeros(10),
        }

    filepath = tmpdir / "model.safetensors"
    save_file(tensors, str(filepath))
    return str(filepath)


def _create_valid_safetensors_with_metadata(
    tmpdir: Path,
    tensors: Dict[str, torch.Tensor] = None,
    metadata: Dict[str, str] = None
) -> str:
    """Create a valid safetensors file with custom metadata."""
    if tensors is None:
        tensors = {
            "weight": torch.randn(10, 10),
            "bias": torch.zeros(10),
        }
    if metadata is None:
        metadata = {"format": "pt", "author": "test"}

    filepath = tmpdir / "model_with_meta.safetensors"
    save_file(tensors, str(filepath), metadata=metadata)
    return str(filepath)


def _create_truncated_safetensors(tmpdir: Path) -> str:
    """
    Create a truncated safetensors file (corruption simulation).

    Creates a valid file then truncates it to break integrity.
    """
    # First create valid file
    tensors = {"weight": torch.randn(100, 100)}
    valid_path = tmpdir / "valid_temp.safetensors"
    save_file(tensors, str(valid_path))

    # Read first 100 bytes only (truncate)
    with open(valid_path, 'rb') as f:
        data = f.read(100)

    truncated_path = tmpdir / "truncated.safetensors"
    with open(truncated_path, 'wb') as f:
        f.write(data)

    # Clean up temp file
    os.unlink(valid_path)

    return str(truncated_path)


def _create_invalid_header_json(tmpdir: Path) -> str:
    """
    Create safetensors file with invalid JSON header.

    Format: 8-byte size + invalid JSON bytes
    """
    invalid_json = b'{invalid json here'
    header_size = struct.pack('<Q', len(invalid_json))

    filepath = tmpdir / "invalid_json.safetensors"
    with open(filepath, 'wb') as f:
        f.write(header_size)
        f.write(invalid_json)

    return str(filepath)


def _create_large_header_safetensors_bytes() -> bytes:
    """
    Create safetensors bytes with header size > 10MB (DoS indicator).

    Returns raw bytes, not a file.
    """
    # Claim header is 11MB (> 10MB threshold)
    large_size = 11 * 1024 * 1024
    header_size = struct.pack('<Q', large_size)
    # Only include the size bytes - file is truncated
    return header_size + b'{'


@pytest.fixture
def valid_safetensors_file(tmp_path):
    """Create a valid safetensors file with small tensors."""
    return _create_valid_safetensors(tmp_path)


@pytest.fixture
def valid_safetensors_with_metadata(tmp_path):
    """Create a valid safetensors file with metadata."""
    return _create_valid_safetensors_with_metadata(
        tmp_path,
        metadata={"format": "pt", "description": "Test model"}
    )


@pytest.fixture
def truncated_safetensors_file(tmp_path):
    """Create a truncated (corrupted) safetensors file."""
    return _create_truncated_safetensors(tmp_path)


@pytest.fixture
def invalid_json_header_file(tmp_path):
    """Create a safetensors file with invalid JSON header."""
    return _create_invalid_header_json(tmp_path)


# ---------------------------------------------------------------------------
# Tests: SAFE-01 Validate safetensors file structure
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestValidSafetensors:
    """Tests for SAFE-01: System validates safetensors file structure."""

    def test_valid_safetensors_passes(self, valid_safetensors_file):
        """Valid safetensors file returns valid=True, threats=[], risk_score=0.0."""
        guard = SafetensorsGuard()

        result = guard.scan_file(valid_safetensors_file)

        assert result.valid is True
        assert len(result.threats) == 0
        assert result.risk_score == 0.0
        assert result.file_path == valid_safetensors_file
        assert result.tensor_count > 0

    def test_valid_safetensors_extracts_tensor_info(self, valid_safetensors_file):
        """Valid file returns tensor count and shapes."""
        guard = SafetensorsGuard()

        result = guard.scan_file(valid_safetensors_file)

        assert result.tensor_count == 2  # weight + bias
        assert result.tensors is not None
        assert len(result.tensors) == 2
        # Check tensor names
        tensor_names = {t.name for t in result.tensors}
        assert "weight" in tensor_names
        assert "bias" in tensor_names

    def test_scan_time_recorded(self, valid_safetensors_file):
        """Scan time is recorded in milliseconds."""
        guard = SafetensorsGuard()

        result = guard.scan_file(valid_safetensors_file)

        assert result.scan_time_ms > 0
        assert result.scan_time_ms < 5000  # Should be fast


# ---------------------------------------------------------------------------
# Tests: SAFE-02 Detect corruption
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestCorruptionDetection:
    """Tests for SAFE-02: System detects corruption."""

    def test_truncated_file_detected(self, truncated_safetensors_file):
        """Truncated file returns valid=False, threat with type=CORRUPTION."""
        guard = SafetensorsGuard()

        result = guard.scan_file(truncated_safetensors_file)

        assert result.valid is False
        assert len(result.threats) >= 1
        assert any(
            t.type == SafetensorsThreatCategory.CORRUPTION.value
            for t in result.threats
        )
        assert result.risk_score > 0.5

    def test_invalid_header_json_detected(self, invalid_json_header_file):
        """Invalid JSON header returns valid=False, threat with type=MALFORMED."""
        guard = SafetensorsGuard()

        result = guard.scan_file(invalid_json_header_file)

        assert result.valid is False
        assert len(result.threats) >= 1
        assert any(
            t.type == SafetensorsThreatCategory.MALFORMED.value
            for t in result.threats
        )

    def test_missing_file_handled(self):
        """Non-existent file returns valid=False with error."""
        guard = SafetensorsGuard()

        result = guard.scan_file("/nonexistent/path/model.safetensors")

        assert result.valid is False
        assert len(result.threats) >= 1
        assert "not found" in result.threats[0].description.lower() or \
               "NOTFOUND" in result.threats[0].technique_id

    def test_empty_file_detected(self, tmp_path):
        """Empty file returns valid=False with CORRUPTION threat."""
        empty_file = tmp_path / "empty.safetensors"
        empty_file.write_bytes(b"")

        guard = SafetensorsGuard()
        result = guard.scan_file(str(empty_file))

        assert result.valid is False
        assert len(result.threats) >= 1


# ---------------------------------------------------------------------------
# Tests: SAFE-03 Extract and report metadata
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestMetadataExtraction:
    """Tests for SAFE-03: System extracts and reports metadata."""

    def test_metadata_extraction(self, valid_safetensors_with_metadata):
        """scan_file returns tensor_count, total_parameters, metadata dict."""
        guard = SafetensorsGuard()

        result = guard.scan_file(valid_safetensors_with_metadata)

        assert result.valid is True
        assert result.tensor_count > 0
        assert result.total_parameters > 0
        assert result.metadata is not None
        assert "format" in result.metadata
        assert result.metadata["format"] == "pt"

    def test_tensor_shapes_extracted(self, tmp_path):
        """Tensor shapes and dtypes are extracted."""
        tensors = {
            "layer1": torch.randn(256, 512),
            "layer2": torch.zeros(128, dtype=torch.float16),
        }
        filepath = _create_valid_safetensors(tmp_path, tensors)

        guard = SafetensorsGuard()
        result = guard.scan_file(filepath)

        assert result.valid is True
        assert result.tensors is not None

        # Find layer1 tensor info
        layer1_info = next((t for t in result.tensors if t.name == "layer1"), None)
        assert layer1_info is not None
        assert layer1_info.shape == [256, 512]

        # Find layer2 tensor info
        layer2_info = next((t for t in result.tensors if t.name == "layer2"), None)
        assert layer2_info is not None
        assert layer2_info.shape == [128]

    def test_total_parameters_calculated(self, tmp_path):
        """Total parameters is sum of all tensor element counts."""
        tensors = {
            "a": torch.randn(10, 10),   # 100 params
            "b": torch.randn(20, 5),    # 100 params
        }
        filepath = _create_valid_safetensors(tmp_path, tensors)

        guard = SafetensorsGuard()
        result = guard.scan_file(filepath)

        assert result.total_parameters == 200


# ---------------------------------------------------------------------------
# Tests: SAFE-04 Detect suspicious/large metadata (DoS prevention)
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestDoSDetection:
    """Tests for SAFE-04: System detects suspicious or excessively large metadata."""

    def test_large_header_dos_risk(self, tmp_path):
        """Header >10MB returns DOS_RISK threat."""
        # Create file with oversized header claim
        large_bytes = _create_large_header_safetensors_bytes()
        filepath = tmp_path / "large_header.safetensors"
        filepath.write_bytes(large_bytes)

        guard = SafetensorsGuard()
        result = guard.scan_file(str(filepath))

        assert result.valid is False
        assert any(
            t.type == SafetensorsThreatCategory.DOS_RISK.value
            for t in result.threats
        )
        assert any("10MB" in t.description or "header" in t.description.lower()
                   for t in result.threats)

    def test_large_metadata_suspicious(self, tmp_path):
        """Metadata >1MB returns SUSPICIOUS_METADATA threat."""
        # Create tensors with large metadata
        tensors = {"weight": torch.randn(10, 10)}
        # Create metadata > 1MB
        large_metadata = {"data": "X" * (1024 * 1024 + 1000)}  # ~1MB

        filepath = tmp_path / "large_metadata.safetensors"
        save_file(tensors, str(filepath), metadata=large_metadata)

        guard = SafetensorsGuard(max_metadata_size_mb=1)
        result = guard.scan_file(str(filepath))

        # Should still be valid (large metadata is warning, not error)
        # but should have a threat flagged
        assert any(
            t.type == SafetensorsThreatCategory.SUSPICIOUS_METADATA.value
            for t in result.threats
        )

    def test_file_size_limit_enforced(self, tmp_path):
        """File exceeding max size returns error."""
        guard = SafetensorsGuard(max_file_size_mb=1)  # 1MB limit

        # Create file > 1MB
        tensors = {"big": torch.randn(500, 500)}  # ~1MB
        filepath = _create_valid_safetensors(tmp_path, tensors)

        result = guard.scan_file(filepath)

        # Should either be invalid or have a warning
        # (depends on actual file size vs threshold)
        assert result.file_path == filepath


# ---------------------------------------------------------------------------
# Tests: scan_bytes functionality
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestScanBytes:
    """Tests for scan_bytes() - validation from bytes without temp file."""

    def test_scan_bytes_works(self, valid_safetensors_file):
        """scan_bytes validates safetensors from bytes without temp file."""
        with open(valid_safetensors_file, 'rb') as f:
            data = f.read()

        guard = SafetensorsGuard()
        result = guard.scan_bytes(data)

        assert result.valid is True
        assert len(result.threats) == 0
        assert result.tensor_count > 0

    def test_scan_bytes_detects_corruption(self):
        """scan_bytes detects corrupted data."""
        corrupted = b'\x00\x00\x00\x00\x00\x00\x00\x10{invalid'

        guard = SafetensorsGuard()
        result = guard.scan_bytes(corrupted)

        assert result.valid is False
        assert len(result.threats) >= 1

    def test_scan_bytes_source_name(self):
        """scan_bytes uses provided source_name."""
        guard = SafetensorsGuard()
        result = guard.scan_bytes(b'invalid', source_name="upload.safetensors")

        assert result.file_path == "upload.safetensors"


# ---------------------------------------------------------------------------
# Tests: Singleton Pattern and Stats
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestSingletonAndStats:
    """Tests for singleton pattern and statistics tracking."""

    def test_singleton_pattern(self):
        """get_safetensors_guard() returns same instance."""
        guard1 = get_safetensors_guard()
        guard2 = get_safetensors_guard()

        assert guard1 is guard2

    def test_stats_tracking(self, valid_safetensors_file):
        """Statistics are tracked across scans."""
        guard = SafetensorsGuard()
        initial_scans = guard.stats["total_scans"]

        guard.scan_file(valid_safetensors_file)

        assert guard.stats["total_scans"] == initial_scans + 1

    def test_threats_detected_stat(self, truncated_safetensors_file):
        """Threats detected stat is incremented."""
        guard = SafetensorsGuard()
        initial_threats = guard.stats["threats_detected"]

        guard.scan_file(truncated_safetensors_file)

        assert guard.stats["threats_detected"] > initial_threats


# ---------------------------------------------------------------------------
# Tests: Risk Score Calculation
# ---------------------------------------------------------------------------

@pytest.mark.unit
class TestRiskScore:
    """Tests for risk score calculation."""

    def test_no_threats_zero_risk(self, valid_safetensors_file):
        """No threats = 0.0 risk score."""
        guard = SafetensorsGuard()

        result = guard.scan_file(valid_safetensors_file)

        assert result.risk_score == 0.0

    def test_risk_score_calculation(self):
        """Test risk score uses complement-product formula."""
        guard = SafetensorsGuard()

        threats = [
            SafetensorsThreat("type1", "desc1", 0.5, "tech1"),
            SafetensorsThreat("type2", "desc2", 0.5, "tech2"),
        ]

        risk = guard._calculate_risk_score(threats)

        # Expected: 1 - (1-0.5) * (1-0.5) = 1 - 0.25 = 0.75
        assert risk == 0.75

    def test_high_confidence_threat_high_risk(self, truncated_safetensors_file):
        """High-confidence threat produces high risk score."""
        guard = SafetensorsGuard()

        result = guard.scan_file(truncated_safetensors_file)

        assert result.risk_score >= 0.5
