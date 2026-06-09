"""
Unit tests for ModelScanner CLI orchestration.

Tests cover:
- Format detection by file extension
- Parallel scanning with ThreadPoolExecutor (CLI-07)
- Severity threshold filtering (CLI-08)
- Directory scanning with recursion
"""

import os
import pickle
import tempfile
from pathlib import Path

import pytest

from src.cli.scanner import ModelScanner, ScanResult, EXTENSIONS


# ---------------------------------------------------------------------------
# Fixtures: Test files
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_safe_pkl(temp_dir):
    """Create a safe pickle file."""
    path = temp_dir / "sample_safe.pkl"
    with open(path, 'wb') as f:
        pickle.dump({'data': [1, 2, 3]}, f)
    return path


@pytest.fixture
def sample_malicious_pkl(temp_dir):
    """Create a malicious pickle file (for testing only - creates GLOBAL opcode)."""
    path = temp_dir / "sample_malicious.pkl"
    # Create pickle with dangerous GLOBAL opcode pointing to os.system
    # Protocol 2: PROTO + GLOBAL + EMPTY_TUPLE + REDUCE + STOP
    malicious = b'\x80\x02cos\nsystem\n)R.'
    with open(path, 'wb') as f:
        f.write(malicious)
    return path


# ---------------------------------------------------------------------------
# Tests: Format Detection
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_scan_file_pickle_format(sample_safe_pkl):
    """Test 1: scan_file with .pkl extension returns ScanResult with format='pickle'"""
    scanner = ModelScanner()
    result = scanner.scan_file(sample_safe_pkl)

    assert isinstance(result, ScanResult)
    assert result.format == 'pickle'
    assert result.file_path == sample_safe_pkl


@pytest.mark.unit
def test_scan_file_gguf_format(temp_dir):
    """Test 2: scan_file with .gguf extension returns ScanResult with format='gguf'"""
    # Create empty .gguf file (guard will handle validation)
    gguf_file = temp_dir / "model.gguf"
    gguf_file.write_bytes(b'GGUF\x03\x00\x00\x00')  # Minimal GGUF v3 header

    scanner = ModelScanner()
    result = scanner.scan_file(gguf_file)

    assert isinstance(result, ScanResult)
    assert result.format == 'gguf'


@pytest.mark.unit
def test_scan_file_safetensors_format(temp_dir):
    """Test 3: scan_file with .safetensors extension returns ScanResult with format='safetensors'"""
    # Create minimal safetensors file
    st_file = temp_dir / "model.safetensors"
    # Minimal header: 8-byte little-endian length + empty JSON metadata
    header = b'\x02\x00\x00\x00\x00\x00\x00\x00{}'
    st_file.write_bytes(header)

    scanner = ModelScanner()
    result = scanner.scan_file(st_file)

    assert isinstance(result, ScanResult)
    assert result.format == 'safetensors'


@pytest.mark.unit
def test_scan_file_onnx_format(temp_dir):
    """Test 4: scan_file with .onnx extension returns ScanResult with format='onnx'"""
    # Create minimal ONNX file (protobuf format)
    onnx_file = temp_dir / "model.onnx"
    # Minimal protobuf header (field 1, string type)
    onnx_file.write_bytes(b'\x08\x07')

    scanner = ModelScanner()
    result = scanner.scan_file(onnx_file)

    assert isinstance(result, ScanResult)
    assert result.format == 'onnx'


@pytest.mark.unit
def test_scan_file_unsupported_format(temp_dir):
    """Test 5: scan_file with unsupported extension returns ScanResult with error"""
    unsupported = temp_dir / "model.txt"
    unsupported.write_text("not a model")

    scanner = ModelScanner()
    result = scanner.scan_file(unsupported)

    assert isinstance(result, ScanResult)
    assert result.error is not None
    assert "unsupported" in result.error.lower()


# ---------------------------------------------------------------------------
# Tests: Directory Scanning
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_scan_paths_directory_recursive(temp_dir):
    """Test 6: scan_paths with directory recursively finds all model files"""
    # Create nested structure
    (temp_dir / "models").mkdir()
    (temp_dir / "models" / "subdir").mkdir()

    pkl1 = temp_dir / "models" / "model1.pkl"
    pkl2 = temp_dir / "models" / "subdir" / "model2.pkl"

    for path in [pkl1, pkl2]:
        with open(path, 'wb') as f:
            pickle.dump({'data': [1, 2, 3]}, f)

    scanner = ModelScanner()
    results = scanner.scan_paths([temp_dir / "models"], recursive=True)

    assert len(results) == 2
    scanned_files = {r.file_path.name for r in results}
    assert scanned_files == {"model1.pkl", "model2.pkl"}


# ---------------------------------------------------------------------------
# Tests: Parallel Scanning (CLI-07)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_scan_paths_parallel_scanning(temp_dir):
    """Test 7: scan_paths with max_workers uses ThreadPoolExecutor for parallel scanning"""
    # Create multiple files
    for i in range(5):
        pkl = temp_dir / f"model{i}.pkl"
        with open(pkl, 'wb') as f:
            pickle.dump({'data': [i]}, f)

    scanner = ModelScanner()
    results = scanner.scan_paths([temp_dir], recursive=False, max_workers=2)

    # Should scan all files
    assert len(results) == 5
    # All should be successful scans
    assert all(r.error is None for r in results)


# ---------------------------------------------------------------------------
# Tests: Severity Filtering (CLI-08)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_severity_threshold_filtering(sample_malicious_pkl, sample_safe_pkl):
    """Test 8: severity_threshold filters out threats below threshold"""
    # Low threshold - should see all threats
    scanner_low = ModelScanner(severity_threshold='low')
    result_low = scanner_low.scan_file(sample_malicious_pkl)

    # High threshold - may filter some threats
    scanner_high = ModelScanner(severity_threshold='high')
    result_high = scanner_high.scan_file(sample_malicious_pkl)

    # Low threshold should show at least as many threats as high threshold
    assert len(result_low.threats) >= len(result_high.threats)


# ---------------------------------------------------------------------------
# Tests: Extension Mapping
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_extensions_mapping():
    """Verify EXTENSIONS dict includes all expected formats"""
    assert '.pkl' in EXTENSIONS
    assert '.pickle' in EXTENSIONS
    assert '.pt' in EXTENSIONS
    assert '.pth' in EXTENSIONS
    assert '.gguf' in EXTENSIONS
    assert '.safetensors' in EXTENSIONS
    assert '.onnx' in EXTENSIONS

    assert EXTENSIONS['.pkl'] == 'pickle'
    assert EXTENSIONS['.gguf'] == 'gguf'
    assert EXTENSIONS['.safetensors'] == 'safetensors'
    assert EXTENSIONS['.onnx'] == 'onnx'
