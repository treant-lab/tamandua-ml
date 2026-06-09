"""
Unit tests for PickleGuard pickle security scanner.

Tests cover:
- PKL-01: Safe parsing without code execution
- PKL-02: Dangerous import detection (os.system, subprocess, eval, exec)
- PKL-03: Obfuscation detection (base64, nested)
- PKL-04: PyTorch archive scanning
"""

import base64
import io
import os
import pickle
import pickletools
import struct
import tempfile
import zipfile
from pathlib import Path

import pytest

from src.ai_security.pickle_guard import (
    PickleGuard,
    PickleScanResult,
    PickleThreat,
    PickleThreatCategory,
    detect_base64_pickle,
    get_pickle_guard,
)


# ---------------------------------------------------------------------------
# Fixtures: Malicious pickle generators (NEVER executed, only scanned)
# ---------------------------------------------------------------------------

def _create_pickle_with_global(module: str, function: str) -> bytes:
    """
    Create a minimal pickle with a GLOBAL opcode.

    Protocol 2 format: PROTO + GLOBAL + REDUCE + STOP
    This crafts raw bytes - does NOT execute pickle.load()
    """
    # Pickle protocol 2
    proto = b'\x80\x02'  # PROTO 2
    # GLOBAL opcode: c<module>\n<function>\n
    global_op = b'c' + module.encode() + b'\n' + function.encode() + b'\n'
    # Empty tuple for args
    empty_tuple = b')'  # EMPTY_TUPLE
    # REDUCE to call the function
    reduce_op = b'R'  # REDUCE
    # STOP
    stop = b'.'

    return proto + global_op + empty_tuple + reduce_op + stop


def _create_pickle_with_inst(module: str, function: str) -> bytes:
    """
    Create a pickle with INST opcode (protocol 0 only).
    INST automatically calls the imported function.
    """
    # INST opcode: i<module>\n<function>\n
    inst_op = b'i' + module.encode() + b'\n' + function.encode() + b'\n'
    # Mark (for args tuple)
    mark = b'('
    # Stop
    stop = b'.'

    return mark + inst_op + stop


def _create_safe_pickle() -> bytes:
    """Create a safe pickle with only basic types."""
    return pickle.dumps({"name": "test", "value": 42, "items": [1, 2, 3]})


def _create_base64_wrapped_malicious() -> bytes:
    """Create base64-encoded malicious pickle."""
    malicious = _create_pickle_with_global("os", "system")
    return base64.b64encode(malicious)


def _create_pytorch_archive(include_malicious: bool = False) -> bytes:
    """
    Create a minimal PyTorch-like ZIP archive with data.pkl.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        if include_malicious:
            zf.writestr('archive/data.pkl', _create_pickle_with_global("os", "system"))
        else:
            zf.writestr('archive/data.pkl', _create_safe_pickle())
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Tests: PKL-01 Safe Parsing
# ---------------------------------------------------------------------------

class TestSafeParsing:
    """Tests for PKL-01: System can parse pickle files without executing code."""

    def test_safe_pickle_returns_safe(self):
        """Clean pickle with safe types returns safe=True."""
        guard = PickleGuard()
        safe_data = _create_safe_pickle()

        result = guard.scan_bytes(safe_data)

        assert result.safe is True
        assert len(result.threats) == 0
        assert result.risk_score == 0.0

    def test_scan_never_executes_code(self):
        """Verify scanning malicious pickle does NOT execute code."""
        guard = PickleGuard()
        # This would run `os.system('whoami')` if executed
        malicious = _create_pickle_with_global("os", "system")

        # If this executed, it would fail or have side effects
        # We're just verifying it doesn't crash and returns unsafe
        result = guard.scan_bytes(malicious)

        assert result.safe is False
        # Code was NOT executed - just analyzed


# ---------------------------------------------------------------------------
# Tests: PKL-02 Dangerous Import Detection
# ---------------------------------------------------------------------------

class TestDangerousImports:
    """Tests for PKL-02: System detects dangerous imports."""

    def test_detect_os_system(self):
        """Detect os.system in pickle."""
        guard = PickleGuard()
        malicious = _create_pickle_with_global("os", "system")

        result = guard.scan_bytes(malicious)

        assert result.safe is False
        assert len(result.threats) >= 1
        threat = result.threats[0]
        assert "os" in threat.module or "os.system" in threat.description
        assert threat.technique_id.startswith("PKL-")

    def test_detect_subprocess_popen(self):
        """Detect subprocess.Popen in pickle."""
        guard = PickleGuard()
        malicious = _create_pickle_with_global("subprocess", "Popen")

        result = guard.scan_bytes(malicious)

        assert result.safe is False
        assert any("subprocess" in t.description or t.module == "subprocess"
                   for t in result.threats)

    def test_detect_builtins_eval(self):
        """Detect builtins.eval in pickle."""
        guard = PickleGuard()
        malicious = _create_pickle_with_global("builtins", "eval")

        result = guard.scan_bytes(malicious)

        assert result.safe is False
        assert any("eval" in t.description or t.function == "eval"
                   for t in result.threats)

    def test_detect_builtins_exec(self):
        """Detect builtins.exec in pickle."""
        guard = PickleGuard()
        malicious = _create_pickle_with_global("builtins", "exec")

        result = guard.scan_bytes(malicious)

        assert result.safe is False
        assert any("exec" in t.description or t.function == "exec"
                   for t in result.threats)

    def test_detect_inst_opcode(self):
        """Detect INST opcode with dangerous import (bypasses some scanners)."""
        guard = PickleGuard()
        malicious = _create_pickle_with_inst("os", "system")

        result = guard.scan_bytes(malicious)

        assert result.safe is False
        assert any("INST" in t.technique_id or "os" in t.description
                   for t in result.threats)


# ---------------------------------------------------------------------------
# Tests: PKL-03 Obfuscation Detection
# ---------------------------------------------------------------------------

class TestObfuscationDetection:
    """Tests for PKL-03: System detects obfuscated exploits."""

    def test_detect_base64_wrapped_pickle(self):
        """Detect base64-encoded malicious pickle."""
        guard = PickleGuard()
        obfuscated = _create_base64_wrapped_malicious()

        result = guard.scan_bytes(obfuscated)

        assert result.safe is False
        # Should detect both obfuscation AND the underlying exploit
        assert any("base64" in t.description.lower() or t.technique_id == "PKL-OBF-B64"
                   for t in result.threats)

    def test_detect_base64_pickle_helper(self):
        """Test detect_base64_pickle helper function."""
        malicious = _create_pickle_with_global("os", "system")
        encoded = base64.b64encode(malicious)

        decoded = detect_base64_pickle(encoded)

        assert decoded is not None
        assert decoded == malicious

    def test_malformed_pickle_fails_closed(self):
        """Malformed/corrupted pickle returns safe=False (fail-closed)."""
        guard = PickleGuard()
        corrupted = b'\x80\x04CORRUPT_DATA_HERE'

        result = guard.scan_bytes(corrupted)

        assert result.safe is False
        assert any(t.type == PickleThreatCategory.MALFORMED.value
                   for t in result.threats)


# ---------------------------------------------------------------------------
# Tests: PKL-04 PyTorch Archive Scanning
# ---------------------------------------------------------------------------

class TestPyTorchScanning:
    """Tests for PKL-04: System analyzes PyTorch files for embedded exploits."""

    def test_scan_benign_pytorch_archive(self):
        """Scan clean PyTorch archive returns safe."""
        guard = PickleGuard()
        archive_data = _create_pytorch_archive(include_malicious=False)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(archive_data)
            temp_path = f.name

        try:
            result = guard.scan_file(temp_path)
            assert result.safe is True
            assert result.nested_files_scanned >= 1
        finally:
            os.unlink(temp_path)

    def test_scan_malicious_pytorch_archive(self):
        """Detect malicious pickle inside PyTorch archive."""
        guard = PickleGuard()
        archive_data = _create_pytorch_archive(include_malicious=True)

        with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
            f.write(archive_data)
            temp_path = f.name

        try:
            result = guard.scan_file(temp_path)
            assert result.safe is False
            assert any("os" in t.description or t.module == "os"
                       for t in result.threats)
        finally:
            os.unlink(temp_path)

    def test_scan_file_not_found(self):
        """Non-existent file returns safe=False with error."""
        guard = PickleGuard()

        result = guard.scan_file("/nonexistent/path/model.pkl")

        assert result.safe is False
        assert any("not found" in t.description.lower()
                   for t in result.threats)


# ---------------------------------------------------------------------------
# Tests: Singleton and Stats
# ---------------------------------------------------------------------------

class TestSingletonAndStats:
    """Tests for singleton pattern and statistics tracking."""

    def test_get_pickle_guard_singleton(self):
        """get_pickle_guard returns same instance."""
        guard1 = get_pickle_guard()
        guard2 = get_pickle_guard()

        assert guard1 is guard2

    def test_stats_tracking(self):
        """Statistics are tracked across scans."""
        guard = PickleGuard()
        safe_data = _create_safe_pickle()

        initial_scans = guard.stats["total_scans"]
        guard.scan_bytes(safe_data)

        assert guard.stats["total_scans"] == initial_scans + 1


# ---------------------------------------------------------------------------
# Tests: Risk Score Calculation
# ---------------------------------------------------------------------------

class TestRiskScore:
    """Tests for risk score calculation."""

    def test_no_threats_zero_risk(self):
        """No threats = 0.0 risk score."""
        guard = PickleGuard()
        safe_data = _create_safe_pickle()

        result = guard.scan_bytes(safe_data)

        assert result.risk_score == 0.0

    def test_high_confidence_threat_high_risk(self):
        """High-confidence threat produces high risk score."""
        guard = PickleGuard()
        malicious = _create_pickle_with_global("os", "system")

        result = guard.scan_bytes(malicious)

        assert result.risk_score >= 0.9
