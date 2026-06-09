"""
Unit tests for GGUFGuard GGUF security scanner.

Tests cover:
- GGUF-01: Metadata extraction without loading tensors
- GGUF-02: Chat template extraction and analysis
- GGUF-03: CVE-2024-34359 pattern detection
- GGUF-04: Tokenizer config scanning
"""

import io
import os
import struct
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from src.ai_security.gguf_guard import (
    GGUFGuard,
    GGUFScanResult,
    GGUFThreat,
    GGUFThreatCategory,
    get_gguf_guard,
    _analyze_jinja2_template_ast,
)


# ---------------------------------------------------------------------------
# Fixtures: GGUF file generators (NEVER contain real exploits, only test patterns)
# ---------------------------------------------------------------------------

def _create_minimal_gguf_header() -> bytes:
    """
    Create minimal GGUF header (magic bytes + version + metadata count).

    Format: GGUF magic (4 bytes) + version (4 bytes) + tensor_count (8 bytes) + metadata_kv_count (8 bytes)
    This is NOT a real GGUF file - just enough to test header parsing.
    """
    magic = b'GGUF'
    version = struct.pack('<I', 3)  # GGUF v3
    tensor_count = struct.pack('<Q', 0)  # No tensors
    metadata_count = struct.pack('<Q', 0)  # No metadata
    return magic + version + tensor_count + metadata_count


def _create_gguf_file_with_template(template: str, tmpdir) -> str:
    """
    Create a test GGUF file with specified chat_template.

    Uses gguf library to create properly formatted file.
    This is a HELPER for testing - never executed by production code.
    """
    from gguf import GGUFWriter

    filepath = os.path.join(tmpdir, "test.gguf")
    writer = GGUFWriter(filepath, "test-model")

    # Add chat_template metadata
    writer.add_string("tokenizer.chat_template", template)
    writer.add_string("general.architecture", "test")

    # Write without tensors
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()

    return filepath


@pytest.fixture
def safe_gguf_file(tmp_path):
    """Create a GGUF file with safe chat template."""
    template = "{% for message in messages %}{{ message.content }}{% endfor %}"
    return _create_gguf_file_with_template(template, tmp_path)


@pytest.fixture
def malicious_gguf_lipsum(tmp_path):
    """Create GGUF with lipsum.__globals__ exploit pattern."""
    template = "{{ lipsum.__globals__['os'].popen('whoami').read() }}"
    return _create_gguf_file_with_template(template, tmp_path)


@pytest.fixture
def malicious_gguf_cycler(tmp_path):
    """Create GGUF with cycler.__init__.__globals__ exploit pattern."""
    template = "{{ cycler.__init__.__globals__['os'].system('ls') }}"
    return _create_gguf_file_with_template(template, tmp_path)


@pytest.fixture
def large_template_gguf(tmp_path):
    """Create GGUF with suspiciously large template (DoS vector)."""
    template = "A" * 60_000  # 60KB
    return _create_gguf_file_with_template(template, tmp_path)


# ---------------------------------------------------------------------------
# Tests: GGUF-01 Metadata Extraction
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_gguf_guard_extracts_metadata_without_loading_tensors(safe_gguf_file):
    """Test that metadata extraction doesn't load tensor data."""
    guard = GGUFGuard()

    result = guard.scan_file(safe_gguf_file)

    # Verify scan completed (means metadata was extracted)
    assert result.file_path == safe_gguf_file
    assert result.metadata_fields_scanned > 0
    # Verify it's fast (no tensor loading)
    assert result.scan_time_ms < 1000  # < 1 second


@pytest.mark.unit
def test_gguf_guard_handles_missing_file():
    """Test graceful handling of non-existent file."""
    guard = GGUFGuard()

    result = guard.scan_file("/nonexistent/path/model.gguf")

    assert not result.safe
    assert len(result.threats) == 1
    assert result.threats[0].technique_id == "GGUF-ERR-NOTFOUND"
    assert result.risk_score == 1.0


@pytest.mark.unit
def test_gguf_guard_enforces_file_size_limit(tmp_path):
    """Test file size limit enforcement."""
    guard = GGUFGuard(max_file_size_mb=1)  # 1MB limit

    # Create dummy file > 1MB
    large_file = tmp_path / "large.gguf"
    large_file.write_bytes(b"X" * (2 * 1024 * 1024))  # 2MB

    result = guard.scan_file(str(large_file))

    assert not result.safe
    assert result.threats[0].technique_id == "GGUF-ERR-TOOLARGE"


# ---------------------------------------------------------------------------
# Tests: GGUF-02 Chat Template Extraction
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_gguf_guard_extracts_chat_template(safe_gguf_file):
    """Test extraction of tokenizer.chat_template field."""
    guard = GGUFGuard()

    result = guard.scan_file(safe_gguf_file)

    # Safe template should pass
    assert result.safe
    assert len(result.threats) == 0


@pytest.mark.unit
def test_gguf_guard_flags_large_template(large_template_gguf):
    """Test detection of suspiciously large chat_template (DoS vector)."""
    guard = GGUFGuard()

    result = guard.scan_file(large_template_gguf)

    assert not result.safe
    assert any(t.technique_id == "GGUF-META-LARGE" for t in result.threats)
    assert any("chat_template" in t.field for t in result.threats)


# ---------------------------------------------------------------------------
# Tests: GGUF-03 CVE-2024-34359 Pattern Detection
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_gguf_guard_detects_lipsum_globals(malicious_gguf_lipsum):
    """Test detection of lipsum.__globals__ exploit pattern."""
    guard = GGUFGuard()

    result = guard.scan_file(malicious_gguf_lipsum)

    assert not result.safe
    assert result.risk_score > 0.5
    # Should detect both dangerous object (lipsum) and attribute (__globals__)
    assert any(t.technique_id == "GGUF-CVE-34359" for t in result.threats)
    assert any("__globals__" in t.description for t in result.threats)


@pytest.mark.unit
def test_gguf_guard_detects_cycler_exploit(malicious_gguf_cycler):
    """Test detection of cycler.__init__.__globals__ exploit pattern."""
    guard = GGUFGuard()

    result = guard.scan_file(malicious_gguf_cycler)

    assert not result.safe
    assert any("cycler" in t.description.lower() for t in result.threats)
    assert any("__globals__" in t.description for t in result.threats)


@pytest.mark.unit
def test_analyze_jinja2_template_detects_eval():
    """Test AST analysis detects eval() function call."""
    template = "{{ eval('1+1') }}"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) > 0
    assert any("eval" in t.description for t in threats)
    assert any(t.confidence > 0.9 for t in threats)


@pytest.mark.unit
def test_analyze_jinja2_template_detects_import():
    """Test AST analysis detects __import__ calls."""
    template = "{{ __import__('os').system('ls') }}"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) > 0
    assert any("__import__" in t.description for t in threats)


@pytest.mark.unit
def test_analyze_jinja2_template_handles_malformed():
    """Test graceful handling of invalid Jinja2 syntax."""
    template = "{{ unclosed"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) == 1
    assert threats[0].type == GGUFThreatCategory.MALFORMED.value
    assert threats[0].confidence >= 0.7


@pytest.mark.unit
def test_analyze_jinja2_template_detects_self_reference():
    """Test detection of 'self' object access (Jinja2 context escape)."""
    template = "{{ self._TemplateReference__context }}"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) > 0
    assert any("self" in t.description.lower() for t in threats)


@pytest.mark.unit
def test_analyze_jinja2_template_detects_namespace():
    """Test detection of 'namespace' object (potential exploit vector)."""
    template = "{{ namespace.__init__.__globals__ }}"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) > 0
    assert any("namespace" in t.description.lower() for t in threats)


@pytest.mark.unit
def test_analyze_jinja2_template_detects_config():
    """Test detection of 'config' object access."""
    template = "{{ config.SECRET_KEY }}"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) > 0
    assert any("config" in t.description.lower() for t in threats)


# ---------------------------------------------------------------------------
# Tests: GGUF-04 Tokenizer Config Scanning
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_gguf_guard_scans_all_string_metadata(tmp_path):
    """Test that all string metadata fields are scanned, not just chat_template."""
    from gguf import GGUFWriter

    filepath = tmp_path / "test.gguf"
    writer = GGUFWriter(str(filepath), "test-model")

    # Add multiple metadata fields
    writer.add_string("general.description", "A" * 15_000)  # Large description
    writer.add_string("general.author", "safe_author")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()

    guard = GGUFGuard()
    result = guard.scan_file(str(filepath))

    # Should flag large description
    assert any(t.field == "general.description" for t in result.threats)


# ---------------------------------------------------------------------------
# Tests: Singleton Pattern and Stats
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_gguf_guard_singleton_returns_same_instance():
    """Test that get_gguf_guard() returns the same instance."""
    guard1 = get_gguf_guard()
    guard2 = get_gguf_guard()

    assert guard1 is guard2


@pytest.mark.unit
def test_gguf_guard_tracks_stats(safe_gguf_file):
    """Test that GGUFGuard tracks scan statistics."""
    guard = GGUFGuard()
    initial_stats = guard.stats.copy()

    guard.scan_file(safe_gguf_file)

    assert guard.stats["total_scans"] == initial_stats["total_scans"] + 1
    assert guard.stats["files_scanned"] == initial_stats["files_scanned"] + 1


@pytest.mark.unit
def test_gguf_guard_risk_score_calculation():
    """Test risk score uses complement-product formula."""
    guard = GGUFGuard()

    threats = [
        GGUFThreat("type1", "desc1", 0.5, "tech1"),
        GGUFThreat("type2", "desc2", 0.5, "tech2"),
    ]

    risk = guard._calculate_risk_score(threats)

    # Expected: 1 - (1-0.5) * (1-0.5) = 1 - 0.25 = 0.75
    assert risk == 0.75


@pytest.mark.unit
def test_gguf_guard_scan_bytes_not_implemented():
    """Test that scan_bytes raises NotImplementedError."""
    guard = GGUFGuard()

    with pytest.raises(NotImplementedError, match="Use scan_file"):
        guard.scan_bytes(b"fake_gguf_data")


# ---------------------------------------------------------------------------
# Tests: Additional CVE-2024-34359 Patterns
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_analyze_jinja2_template_detects_joiner():
    """Test detection of 'joiner' object (similar to cycler)."""
    template = "{{ joiner.__init__.__globals__ }}"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) > 0
    assert any("joiner" in t.description.lower() for t in threats)


@pytest.mark.unit
def test_analyze_jinja2_template_detects_builtins():
    """Test detection of __builtins__ access."""
    template = "{{ {}.__class__.__bases__[0].__subclasses__()[104].__init__.__globals__['__builtins__'] }}"

    threats = _analyze_jinja2_template_ast(template)

    assert len(threats) > 0
    # Should detect multiple dangerous patterns
    assert any("__builtins__" in t.description for t in threats)
    assert any("__class__" in t.description for t in threats)
