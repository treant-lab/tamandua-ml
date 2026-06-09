"""
Unit tests for CLI entry point.

Tests cover:
- CLI argument parsing
- Output format options
- Exit codes (CLI-04)
- Severity filtering (CLI-08)
"""

import json
import pickle
import tempfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from src.cli.main import scan


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cli_runner():
    """Create Click test runner."""
    return CliRunner()


@pytest.fixture
def temp_test_dir():
    """Create temporary directory with test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create safe pickle
        safe_pkl = tmpdir / "safe.pkl"
        with open(safe_pkl, 'wb') as f:
            pickle.dump({'data': [1, 2, 3]}, f)

        # Create malicious pickle
        malicious_pkl = tmpdir / "malicious.pkl"
        with open(malicious_pkl, 'wb') as f:
            # GLOBAL opcode with os.system
            f.write(b'\x80\x02cos\nsystem\n)R.')

        # Create subdirectory with another file
        subdir = tmpdir / "models"
        subdir.mkdir()
        nested_pkl = subdir / "nested.pkl"
        with open(nested_pkl, 'wb') as f:
            pickle.dump({'nested': True}, f)

        yield tmpdir


# ---------------------------------------------------------------------------
# Tests: Basic CLI Functionality
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_help_command(cli_runner):
    """Test 1: --help shows usage with all options"""
    result = cli_runner.invoke(scan, ['--help'])

    assert result.exit_code == 0
    assert 'paths' in result.output.lower()
    assert 'format' in result.output.lower()
    assert 'output' in result.output.lower()
    assert 'recursive' in result.output.lower()
    assert 'severity' in result.output.lower()


@pytest.mark.unit
def test_scan_single_file_json(cli_runner, temp_test_dir):
    """Test 2: Scan single file and output JSON to stdout"""
    safe_file = temp_test_dir / "safe.pkl"

    result = cli_runner.invoke(scan, [str(safe_file)])

    assert result.exit_code == 0
    # Should be valid JSON
    data = json.loads(result.output)
    assert 'results' in data
    assert 'summary' in data


@pytest.mark.unit
def test_scan_directory_recursive(cli_runner, temp_test_dir):
    """Test 3: Scan directory recursively finds all files"""
    result = cli_runner.invoke(scan, [str(temp_test_dir)])

    assert result.exit_code in [0, 1]  # May have threats or not
    data = json.loads(result.output)
    # Should find at least 3 files (safe.pkl, malicious.pkl, models/nested.pkl)
    assert data['summary']['total_files'] >= 3


@pytest.mark.unit
def test_text_format_output(cli_runner, temp_test_dir):
    """Test 4: --format text outputs Rich table format"""
    safe_file = temp_test_dir / "safe.pkl"

    result = cli_runner.invoke(scan, [str(safe_file), '--format', 'text'])

    assert result.exit_code == 0
    # Should contain table elements (not JSON)
    assert 'safe.pkl' in result.output
    assert '{' not in result.output  # Not JSON


@pytest.mark.unit
def test_output_to_file(cli_runner, temp_test_dir):
    """Test 5: --output writes to file instead of stdout"""
    safe_file = temp_test_dir / "safe.pkl"
    output_file = temp_test_dir / "results.json"

    result = cli_runner.invoke(scan, [
        str(safe_file),
        '--output', str(output_file)
    ])

    assert result.exit_code == 0
    # File should exist and contain JSON
    assert output_file.exists()
    data = json.loads(output_file.read_text())
    assert 'results' in data


@pytest.mark.unit
def test_no_recursive_flag(cli_runner, temp_test_dir):
    """Test 6: --no-recursive does not recurse into subdirectories"""
    result = cli_runner.invoke(scan, [str(temp_test_dir), '--no-recursive'])

    data = json.loads(result.output)
    # Should only find files in root (safe.pkl, malicious.pkl), not models/nested.pkl
    assert data['summary']['total_files'] == 2


@pytest.mark.unit
def test_severity_high_filter(cli_runner, temp_test_dir):
    """Test 7: --severity high filters out low/medium severity threats"""
    malicious_file = temp_test_dir / "malicious.pkl"

    # Scan with low threshold
    result_low = cli_runner.invoke(scan, [str(malicious_file), '--severity', 'low'])
    data_low = json.loads(result_low.output)

    # Scan with high threshold
    result_high = cli_runner.invoke(scan, [str(malicious_file), '--severity', 'high'])
    data_high = json.loads(result_high.output)

    # High threshold should filter some threats (or at least not show more)
    threats_low = sum(len(r['threats']) for r in data_low['results'])
    threats_high = sum(len(r['threats']) for r in data_high['results'])
    assert threats_high <= threats_low


# ---------------------------------------------------------------------------
# Tests: Exit Codes (CLI-04)
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_exit_code_0_clean(cli_runner, temp_test_dir):
    """Test 8: Exit code is 0 when all files clean"""
    safe_file = temp_test_dir / "safe.pkl"

    result = cli_runner.invoke(scan, [str(safe_file)])

    assert result.exit_code == 0


@pytest.mark.unit
def test_exit_code_1_threats(cli_runner, temp_test_dir):
    """Test 9: Exit code is 1 when threats found"""
    malicious_file = temp_test_dir / "malicious.pkl"

    result = cli_runner.invoke(scan, [str(malicious_file)])

    assert result.exit_code == 1


@pytest.mark.unit
def test_exit_code_2_error(cli_runner):
    """Test 10: Exit code is 2 when error occurs (e.g., file not found)"""
    result = cli_runner.invoke(scan, ['/nonexistent/file.pkl'])

    assert result.exit_code == 2


# ---------------------------------------------------------------------------
# Tests: Additional Options
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_quiet_flag_suppresses_progress(cli_runner, temp_test_dir):
    """Test quiet flag suppresses progress output"""
    safe_file = temp_test_dir / "safe.pkl"

    result = cli_runner.invoke(scan, [str(safe_file), '--quiet'])

    # Should still have JSON output but no extra messages
    data = json.loads(result.output)
    assert 'results' in data


@pytest.mark.unit
def test_parallel_workers_option(cli_runner, temp_test_dir):
    """Test parallel workers option"""
    result = cli_runner.invoke(scan, [str(temp_test_dir), '--parallel', '2'])

    # Should complete successfully
    assert result.exit_code in [0, 1]
    data = json.loads(result.output)
    assert 'results' in data


@pytest.mark.unit
def test_version_option(cli_runner):
    """Test --version shows version information"""
    result = cli_runner.invoke(scan, ['--version'])

    assert result.exit_code == 0
    assert 'tamandua-scan' in result.output.lower()
    assert '4.0.0' in result.output
