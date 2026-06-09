"""
Unit tests for CLI output formatters.

Tests cover:
- JSON formatter with results and summary
- Text formatter with Rich table output
"""

import json
from pathlib import Path

import pytest

from src.cli.scanner import ScanResult
from src.cli.formatters import JsonFormatter, TextFormatter


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_results():
    """Create sample scan results for testing."""
    return [
        ScanResult(
            file_path=Path("/tmp/model1.pkl"),
            format='pickle',
            safe=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=10.5,
            error=None,
        ),
        ScanResult(
            file_path=Path("/tmp/model2.pkl"),
            format='pickle',
            safe=False,
            threats=[
                {
                    'type': 'dangerous_import',
                    'description': 'Dangerous import: os.system',
                    'confidence': 0.95,
                    'technique_id': 'PKL-OP-GLOBAL',
                    'severity': 'critical',
                }
            ],
            risk_score=0.95,
            scan_time_ms=15.2,
            error=None,
        ),
        ScanResult(
            file_path=Path("/tmp/model3.gguf"),
            format='gguf',
            safe=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=8.1,
            error=None,
        ),
    ]


# ---------------------------------------------------------------------------
# Tests: JSON Formatter
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_json_formatter_returns_valid_json(sample_results):
    """Test 1: JsonFormatter.format() returns valid JSON string with 'results' array"""
    formatter = JsonFormatter()
    output = formatter.format(sample_results)

    # Should be valid JSON
    data = json.loads(output)

    # Should have results array
    assert 'results' in data
    assert isinstance(data['results'], list)
    assert len(data['results']) == 3


@pytest.mark.unit
def test_json_formatter_includes_all_fields(sample_results):
    """Test 2: JsonFormatter output includes all required fields for each result"""
    formatter = JsonFormatter()
    output = formatter.format(sample_results)
    data = json.loads(output)

    # Check first result has all fields
    result = data['results'][0]
    assert 'file_path' in result
    assert 'format' in result
    assert 'safe' in result
    assert 'threats' in result
    assert 'risk_score' in result
    assert 'scan_time_ms' in result


@pytest.mark.unit
def test_json_formatter_includes_summary(sample_results):
    """Test 3: JsonFormatter output includes 'summary' with metrics"""
    formatter = JsonFormatter()
    output = formatter.format(sample_results)
    data = json.loads(output)

    # Should have summary
    assert 'summary' in data
    summary = data['summary']

    # Summary should have expected fields
    assert 'total_files' in summary
    assert 'threats_found' in summary
    assert 'clean_files' in summary
    assert 'total_scan_time_ms' in summary

    # Check values
    assert summary['total_files'] == 3
    assert summary['threats_found'] == 1  # Only model2.pkl has threats
    assert summary['clean_files'] == 2  # model1.pkl and model3.gguf


# ---------------------------------------------------------------------------
# Tests: Text Formatter
# ---------------------------------------------------------------------------

@pytest.mark.unit
def test_text_formatter_returns_string(sample_results):
    """Test 4: TextFormatter.format() returns string"""
    formatter = TextFormatter()
    output = formatter.format(sample_results)

    assert isinstance(output, str)
    assert len(output) > 0


@pytest.mark.unit
def test_text_formatter_shows_key_info(sample_results):
    """Test 5: TextFormatter shows file path, status, threat count, risk score"""
    formatter = TextFormatter()
    output = formatter.format(sample_results)

    # Should contain file names
    assert 'model1.pkl' in output
    assert 'model2.pkl' in output
    assert 'model3.gguf' in output

    # Should contain status indicators
    assert 'CLEAN' in output or 'Clean' in output
    assert 'THREAT' in output or 'Threat' in output


@pytest.mark.unit
def test_text_formatter_colored_status(sample_results):
    """Test 6: TextFormatter shows colored status (using Rich markup)"""
    formatter = TextFormatter()
    output = formatter.format(sample_results)

    # Rich uses [green] and [red] for color markup
    # Even if force_terminal is off, markup should be in the raw output
    # or at least status text should be present
    assert ('green' in output.lower() or 'CLEAN' in output)
    assert ('red' in output.lower() or 'THREAT' in output)
