"""
Tests for SARIF 2.1.0 formatter.
"""

import json
import pytest
from pathlib import Path

from src.cli.formatters.sarif import SarifFormatter
from src.cli.scanner import ScanResult


@pytest.mark.unit
class TestSarifFormatter:
    """Test suite for SARIF 2.1.0 output formatter."""

    @pytest.fixture
    def formatter(self):
        """Create formatter instance."""
        return SarifFormatter()

    @pytest.fixture
    def sample_result(self):
        """Create sample scan result with threats."""
        return ScanResult(
            file_path=Path("malicious.pkl"),
            format="pickle",
            safe=False,
            threats=[
                {
                    'type': 'code_execution',
                    'description': 'Dangerous pickle import: os.system',
                    'confidence': 0.95,
                    'technique_id': 'PKL-OP-GLOBAL',
                    'severity': 'critical',
                },
                {
                    'type': 'obfuscation',
                    'description': 'Base64-encoded pickle detected',
                    'confidence': 0.6,
                    'technique_id': 'PKL-OBF-B64',
                    'severity': 'medium',
                },
            ],
            risk_score=0.85,
            scan_time_ms=12.5,
        )

    def test_format_returns_valid_json(self, formatter, sample_result):
        """Test 1: SarifFormatter.format() returns valid JSON string."""
        output = formatter.format([sample_result])

        # Should be parseable JSON
        parsed = json.loads(output)
        assert isinstance(parsed, dict)

    def test_output_has_sarif_schema(self, formatter, sample_result):
        """Test 2: Output has $schema pointing to SARIF 2.1.0 schema URL."""
        output = formatter.format([sample_result])
        parsed = json.loads(output)

        assert '$schema' in parsed
        assert 'sarif-schema-2.1.0.json' in parsed['$schema']

    def test_output_has_version(self, formatter, sample_result):
        """Test 3: Output has version: 2.1.0."""
        output = formatter.format([sample_result])
        parsed = json.loads(output)

        assert 'version' in parsed
        assert parsed['version'] == '2.1.0'

    def test_tool_metadata(self, formatter, sample_result):
        """Test 4: Output has tool.driver.name and version."""
        output = formatter.format([sample_result])
        parsed = json.loads(output)

        assert 'runs' in parsed
        assert len(parsed['runs']) > 0
        run = parsed['runs'][0]

        assert 'tool' in run
        assert 'driver' in run['tool']
        driver = run['tool']['driver']

        assert driver['name'] == 'tamandua-scan'
        assert driver['version'] == '4.0.0'

    def test_threats_become_results(self, formatter, sample_result):
        """Test 5: Each threat becomes a result with ruleId = technique_id."""
        output = formatter.format([sample_result])
        parsed = json.loads(output)

        run = parsed['runs'][0]
        results = run['results']

        # Should have 2 results from 2 threats
        assert len(results) == 2

        # Check ruleIds match technique_ids
        rule_ids = [r['ruleId'] for r in results]
        assert 'PKL-OP-GLOBAL' in rule_ids
        assert 'PKL-OBF-B64' in rule_ids

    def test_severity_to_level_mapping(self, formatter, sample_result):
        """Test 6: Result level is error/warning/note based on severity."""
        output = formatter.format([sample_result])
        parsed = json.loads(output)

        run = parsed['runs'][0]
        results = run['results']

        # Find critical severity result
        critical_result = next(r for r in results if r['ruleId'] == 'PKL-OP-GLOBAL')
        assert critical_result['level'] == 'error'

        # Find medium severity result
        medium_result = next(r for r in results if r['ruleId'] == 'PKL-OBF-B64')
        assert medium_result['level'] == 'warning'

    def test_physical_location(self, formatter, sample_result):
        """Test 7: Result has physicalLocation with artifactLocation.uri."""
        output = formatter.format([sample_result])
        parsed = json.loads(output)

        run = parsed['runs'][0]
        results = run['results']

        for result in results:
            assert 'locations' in result
            assert len(result['locations']) > 0

            location = result['locations'][0]
            assert 'physicalLocation' in location

            phys_loc = location['physicalLocation']
            assert 'artifactLocation' in phys_loc
            assert 'uri' in phys_loc['artifactLocation']
            assert 'malicious.pkl' in phys_loc['artifactLocation']['uri']

    def test_rules_array(self, formatter, sample_result):
        """Test 8: Rules array contains unique rule definitions from all threats."""
        output = formatter.format([sample_result])
        parsed = json.loads(output)

        run = parsed['runs'][0]
        driver = run['tool']['driver']

        assert 'rules' in driver
        rules = driver['rules']

        # Should have 2 unique rules
        assert len(rules) == 2

        # Check rule IDs
        rule_ids = [r['id'] for r in rules]
        assert 'PKL-OP-GLOBAL' in rule_ids
        assert 'PKL-OBF-B64' in rule_ids

        # Verify rule structure
        for rule in rules:
            assert 'id' in rule
            assert 'name' in rule
            assert 'shortDescription' in rule
            assert 'text' in rule['shortDescription']

    def test_empty_results(self, formatter):
        """Test: Empty results list produces valid SARIF."""
        output = formatter.format([])
        parsed = json.loads(output)

        assert parsed['version'] == '2.1.0'
        assert len(parsed['runs'][0]['results']) == 0
        assert len(parsed['runs'][0]['tool']['driver']['rules']) == 0

    def test_clean_file_no_threats(self, formatter):
        """Test: Clean file (no threats) produces empty results."""
        clean_result = ScanResult(
            file_path=Path("clean.pkl"),
            format="pickle",
            safe=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=5.0,
        )

        output = formatter.format([clean_result])
        parsed = json.loads(output)

        assert len(parsed['runs'][0]['results']) == 0
