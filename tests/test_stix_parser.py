"""
Tests for STIX 2.1 parser.
"""

import pytest
from datetime import datetime

from src.threat_intel.stix_parser import StixParser, StixBundle, StixObject


class TestStixParser:
    """Test STIX 2.1 parser functionality."""

    def test_parse_simple_bundle(self):
        """Test parsing a simple STIX bundle."""
        bundle_data = {
            "type": "bundle",
            "id": "bundle--test-123",
            "objects": [
                {
                    "type": "indicator",
                    "id": "indicator--test-456",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "name": "Malicious IP",
                    "pattern": "[ipv4-addr:value = '192.168.1.100']",
                    "pattern_type": "stix",
                    "valid_from": "2025-01-01T00:00:00.000Z",
                }
            ],
        }

        bundle = StixParser.parse_bundle(bundle_data)

        assert isinstance(bundle, StixBundle)
        assert bundle.id == "bundle--test-123"
        assert len(bundle.objects) == 1
        assert len(bundle.indicators) == 1

    def test_parse_pattern_ipv4(self):
        """Test parsing IPv4 pattern."""
        pattern = "[ipv4-addr:value = '192.168.1.100']"
        result = StixParser.parse_pattern(pattern)

        assert result is not None
        assert result[0] == "ip"
        assert result[1] == "192.168.1.100"

    def test_parse_pattern_domain(self):
        """Test parsing domain pattern."""
        pattern = "[domain-name:value = 'evil.com']"
        result = StixParser.parse_pattern(pattern)

        assert result is not None
        assert result[0] == "domain"
        assert result[1] == "evil.com"

    def test_parse_pattern_sha256(self):
        """Test parsing SHA-256 hash pattern."""
        pattern = "[file:hashes.'SHA-256' = 'abc123def456']"
        result = StixParser.parse_pattern(pattern)

        assert result is not None
        assert result[0] == "hash_sha256"
        assert result[1] == "abc123def456"

    def test_parse_pattern_url(self):
        """Test parsing URL pattern."""
        pattern = "[url:value = 'http://evil.com/malware.exe']"
        result = StixParser.parse_pattern(pattern)

        assert result is not None
        assert result[0] == "url"
        assert result[1] == "http://evil.com/malware.exe"

    def test_parse_pattern_email(self):
        """Test parsing email pattern."""
        pattern = "[email-addr:value = 'badguy@evil.com']"
        result = StixParser.parse_pattern(pattern)

        assert result is not None
        assert result[0] == "email"
        assert result[1] == "badguy@evil.com"

    def test_parse_pattern_unsupported(self):
        """Test parsing unsupported pattern."""
        pattern = "[some-custom-type:value = 'test']"
        result = StixParser.parse_pattern(pattern)

        assert result is None

    def test_indicator_to_ioc(self):
        """Test converting STIX indicator to IOC."""
        indicator_data = {
            "type": "indicator",
            "id": "indicator--test-789",
            "spec_version": "2.1",
            "created": "2025-01-01T00:00:00.000Z",
            "modified": "2025-01-01T00:00:00.000Z",
            "name": "Malicious Domain",
            "description": "Known C2 domain",
            "pattern": "[domain-name:value = 'c2.evil.com']",
            "pattern_type": "stix",
            "valid_from": "2025-01-01T00:00:00.000Z",
            "labels": ["c2", "malware"],
            "confidence": 85,
        }

        indicator = StixObject(indicator_data)
        ioc = StixParser.indicator_to_ioc(indicator)

        assert ioc is not None
        assert ioc["type"] == "domain"
        assert ioc["value"] == "c2.evil.com"
        assert ioc["confidence"] == 0.85
        assert ioc["severity"] == "high"
        assert "c2" in ioc["tags"]
        assert "malware" in ioc["tags"]
        assert "stix_import" in ioc["tags"]

    def test_extract_iocs_from_bundle(self):
        """Test extracting IOCs from a bundle with relationships."""
        bundle_data = {
            "type": "bundle",
            "id": "bundle--test-999",
            "objects": [
                {
                    "type": "indicator",
                    "id": "indicator--ioc-1",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "name": "Malicious IP",
                    "pattern": "[ipv4-addr:value = '10.0.0.1']",
                    "pattern_type": "stix",
                    "valid_from": "2025-01-01T00:00:00.000Z",
                },
                {
                    "type": "malware",
                    "id": "malware--mal-1",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "name": "Emotet",
                    "is_family": True,
                },
                {
                    "type": "relationship",
                    "id": "relationship--rel-1",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "relationship_type": "indicates",
                    "source_ref": "indicator--ioc-1",
                    "target_ref": "malware--mal-1",
                },
            ],
        }

        bundle = StixParser.parse_bundle(bundle_data)
        iocs, context = StixParser.extract_iocs_from_bundle(bundle)

        assert len(iocs) == 1
        assert iocs[0]["type"] == "ip"
        assert iocs[0]["value"] == "10.0.0.1"
        assert "malware:Emotet" in iocs[0]["tags"]

        assert len(context["malware_families"]) == 1
        assert "Emotet" in context["malware_families"]

    def test_create_indicator_from_ioc(self):
        """Test creating STIX indicator from IOC."""
        ioc = {
            "type": "ip",
            "value": "192.168.1.200",
            "description": "Malicious IP address",
            "tags": ["c2", "botnet"],
            "confidence": 0.9,
        }

        indicator = StixParser.create_indicator_from_ioc(ioc)

        assert indicator["type"] == "indicator"
        assert indicator["spec_version"] == "2.1"
        assert indicator["pattern"] == "[ipv4-addr:value = '192.168.1.200']"
        assert indicator["pattern_type"] == "stix"
        assert indicator["confidence"] == 90  # Converted to 0-100 scale
        assert "c2" in indicator["labels"]
        assert "botnet" in indicator["labels"]
        assert "command-and-control" in indicator["indicator_types"]

    def test_create_bundle(self):
        """Test creating a STIX bundle."""
        indicators = [
            {
                "type": "indicator",
                "id": "indicator--test-1",
                "spec_version": "2.1",
                "created": "2025-01-01T00:00:00.000Z",
                "modified": "2025-01-01T00:00:00.000Z",
                "pattern": "[ipv4-addr:value = '1.2.3.4']",
                "pattern_type": "stix",
                "valid_from": "2025-01-01T00:00:00.000Z",
            }
        ]

        bundle = StixParser.create_bundle(indicators)

        assert bundle["type"] == "bundle"
        assert "id" in bundle
        assert len(bundle["objects"]) == 2  # 1 indicator + 1 identity
        assert bundle["objects"][0]["type"] == "identity"  # Tamandua identity

    def test_bundle_get_relationships(self):
        """Test getting relationships for an object."""
        bundle_data = {
            "type": "bundle",
            "id": "bundle--test-rel",
            "objects": [
                {
                    "type": "indicator",
                    "id": "indicator--src",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "pattern": "[ipv4-addr:value = '1.1.1.1']",
                    "pattern_type": "stix",
                    "valid_from": "2025-01-01T00:00:00.000Z",
                },
                {
                    "type": "malware",
                    "id": "malware--tgt",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "name": "Malware",
                    "is_family": True,
                },
                {
                    "type": "relationship",
                    "id": "relationship--1",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "relationship_type": "indicates",
                    "source_ref": "indicator--src",
                    "target_ref": "malware--tgt",
                },
            ],
        }

        bundle = StixParser.parse_bundle(bundle_data)
        rels = bundle.get_relationships_for("indicator--src")

        assert len(rels) == 1
        assert rels[0].data["relationship_type"] == "indicates"

        # Test filtered by type
        rels_filtered = bundle.get_relationships_for("indicator--src", "indicates")
        assert len(rels_filtered) == 1

        rels_wrong_type = bundle.get_relationships_for("indicator--src", "uses")
        assert len(rels_wrong_type) == 0

    def test_bundle_get_related_objects(self):
        """Test getting related objects."""
        bundle_data = {
            "type": "bundle",
            "id": "bundle--test-related",
            "objects": [
                {
                    "type": "indicator",
                    "id": "indicator--main",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "pattern": "[ipv4-addr:value = '2.2.2.2']",
                    "pattern_type": "stix",
                    "valid_from": "2025-01-01T00:00:00.000Z",
                },
                {
                    "type": "malware",
                    "id": "malware--related",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "name": "Related Malware",
                    "is_family": True,
                },
                {
                    "type": "relationship",
                    "id": "relationship--link",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "relationship_type": "indicates",
                    "source_ref": "indicator--main",
                    "target_ref": "malware--related",
                },
            ],
        }

        bundle = StixParser.parse_bundle(bundle_data)
        related = bundle.get_related_objects("indicator--main")

        assert len(related) == 1
        assert related[0].id == "malware--related"
        assert related[0].is_malware

    def test_mitre_attack_extraction(self):
        """Test extracting MITRE ATT&CK techniques."""
        bundle_data = {
            "type": "bundle",
            "id": "bundle--mitre",
            "objects": [
                {
                    "type": "attack-pattern",
                    "id": "attack-pattern--t1059",
                    "spec_version": "2.1",
                    "created": "2025-01-01T00:00:00.000Z",
                    "modified": "2025-01-01T00:00:00.000Z",
                    "name": "Command and Scripting Interpreter",
                    "external_references": [
                        {
                            "source_name": "mitre-attack",
                            "external_id": "T1059",
                            "url": "https://attack.mitre.org/techniques/T1059",
                        }
                    ],
                }
            ],
        }

        bundle = StixParser.parse_bundle(bundle_data)
        attack_pattern = bundle.attack_patterns[0]
        mitre_id = attack_pattern.get_mitre_id()

        assert mitre_id == "T1059"
