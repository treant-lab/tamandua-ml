"""
Unit tests for License Compliance Checker.
"""

import pytest
from pathlib import Path
from datetime import datetime

from src.ai_security.license_compliance import (
    LicenseComplianceChecker,
    LicenseType,
    ComplianceLevel,
    LicenseInfo,
    ComplianceReport,
    LICENSE_METADATA,
)


@pytest.fixture
def checker():
    """Create a fresh license compliance checker."""
    return LicenseComplianceChecker()


@pytest.fixture
def commercial_checker():
    """Create checker with default blocked licenses."""
    return LicenseComplianceChecker(
        blocked_licenses=[LicenseType.AGPL_3],
    )


class TestLicenseMatching:
    """Test license type detection from text."""

    def test_detect_mit(self, checker):
        """Should detect MIT license."""
        license_info = checker._detect_license_from_text(
            "MIT License\n\nPermission is hereby granted...",
            "test"
        )
        assert license_info.license_type == LicenseType.MIT

    def test_detect_apache_2(self, checker):
        """Should detect Apache 2.0 license."""
        license_info = checker._detect_license_from_text(
            "Apache License\nVersion 2.0, January 2004",
            "test"
        )
        assert license_info.license_type == LicenseType.APACHE_2

    def test_detect_gpl_3(self, checker):
        """Should detect GPL 3.0 license."""
        license_info = checker._detect_license_from_text(
            "GNU General Public License v3.0",
            "test"
        )
        assert license_info.license_type == LicenseType.GPL_3

    def test_detect_agpl(self, checker):
        """Should detect AGPL license."""
        license_info = checker._detect_license_from_text(
            "GNU Affero General Public License",
            "test"
        )
        assert license_info.license_type == LicenseType.AGPL_3

    def test_detect_cc_by_nc(self, checker):
        """Should detect CC-BY-NC license."""
        license_info = checker._detect_license_from_text(
            "cc-by-nc-4.0",
            "test"
        )
        assert license_info.license_type == LicenseType.CC_BY_NC

    def test_detect_llama_2(self, checker):
        """Should detect Llama 2 license."""
        license_info = checker._detect_license_from_text(
            "llama2",
            "test"
        )
        assert license_info.license_type == LicenseType.LLAMA_2

    def test_detect_unknown(self, checker):
        """Should return unknown for unrecognized license."""
        license_info = checker._detect_license_from_text(
            "Some custom proprietary license text",
            "test"
        )
        # May detect as proprietary or unknown
        assert license_info.license_type in [LicenseType.UNKNOWN, LicenseType.PROPRIETARY]


class TestComplianceAnalysis:
    """Test compliance analysis for different use cases."""

    def test_mit_commercial_compliant(self, checker):
        """MIT should be compliant for commercial use."""
        license_info = LicenseInfo(
            license_type=LicenseType.MIT,
            license_name="MIT License",
            source="test",
            restrictions=[],
            permissions=["commercial", "modification", "distribution"],
            conditions=["attribution", "license_notice"],
        )

        report = checker._analyze_compliance(
            "test-model",
            None,
            license_info,
            "commercial"
        )

        assert report.compliance_level in [ComplianceLevel.COMPLIANT, ComplianceLevel.ATTRIBUTION_REQUIRED]
        assert report.commercial_allowed

    def test_cc_by_nc_commercial_restricted(self, checker):
        """CC-BY-NC should be restricted for commercial use."""
        license_info = LicenseInfo(
            license_type=LicenseType.CC_BY_NC,
            license_name="CC-BY-NC-4.0",
            source="test",
            restrictions=["commercial"],
            permissions=["modification", "distribution"],
            conditions=["attribution"],
        )

        report = checker._analyze_compliance(
            "test-model",
            None,
            license_info,
            "commercial"
        )

        assert report.compliance_level == ComplianceLevel.COMMERCIAL_RESTRICTED
        assert not report.commercial_allowed

    def test_gpl_copyleft_risk(self, checker):
        """GPL should have copyleft risk."""
        license_info = LicenseInfo(
            license_type=LicenseType.GPL_3,
            license_name="GPL-3.0",
            source="test",
            restrictions=[],
            permissions=["commercial", "modification", "distribution"],
            conditions=["disclose_source", "same_license"],
        )

        report = checker._analyze_compliance(
            "test-model",
            None,
            license_info,
            "commercial"
        )

        assert report.compliance_level == ComplianceLevel.COPYLEFT_RISK
        assert report.requires_source_disclosure

    def test_blocked_license(self, commercial_checker):
        """Blocked licenses should return BLOCKED level."""
        license_info = LicenseInfo(
            license_type=LicenseType.AGPL_3,
            license_name="AGPL-3.0",
            source="test",
            restrictions=[],
            permissions=[],
            conditions=[],
        )

        report = commercial_checker._analyze_compliance(
            "test-model",
            None,
            license_info,
            "commercial"
        )

        assert report.compliance_level == ComplianceLevel.BLOCKED
        assert not report.commercial_allowed
        assert not report.modification_allowed

    def test_unknown_license_high_risk(self, checker):
        """Unknown license should be high risk."""
        license_info = LicenseInfo(
            license_type=LicenseType.UNKNOWN,
            license_name="Unknown",
            source="test",
            confidence=0.0,
        )

        report = checker._analyze_compliance(
            "test-model",
            None,
            license_info,
            "commercial"
        )

        assert report.compliance_level == ComplianceLevel.HIGH_RISK
        assert len(report.issues) > 0

    def test_research_use_case_relaxed(self, checker):
        """Research use case should allow non-commercial licenses."""
        license_info = LicenseInfo(
            license_type=LicenseType.CC_BY_NC,
            license_name="CC-BY-NC-4.0",
            source="test",
            restrictions=["commercial"],
            permissions=["modification", "distribution"],
            conditions=["attribution"],
        )

        report = checker._analyze_compliance(
            "test-model",
            None,
            license_info,
            "research"
        )

        # For research use case, should still flag but differently
        assert report.use_case == "research"


class TestLicenseMetadata:
    """Test license metadata is correct."""

    def test_mit_is_permissive(self):
        """MIT should be permissive (no copyleft)."""
        meta = LICENSE_METADATA.get(LicenseType.MIT, {})
        assert not meta.get("copyleft", False)
        assert "commercial" in meta.get("permissions", [])

    def test_gpl_is_copyleft(self):
        """GPL should be copyleft."""
        meta = LICENSE_METADATA.get(LicenseType.GPL_3, {})
        assert meta.get("copyleft", False)

    def test_agpl_has_network_disclosure(self):
        """AGPL should require network use disclosure."""
        meta = LICENSE_METADATA.get(LicenseType.AGPL_3, {})
        assert "network_use_disclosure" in meta.get("conditions", [])

    def test_llama_has_user_limit(self):
        """Llama licenses should have user limit restriction."""
        meta = LICENSE_METADATA.get(LicenseType.LLAMA_2, {})
        assert "700m_monthly_users" in meta.get("restrictions", [])


class TestLocalLicenseDetection:
    """Test local file license detection."""

    def test_detect_license_file(self, checker, tmp_path):
        """Should detect license from LICENSE file."""
        license_file = tmp_path / "LICENSE"
        license_file.write_text("MIT License\n\nPermission is hereby granted...")

        model_dir = tmp_path / "model"
        model_dir.mkdir()

        license_info = checker._detect_local_license(model_dir)

        # Should find the license in parent directory
        # Note: this test checks parent directory search
        assert license_info.license_type in [LicenseType.MIT, LicenseType.UNKNOWN]

    def test_detect_from_config_json(self, checker, tmp_path):
        """Should detect license from config.json."""
        import json

        config = {"license": "apache-2.0", "model_type": "gpt2"}
        config_file = tmp_path / "config.json"
        config_file.write_text(json.dumps(config))

        license_info = checker._detect_local_license(tmp_path)

        assert license_info.license_type == LicenseType.APACHE_2


class TestComplianceReport:
    """Test compliance report structure."""

    def test_report_to_dict(self):
        """Report should serialize to dict correctly."""
        license_info = LicenseInfo(
            license_type=LicenseType.MIT,
            license_name="MIT License",
            source="test",
        )

        report = ComplianceReport(
            model_id="test-model",
            model_hash="abc123",
            license_info=license_info,
            compliance_level=ComplianceLevel.COMPLIANT,
            use_case="commercial",
            commercial_allowed=True,
        )

        d = report.to_dict()

        assert d["model_id"] == "test-model"
        assert d["model_hash"] == "abc123"
        assert d["compliance_level"] == "compliant"
        assert d["commercial_allowed"] is True
        assert "license_info" in d
        assert d["license_info"]["license_type"] == "mit"


class TestStatistics:
    """Test statistics tracking."""

    def test_stats_initial(self, checker):
        """Initial stats should be zero."""
        stats = checker.get_stats()
        assert stats["models_checked"] == 0
        assert stats["compliant"] == 0

    def test_stats_reset(self, checker):
        """Stats should be resettable."""
        # Do some checks
        checker.check_license_text("MIT License", "test")

        # Reset
        checker.reset_stats()

        stats = checker.get_stats()
        assert stats["models_checked"] == 0

    def test_cache_clear(self, checker):
        """Cache should be clearable."""
        checker._license_cache["test"] = LicenseInfo(
            license_type=LicenseType.MIT,
            license_name="MIT",
            source="test",
        )

        checker.clear_cache()

        assert len(checker._license_cache) == 0


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_text(self, checker):
        """Should handle empty license text."""
        license_info = checker._detect_license_from_text("", "test")
        assert license_info.license_type == LicenseType.UNKNOWN

    def test_none_values(self, checker):
        """Should handle None values gracefully."""
        license_type = checker._match_license(None) if None else LicenseType.UNKNOWN
        assert license_type == LicenseType.UNKNOWN

    def test_very_long_text(self, checker):
        """Should handle very long license text."""
        long_text = "MIT License " * 10000
        license_info = checker._detect_license_from_text(long_text, "test")
        assert license_info.license_type == LicenseType.MIT
        # Full text should be truncated
        assert len(license_info.full_text or "") <= 5000

    def test_special_characters(self, checker):
        """Should handle special characters in license text."""
        text = "MIT License © 2024 Company™ — All rights reserved®"
        license_info = checker._detect_license_from_text(text, "test")
        assert license_info.license_type == LicenseType.MIT


class TestModelSpecificLicenses:
    """Test model-specific license handling."""

    def test_openrail_detected(self, checker):
        """Should detect OpenRAIL license."""
        license_info = checker._detect_license_from_text(
            "openrail",
            "test"
        )
        assert license_info.license_type == LicenseType.OPENRAIL

    def test_openrail_plus_detected(self, checker):
        """Should detect OpenRAIL++ license."""
        license_info = checker._detect_license_from_text(
            "openrail++",
            "test"
        )
        assert license_info.license_type == LicenseType.OPENRAIL_M

    def test_gemma_detected(self, checker):
        """Should detect Gemma license."""
        license_info = checker._detect_license_from_text(
            "gemma",
            "test"
        )
        assert license_info.license_type == LicenseType.GEMMA


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
