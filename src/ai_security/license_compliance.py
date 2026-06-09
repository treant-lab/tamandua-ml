"""
Model License Compliance Detection.

Detects and tracks AI model licenses to ensure compliance with:
- Open source licenses (GPL, LGPL, AGPL, Apache, MIT, BSD)
- Commercial restrictions (non-commercial, research-only)
- HuggingFace model licenses
- Custom/proprietary licenses

MITRE ATLAS: AML.T0049 (IP Theft), AML.T0051 (Model Supply Chain)
"""

import re
import json
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional
from pathlib import Path
import logging

import httpx

logger = logging.getLogger(__name__)


class LicenseType(str, Enum):
    """License categories by restriction level."""

    # Permissive (generally safe for commercial use)
    MIT = "mit"
    APACHE_2 = "apache-2.0"
    BSD_2 = "bsd-2-clause"
    BSD_3 = "bsd-3-clause"
    UNLICENSE = "unlicense"
    CC0 = "cc0-1.0"
    WTFPL = "wtfpl"

    # Copyleft (requires source disclosure)
    GPL_2 = "gpl-2.0"
    GPL_3 = "gpl-3.0"
    LGPL_2_1 = "lgpl-2.1"
    LGPL_3 = "lgpl-3.0"
    AGPL_3 = "agpl-3.0"
    MPL_2 = "mpl-2.0"

    # Non-commercial / Research
    CC_BY_NC = "cc-by-nc-4.0"
    CC_BY_NC_SA = "cc-by-nc-sa-4.0"
    CC_BY_NC_ND = "cc-by-nc-nd-4.0"
    OPENRAIL = "openrail"
    OPENRAIL_M = "openrail++"
    LLAMA_2 = "llama2"
    LLAMA_3 = "llama3"
    GEMMA = "gemma"

    # Proprietary / Unknown
    PROPRIETARY = "proprietary"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


class ComplianceLevel(str, Enum):
    """License compliance risk levels."""

    COMPLIANT = "compliant"           # Safe for intended use
    ATTRIBUTION_REQUIRED = "attribution_required"  # Need to add attribution
    COPYLEFT_RISK = "copyleft_risk"   # May require source disclosure
    COMMERCIAL_RESTRICTED = "commercial_restricted"  # Cannot use commercially
    HIGH_RISK = "high_risk"           # Legal review required
    BLOCKED = "blocked"               # Cannot use at all


@dataclass
class LicenseInfo:
    """Information about a model's license."""

    license_type: LicenseType
    license_name: str
    source: str  # Where license info was found
    url: Optional[str] = None
    full_text: Optional[str] = None
    restrictions: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    detected_at: datetime = field(default_factory=datetime.now)
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "license_type": self.license_type.value,
            "license_name": self.license_name,
            "source": self.source,
            "url": self.url,
            "restrictions": self.restrictions,
            "permissions": self.permissions,
            "conditions": self.conditions,
            "detected_at": self.detected_at.isoformat(),
            "confidence": self.confidence,
        }


@dataclass
class ComplianceReport:
    """License compliance analysis report."""

    model_id: str
    model_hash: Optional[str]
    license_info: LicenseInfo
    compliance_level: ComplianceLevel
    use_case: str  # commercial, research, internal
    issues: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    requires_attribution: bool = False
    requires_source_disclosure: bool = False
    commercial_allowed: bool = True
    modification_allowed: bool = True
    distribution_allowed: bool = True
    analyzed_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_hash": self.model_hash,
            "license_info": self.license_info.to_dict(),
            "compliance_level": self.compliance_level.value,
            "use_case": self.use_case,
            "issues": self.issues,
            "recommendations": self.recommendations,
            "requires_attribution": self.requires_attribution,
            "requires_source_disclosure": self.requires_source_disclosure,
            "commercial_allowed": self.commercial_allowed,
            "modification_allowed": self.modification_allowed,
            "distribution_allowed": self.distribution_allowed,
            "analyzed_at": self.analyzed_at.isoformat(),
        }


# License metadata for compliance checks
LICENSE_METADATA = {
    # Permissive licenses
    LicenseType.MIT: {
        "name": "MIT License",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "license_notice"],
        "restrictions": [],
        "copyleft": False,
    },
    LicenseType.APACHE_2: {
        "name": "Apache License 2.0",
        "permissions": ["commercial", "modification", "distribution", "private_use", "patent_use"],
        "conditions": ["attribution", "license_notice", "state_changes"],
        "restrictions": ["trademark_use"],
        "copyleft": False,
    },
    LicenseType.BSD_2: {
        "name": "BSD 2-Clause License",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "license_notice"],
        "restrictions": [],
        "copyleft": False,
    },
    LicenseType.BSD_3: {
        "name": "BSD 3-Clause License",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "license_notice"],
        "restrictions": ["endorsement"],
        "copyleft": False,
    },

    # Copyleft licenses
    LicenseType.GPL_2: {
        "name": "GNU General Public License v2.0",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["disclose_source", "same_license", "license_notice", "state_changes"],
        "restrictions": ["liability", "warranty"],
        "copyleft": True,
    },
    LicenseType.GPL_3: {
        "name": "GNU General Public License v3.0",
        "permissions": ["commercial", "modification", "distribution", "private_use", "patent_use"],
        "conditions": ["disclose_source", "same_license", "license_notice", "state_changes"],
        "restrictions": ["liability", "warranty"],
        "copyleft": True,
    },
    LicenseType.AGPL_3: {
        "name": "GNU Affero General Public License v3.0",
        "permissions": ["commercial", "modification", "distribution", "private_use", "patent_use"],
        "conditions": ["disclose_source", "same_license", "license_notice", "state_changes", "network_use_disclosure"],
        "restrictions": ["liability", "warranty"],
        "copyleft": True,
    },
    LicenseType.LGPL_3: {
        "name": "GNU Lesser General Public License v3.0",
        "permissions": ["commercial", "modification", "distribution", "private_use", "patent_use"],
        "conditions": ["disclose_source", "same_license_library", "license_notice"],
        "restrictions": ["liability", "warranty"],
        "copyleft": True,  # Weak copyleft
    },

    # Non-commercial licenses
    LicenseType.CC_BY_NC: {
        "name": "Creative Commons Attribution-NonCommercial 4.0",
        "permissions": ["modification", "distribution", "private_use"],
        "conditions": ["attribution", "license_notice"],
        "restrictions": ["commercial"],
        "copyleft": False,
    },
    LicenseType.CC_BY_NC_SA: {
        "name": "Creative Commons Attribution-NonCommercial-ShareAlike 4.0",
        "permissions": ["modification", "distribution", "private_use"],
        "conditions": ["attribution", "license_notice", "same_license"],
        "restrictions": ["commercial"],
        "copyleft": True,
    },
    LicenseType.CC_BY_NC_ND: {
        "name": "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0",
        "permissions": ["distribution", "private_use"],
        "conditions": ["attribution", "license_notice"],
        "restrictions": ["commercial", "modification"],
        "copyleft": False,
    },

    # Model-specific licenses
    LicenseType.OPENRAIL: {
        "name": "OpenRAIL License",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "use_restrictions"],
        "restrictions": ["harmful_use"],
        "copyleft": False,
    },
    LicenseType.OPENRAIL_M: {
        "name": "OpenRAIL++ License",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "use_restrictions", "derivative_restrictions"],
        "restrictions": ["harmful_use"],
        "copyleft": False,
    },
    LicenseType.LLAMA_2: {
        "name": "Llama 2 Community License",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "use_restrictions", "monthly_user_limit"],
        "restrictions": ["harmful_use", "700m_monthly_users"],
        "copyleft": False,
    },
    LicenseType.LLAMA_3: {
        "name": "Llama 3 Community License",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "use_restrictions", "monthly_user_limit"],
        "restrictions": ["harmful_use", "700m_monthly_users"],
        "copyleft": False,
    },
    LicenseType.GEMMA: {
        "name": "Gemma Terms of Use",
        "permissions": ["commercial", "modification", "distribution", "private_use"],
        "conditions": ["attribution", "use_restrictions"],
        "restrictions": ["harmful_use", "competitive_model_training"],
        "copyleft": False,
    },
}

# License detection patterns
LICENSE_PATTERNS = {
    # SPDX identifiers
    r'\bMIT\b': LicenseType.MIT,
    r'\bApache[- ]2\.0\b': LicenseType.APACHE_2,
    r'\bapache-2\.0\b': LicenseType.APACHE_2,
    r'\bBSD[- ]2[- ]Clause\b': LicenseType.BSD_2,
    r'\bBSD[- ]3[- ]Clause\b': LicenseType.BSD_3,
    r'\bGPL[- ]?2\.0\b': LicenseType.GPL_2,
    r'\bGPL[- ]?3\.0\b': LicenseType.GPL_3,
    r'\bgpl-3\.0\b': LicenseType.GPL_3,
    r'\bAGPL[- ]?3\.0\b': LicenseType.AGPL_3,
    r'\bagpl-3\.0\b': LicenseType.AGPL_3,
    r'\bLGPL[- ]?3\.0\b': LicenseType.LGPL_3,
    r'\bMPL[- ]?2\.0\b': LicenseType.MPL_2,
    r'\bCC[- ]BY[- ]NC[- ]4\.0\b': LicenseType.CC_BY_NC,
    r'\bcc-by-nc-4\.0\b': LicenseType.CC_BY_NC,
    r'\bCC[- ]BY[- ]NC[- ]SA[- ]4\.0\b': LicenseType.CC_BY_NC_SA,
    r'\bCC[- ]BY[- ]NC[- ]ND[- ]4\.0\b': LicenseType.CC_BY_NC_ND,
    r'\bCC0[- ]1\.0\b': LicenseType.CC0,
    r'\bUnlicense\b': LicenseType.UNLICENSE,

    # Model-specific
    r'\bopenrail\+\+\b': LicenseType.OPENRAIL_M,
    r'\bopenrail\b': LicenseType.OPENRAIL,
    r'\bllama[- ]?2\b': LicenseType.LLAMA_2,
    r'\bllama[- ]?3\b': LicenseType.LLAMA_3,
    r'\bgemma\b': LicenseType.GEMMA,

    # Full names
    r'GNU General Public License v3': LicenseType.GPL_3,
    r'GNU General Public License v2': LicenseType.GPL_2,
    r'GNU Affero General Public License': LicenseType.AGPL_3,
    r'Creative Commons Attribution-NonCommercial': LicenseType.CC_BY_NC,
}


class LicenseComplianceChecker:
    """
    Checks AI model license compliance.

    Detects licenses from:
    - HuggingFace model cards
    - Model config files
    - License files in model directories
    - Embedded metadata
    """

    def __init__(
        self,
        huggingface_token: Optional[str] = None,
        blocked_licenses: Optional[list[LicenseType]] = None,
        require_attribution_tracking: bool = True,
    ):
        """
        Initialize the license compliance checker.

        Args:
            huggingface_token: HuggingFace API token for model card access
            blocked_licenses: Licenses that should be blocked entirely
            require_attribution_tracking: Whether to track attribution requirements
        """
        self.huggingface_token = huggingface_token
        self.blocked_licenses = blocked_licenses or [
            LicenseType.AGPL_3,  # Network copyleft is risky
        ]
        self.require_attribution_tracking = require_attribution_tracking

        # Statistics
        self.stats = {
            "models_checked": 0,
            "compliant": 0,
            "attribution_required": 0,
            "copyleft_risk": 0,
            "commercial_restricted": 0,
            "blocked": 0,
            "unknown_license": 0,
        }

        # License cache
        self._license_cache: dict[str, LicenseInfo] = {}

    async def check_huggingface_model(
        self,
        model_id: str,
        use_case: str = "commercial",
    ) -> ComplianceReport:
        """
        Check license compliance for a HuggingFace model.

        Args:
            model_id: HuggingFace model ID (e.g., "meta-llama/Llama-2-7b")
            use_case: Intended use case (commercial, research, internal)

        Returns:
            ComplianceReport with analysis results
        """
        self.stats["models_checked"] += 1

        # Check cache
        if model_id in self._license_cache:
            license_info = self._license_cache[model_id]
        else:
            license_info = await self._fetch_huggingface_license(model_id)
            self._license_cache[model_id] = license_info

        return self._analyze_compliance(model_id, None, license_info, use_case)

    def check_local_model(
        self,
        model_path: str,
        use_case: str = "commercial",
    ) -> ComplianceReport:
        """
        Check license compliance for a local model.

        Args:
            model_path: Path to model directory or file
            use_case: Intended use case

        Returns:
            ComplianceReport with analysis results
        """
        self.stats["models_checked"] += 1

        path = Path(model_path)
        model_hash = self._compute_model_hash(path)
        license_info = self._detect_local_license(path)

        return self._analyze_compliance(
            str(path), model_hash, license_info, use_case
        )

    def check_license_text(
        self,
        license_text: str,
        model_id: str = "unknown",
        use_case: str = "commercial",
    ) -> ComplianceReport:
        """
        Check license compliance from raw license text.

        Args:
            license_text: The license text to analyze
            model_id: Model identifier for reporting
            use_case: Intended use case

        Returns:
            ComplianceReport with analysis results
        """
        self.stats["models_checked"] += 1

        license_info = self._detect_license_from_text(license_text, "provided_text")
        return self._analyze_compliance(model_id, None, license_info, use_case)

    async def _fetch_huggingface_license(self, model_id: str) -> LicenseInfo:
        """Fetch license info from HuggingFace Hub."""
        try:
            headers = {}
            if self.huggingface_token:
                headers["Authorization"] = f"Bearer {self.huggingface_token}"

            # Fetch model card
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"https://huggingface.co/api/models/{model_id}",
                    headers=headers,
                    timeout=30.0,
                )

                if response.status_code != 200:
                    logger.warning(f"Failed to fetch model {model_id}: {response.status_code}")
                    return LicenseInfo(
                        license_type=LicenseType.UNKNOWN,
                        license_name="Unknown",
                        source="huggingface_api_error",
                        confidence=0.0,
                    )

                data = response.json()

            # Extract license from model card
            license_str = data.get("cardData", {}).get("license", "")
            if not license_str:
                license_str = data.get("license", "")

            if license_str:
                license_type = self._match_license(license_str)
                metadata = LICENSE_METADATA.get(license_type, {})

                return LicenseInfo(
                    license_type=license_type,
                    license_name=metadata.get("name", license_str),
                    source="huggingface_model_card",
                    url=f"https://huggingface.co/{model_id}",
                    restrictions=metadata.get("restrictions", []),
                    permissions=metadata.get("permissions", []),
                    conditions=metadata.get("conditions", []),
                    confidence=0.95 if license_type != LicenseType.UNKNOWN else 0.3,
                )

            # Try to read LICENSE file
            try:
                license_response = await client.get(
                    f"https://huggingface.co/{model_id}/raw/main/LICENSE",
                    headers=headers,
                    timeout=10.0,
                )
                if license_response.status_code == 200:
                    return self._detect_license_from_text(
                        license_response.text,
                        "huggingface_license_file",
                    )
            except Exception:
                pass

            return LicenseInfo(
                license_type=LicenseType.UNKNOWN,
                license_name="Unknown",
                source="huggingface_not_found",
                url=f"https://huggingface.co/{model_id}",
                confidence=0.0,
            )

        except Exception as e:
            logger.error(f"Error fetching HuggingFace license: {e}")
            return LicenseInfo(
                license_type=LicenseType.UNKNOWN,
                license_name="Unknown",
                source="huggingface_error",
                confidence=0.0,
            )

    def _detect_local_license(self, model_path: Path) -> LicenseInfo:
        """Detect license from local model files."""
        # Search for license files
        license_files = [
            "LICENSE", "LICENSE.txt", "LICENSE.md",
            "COPYING", "COPYING.txt",
            "license", "license.txt", "license.md",
        ]

        search_dirs = [model_path] if model_path.is_dir() else [model_path.parent]

        for search_dir in search_dirs:
            for license_file in license_files:
                license_path = search_dir / license_file
                if license_path.exists():
                    try:
                        content = license_path.read_text(encoding="utf-8", errors="ignore")
                        return self._detect_license_from_text(
                            content, f"local_file:{license_path}"
                        )
                    except Exception as e:
                        logger.warning(f"Error reading license file: {e}")

        # Check config files for license info
        config_files = ["config.json", "model_card.json", "README.md"]
        for search_dir in search_dirs:
            for config_file in config_files:
                config_path = search_dir / config_file
                if config_path.exists():
                    try:
                        content = config_path.read_text(encoding="utf-8", errors="ignore")

                        if config_file.endswith(".json"):
                            data = json.loads(content)
                            license_str = data.get("license", "")
                            if license_str:
                                license_type = self._match_license(license_str)
                                metadata = LICENSE_METADATA.get(license_type, {})
                                return LicenseInfo(
                                    license_type=license_type,
                                    license_name=metadata.get("name", license_str),
                                    source=f"local_config:{config_path}",
                                    restrictions=metadata.get("restrictions", []),
                                    permissions=metadata.get("permissions", []),
                                    conditions=metadata.get("conditions", []),
                                    confidence=0.9,
                                )
                        else:
                            # Search README for license info
                            license_match = re.search(
                                r'license[:\s]+([^\n]+)',
                                content,
                                re.IGNORECASE
                            )
                            if license_match:
                                license_type = self._match_license(license_match.group(1))
                                if license_type != LicenseType.UNKNOWN:
                                    metadata = LICENSE_METADATA.get(license_type, {})
                                    return LicenseInfo(
                                        license_type=license_type,
                                        license_name=metadata.get("name", license_match.group(1)),
                                        source=f"local_readme:{config_path}",
                                        restrictions=metadata.get("restrictions", []),
                                        permissions=metadata.get("permissions", []),
                                        conditions=metadata.get("conditions", []),
                                        confidence=0.7,
                                    )
                    except Exception as e:
                        logger.warning(f"Error reading config file: {e}")

        return LicenseInfo(
            license_type=LicenseType.UNKNOWN,
            license_name="Unknown",
            source="local_not_found",
            confidence=0.0,
        )

    def _detect_license_from_text(
        self,
        text: str,
        source: str,
    ) -> LicenseInfo:
        """Detect license type from license text."""
        license_type = self._match_license(text)
        metadata = LICENSE_METADATA.get(license_type, {})

        # Extract key terms for unknown licenses
        restrictions = []
        if license_type == LicenseType.UNKNOWN:
            if re.search(r'non[- ]?commercial', text, re.IGNORECASE):
                restrictions.append("commercial")
            if re.search(r'no[- ]?derivatives?', text, re.IGNORECASE):
                restrictions.append("modification")
            if re.search(r'share[- ]?alike|copyleft', text, re.IGNORECASE):
                restrictions.append("same_license_required")

        return LicenseInfo(
            license_type=license_type,
            license_name=metadata.get("name", "Custom License"),
            source=source,
            full_text=text[:5000] if len(text) > 5000 else text,
            restrictions=metadata.get("restrictions", restrictions),
            permissions=metadata.get("permissions", []),
            conditions=metadata.get("conditions", []),
            confidence=0.85 if license_type != LicenseType.UNKNOWN else 0.4,
        )

    def _match_license(self, text: str) -> LicenseType:
        """Match text to a known license type."""
        text_lower = text.lower()

        # Check exact SPDX identifiers first
        for pattern, license_type in LICENSE_PATTERNS.items():
            if re.search(pattern, text, re.IGNORECASE):
                return license_type

        # Check for common license names
        if "mit" in text_lower and "license" in text_lower:
            return LicenseType.MIT
        if "apache" in text_lower and "2.0" in text_lower:
            return LicenseType.APACHE_2
        if "gpl" in text_lower:
            if "agpl" in text_lower or "affero" in text_lower:
                return LicenseType.AGPL_3
            if "lgpl" in text_lower or "lesser" in text_lower:
                return LicenseType.LGPL_3
            if "3" in text_lower:
                return LicenseType.GPL_3
            return LicenseType.GPL_2
        if "bsd" in text_lower:
            if "3" in text_lower or "three" in text_lower:
                return LicenseType.BSD_3
            return LicenseType.BSD_2
        if "creative commons" in text_lower:
            if "noncommercial" in text_lower or "nc" in text_lower:
                if "sharealike" in text_lower or "sa" in text_lower:
                    return LicenseType.CC_BY_NC_SA
                if "noderivatives" in text_lower or "nd" in text_lower:
                    return LicenseType.CC_BY_NC_ND
                return LicenseType.CC_BY_NC
            return LicenseType.CC0

        # Check for proprietary indicators
        if "proprietary" in text_lower or "all rights reserved" in text_lower:
            return LicenseType.PROPRIETARY

        return LicenseType.UNKNOWN

    def _analyze_compliance(
        self,
        model_id: str,
        model_hash: Optional[str],
        license_info: LicenseInfo,
        use_case: str,
    ) -> ComplianceReport:
        """Analyze compliance for a given license and use case."""
        issues = []
        recommendations = []

        metadata = LICENSE_METADATA.get(license_info.license_type, {})

        # Check if license is blocked
        if license_info.license_type in self.blocked_licenses:
            self.stats["blocked"] += 1
            return ComplianceReport(
                model_id=model_id,
                model_hash=model_hash,
                license_info=license_info,
                compliance_level=ComplianceLevel.BLOCKED,
                use_case=use_case,
                issues=[f"License {license_info.license_type.value} is blocked by policy"],
                recommendations=["Find an alternative model with a compliant license"],
                commercial_allowed=False,
                modification_allowed=False,
                distribution_allowed=False,
            )

        # Check for unknown license
        if license_info.license_type == LicenseType.UNKNOWN:
            self.stats["unknown_license"] += 1
            issues.append("License could not be determined")
            recommendations.append("Verify license manually before use")
            recommendations.append("Contact model author for license clarification")

            return ComplianceReport(
                model_id=model_id,
                model_hash=model_hash,
                license_info=license_info,
                compliance_level=ComplianceLevel.HIGH_RISK,
                use_case=use_case,
                issues=issues,
                recommendations=recommendations,
                commercial_allowed=False,  # Assume no until verified
                modification_allowed=False,
                distribution_allowed=False,
            )

        # Check commercial restrictions
        commercial_allowed = "commercial" not in license_info.restrictions
        if use_case == "commercial" and not commercial_allowed:
            self.stats["commercial_restricted"] += 1
            issues.append(f"License {license_info.license_name} prohibits commercial use")
            recommendations.append("Use for research/internal purposes only")
            recommendations.append("Seek commercial license from model author")

            return ComplianceReport(
                model_id=model_id,
                model_hash=model_hash,
                license_info=license_info,
                compliance_level=ComplianceLevel.COMMERCIAL_RESTRICTED,
                use_case=use_case,
                issues=issues,
                recommendations=recommendations,
                commercial_allowed=False,
                modification_allowed="modification" not in license_info.restrictions,
                distribution_allowed=True,
                requires_attribution="attribution" in license_info.conditions,
            )

        # Check copyleft requirements
        requires_source_disclosure = metadata.get("copyleft", False)
        if requires_source_disclosure:
            self.stats["copyleft_risk"] += 1
            issues.append(f"License {license_info.license_name} has copyleft requirements")

            if "network_use_disclosure" in license_info.conditions:
                issues.append("AGPL requires source disclosure for network services")
                recommendations.append("Consult legal for AGPL compliance")
            else:
                recommendations.append("Ensure derivative works use same license")
                recommendations.append("Prepare to disclose source code if distributing")

            return ComplianceReport(
                model_id=model_id,
                model_hash=model_hash,
                license_info=license_info,
                compliance_level=ComplianceLevel.COPYLEFT_RISK,
                use_case=use_case,
                issues=issues,
                recommendations=recommendations,
                commercial_allowed=commercial_allowed,
                modification_allowed=True,
                distribution_allowed=True,
                requires_attribution="attribution" in license_info.conditions,
                requires_source_disclosure=True,
            )

        # Check attribution requirements
        requires_attribution = "attribution" in license_info.conditions
        if requires_attribution:
            self.stats["attribution_required"] += 1
            issues.append("License requires attribution")
            recommendations.append("Add attribution in documentation/UI")
            recommendations.append(f"Include license notice: {license_info.license_name}")

            return ComplianceReport(
                model_id=model_id,
                model_hash=model_hash,
                license_info=license_info,
                compliance_level=ComplianceLevel.ATTRIBUTION_REQUIRED,
                use_case=use_case,
                issues=issues,
                recommendations=recommendations,
                commercial_allowed=commercial_allowed,
                modification_allowed="modification" not in license_info.restrictions,
                distribution_allowed=True,
                requires_attribution=True,
            )

        # License is compliant
        self.stats["compliant"] += 1
        return ComplianceReport(
            model_id=model_id,
            model_hash=model_hash,
            license_info=license_info,
            compliance_level=ComplianceLevel.COMPLIANT,
            use_case=use_case,
            issues=[],
            recommendations=[],
            commercial_allowed=commercial_allowed,
            modification_allowed=True,
            distribution_allowed=True,
            requires_attribution=requires_attribution,
        )

    def _compute_model_hash(self, path: Path) -> Optional[str]:
        """Compute hash of model file(s)."""
        try:
            if path.is_file():
                hasher = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(8192), b""):
                        hasher.update(chunk)
                return hasher.hexdigest()[:16]
            elif path.is_dir():
                # Hash all model files
                hasher = hashlib.sha256()
                for model_file in sorted(path.glob("*.bin")) + sorted(path.glob("*.safetensors")):
                    hasher.update(model_file.name.encode())
                    hasher.update(str(model_file.stat().st_size).encode())
                return hasher.hexdigest()[:16] if hasher.digest_size > 0 else None
            return None
        except Exception:
            return None

    def get_stats(self) -> dict:
        """Get compliance check statistics."""
        return self.stats.copy()

    def reset_stats(self) -> None:
        """Reset statistics."""
        for key in self.stats:
            self.stats[key] = 0

    def clear_cache(self) -> None:
        """Clear the license cache."""
        self._license_cache.clear()


# Convenience function for API
async def check_model_license(
    model_id: str,
    use_case: str = "commercial",
    huggingface_token: Optional[str] = None,
) -> dict:
    """
    Check license compliance for a model.

    Args:
        model_id: HuggingFace model ID or local path
        use_case: Intended use case (commercial, research, internal)
        huggingface_token: Optional HuggingFace API token

    Returns:
        Compliance report as dict
    """
    checker = LicenseComplianceChecker(huggingface_token=huggingface_token)

    if "/" in model_id and not Path(model_id).exists():
        # Looks like a HuggingFace model ID
        report = await checker.check_huggingface_model(model_id, use_case)
    else:
        # Local path
        report = checker.check_local_model(model_id, use_case)

    return report.to_dict()
