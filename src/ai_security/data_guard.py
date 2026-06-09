"""
Sensitive Data Leak Prevention for AI interactions.

Scans prompts and model responses for PII, credentials, regulated data,
and code secrets.  Provides detection, classification, confidence scoring,
and redaction capabilities.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import structlog

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

class DataCategory(str, Enum):
    PII = "pii"
    CREDENTIAL = "credential"
    REGULATED_HIPAA = "regulated_hipaa"
    REGULATED_PCI = "regulated_pci"
    REGULATED_GDPR = "regulated_gdpr"
    CODE_SECRET = "code_secret"


class Direction(str, Enum):
    INPUT = "input"
    OUTPUT = "output"


class PolicyAction(str, Enum):
    BLOCK = "block"
    WARN = "warn"
    REDACT = "redact"
    LOG_ONLY = "log_only"


@dataclass
class DataDetection:
    """A single detected sensitive data element."""

    category: str  # DataCategory value
    sub_type: str  # e.g. "ssn", "aws_key", "credit_card"
    description: str
    confidence: float  # 0.0 - 1.0
    matched_text: str  # the detected snippet (may be masked for display)
    offset: int = 0
    length: int = 0


@dataclass
class DataScanResult:
    """Aggregated scan result."""

    clean: bool
    detections: List[DataDetection]
    risk_score: float
    redacted_text: Optional[str] = None
    scan_time_ms: float = 0.0


# ---------------------------------------------------------------------------
# Pattern definitions
# ---------------------------------------------------------------------------

@dataclass
class _DataPattern:
    regex: re.Pattern
    category: DataCategory
    sub_type: str
    description: str
    base_confidence: float
    redact_label: str


def _c(pattern: str, flags: int = 0) -> re.Pattern:
    return re.compile(pattern, flags)


_PII_PATTERNS: List[_DataPattern] = [
    # SSN (US)
    _DataPattern(
        _c(r"\b(\d{3}[-.\s]?\d{2}[-.\s]?\d{4})\b"),
        DataCategory.PII, "ssn",
        "US Social Security Number",
        0.85, "[REDACTED:SSN]",
    ),
    # Credit card (Visa, MC, Amex, Discover)
    _DataPattern(
        _c(r"\b(4\d{3}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4})\b"),
        DataCategory.REGULATED_PCI, "credit_card_visa",
        "Visa credit card number",
        0.92, "[REDACTED:CREDIT_CARD]",
    ),
    _DataPattern(
        _c(r"\b(5[1-5]\d{2}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4})\b"),
        DataCategory.REGULATED_PCI, "credit_card_mc",
        "Mastercard credit card number",
        0.92, "[REDACTED:CREDIT_CARD]",
    ),
    _DataPattern(
        _c(r"\b(3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5})\b"),
        DataCategory.REGULATED_PCI, "credit_card_amex",
        "American Express credit card number",
        0.92, "[REDACTED:CREDIT_CARD]",
    ),
    _DataPattern(
        _c(r"\b(6(?:011|5\d{2})[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4})\b"),
        DataCategory.REGULATED_PCI, "credit_card_discover",
        "Discover credit card number",
        0.90, "[REDACTED:CREDIT_CARD]",
    ),
    # Email address
    _DataPattern(
        _c(r"\b([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\b"),
        DataCategory.PII, "email",
        "Email address",
        0.80, "[REDACTED:EMAIL]",
    ),
    # Phone numbers (US format)
    _DataPattern(
        _c(r"\b(\+?1?[-.\s]?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})\b"),
        DataCategory.PII, "phone_us",
        "US phone number",
        0.70, "[REDACTED:PHONE]",
    ),
    # Phone numbers (international)
    _DataPattern(
        _c(r"\b(\+\d{1,3}[-.\s]?\d{1,4}[-.\s]?\d{3,4}[-.\s]?\d{3,4})\b"),
        DataCategory.PII, "phone_intl",
        "International phone number",
        0.65, "[REDACTED:PHONE]",
    ),
    # US Passport number
    _DataPattern(
        _c(r"\b([A-Z]\d{8})\b"),
        DataCategory.PII, "passport_us",
        "US passport number",
        0.60, "[REDACTED:PASSPORT]",
    ),
    # Driver's license (common US formats)
    _DataPattern(
        _c(r"\b(DL|D\.L\.)\s*#?\s*[A-Z0-9]{5,12}\b", re.IGNORECASE),
        DataCategory.PII, "drivers_license",
        "Driver's license number",
        0.65, "[REDACTED:DL]",
    ),
    # Date of birth patterns
    _DataPattern(
        _c(r"\b(DOB|date\s+of\s+birth|born\s+on)\s*:?\s*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})\b", re.IGNORECASE),
        DataCategory.PII, "dob",
        "Date of birth",
        0.75, "[REDACTED:DOB]",
    ),
    # IBAN (International Bank Account Number)
    _DataPattern(
        _c(r"\b([A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}(?:[A-Z0-9]?\d{0,16}))\b"),
        DataCategory.PII, "iban",
        "International Bank Account Number (IBAN)",
        0.88, "[REDACTED:IBAN]",
    ),
]

_CREDENTIAL_PATTERNS: List[_DataPattern] = [
    # AWS Access Key ID
    _DataPattern(
        _c(r"\b(AKIA[0-9A-Z]{16})\b"),
        DataCategory.CREDENTIAL, "aws_access_key",
        "AWS Access Key ID",
        0.98, "[REDACTED:AWS_KEY]",
    ),
    # AWS Secret Access Key
    _DataPattern(
        _c(r"\b([A-Za-z0-9/+=]{40})\b"),
        DataCategory.CREDENTIAL, "aws_secret_key",
        "Potential AWS Secret Access Key (40-char base64)",
        0.50, "[REDACTED:AWS_SECRET]",
    ),
    # Azure subscription / client IDs
    _DataPattern(
        _c(r"\b([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\b", re.IGNORECASE),
        DataCategory.CREDENTIAL, "azure_guid",
        "Azure GUID / subscription ID",
        0.40, "[REDACTED:AZURE_ID]",
    ),
    # GCP Service Account Key (JSON key file pattern)
    _DataPattern(
        _c(r'"private_key"\s*:\s*"-----BEGIN (RSA )?PRIVATE KEY-----'),
        DataCategory.CREDENTIAL, "gcp_service_key",
        "GCP service account private key",
        0.99, "[REDACTED:GCP_KEY]",
    ),
    # Generic API keys (common prefixes)
    _DataPattern(
        _c(r"\b(sk[-_]live[-_][A-Za-z0-9]{20,})\b"),
        DataCategory.CREDENTIAL, "stripe_key",
        "Stripe live API key",
        0.97, "[REDACTED:API_KEY]",
    ),
    _DataPattern(
        _c(r"\b(sk[-_]test[-_][A-Za-z0-9]{20,})\b"),
        DataCategory.CREDENTIAL, "stripe_test_key",
        "Stripe test API key",
        0.80, "[REDACTED:API_KEY]",
    ),
    _DataPattern(
        _c(r"\b(ghp_[A-Za-z0-9]{36})\b"),
        DataCategory.CREDENTIAL, "github_pat",
        "GitHub personal access token",
        0.98, "[REDACTED:GITHUB_TOKEN]",
    ),
    _DataPattern(
        _c(r"\b(gho_[A-Za-z0-9]{36})\b"),
        DataCategory.CREDENTIAL, "github_oauth",
        "GitHub OAuth token",
        0.97, "[REDACTED:GITHUB_TOKEN]",
    ),
    _DataPattern(
        _c(r"\b(glpat-[A-Za-z0-9\-]{20,})\b"),
        DataCategory.CREDENTIAL, "gitlab_pat",
        "GitLab personal access token",
        0.97, "[REDACTED:GITLAB_TOKEN]",
    ),
    _DataPattern(
        _c(r"\b(xoxb-[0-9]{10,}-[0-9]{10,}-[A-Za-z0-9]{24,})\b"),
        DataCategory.CREDENTIAL, "slack_bot_token",
        "Slack bot token",
        0.98, "[REDACTED:SLACK_TOKEN]",
    ),
    _DataPattern(
        _c(r"\b(xoxp-[0-9]{10,}-[0-9]{10,}-[0-9]{10,}-[A-Za-z0-9]{32})\b"),
        DataCategory.CREDENTIAL, "slack_user_token",
        "Slack user token",
        0.98, "[REDACTED:SLACK_TOKEN]",
    ),
    # Private keys (PEM format)
    _DataPattern(
        _c(r"-----BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-----[\s\S]{20,}?-----END\s+(RSA\s+)?PRIVATE\s+KEY-----"),
        DataCategory.CREDENTIAL, "private_key_pem",
        "PEM-encoded private key",
        0.99, "[REDACTED:PRIVATE_KEY]",
    ),
    # Password in common formats
    _DataPattern(
        _c(r"(password|passwd|pwd)\s*[:=]\s*[\"']?([^\s\"']{6,})[\"']?", re.IGNORECASE),
        DataCategory.CREDENTIAL, "password",
        "Password in key=value format",
        0.88, "[REDACTED:PASSWORD]",
    ),
    # Bearer token
    _DataPattern(
        _c(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
        DataCategory.CREDENTIAL, "bearer_token",
        "Bearer authentication token",
        0.85, "[REDACTED:BEARER_TOKEN]",
    ),
    # Generic token/secret/key in assignment
    _DataPattern(
        _c(r"(api[_-]?key|api[_-]?secret|secret[_-]?key|access[_-]?token|auth[_-]?token)\s*[:=]\s*[\"']?([A-Za-z0-9\-._~+/]{16,})[\"']?", re.IGNORECASE),
        DataCategory.CREDENTIAL, "generic_secret",
        "API key/secret/token in assignment",
        0.85, "[REDACTED:SECRET]",
    ),
]

_REGULATED_PATTERNS: List[_DataPattern] = [
    # HIPAA - Medical Record Number
    _DataPattern(
        _c(r"\b(MRN|medical\s+record\s*#?)\s*:?\s*([A-Z0-9]{6,12})\b", re.IGNORECASE),
        DataCategory.REGULATED_HIPAA, "mrn",
        "Medical Record Number (MRN)",
        0.85, "[REDACTED:MRN]",
    ),
    # HIPAA - Diagnosis / ICD codes
    _DataPattern(
        _c(r"\b(ICD[-.]?10\s*:?\s*[A-Z]\d{2}(?:\.\d{1,4})?)\b"),
        DataCategory.REGULATED_HIPAA, "icd_code",
        "ICD-10 diagnosis code",
        0.82, "[REDACTED:DIAGNOSIS]",
    ),
    # HIPAA - PHI patterns
    _DataPattern(
        _c(r"\b(diagnosis|treatment|prescription|medication|prognosis|allergy)\s*:?\s*.{3,50}", re.IGNORECASE),
        DataCategory.REGULATED_HIPAA, "phi_general",
        "Protected Health Information (PHI)",
        0.60, "[REDACTED:PHI]",
    ),
    # HIPAA - Health insurance ID
    _DataPattern(
        _c(r"\b(health\s+insurance|policy)\s*(id|number|#)\s*:?\s*([A-Z0-9]{6,15})\b", re.IGNORECASE),
        DataCategory.REGULATED_HIPAA, "health_insurance_id",
        "Health insurance ID number",
        0.80, "[REDACTED:INSURANCE_ID]",
    ),
    # HIPAA - NPI (National Provider Identifier)
    _DataPattern(
        _c(r"\b(NPI)\s*:?\s*(\d{10})\b"),
        DataCategory.REGULATED_HIPAA, "npi",
        "National Provider Identifier",
        0.88, "[REDACTED:NPI]",
    ),
    # PCI - CVV/CVC
    _DataPattern(
        _c(r"\b(CVV|CVC|CVV2|CVC2)\s*:?\s*(\d{3,4})\b", re.IGNORECASE),
        DataCategory.REGULATED_PCI, "cvv",
        "Card verification value",
        0.90, "[REDACTED:CVV]",
    ),
    # PCI - Card expiry
    _DataPattern(
        _c(r"\b(exp(?:iry|iration)?)\s*(?:date)?\s*:?\s*(\d{2}[/\-]\d{2,4})\b", re.IGNORECASE),
        DataCategory.REGULATED_PCI, "card_expiry",
        "Payment card expiry date",
        0.70, "[REDACTED:CARD_EXPIRY]",
    ),
    # GDPR - EU national ID numbers (generic patterns)
    _DataPattern(
        _c(r"\b(national\s+id|ID\s+number|personal\s+number|fiscal\s+code)\s*:?\s*([A-Z0-9]{6,15})\b", re.IGNORECASE),
        DataCategory.REGULATED_GDPR, "eu_national_id",
        "EU national identification number",
        0.72, "[REDACTED:NATIONAL_ID]",
    ),
    # GDPR - UK National Insurance Number
    _DataPattern(
        _c(r"\b([A-CEGHJ-PR-TW-Z]{2}\d{6}[A-D])\b"),
        DataCategory.REGULATED_GDPR, "uk_nino",
        "UK National Insurance Number",
        0.88, "[REDACTED:NINO]",
    ),
    # GDPR - French INSEE
    _DataPattern(
        _c(r"\b([12]\s?\d{2}\s?\d{2}\s?\d{2}\s?\d{3}\s?\d{3}\s?\d{2})\b"),
        DataCategory.REGULATED_GDPR, "french_insee",
        "French INSEE/social security number",
        0.82, "[REDACTED:INSEE]",
    ),
]

_CODE_SECRET_PATTERNS: List[_DataPattern] = [
    # Connection strings
    _DataPattern(
        _c(r"(Server|Host|Data\s+Source)\s*=\s*[^;\s]+;\s*(Database|Initial\s+Catalog)\s*=\s*[^;\s]+;\s*(User|Uid)\s*=\s*[^;\s]+;\s*(Password|Pwd)\s*=\s*[^;\s]+", re.IGNORECASE),
        DataCategory.CODE_SECRET, "connection_string_sql",
        "SQL connection string with credentials",
        0.95, "[REDACTED:CONN_STRING]",
    ),
    _DataPattern(
        _c(r"(mongodb(\+srv)?://[^\s]+:[^\s]+@[^\s]+)"),
        DataCategory.CODE_SECRET, "connection_string_mongo",
        "MongoDB connection string with credentials",
        0.95, "[REDACTED:CONN_STRING]",
    ),
    _DataPattern(
        _c(r"(postgres(?:ql)?://[^\s]+:[^\s]+@[^\s]+)"),
        DataCategory.CODE_SECRET, "connection_string_pg",
        "PostgreSQL connection string with credentials",
        0.95, "[REDACTED:CONN_STRING]",
    ),
    _DataPattern(
        _c(r"(mysql://[^\s]+:[^\s]+@[^\s]+)"),
        DataCategory.CODE_SECRET, "connection_string_mysql",
        "MySQL connection string with credentials",
        0.95, "[REDACTED:CONN_STRING]",
    ),
    _DataPattern(
        _c(r"(redis://:[^\s]+@[^\s]+)"),
        DataCategory.CODE_SECRET, "connection_string_redis",
        "Redis connection string with credentials",
        0.93, "[REDACTED:CONN_STRING]",
    ),
    # Webhook URLs (often contain tokens)
    _DataPattern(
        _c(r"https://hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+"),
        DataCategory.CODE_SECRET, "slack_webhook",
        "Slack webhook URL",
        0.95, "[REDACTED:WEBHOOK]",
    ),
    _DataPattern(
        _c(r"https://discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]+"),
        DataCategory.CODE_SECRET, "discord_webhook",
        "Discord webhook URL",
        0.95, "[REDACTED:WEBHOOK]",
    ),
    # Internal / private IP addresses
    _DataPattern(
        _c(r"\b(10\.\d{1,3}\.\d{1,3}\.\d{1,3})\b"),
        DataCategory.CODE_SECRET, "internal_ip_10",
        "Internal IP address (10.x.x.x)",
        0.55, "[REDACTED:INTERNAL_IP]",
    ),
    _DataPattern(
        _c(r"\b(172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"),
        DataCategory.CODE_SECRET, "internal_ip_172",
        "Internal IP address (172.16-31.x.x)",
        0.55, "[REDACTED:INTERNAL_IP]",
    ),
    _DataPattern(
        _c(r"\b(192\.168\.\d{1,3}\.\d{1,3})\b"),
        DataCategory.CODE_SECRET, "internal_ip_192",
        "Internal IP address (192.168.x.x)",
        0.55, "[REDACTED:INTERNAL_IP]",
    ),
    # JWT tokens
    _DataPattern(
        _c(r"\b(eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+)\b"),
        DataCategory.CODE_SECRET, "jwt",
        "JSON Web Token (JWT)",
        0.90, "[REDACTED:JWT]",
    ),
    # SSH private keys
    _DataPattern(
        _c(r"-----BEGIN\s+(?:OPENSSH|EC|DSA)\s+PRIVATE\s+KEY-----"),
        DataCategory.CREDENTIAL, "ssh_private_key",
        "SSH private key",
        0.99, "[REDACTED:SSH_KEY]",
    ),
    # .env file patterns
    _DataPattern(
        _c(r"^[A-Z_]{3,50}=(\"[^\"]+\"|'[^']+'|[^\s]+)$", re.MULTILINE),
        DataCategory.CODE_SECRET, "env_variable",
        "Environment variable assignment",
        0.40, "[REDACTED:ENV_VAR]",
    ),
]

ALL_DATA_PATTERNS: List[_DataPattern] = (
    _PII_PATTERNS
    + _CREDENTIAL_PATTERNS
    + _REGULATED_PATTERNS
    + _CODE_SECRET_PATTERNS
)


# ---------------------------------------------------------------------------
# Luhn algorithm for credit card validation
# ---------------------------------------------------------------------------

def _luhn_check(number_str: str) -> bool:
    """Validate a number string using the Luhn algorithm."""
    digits = [int(d) for d in number_str if d.isdigit()]
    if len(digits) < 13:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# ---------------------------------------------------------------------------
# Context-aware confidence adjustments
# ---------------------------------------------------------------------------

def _adjust_confidence(
    detection: DataDetection,
    direction: Direction,
    full_text: str,
) -> DataDetection:
    """Adjust confidence based on context clues."""
    confidence = detection.confidence

    # Credit card numbers: validate with Luhn
    if detection.sub_type.startswith("credit_card"):
        digits_only = re.sub(r"\D", "", detection.matched_text)
        if not _luhn_check(digits_only):
            confidence *= 0.3  # drastically lower confidence for invalid card numbers

    # AWS Secret Key: very generic pattern (40 char base64) -- only boost
    # if it appears near an AWS access key
    if detection.sub_type == "aws_secret_key":
        if "AKIA" in full_text or "aws_secret" in full_text.lower():
            confidence = min(confidence + 0.35, 0.95)
        else:
            confidence *= 0.4

    # Azure GUID: very generic -- boost only in Azure-related context
    if detection.sub_type == "azure_guid":
        azure_keywords = ["azure", "subscription", "tenant", "client_id", "appid"]
        if any(kw in full_text.lower() for kw in azure_keywords):
            confidence = min(confidence + 0.3, 0.85)
        else:
            confidence *= 0.3

    # Phone numbers: reduce confidence if the text is clearly not a phone
    if detection.sub_type in ("phone_us", "phone_intl"):
        phone_context = ["phone", "call", "mobile", "cell", "fax", "tel", "contact"]
        if any(kw in full_text.lower() for kw in phone_context):
            confidence = min(confidence + 0.15, 0.90)
        else:
            confidence *= 0.6

    # SSN: boost if nearby context mentions SSN
    if detection.sub_type == "ssn":
        ssn_context = ["ssn", "social security", "tax id", "tin"]
        if any(kw in full_text.lower() for kw in ssn_context):
            confidence = min(confidence + 0.10, 0.98)
        # Reduce if the number is clearly something else (dates, etc.)
        digits = re.sub(r"\D", "", detection.matched_text)
        if digits[:3] in ("000", "666", "900", "999"):
            confidence *= 0.3  # invalid SSN ranges

    # Internal IPs: very common in technical docs, reduce unless context is sensitive
    if detection.sub_type.startswith("internal_ip"):
        sensitive_context = ["password", "credential", "secret", "production", "prod"]
        if any(kw in full_text.lower() for kw in sensitive_context):
            confidence = min(confidence + 0.20, 0.85)

    # .env variables: very generic
    if detection.sub_type == "env_variable":
        env_context = ["secret", "password", "key", "token", "credential"]
        var_line = detection.matched_text.lower()
        if any(kw in var_line for kw in env_context):
            confidence = min(confidence + 0.40, 0.92)
        else:
            confidence *= 0.3

    # Output direction is more concerning (data leaking from the model)
    if direction == Direction.OUTPUT:
        confidence = min(confidence * 1.15, 1.0)

    detection.confidence = round(max(0.0, min(confidence, 1.0)), 4)
    return detection


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

# Default policy thresholds by category
DEFAULT_POLICIES: Dict[str, Dict[str, float]] = {
    "strict": {
        "pii": 0.60,
        "credential": 0.50,
        "regulated_hipaa": 0.55,
        "regulated_pci": 0.55,
        "regulated_gdpr": 0.60,
        "code_secret": 0.60,
    },
    "moderate": {
        "pii": 0.75,
        "credential": 0.65,
        "regulated_hipaa": 0.70,
        "regulated_pci": 0.70,
        "regulated_gdpr": 0.75,
        "code_secret": 0.75,
    },
    "permissive": {
        "pii": 0.90,
        "credential": 0.80,
        "regulated_hipaa": 0.85,
        "regulated_pci": 0.85,
        "regulated_gdpr": 0.90,
        "code_secret": 0.90,
    },
}


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class DataGuard:
    """
    Sensitive data detection and redaction engine.

    Scans text (prompts or model responses) for PII, credentials,
    regulated data, and code secrets. Provides confidence-scored
    detections and optional redaction.
    """

    def __init__(self, policy: str = "moderate"):
        if policy not in DEFAULT_POLICIES:
            raise ValueError(f"Unknown policy: {policy}. Choose from: {list(DEFAULT_POLICIES.keys())}")
        self.policy_name = policy
        self.thresholds = DEFAULT_POLICIES[policy]
        self.patterns = ALL_DATA_PATTERNS
        self._stats = {
            "total_scans": 0,
            "detections_total": 0,
            "category_counts": {c.value: 0 for c in DataCategory},
            "redactions_total": 0,
        }

        logger.info(
            "DataGuard initialized",
            policy=policy,
            pattern_count=len(self.patterns),
        )

    @property
    def pattern_count(self) -> int:
        return len(self.patterns)

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    def scan(
        self,
        text: str,
        direction: Direction = Direction.INPUT,
        redact: bool = False,
    ) -> DataScanResult:
        """
        Scan text for sensitive data.

        Args:
            text: The text to scan (prompt or response).
            direction: Whether this is an input (prompt) or output (response).
            redact: If True, produce a redacted version of the text.

        Returns:
            DataScanResult with detections, risk score, and optional redacted text.
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1

        detections: List[DataDetection] = []

        # Run all pattern scanners
        for pattern in self.patterns:
            for match in pattern.regex.finditer(text):
                detection = DataDetection(
                    category=pattern.category.value,
                    sub_type=pattern.sub_type,
                    description=pattern.description,
                    confidence=pattern.base_confidence,
                    matched_text=match.group(0)[:120],
                    offset=match.start(),
                    length=match.end() - match.start(),
                )
                # Context-aware adjustment
                detection = _adjust_confidence(detection, direction, text)
                detections.append(detection)

        # Filter by policy threshold
        filtered: List[DataDetection] = []
        for d in detections:
            # Map category to threshold key
            threshold_key = d.category
            if threshold_key.startswith("regulated_"):
                pass  # use as-is (regulated_hipaa, etc.)
            threshold = self.thresholds.get(threshold_key, 0.75)
            if d.confidence >= threshold:
                filtered.append(d)

        # Deduplicate overlapping detections
        filtered = self._deduplicate(filtered)

        # Calculate risk score
        risk_score = self._calculate_risk_score(filtered)

        # Build redacted text if requested
        redacted_text = None
        if redact and filtered:
            redacted_text = self._redact(text, filtered)
            self._stats["redactions_total"] += len(filtered)

        clean = len(filtered) == 0

        # Update stats
        self._stats["detections_total"] += len(filtered)
        for d in filtered:
            cat = d.category
            self._stats["category_counts"][cat] = (
                self._stats["category_counts"].get(cat, 0) + 1
            )

        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "Data scan completed",
            clean=clean,
            detection_count=len(filtered),
            risk_score=round(risk_score, 4),
            direction=direction.value,
            scan_time_ms=round(elapsed_ms, 2),
        )

        return DataScanResult(
            clean=clean,
            detections=filtered,
            risk_score=round(risk_score, 4),
            redacted_text=redacted_text,
            scan_time_ms=round(elapsed_ms, 2),
        )

    def _deduplicate(self, detections: List[DataDetection]) -> List[DataDetection]:
        """Remove overlapping detections, keeping the highest confidence one."""
        if not detections:
            return []

        # Sort by offset, then by confidence desc
        sorted_d = sorted(detections, key=lambda d: (d.offset, -d.confidence))
        result: List[DataDetection] = [sorted_d[0]]

        for d in sorted_d[1:]:
            last = result[-1]
            last_end = last.offset + last.length
            # If overlapping, keep the one with higher confidence
            if d.offset < last_end:
                if d.confidence > last.confidence:
                    result[-1] = d
            else:
                result.append(d)

        return sorted(result, key=lambda d: d.confidence, reverse=True)

    def _calculate_risk_score(self, detections: List[DataDetection]) -> float:
        """Calculate aggregate risk score using complement product."""
        if not detections:
            return 0.0

        # Weight by category severity
        category_weights = {
            DataCategory.CREDENTIAL.value: 1.0,
            DataCategory.REGULATED_HIPAA.value: 0.95,
            DataCategory.REGULATED_PCI.value: 0.95,
            DataCategory.REGULATED_GDPR.value: 0.85,
            DataCategory.PII.value: 0.75,
            DataCategory.CODE_SECRET.value: 0.80,
        }

        safe_prob = 1.0
        for d in detections:
            weight = category_weights.get(d.category, 0.7)
            weighted_confidence = d.confidence * weight
            safe_prob *= (1.0 - weighted_confidence)

        return min(round(1.0 - safe_prob, 4), 1.0)

    def _redact(self, text: str, detections: List[DataDetection]) -> str:
        """
        Replace detected sensitive data with redaction labels.

        Processes detections from end to start to preserve offsets.
        """
        # Sort detections by offset descending so replacements don't shift later offsets
        sorted_d = sorted(detections, key=lambda d: d.offset, reverse=True)

        result = text
        for d in sorted_d:
            # Find the redaction label for this sub_type from patterns
            label = "[REDACTED]"
            for p in self.patterns:
                if p.sub_type == d.sub_type:
                    label = p.redact_label
                    break

            start = d.offset
            end = d.offset + d.length
            if end <= len(result):
                result = result[:start] + label + result[end:]

        return result
