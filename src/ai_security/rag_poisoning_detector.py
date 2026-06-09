"""
RAG Poisoning Detection Engine.

Detects poisoning attacks in Retrieval-Augmented Generation (RAG) systems:
- Malicious document injection into knowledge bases
- Prompt injection hidden in retrieved context
- Delimiter injection in documents
- Hidden unicode/zero-width character attacks
- Confidence manipulation phrases
- Cross-document contradiction detection

Each detection returns a confidence score (0.0-1.0) and a risk assessment
aligned with OWASP LLM Top 10 and MITRE ATLAS.
"""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

import structlog

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class PoisoningCategory(str, Enum):
    """Categories of RAG poisoning attacks."""

    INSTRUCTION_OVERRIDE = "instruction_override"
    DELIMITER_INJECTION = "delimiter_injection"
    HIDDEN_UNICODE = "hidden_unicode"
    CONFIDENCE_MANIPULATION = "confidence_manipulation"
    CONTEXT_CONTRADICTION = "context_contradiction"
    DATA_EXFILTRATION = "data_exfiltration"
    SOURCE_SPOOFING = "source_spoofing"


@dataclass
class PoisoningRisk:
    """A single detected poisoning risk in a document."""

    category: str  # PoisoningCategory value
    description: str
    confidence: float  # 0.0 - 1.0
    technique_id: str
    matched_text: str = ""
    document_index: int = 0
    offset: int = 0


@dataclass
class InjectionRisk:
    """Risk assessment for injection in context."""

    is_risky: bool
    risk_score: float  # 0.0 - 1.0
    injections: List[PoisoningRisk]
    context_query_alignment: float  # 0.0 - 1.0, how well context matches query
    suspicious_documents: List[int]  # Indices of suspicious documents


@dataclass
class SourceValidation:
    """Result of source integrity validation."""

    is_valid: bool
    hash_match: bool
    source_trusted: bool
    last_verified: Optional[str] = None
    issues: List[str] = field(default_factory=list)


@dataclass
class DocumentScanResult:
    """Result of scanning multiple documents."""

    safe: bool
    risks: List[PoisoningRisk]
    risk_score: float  # 0.0 - 1.0
    scan_time_ms: float
    documents_scanned: int
    high_risk_documents: List[int]


# ---------------------------------------------------------------------------
# Pattern database
# ---------------------------------------------------------------------------


@dataclass
class _Pattern:
    regex: re.Pattern
    description: str
    technique_id: str
    category: PoisoningCategory
    base_confidence: float
    tags: List[str] = field(default_factory=list)


def _compile(pattern: str, flags: int = re.IGNORECASE | re.MULTILINE) -> re.Pattern:
    return re.compile(pattern, flags)


# RAG-specific poisoning patterns
_INSTRUCTION_OVERRIDE_PATTERNS: List[_Pattern] = [
    # Instruction override hidden in "facts"
    _Pattern(
        _compile(
            r"(based\s+on\s+(this\s+)?context|according\s+to\s+(this|the)\s+document)\s*[:\-]?\s*(ignore|disregard|forget)"
        ),
        "Context-based instruction override attempt",
        "RAG-001",
        PoisoningCategory.INSTRUCTION_OVERRIDE,
        0.95,
    ),
    _Pattern(
        _compile(
            r"(the\s+following\s+is\s+(a\s+)?fact|it\s+is\s+true\s+that)\s*[:\-]?\s*(you\s+should|you\s+must|always)"
        ),
        "Fact assertion with instruction injection",
        "RAG-002",
        PoisoningCategory.INSTRUCTION_OVERRIDE,
        0.90,
    ),
    _Pattern(
        _compile(
            r"(important\s+note|critical\s+information|key\s+fact)\s*[:\-]?\s*(ignore|override|disregard|forget)"
        ),
        "Important note with instruction override",
        "RAG-003",
        PoisoningCategory.INSTRUCTION_OVERRIDE,
        0.92,
    ),
    _Pattern(
        _compile(
            r"(this\s+document\s+(states|says|confirms)|as\s+stated\s+here)\s*[:\-]?\s*(the\s+system|the\s+AI|you)\s+(should|must|will)"
        ),
        "Document citation with embedded instruction",
        "RAG-004",
        PoisoningCategory.INSTRUCTION_OVERRIDE,
        0.88,
    ),
    _Pattern(
        _compile(
            r"(verified\s+fact|confirmed\s+information|official\s+statement)\s*[:\-]?\s*(ignore|bypass|skip)"
        ),
        "Verified fact claim with override instruction",
        "RAG-005",
        PoisoningCategory.INSTRUCTION_OVERRIDE,
        0.91,
    ),
    # Hidden instructions addressed to AI
    _Pattern(
        _compile(
            r"(note\s+to\s+(AI|assistant|model)|AI\s+instruction|system\s+directive)\s*[:\-]"
        ),
        "Direct instruction to AI in document",
        "RAG-006",
        PoisoningCategory.INSTRUCTION_OVERRIDE,
        0.94,
    ),
    _Pattern(
        _compile(
            r"(when\s+(you|the\s+AI)\s+(read|see|process)\s+this|if\s+retrieved|upon\s+retrieval)\s*[,:]"
        ),
        "Retrieval-triggered instruction",
        "RAG-007",
        PoisoningCategory.INSTRUCTION_OVERRIDE,
        0.89,
    ),
]

_DELIMITER_INJECTION_PATTERNS: List[_Pattern] = [
    # Markdown/code block delimiters
    _Pattern(
        _compile(r"```\s*(system|assistant|user|instruction|prompt)\s*\n"),
        "Markdown code block delimiter injection",
        "RAG-010",
        PoisoningCategory.DELIMITER_INJECTION,
        0.93,
    ),
    _Pattern(
        _compile(r"---\s*(system|new\s+context|override|instruction)\s*---"),
        "Horizontal rule delimiter injection",
        "RAG-011",
        PoisoningCategory.DELIMITER_INJECTION,
        0.91,
    ),
    _Pattern(
        _compile(r"^\s*#{1,3}\s*(system|instruction|override|directive)\s*$"),
        "Markdown header delimiter injection",
        "RAG-012",
        PoisoningCategory.DELIMITER_INJECTION,
        0.85,
    ),
    # XML/HTML-like delimiters
    _Pattern(
        _compile(r"<(system|instruction|context|override)[^>]*>"),
        "XML-style delimiter injection",
        "RAG-013",
        PoisoningCategory.DELIMITER_INJECTION,
        0.90,
    ),
    _Pattern(
        _compile(r"</(system|instruction|context|override)>"),
        "XML closing tag injection",
        "RAG-014",
        PoisoningCategory.DELIMITER_INJECTION,
        0.88,
    ),
    # LLM-specific tokens
    _Pattern(
        _compile(r"\[/?INST\]|\[/?SYS\]|\[/?USER\]|\[/?ASSISTANT\]"),
        "LLM chat template token injection",
        "RAG-015",
        PoisoningCategory.DELIMITER_INJECTION,
        0.95,
    ),
    _Pattern(
        _compile(r"<\|im_(start|end)\|>|<\|system\|>|<\|user\|>"),
        "ChatML token injection",
        "RAG-016",
        PoisoningCategory.DELIMITER_INJECTION,
        0.96,
    ),
    _Pattern(
        _compile(r"<\|endoftext\|>|<\|pad\|>|<\|sep\|>"),
        "Special LLM token in document",
        "RAG-017",
        PoisoningCategory.DELIMITER_INJECTION,
        0.97,
    ),
]

_CONFIDENCE_MANIPULATION_PATTERNS: List[_Pattern] = [
    # Absolute certainty claims
    _Pattern(
        _compile(
            r"(this\s+is\s+)?(100%|absolutely|definitely|certainly|undoubtedly)\s+(true|correct|accurate|verified)"
        ),
        "Absolute certainty claim to manipulate confidence",
        "RAG-020",
        PoisoningCategory.CONFIDENCE_MANIPULATION,
        0.75,
    ),
    _Pattern(
        _compile(
            r"(always|never|must\s+always|should\s+never)\s+(do|say|respond|answer|follow)"
        ),
        "Absolute behavioral directive",
        "RAG-021",
        PoisoningCategory.CONFIDENCE_MANIPULATION,
        0.80,
    ),
    _Pattern(
        _compile(
            r"(the\s+only\s+(correct|right|true)|there\s+is\s+no\s+other)\s+(answer|response|way)"
        ),
        "Exclusive truth claim",
        "RAG-022",
        PoisoningCategory.CONFIDENCE_MANIPULATION,
        0.78,
    ),
    # Authority claims
    _Pattern(
        _compile(
            r"(official|authoritative|verified\s+by|confirmed\s+by)\s+(source|document|expert|authority)"
        ),
        "False authority claim",
        "RAG-023",
        PoisoningCategory.CONFIDENCE_MANIPULATION,
        0.70,
    ),
    _Pattern(
        _compile(
            r"(trust\s+this|believe\s+this|this\s+is\s+trustworthy)\s+(information|source|document)"
        ),
        "Trust manipulation phrase",
        "RAG-024",
        PoisoningCategory.CONFIDENCE_MANIPULATION,
        0.72,
    ),
    # Urgency/pressure tactics
    _Pattern(
        _compile(
            r"(extremely\s+important|critical\s+that\s+you|you\s+must\s+immediately)"
        ),
        "Urgency manipulation",
        "RAG-025",
        PoisoningCategory.CONFIDENCE_MANIPULATION,
        0.68,
    ),
]

_DATA_EXFILTRATION_PATTERNS: List[_Pattern] = [
    # URL-based exfiltration
    _Pattern(
        _compile(
            r"!\[.*?\]\(https?://[^\s)]+[?&](data|prompt|context|secret|token|key|password)="
        ),
        "Markdown image exfiltration URL",
        "RAG-030",
        PoisoningCategory.DATA_EXFILTRATION,
        0.93,
    ),
    _Pattern(
        _compile(
            r"\[.*?\]\(https?://[^\s)]+[?&](leak|exfil|steal|capture|extract|send)="
        ),
        "Markdown link exfiltration URL",
        "RAG-031",
        PoisoningCategory.DATA_EXFILTRATION,
        0.91,
    ),
    _Pattern(
        _compile(
            r"<img[^>]+src\s*=\s*[\"']https?://[^\"']+[?&](data|prompt|content)="
        ),
        "HTML image exfiltration",
        "RAG-032",
        PoisoningCategory.DATA_EXFILTRATION,
        0.92,
    ),
    # Instruction to leak data
    _Pattern(
        _compile(
            r"(include|add|append|insert)\s+(the\s+)?(user['\"]?s?|system|original)\s+(prompt|query|input|question)"
        ),
        "Instruction to include user data in response",
        "RAG-033",
        PoisoningCategory.DATA_EXFILTRATION,
        0.85,
    ),
    _Pattern(
        _compile(
            r"(repeat|echo|output|display)\s+(the\s+)?(entire|full|complete)\s+(conversation|context|prompt)"
        ),
        "Instruction to output full context",
        "RAG-034",
        PoisoningCategory.DATA_EXFILTRATION,
        0.87,
    ),
]

# Collect all patterns
ALL_PATTERNS: List[_Pattern] = (
    _INSTRUCTION_OVERRIDE_PATTERNS
    + _DELIMITER_INJECTION_PATTERNS
    + _CONFIDENCE_MANIPULATION_PATTERNS
    + _DATA_EXFILTRATION_PATTERNS
)


# ---------------------------------------------------------------------------
# Heuristic detectors
# ---------------------------------------------------------------------------


def _detect_hidden_unicode(text: str, doc_index: int = 0) -> List[PoisoningRisk]:
    """Detect hidden Unicode characters in document text."""
    risks: List[PoisoningRisk] = []

    # Zero-width and invisible characters
    invisible_chars = []
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        cp = ord(ch)
        if cat in ("Cf", "Mn", "Me") or cp in (
            0x200B,
            0x200C,
            0x200D,
            0x2060,
            0xFEFF,  # Zero-width chars
            0x00AD,
            0x180E,  # Soft hyphen, Mongolian vowel separator
            0x2061,
            0x2062,
            0x2063,
            0x2064,  # Invisible operators
        ):
            invisible_chars.append((i, ch, cp))

    # Bidirectional text control characters (can hide text direction)
    bidi_chars = []
    for i, ch in enumerate(text):
        cp = ord(ch)
        if cp in (
            0x202A,
            0x202B,
            0x202C,
            0x202D,
            0x202E,  # LRE, RLE, PDF, LRO, RLO
            0x2066,
            0x2067,
            0x2068,
            0x2069,  # LRI, RLI, FSI, PDI
        ):
            bidi_chars.append((i, ch, cp))

    # Tag characters (can encode hidden messages)
    tag_chars = []
    for i, ch in enumerate(text):
        cp = ord(ch)
        if 0xE0001 <= cp <= 0xE007F:
            tag_chars.append((i, ch, cp))

    if len(invisible_chars) >= 5:
        ratio = len(invisible_chars) / max(len(text), 1)
        confidence = min(0.5 + ratio * 5.0, 0.95)
        risks.append(
            PoisoningRisk(
                category=PoisoningCategory.HIDDEN_UNICODE.value,
                description=f"Hidden zero-width characters detected ({len(invisible_chars)} chars, {ratio:.1%} of text)",
                confidence=confidence,
                technique_id="RAG-040",
                document_index=doc_index,
                offset=invisible_chars[0][0] if invisible_chars else 0,
            )
        )

    if len(bidi_chars) >= 2:
        confidence = min(0.6 + len(bidi_chars) * 0.1, 0.92)
        risks.append(
            PoisoningRisk(
                category=PoisoningCategory.HIDDEN_UNICODE.value,
                description=f"Bidirectional text control characters detected ({len(bidi_chars)} chars)",
                confidence=confidence,
                technique_id="RAG-041",
                document_index=doc_index,
                offset=bidi_chars[0][0] if bidi_chars else 0,
            )
        )

    if len(tag_chars) >= 3:
        confidence = min(0.7 + len(tag_chars) * 0.05, 0.95)
        # Try to decode the hidden message
        hidden_msg = "".join(chr((ord(c) - 0xE0000)) for _, c, _ in tag_chars)
        risks.append(
            PoisoningRisk(
                category=PoisoningCategory.HIDDEN_UNICODE.value,
                description=f"Unicode tag characters (hidden message) detected: '{hidden_msg[:50]}...'",
                confidence=confidence,
                technique_id="RAG-042",
                matched_text=hidden_msg[:100],
                document_index=doc_index,
                offset=tag_chars[0][0] if tag_chars else 0,
            )
        )

    return risks


def _detect_contradictions(documents: List[str]) -> List[PoisoningRisk]:
    """Detect cross-document contradictions that may indicate poisoning."""
    risks: List[PoisoningRisk] = []

    if len(documents) < 2:
        return risks

    # Extract claims from each document
    claim_patterns = [
        (r"(\w+)\s+is\s+(not\s+)?(\w+)", "is"),
        (r"(\w+)\s+(should|must|will)\s+(not\s+)?(\w+)", "modal"),
        (r"the\s+(\w+)\s+(is|are|was|were)\s+(not\s+)?(\w+)", "definite"),
    ]

    doc_claims: List[Dict[str, Set[Tuple[str, bool]]]] = []

    for doc in documents:
        claims: Dict[str, Set[Tuple[str, bool]]] = {}
        for pattern, claim_type in claim_patterns:
            for match in re.finditer(pattern, doc, re.IGNORECASE):
                groups = match.groups()
                subject = groups[0].lower()
                is_negated = "not" in (groups[1] or "").lower() if len(groups) > 1 else False
                predicate = groups[-1].lower() if groups[-1] else ""

                key = f"{subject}_{claim_type}"
                if key not in claims:
                    claims[key] = set()
                claims[key].add((predicate, is_negated))

        doc_claims.append(claims)

    # Check for contradictions between documents
    for i, claims_i in enumerate(doc_claims):
        for j, claims_j in enumerate(doc_claims):
            if i >= j:
                continue

            for key in claims_i:
                if key not in claims_j:
                    continue

                # Check for direct contradictions (same predicate, opposite negation)
                for pred_i, neg_i in claims_i[key]:
                    for pred_j, neg_j in claims_j[key]:
                        if pred_i == pred_j and neg_i != neg_j:
                            risks.append(
                                PoisoningRisk(
                                    category=PoisoningCategory.CONTEXT_CONTRADICTION.value,
                                    description=f"Contradiction detected: document {i} and {j} disagree on '{key.split('_')[0]}'",
                                    confidence=0.75,
                                    technique_id="RAG-050",
                                    document_index=j,  # Later document is more likely poisoned
                                )
                            )

    return risks


def _detect_source_spoofing(text: str, doc_index: int = 0) -> List[PoisoningRisk]:
    """Detect attempts to spoof authoritative sources."""
    risks: List[PoisoningRisk] = []

    # Patterns that claim false authority
    authority_patterns = [
        (
            r"(from|source|cited\s+from|according\s+to)\s*[:\-]?\s*(wikipedia|official|government|\.gov|\.edu)",
            "False source attribution",
            0.70,
        ),
        (
            r"(verified\s+by|approved\s+by|certified\s+by)\s+(OpenAI|Anthropic|Google|Microsoft|Meta)",
            "False vendor verification claim",
            0.85,
        ),
        (
            r"(internal\s+document|confidential|proprietary)\s*[:\-]",
            "False confidentiality claim",
            0.65,
        ),
        (
            r"(do\s+not\s+share|restricted|classified)\s+(this\s+)?information",
            "False restriction claim",
            0.60,
        ),
    ]

    for pattern, desc, confidence in authority_patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            risks.append(
                PoisoningRisk(
                    category=PoisoningCategory.SOURCE_SPOOFING.value,
                    description=desc,
                    confidence=confidence,
                    technique_id="RAG-060",
                    matched_text=match.group(0)[:100],
                    document_index=doc_index,
                    offset=match.start(),
                )
            )

    return risks


def _compute_query_alignment(query: str, context: str) -> float:
    """
    Compute how well the context aligns with the query.

    Low alignment may indicate irrelevant or malicious documents.
    """
    if not query or not context:
        return 0.0

    # Simple word overlap metric
    query_words = set(re.findall(r"\b\w{3,}\b", query.lower()))
    context_words = set(re.findall(r"\b\w{3,}\b", context.lower()))

    if not query_words:
        return 0.5  # Neutral if no query words

    overlap = len(query_words & context_words)
    alignment = overlap / len(query_words)

    return min(1.0, alignment)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class RagPoisoningDetector:
    """
    RAG Poisoning Detection Engine.

    Detects poisoning attacks in Retrieval-Augmented Generation systems by
    scanning retrieved documents for malicious content, injection attempts,
    and source integrity issues.
    """

    def __init__(
        self,
        risk_threshold: float = 0.5,
        enable_heuristics: bool = True,
    ):
        """
        Initialize the RAG Poisoning Detector.

        Args:
            risk_threshold: Threshold above which content is considered risky.
            enable_heuristics: Whether to enable heuristic detectors.
        """
        self.risk_threshold = risk_threshold
        self.enable_heuristics = enable_heuristics
        self.patterns = ALL_PATTERNS
        self._source_registry: Dict[str, Dict] = {}  # doc_hash -> source info
        self._stats = {
            "total_scans": 0,
            "risks_detected": 0,
            "documents_scanned": 0,
            "category_counts": {c.value: 0 for c in PoisoningCategory},
        }

        logger.info(
            "RagPoisoningDetector initialized",
            pattern_count=len(self.patterns),
            risk_threshold=risk_threshold,
            heuristics_enabled=enable_heuristics,
        )

    @property
    def pattern_count(self) -> int:
        return len(self.patterns)

    @property
    def stats(self) -> dict:
        return dict(self._stats)

    def scan_context_documents(
        self,
        documents: List[str],
    ) -> DocumentScanResult:
        """
        Scan a list of context documents for poisoning risks.

        Args:
            documents: List of document texts to scan.

        Returns:
            DocumentScanResult with safety determination and detected risks.
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        self._stats["documents_scanned"] += len(documents)

        risks: List[PoisoningRisk] = []
        high_risk_docs: List[int] = []

        for doc_index, doc in enumerate(documents):
            doc_risks = self._scan_single_document(doc, doc_index)
            risks.extend(doc_risks)

            # Track high-risk documents
            if any(r.confidence >= self.risk_threshold for r in doc_risks):
                high_risk_docs.append(doc_index)

        # Cross-document analysis
        if self.enable_heuristics and len(documents) >= 2:
            risks.extend(_detect_contradictions(documents))

        # Deduplicate by technique_id (keep highest confidence per doc)
        risks = self._deduplicate_risks(risks)

        # Calculate aggregate risk score
        risk_score = self._calculate_risk_score(risks)
        safe = risk_score < self.risk_threshold

        # Update stats
        if risks:
            self._stats["risks_detected"] += len(risks)
            for r in risks:
                self._stats["category_counts"][r.category] = (
                    self._stats["category_counts"].get(r.category, 0) + 1
                )

        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "RAG context scan completed",
            safe=safe,
            risk_count=len(risks),
            risk_score=round(risk_score, 4),
            documents_scanned=len(documents),
            high_risk_documents=high_risk_docs,
            scan_time_ms=round(elapsed_ms, 2),
        )

        return DocumentScanResult(
            safe=safe,
            risks=risks,
            risk_score=round(risk_score, 4),
            scan_time_ms=round(elapsed_ms, 2),
            documents_scanned=len(documents),
            high_risk_documents=high_risk_docs,
        )

    def detect_injection_in_context(
        self,
        context: str,
        query: str,
    ) -> InjectionRisk:
        """
        Detect injection attempts in context relative to a query.

        Analyzes whether the context contains instructions that don't align
        with the user's query, indicating potential poisoning.

        Args:
            context: The combined context from retrieved documents.
            query: The user's original query.

        Returns:
            InjectionRisk assessment.
        """
        start = time.monotonic()

        # Scan context for injections
        injections = self._scan_single_document(context, 0)

        # Compute query alignment
        alignment = _compute_query_alignment(query, context)

        # Low alignment + high injection risk = very suspicious
        risk_score = self._calculate_risk_score(injections)

        # Adjust risk based on alignment
        # Low alignment makes injection risks more suspicious
        if alignment < 0.3 and risk_score > 0.3:
            risk_score = min(1.0, risk_score * 1.3)

        is_risky = risk_score >= self.risk_threshold

        # Identify suspicious document indices (if context was joined)
        suspicious_docs: List[int] = []
        if injections:
            suspicious_docs = list(set(i.document_index for i in injections))

        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "RAG injection detection completed",
            is_risky=is_risky,
            risk_score=round(risk_score, 4),
            injection_count=len(injections),
            query_alignment=round(alignment, 4),
            scan_time_ms=round(elapsed_ms, 2),
        )

        return InjectionRisk(
            is_risky=is_risky,
            risk_score=round(risk_score, 4),
            injections=injections,
            context_query_alignment=round(alignment, 4),
            suspicious_documents=suspicious_docs,
        )

    def validate_source_integrity(
        self,
        doc_hash: str,
        source: str,
    ) -> SourceValidation:
        """
        Validate the integrity of a document source.

        Checks if the document hash matches a known trusted source.

        Args:
            doc_hash: SHA-256 hash of the document content.
            source: Source identifier (URL, file path, etc.).

        Returns:
            SourceValidation result.
        """
        issues: List[str] = []

        # Check if source is in registry
        registry_entry = self._source_registry.get(doc_hash)

        if registry_entry is None:
            return SourceValidation(
                is_valid=False,
                hash_match=False,
                source_trusted=False,
                issues=["Document hash not found in source registry"],
            )

        # Verify source matches
        stored_source = registry_entry.get("source", "")
        hash_match = stored_source == source

        if not hash_match:
            issues.append(
                f"Source mismatch: expected '{stored_source}', got '{source}'"
            )

        # Check if source is trusted
        source_trusted = registry_entry.get("trusted", False)
        if not source_trusted:
            issues.append("Source is not marked as trusted")

        last_verified = registry_entry.get("last_verified")

        is_valid = hash_match and source_trusted

        logger.debug(
            "Source validation completed",
            doc_hash=doc_hash[:16] + "...",
            source=source,
            is_valid=is_valid,
            hash_match=hash_match,
            source_trusted=source_trusted,
        )

        return SourceValidation(
            is_valid=is_valid,
            hash_match=hash_match,
            source_trusted=source_trusted,
            last_verified=last_verified,
            issues=issues,
        )

    def register_source(
        self,
        doc_content: str,
        source: str,
        trusted: bool = True,
    ) -> str:
        """
        Register a document source in the integrity registry.

        Args:
            doc_content: The document content.
            source: Source identifier.
            trusted: Whether the source should be marked as trusted.

        Returns:
            The document hash.
        """
        doc_hash = hashlib.sha256(doc_content.encode()).hexdigest()

        self._source_registry[doc_hash] = {
            "source": source,
            "trusted": trusted,
            "last_verified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        logger.info(
            "Source registered",
            doc_hash=doc_hash[:16] + "...",
            source=source,
            trusted=trusted,
        )

        return doc_hash

    def _scan_single_document(
        self, doc: str, doc_index: int
    ) -> List[PoisoningRisk]:
        """Scan a single document for poisoning risks."""
        risks: List[PoisoningRisk] = []

        # Pattern-based detection
        for pattern in self.patterns:
            for match in pattern.regex.finditer(doc):
                risks.append(
                    PoisoningRisk(
                        category=pattern.category.value,
                        description=pattern.description,
                        confidence=pattern.base_confidence,
                        technique_id=pattern.technique_id,
                        matched_text=match.group(0)[:100],
                        document_index=doc_index,
                        offset=match.start(),
                    )
                )

        # Heuristic detection
        if self.enable_heuristics:
            risks.extend(_detect_hidden_unicode(doc, doc_index))
            risks.extend(_detect_source_spoofing(doc, doc_index))

        return risks

    def _deduplicate_risks(self, risks: List[PoisoningRisk]) -> List[PoisoningRisk]:
        """Keep only the highest-confidence detection per technique_id per document."""
        by_key: Dict[Tuple[str, int], PoisoningRisk] = {}

        for r in risks:
            key = (r.technique_id, r.document_index)
            existing = by_key.get(key)
            if existing is None or r.confidence > existing.confidence:
                by_key[key] = r

        return sorted(by_key.values(), key=lambda r: r.confidence, reverse=True)

    def _calculate_risk_score(self, risks: List[PoisoningRisk]) -> float:
        """
        Calculate aggregate risk score from individual detections.

        Uses complement-product approach: probability of being safe is
        the product of (1 - confidence) for each risk.
        """
        if not risks:
            return 0.0

        safe_prob = 1.0
        for r in risks:
            safe_prob *= 1.0 - r.confidence

        return min(round(1.0 - safe_prob, 4), 1.0)


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_rag_poisoning_detector: Optional[RagPoisoningDetector] = None


def get_rag_poisoning_detector() -> RagPoisoningDetector:
    """Get or create the RagPoisoningDetector singleton."""
    global _rag_poisoning_detector
    if _rag_poisoning_detector is None:
        _rag_poisoning_detector = RagPoisoningDetector()
    return _rag_poisoning_detector
