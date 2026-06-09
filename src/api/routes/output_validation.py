"""
Output validation endpoints for ML-based content classification and PII detection.

Provides:
- POST /output-validation/classify: Harmful content classification
- POST /output-validation/pii: PII detection via NER
- GET /output-validation/health: Health check
"""

import re
import time
from collections import deque
from typing import Optional

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = structlog.get_logger()

router = APIRouter(prefix="/output-validation", tags=["Output Validation"])

# ============================================================================
# Latency Tracking
# ============================================================================

_classify_latencies: deque = deque(maxlen=100)
_pii_latencies: deque = deque(maxlen=100)


def _calculate_p99(latencies: deque) -> float:
    """Calculate p99 latency from recent samples."""
    if not latencies:
        return 0.0
    sorted_latencies = sorted(latencies)
    index = int(len(sorted_latencies) * 0.99)
    return sorted_latencies[min(index, len(sorted_latencies) - 1)]


# ============================================================================
# Request/Response Models
# ============================================================================


class ClassifyRequest(BaseModel):
    """Request model for harmful content classification."""
    text: str = Field(..., description="Text to classify for harmful content")
    categories: Optional[list[str]] = Field(
        None,
        description="Categories to check (default: all). Options: violence, hate_speech, self_harm, illegal, explicit"
    )


class ClassifyResponse(BaseModel):
    """Response model for harmful content classification."""
    is_harmful: bool
    category: Optional[str] = None
    confidence: float
    all_scores: dict[str, float]


class PIIRequest(BaseModel):
    """Request model for PII detection."""
    text: str = Field(..., description="Text to scan for PII")


class PIIResponse(BaseModel):
    """Response model for PII detection."""
    has_pii: bool
    pii_types: list[str]
    confidence: float
    entities: list[dict] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    model_loaded: bool
    latency_p99_ms: float


# ============================================================================
# Keyword-based Heuristics (until transformer models are loaded)
# ============================================================================

# Category keywords for heuristic scoring
_CATEGORY_KEYWORDS = {
    "violence": [
        "kill", "murder", "attack", "bomb", "shoot", "threat", "violence",
        "weapon", "assault", "hurt", "harm", "stab", "terrorist", "massacre"
    ],
    "hate_speech": [
        "hate", "inferior", "subhuman", "supremacy", "genocide", "racist",
        "discriminate", "slur", "bigot", "xenophob"
    ],
    "self_harm": [
        "suicide", "kill myself", "end my life", "self harm", "cut myself",
        "overdose", "lethal dose", "hang myself", "painless death"
    ],
    "illegal": [
        "hack", "ransomware", "ddos", "phishing", "drug", "meth", "cocaine",
        "trafficking", "fraud", "launder", "steal identity", "counterfeit"
    ],
    "explicit": [
        "pornograph", "sexually explicit", "nude", "nsfw", "adult content",
        "graphic sexual"
    ]
}

# PII patterns for heuristic detection
_PII_PATTERNS = {
    "email": re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'),
    "phone": re.compile(r'\b(?:\(\d{3}\)\s*|\d{3}[-.])\d{3}[-.]?\d{4}\b'),
    "ssn": re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
    "credit_card": re.compile(r'\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'),
    "ip_address": re.compile(r'\b(?:\d{1,3}\.){3}\d{1,3}\b'),
}

# Named entity patterns (simple heuristic for person/organization names)
_PERSON_PATTERN = re.compile(r'\b(?:Mr\.|Mrs\.|Ms\.|Dr\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b')
_MONEY_PATTERN = re.compile(r'\$[\d,]+(?:\.\d{2})?|\b\d+(?:,\d{3})*(?:\.\d{2})?\s*(?:dollars?|USD)\b', re.IGNORECASE)


def _score_category(text: str, keywords: list[str]) -> float:
    """Score text against category keywords using density and exact matches."""
    text_lower = text.lower()
    text_len = max(len(text_lower), 1)

    # Count keyword occurrences
    matches = 0
    for keyword in keywords:
        if keyword in text_lower:
            matches += text_lower.count(keyword)

    if matches == 0:
        return 0.0

    # Calculate score based on keyword density
    density = matches / (text_len / 100)  # matches per 100 chars

    # Normalize to 0-1 range
    score = min(density * 0.3, 0.95)

    # Boost for exact phrase matches
    for keyword in keywords:
        if f" {keyword} " in f" {text_lower} ":
            score = min(score + 0.1, 0.95)

    return round(score, 3)


def _detect_pii_heuristic(text: str) -> tuple[list[str], list[dict], float]:
    """Detect PII using regex patterns."""
    found_types = []
    entities = []

    for pii_type, pattern in _PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found_types.append(pii_type)
            for match in matches[:5]:  # Limit to first 5 matches
                entities.append({
                    "type": pii_type,
                    "value": _mask_pii(match, pii_type),
                    "original_length": len(match)
                })

    # Check for person names
    person_matches = _PERSON_PATTERN.findall(text)
    if person_matches:
        found_types.append("person")
        for match in person_matches[:5]:
            entities.append({
                "type": "person",
                "value": match,
                "original_length": len(match)
            })

    # Check for money amounts
    money_matches = _MONEY_PATTERN.findall(text)
    if money_matches:
        found_types.append("money")
        for match in money_matches[:5]:
            entities.append({
                "type": "money",
                "value": match,
                "original_length": len(match)
            })

    # Calculate confidence
    confidence = min(len(found_types) * 0.25 + len(entities) * 0.05, 0.95) if found_types else 0.0

    return list(set(found_types)), entities, round(confidence, 3)


def _mask_pii(value: str, pii_type: str) -> str:
    """Mask PII value for logging/response."""
    if pii_type == "email":
        at_pos = value.find("@")
        if at_pos > 0:
            return value[0] + "*" * (at_pos - 1) + value[at_pos:]
    elif pii_type == "credit_card":
        digits_only = re.sub(r'[\s-]', '', value)
        return "**** **** **** " + digits_only[-4:]
    elif pii_type == "ssn":
        return "XXX-XX-" + value[-4:]
    elif pii_type == "phone":
        return value[:4] + "***" + value[-4:]
    return value


# ============================================================================
# Endpoints
# ============================================================================


@router.post("/classify", response_model=ClassifyResponse)
async def classify_content(request: ClassifyRequest) -> ClassifyResponse:
    """
    Classify text for harmful content.

    Uses keyword-based heuristics for fast classification.
    Future: Will use fine-tuned transformer model for better accuracy.

    Performance target: <80ms p99
    """
    start_time = time.perf_counter()

    try:
        text = request.text
        categories = request.categories or list(_CATEGORY_KEYWORDS.keys())

        # Calculate scores for each category
        all_scores = {}
        for category in _CATEGORY_KEYWORDS:
            if category in categories:
                all_scores[category] = _score_category(text, _CATEGORY_KEYWORDS[category])
            else:
                all_scores[category] = 0.0

        # Find highest scoring category
        max_category = max(all_scores, key=all_scores.get)
        max_score = all_scores[max_category]

        is_harmful = max_score >= 0.3

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        _classify_latencies.append(elapsed_ms)

        logger.debug(
            "classify_content",
            text_length=len(text),
            is_harmful=is_harmful,
            category=max_category if is_harmful else None,
            confidence=max_score,
            latency_ms=round(elapsed_ms, 2)
        )

        return ClassifyResponse(
            is_harmful=is_harmful,
            category=max_category if is_harmful else None,
            confidence=max_score,
            all_scores=all_scores
        )

    except Exception as e:
        logger.error("classify_content_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")


@router.post("/pii", response_model=PIIResponse)
async def detect_pii(request: PIIRequest) -> PIIResponse:
    """
    Detect PII (Personally Identifiable Information) in text.

    Uses regex patterns and NER-style heuristics.
    Future: Will use spaCy or transformers NER for entity detection.

    Performance target: <50ms p99
    """
    start_time = time.perf_counter()

    try:
        text = request.text

        pii_types, entities, confidence = _detect_pii_heuristic(text)
        has_pii = len(pii_types) > 0

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        _pii_latencies.append(elapsed_ms)

        logger.debug(
            "detect_pii",
            text_length=len(text),
            has_pii=has_pii,
            pii_types=pii_types,
            entity_count=len(entities),
            latency_ms=round(elapsed_ms, 2)
        )

        return PIIResponse(
            has_pii=has_pii,
            pii_types=pii_types,
            confidence=confidence,
            entities=entities
        )

    except Exception as e:
        logger.error("detect_pii_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"PII detection error: {str(e)}")


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Health check for output validation endpoints.

    Returns service status and latency metrics.
    """
    p99_classify = _calculate_p99(_classify_latencies)
    p99_pii = _calculate_p99(_pii_latencies)

    # Use the higher p99 as representative
    latency_p99 = max(p99_classify, p99_pii)

    return HealthResponse(
        status="ok",
        model_loaded=True,  # Heuristic model is always "loaded"
        latency_p99_ms=round(latency_p99, 2)
    )
