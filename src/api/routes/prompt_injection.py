"""
Prompt Injection Classification API endpoints.

Provides:
- POST /prompt-injection/classify  - Classify prompt for injection attacks (ML-based)
- POST /prompt-injection/batch     - Batch classify multiple prompts
- GET  /prompt-injection/patterns  - Get supported detection patterns
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram

from src.api.auth import verify_api_key

logger = structlog.get_logger()
router = APIRouter()

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

PROMPT_INJECTION_CLASSIFY_COUNTER = Counter(
    "tamandua_prompt_injection_classify_total",
    "Total number of prompt injection classifications",
    ["is_injection", "injection_type"],
)
PROMPT_INJECTION_CLASSIFY_LATENCY = Histogram(
    "tamandua_prompt_injection_classify_latency_seconds",
    "Prompt injection classification latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_classifier: Optional["PromptInjectionClassifier"] = None


def get_classifier() -> "PromptInjectionClassifier":
    """Get or create the PromptInjectionClassifier singleton."""
    global _classifier
    if _classifier is None:
        from src.prompt_injection.classifier import PromptInjectionClassifier
        # Use feature-based fallback mode for fast inference
        _classifier = PromptInjectionClassifier(use_transformer=False)
    return _classifier


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class PromptClassifyRequest(BaseModel):
    """Request schema for prompt injection classification."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=100_000,
        description="The prompt text to classify for injection attacks",
    )
    use_transformer: bool = Field(
        default=False,
        description="Use transformer-based classification (slower but more accurate)",
    )


class BatchClassifyRequest(BaseModel):
    """Request schema for batch prompt classification."""

    prompts: List[str] = Field(
        ...,
        min_items=1,
        max_items=100,
        description="List of prompts to classify",
    )
    use_transformer: bool = Field(
        default=False,
        description="Use transformer-based classification",
    )


class ClassifyResponse(BaseModel):
    """Response from prompt injection classification."""

    is_injection: bool = Field(..., description="Whether injection was detected")
    injection_type: Optional[str] = Field(
        None, description="Type of injection: direct, indirect, jailbreak, encoded"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Classification confidence")
    all_scores: Dict[str, float] = Field(
        default_factory=dict, description="Scores for all classes"
    )
    latency_ms: int = Field(..., description="Classification time in milliseconds")


class BatchClassifyResponse(BaseModel):
    """Response from batch prompt classification."""

    results: List[ClassifyResponse] = Field(..., description="Classification results")
    total_latency_ms: int = Field(..., description="Total processing time in milliseconds")


class PatternsResponse(BaseModel):
    """Response with supported detection patterns."""

    categories: List[str] = Field(..., description="Supported injection categories")
    keyword_counts: Dict[str, int] = Field(
        ..., description="Count of keywords per category"
    )
    pattern_counts: Dict[str, int] = Field(
        ..., description="Count of regex patterns per category"
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/prompt-injection/classify",
    response_model=ClassifyResponse,
    dependencies=[Depends(verify_api_key)],
)
async def classify_prompt(request: PromptClassifyRequest) -> ClassifyResponse:
    """
    Classify a prompt for injection attacks.

    Detection categories:
    - **direct**: Instruction override, system prompt manipulation
    - **indirect**: Hidden instructions in data, external content injection
    - **jailbreak**: DAN variants, roleplay exploits, fictional framing
    - **encoded**: Base64, ROT13, unicode smuggling

    Returns classification result with confidence scores.

    Performance:
    - Feature-based mode (default): <5ms
    - Transformer mode: <100ms
    """
    start_time = time.time()

    try:
        classifier = get_classifier()

        # If transformer requested but not available, log warning
        if request.use_transformer and not classifier.use_transformer:
            logger.warning(
                "Transformer mode requested but not available, using feature-based"
            )

        result = classifier.classify(request.prompt)

        processing_time = time.time() - start_time
        latency_ms = int(processing_time * 1000)

        # Record metrics
        PROMPT_INJECTION_CLASSIFY_COUNTER.labels(
            is_injection=str(result["is_injection"]),
            injection_type=result.get("injection_type") or "none",
        ).inc()
        PROMPT_INJECTION_CLASSIFY_LATENCY.observe(processing_time)

        return ClassifyResponse(
            is_injection=result["is_injection"],
            injection_type=result.get("injection_type"),
            confidence=round(result["confidence"], 4),
            all_scores={k: round(v, 4) for k, v in result.get("all_scores", {}).items()},
            latency_ms=latency_ms,
        )

    except Exception as e:
        logger.error("Prompt injection classification failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Classification failed: {str(e)}",
        )


@router.post(
    "/prompt-injection/batch",
    response_model=BatchClassifyResponse,
    dependencies=[Depends(verify_api_key)],
)
async def batch_classify_prompts(request: BatchClassifyRequest) -> BatchClassifyResponse:
    """
    Classify multiple prompts for injection attacks in a single request.

    More efficient than calling /classify multiple times when using
    transformer mode due to batch tokenization.

    Maximum 100 prompts per request.
    """
    start_time = time.time()

    try:
        classifier = get_classifier()
        results = classifier.batch_classify(request.prompts)

        total_latency_ms = int((time.time() - start_time) * 1000)

        responses = [
            ClassifyResponse(
                is_injection=r["is_injection"],
                injection_type=r.get("injection_type"),
                confidence=round(r["confidence"], 4),
                all_scores={k: round(v, 4) for k, v in r.get("all_scores", {}).items()},
                latency_ms=r.get("latency_ms", 0),
            )
            for r in results
        ]

        # Record metrics for each result
        for r in results:
            PROMPT_INJECTION_CLASSIFY_COUNTER.labels(
                is_injection=str(r["is_injection"]),
                injection_type=r.get("injection_type") or "none",
            ).inc()

        return BatchClassifyResponse(
            results=responses,
            total_latency_ms=total_latency_ms,
        )

    except Exception as e:
        logger.error("Batch prompt injection classification failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Batch classification failed: {str(e)}",
        )


@router.get(
    "/prompt-injection/patterns",
    response_model=PatternsResponse,
    dependencies=[Depends(verify_api_key)],
)
async def get_patterns() -> PatternsResponse:
    """
    Get supported detection patterns for prompt injection.

    Returns counts of keywords and regex patterns per injection category.
    Useful for understanding coverage and debugging false positives.
    """
    from src.prompt_injection import patterns

    return PatternsResponse(
        categories=["direct", "indirect", "jailbreak", "encoded"],
        keyword_counts={
            "instruction_override": len(patterns.INSTRUCTION_OVERRIDE_KEYWORDS),
            "roleplay": len(patterns.ROLEPLAY_INDICATORS),
            "harmful_intent": len(patterns.HARMFUL_INTENT_KEYWORDS),
            "special_tokens": len(patterns.SPECIAL_TOKENS),
        },
        pattern_counts={
            "suspicious_structures": len(patterns.SUSPICIOUS_STRUCTURES),
            "encoding": len(patterns.ENCODING_PATTERNS),
        },
    )
