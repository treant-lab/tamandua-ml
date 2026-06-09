"""
FastAPI endpoints for model fingerprinting and watermark detection.

Provides:
- POST /fingerprint/extract           - Extract fingerprint from model file
- POST /fingerprint/compare           - Compare two fingerprints
- POST /fingerprint/detect-watermark  - Detect watermarks in model
- POST /fingerprint/detect-removal    - Detect watermark tampering
- POST /fingerprint/register          - Register known fingerprint
- POST /fingerprint/find-match        - Find matching known model
- POST /fingerprint/detect-fine-tuning - Detect fine-tuned variants
"""

from __future__ import annotations

import os
import tempfile
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram

from src.api.auth import verify_api_key
from src.ai_security.model_fingerprinting import (
    ModelFingerprinter,
    ModelFingerprint,
    LayerFingerprint,
    WatermarkPattern,
    WatermarkResult,
    FingerprintComparison,
    RemovalDetectionResult,
    get_model_fingerprinter,
)
from src.ai_security.weight_extractors import get_extractor_for_file

logger = structlog.get_logger()
router = APIRouter()

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

FINGERPRINT_COUNTER = Counter(
    "tamandua_fingerprint_operations_total",
    "Total fingerprinting operations",
    ["operation", "success"],
)
FINGERPRINT_LATENCY = Histogram(
    "tamandua_fingerprint_latency_seconds",
    "Fingerprinting operation latency",
    ["operation"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class LayerFingerprintResponse(BaseModel):
    """Layer fingerprint response."""
    name: str
    shape: List[int]
    mean: float
    std: float
    min_val: float
    max_val: float
    histogram: List[float]
    l2_norm: float
    spectral_norm: Optional[float] = None


class ModelFingerprintResponse(BaseModel):
    """Model fingerprint response."""
    fingerprint_id: str
    model_name: Optional[str]
    architecture_hash: str
    layer_count: int
    total_parameters: int
    layer_fingerprints: List[LayerFingerprintResponse]
    global_stats: Dict[str, float]
    activation_fingerprint: Optional[List[float]] = None
    created_at: str
    metadata: Dict[str, Any]


class ExtractFingerprintResponse(BaseModel):
    """Response for fingerprint extraction."""
    fingerprint: ModelFingerprintResponse
    extraction_time_ms: int


class WatermarkPatternResponse(BaseModel):
    """Watermark pattern response."""
    pattern_type: str
    confidence: float
    layer_name: Optional[str]
    description: str
    trigger_inputs: Optional[List[Any]] = None


class WatermarkResultResponse(BaseModel):
    """Watermark detection result response."""
    has_watermark: bool
    confidence: float
    patterns: List[WatermarkPatternResponse]
    watermark_type: Optional[str] = None
    is_legitimate: Optional[bool] = None
    vendor: Optional[str] = None
    analysis_time_ms: int


class FingerprintComparisonResponse(BaseModel):
    """Fingerprint comparison response."""
    similarity_score: float
    architecture_match: bool
    likely_derivative: bool
    layer_similarities: Dict[str, float]
    divergent_layers: List[str]
    relationship: str


class RemovalDetectionResponse(BaseModel):
    """Watermark removal detection response."""
    tampered: bool
    confidence: float
    tampering_type: Optional[str]
    affected_layers: List[str]
    original_watermark_intact: bool
    description: str


class CompareRequest(BaseModel):
    """Request to compare two fingerprints."""
    fingerprint1: ModelFingerprintResponse
    fingerprint2: ModelFingerprintResponse


class RegisterRequest(BaseModel):
    """Request to register a known fingerprint."""
    model_id: str = Field(..., description="Unique model identifier")
    fingerprint: ModelFingerprintResponse


class FindMatchRequest(BaseModel):
    """Request to find matching model."""
    fingerprint: ModelFingerprintResponse
    threshold: float = Field(0.85, ge=0.0, le=1.0, description="Similarity threshold")


class MatchResponse(BaseModel):
    """Response for matching model."""
    found: bool
    model_id: Optional[str] = None
    comparison: Optional[FingerprintComparisonResponse] = None


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _layer_fp_to_response(lf: LayerFingerprint) -> LayerFingerprintResponse:
    """Convert LayerFingerprint to response model."""
    return LayerFingerprintResponse(
        name=lf.name,
        shape=list(lf.shape),
        mean=lf.mean,
        std=lf.std,
        min_val=lf.min_val,
        max_val=lf.max_val,
        histogram=lf.histogram,
        l2_norm=lf.l2_norm,
        spectral_norm=lf.spectral_norm,
    )


def _fingerprint_to_response(fp: ModelFingerprint) -> ModelFingerprintResponse:
    """Convert ModelFingerprint to response model."""
    return ModelFingerprintResponse(
        fingerprint_id=fp.fingerprint_id,
        model_name=fp.model_name,
        architecture_hash=fp.architecture_hash,
        layer_count=fp.layer_count,
        total_parameters=fp.total_parameters,
        layer_fingerprints=[_layer_fp_to_response(lf) for lf in fp.layer_fingerprints],
        global_stats=fp.global_stats,
        activation_fingerprint=fp.activation_fingerprint,
        created_at=fp.created_at.isoformat(),
        metadata=fp.metadata,
    )


def _response_to_fingerprint(resp: ModelFingerprintResponse) -> ModelFingerprint:
    """Convert response model back to ModelFingerprint."""
    layer_fps = [
        LayerFingerprint(
            name=lf.name,
            shape=tuple(lf.shape),
            mean=lf.mean,
            std=lf.std,
            min_val=lf.min_val,
            max_val=lf.max_val,
            histogram=lf.histogram,
            l2_norm=lf.l2_norm,
            spectral_norm=lf.spectral_norm,
        )
        for lf in resp.layer_fingerprints
    ]

    return ModelFingerprint(
        fingerprint_id=resp.fingerprint_id,
        model_name=resp.model_name,
        architecture_hash=resp.architecture_hash,
        layer_count=resp.layer_count,
        total_parameters=resp.total_parameters,
        layer_fingerprints=layer_fps,
        global_stats=resp.global_stats,
        activation_fingerprint=resp.activation_fingerprint,
        created_at=datetime.fromisoformat(resp.created_at),
        metadata=resp.metadata,
    )


def _comparison_to_response(comp: FingerprintComparison) -> FingerprintComparisonResponse:
    """Convert FingerprintComparison to response model."""
    return FingerprintComparisonResponse(
        similarity_score=comp.similarity_score,
        architecture_match=comp.architecture_match,
        likely_derivative=comp.likely_derivative,
        layer_similarities=comp.layer_similarities,
        divergent_layers=comp.divergent_layers,
        relationship=comp.relationship,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/fingerprint/extract",
    response_model=ExtractFingerprintResponse,
    dependencies=[Depends(verify_api_key)],
)
async def extract_fingerprint(
    file: UploadFile = File(...),
    model_name: Optional[str] = Query(None, description="Optional model name"),
) -> ExtractFingerprintResponse:
    """
    Extract unique fingerprint from a model file.

    Supports: safetensors, ONNX, PyTorch (.pt, .pth, .bin)
    """
    start_time = time.time()

    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename or "model.safetensors")[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        # Extract weights
        extractor = get_extractor_for_file(tmp_path)
        weights = extractor.extract_weights_from_file(tmp_path)

        # Extract fingerprint
        fingerprinter = get_model_fingerprinter()
        fp = fingerprinter.extract_fingerprint(
            weights,
            model_name=model_name,
            metadata={"filename": file.filename},
        )

        processing_time = time.time() - start_time

        FINGERPRINT_COUNTER.labels(operation="extract", success="true").inc()
        FINGERPRINT_LATENCY.labels(operation="extract").observe(processing_time)

        logger.info(
            "Fingerprint extracted",
            fingerprint_id=fp.fingerprint_id[:16] + "...",
            layer_count=fp.layer_count,
            elapsed_ms=int(processing_time * 1000),
        )

        return ExtractFingerprintResponse(
            fingerprint=_fingerprint_to_response(fp),
            extraction_time_ms=int(processing_time * 1000),
        )

    except Exception as e:
        FINGERPRINT_COUNTER.labels(operation="extract", success="false").inc()
        logger.error("Fingerprint extraction failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")

    finally:
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@router.post(
    "/fingerprint/detect-watermark",
    response_model=WatermarkResultResponse,
    dependencies=[Depends(verify_api_key)],
)
async def detect_watermark(
    file: UploadFile = File(...),
    check_triggers: bool = Query(True, description="Check for trigger-based watermarks"),
) -> WatermarkResultResponse:
    """
    Detect if model contains intentional watermark.

    Detects vendor watermarks, statistical patterns, and trigger-based watermarks.
    """
    start_time = time.time()

    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename or "model.safetensors")[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        # Extract weights
        extractor = get_extractor_for_file(tmp_path)
        weights = extractor.extract_weights_from_file(tmp_path)

        # Detect watermark
        fingerprinter = get_model_fingerprinter()
        result = fingerprinter.detect_watermark(weights, check_triggers=check_triggers)

        processing_time = time.time() - start_time

        FINGERPRINT_COUNTER.labels(operation="detect_watermark", success="true").inc()
        FINGERPRINT_LATENCY.labels(operation="detect_watermark").observe(processing_time)

        logger.info(
            "Watermark detection complete",
            has_watermark=result.has_watermark,
            confidence=round(result.confidence, 4),
            elapsed_ms=int(processing_time * 1000),
        )

        return WatermarkResultResponse(
            has_watermark=result.has_watermark,
            confidence=result.confidence,
            patterns=[
                WatermarkPatternResponse(
                    pattern_type=p.pattern_type,
                    confidence=p.confidence,
                    layer_name=p.layer_name,
                    description=p.description,
                    trigger_inputs=p.trigger_inputs,
                )
                for p in result.patterns
            ],
            watermark_type=result.watermark_type,
            is_legitimate=result.is_legitimate,
            vendor=result.vendor,
            analysis_time_ms=result.analysis_time_ms,
        )

    except Exception as e:
        FINGERPRINT_COUNTER.labels(operation="detect_watermark", success="false").inc()
        logger.error("Watermark detection failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@router.post(
    "/fingerprint/compare",
    response_model=FingerprintComparisonResponse,
    dependencies=[Depends(verify_api_key)],
)
async def compare_fingerprints(request: CompareRequest) -> FingerprintComparisonResponse:
    """
    Compare two model fingerprints.

    Returns similarity score, relationship (identical, fine-tuned, different),
    and per-layer similarity breakdown.
    """
    start_time = time.time()

    # Convert responses to internal types
    fp1 = _response_to_fingerprint(request.fingerprint1)
    fp2 = _response_to_fingerprint(request.fingerprint2)

    # Compare
    fingerprinter = get_model_fingerprinter()
    comparison = fingerprinter.compare_fingerprints(fp1, fp2)

    processing_time = time.time() - start_time

    FINGERPRINT_COUNTER.labels(operation="compare", success="true").inc()
    FINGERPRINT_LATENCY.labels(operation="compare").observe(processing_time)

    logger.info(
        "Fingerprint comparison complete",
        similarity=round(comparison.similarity_score, 4),
        relationship=comparison.relationship,
        elapsed_ms=int(processing_time * 1000),
    )

    return _comparison_to_response(comparison)


@router.post(
    "/fingerprint/detect-removal",
    response_model=RemovalDetectionResponse,
    dependencies=[Depends(verify_api_key)],
)
async def detect_watermark_removal(
    file: UploadFile = File(...),
    original_fingerprint: str = Query(..., description="JSON of original fingerprint"),
) -> RemovalDetectionResponse:
    """
    Detect if watermark was removed or tampered with.

    Compares current model against original fingerprint to detect tampering.
    """
    import json

    start_time = time.time()

    # Parse original fingerprint
    try:
        fp_data = json.loads(original_fingerprint)
        original_fp_response = ModelFingerprintResponse(**fp_data)
        original_fp = _response_to_fingerprint(original_fp_response)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid original fingerprint JSON: {str(e)}"
        )

    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename or "model.safetensors")[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        # Extract weights
        extractor = get_extractor_for_file(tmp_path)
        weights = extractor.extract_weights_from_file(tmp_path)

        # Detect removal
        fingerprinter = get_model_fingerprinter()
        result = fingerprinter.detect_watermark_removal(original_fp, weights)

        processing_time = time.time() - start_time

        FINGERPRINT_COUNTER.labels(operation="detect_removal", success="true").inc()
        FINGERPRINT_LATENCY.labels(operation="detect_removal").observe(processing_time)

        logger.info(
            "Watermark removal detection complete",
            tampered=result.tampered,
            confidence=round(result.confidence, 4),
            elapsed_ms=int(processing_time * 1000),
        )

        return RemovalDetectionResponse(
            tampered=result.tampered,
            confidence=result.confidence,
            tampering_type=result.tampering_type,
            affected_layers=result.affected_layers,
            original_watermark_intact=result.original_watermark_intact,
            description=result.description,
        )

    except Exception as e:
        FINGERPRINT_COUNTER.labels(operation="detect_removal", success="false").inc()
        logger.error("Watermark removal detection failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@router.post(
    "/fingerprint/register",
    dependencies=[Depends(verify_api_key)],
)
async def register_fingerprint(request: RegisterRequest) -> Dict[str, str]:
    """
    Register a known fingerprint in the database.

    Registered fingerprints can be used to detect fine-tuned variants
    and identify model provenance.
    """
    fp = _response_to_fingerprint(request.fingerprint)

    fingerprinter = get_model_fingerprinter()
    fingerprinter.register_known_fingerprint(fp, request.model_id)

    FINGERPRINT_COUNTER.labels(operation="register", success="true").inc()

    logger.info(
        "Fingerprint registered",
        model_id=request.model_id,
        fingerprint_id=fp.fingerprint_id[:16] + "...",
    )

    return {
        "status": "registered",
        "model_id": request.model_id,
        "fingerprint_id": fp.fingerprint_id,
    }


@router.post(
    "/fingerprint/find-match",
    response_model=MatchResponse,
    dependencies=[Depends(verify_api_key)],
)
async def find_matching_model(request: FindMatchRequest) -> MatchResponse:
    """
    Find matching model in known fingerprint database.

    Returns the best matching model if similarity exceeds threshold.
    """
    fp = _response_to_fingerprint(request.fingerprint)

    fingerprinter = get_model_fingerprinter()
    match = fingerprinter.find_matching_model(fp, threshold=request.threshold)

    FINGERPRINT_COUNTER.labels(operation="find_match", success="true").inc()

    if match:
        model_id, comparison = match
        logger.info(
            "Found matching model",
            model_id=model_id,
            similarity=round(comparison.similarity_score, 4),
        )
        return MatchResponse(
            found=True,
            model_id=model_id,
            comparison=_comparison_to_response(comparison),
        )
    else:
        logger.info("No matching model found")
        return MatchResponse(found=False)


@router.post(
    "/fingerprint/detect-fine-tuning",
    response_model=MatchResponse,
    dependencies=[Depends(verify_api_key)],
)
async def detect_fine_tuning(
    file: UploadFile = File(...),
) -> MatchResponse:
    """
    Detect if model is fine-tuned from a known base model.

    Extracts fingerprint and checks against registered base models.
    """
    start_time = time.time()

    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename or "model.safetensors")[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        # Extract weights and fingerprint
        extractor = get_extractor_for_file(tmp_path)
        weights = extractor.extract_weights_from_file(tmp_path)

        fingerprinter = get_model_fingerprinter()
        fp = fingerprinter.extract_fingerprint(weights)

        # Detect fine-tuning
        result = fingerprinter.detect_fine_tuning(fp)

        processing_time = time.time() - start_time

        FINGERPRINT_COUNTER.labels(operation="detect_fine_tuning", success="true").inc()
        FINGERPRINT_LATENCY.labels(operation="detect_fine_tuning").observe(processing_time)

        if result:
            model_id, comparison = result
            logger.info(
                "Detected fine-tuned variant",
                base_model=model_id,
                similarity=round(comparison.similarity_score, 4),
                elapsed_ms=int(processing_time * 1000),
            )
            return MatchResponse(
                found=True,
                model_id=model_id,
                comparison=_comparison_to_response(comparison),
            )
        else:
            logger.info(
                "No fine-tuning detected",
                elapsed_ms=int(processing_time * 1000),
            )
            return MatchResponse(found=False)

    except Exception as e:
        FINGERPRINT_COUNTER.labels(operation="detect_fine_tuning", success="false").inc()
        logger.error("Fine-tuning detection failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
