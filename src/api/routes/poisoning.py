"""
FastAPI endpoints for model poisoning detection.

Provides:
- POST /detect           - Full poisoning analysis
- POST /label-flip       - Label-flip specific analysis
- POST /contamination    - Data contamination check
- GET  /signatures       - List known poisoning signatures
"""

from __future__ import annotations

import os
import tempfile
import time
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram

from src.api.auth import verify_api_key
from src.ai_security.poisoning_detector import (
    PoisoningDetector,
    PoisoningResult,
    TriggerPattern,
    PoisoningIndicator,
)
from src.ai_security.data_contamination import (
    DataContaminationDetector,
    GradientPoisoningResult,
    TrainingAnomaly,
    IntegrityResult,
    KnownSignature,
    KNOWN_ATTACK_SIGNATURES,
)

logger = structlog.get_logger()
router = APIRouter()

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

POISONING_SCAN_COUNTER = Counter(
    "tamandua_ai_poisoning_scans_total",
    "Total number of poisoning detection scans",
    ["detected", "scan_type"],
)
POISONING_SCAN_LATENCY = Histogram(
    "tamandua_ai_poisoning_scan_latency_seconds",
    "Poisoning scan latency in seconds",
    buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
)

# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

_poisoning_detector: Optional[PoisoningDetector] = None
_contamination_detector: Optional[DataContaminationDetector] = None


def get_poisoning_detector() -> PoisoningDetector:
    """Get or create the PoisoningDetector singleton."""
    global _poisoning_detector
    if _poisoning_detector is None:
        _poisoning_detector = PoisoningDetector(threshold=0.3)
    return _poisoning_detector


def get_contamination_detector() -> DataContaminationDetector:
    """Get or create the DataContaminationDetector singleton."""
    global _contamination_detector
    if _contamination_detector is None:
        _contamination_detector = DataContaminationDetector()
    return _contamination_detector


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class TriggerPatternResponse(BaseModel):
    """Response schema for a detected trigger pattern."""

    layer_name: str = Field(..., description="Name of the layer containing the pattern")
    pattern_type: str = Field(..., description="Type of pattern (sparse_activation, concentrated_weights, etc.)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    description: str = Field(..., description="Human-readable description")


class PoisoningIndicatorResponse(BaseModel):
    """Response schema for a poisoning indicator."""

    indicator_type: str = Field(..., description="Type of indicator")
    severity: str = Field(..., description="Severity level (low, medium, high, critical)")
    evidence: str = Field(..., description="Evidence description")
    recommendation: str = Field(..., description="Recommended action")


class PoisoningResultResponse(BaseModel):
    """Response schema for full poisoning analysis."""

    poisoning_score: float = Field(..., ge=0.0, le=1.0, description="Overall poisoning likelihood")
    label_flip_score: float = Field(..., ge=0.0, le=1.0, description="Label-flip attack score")
    trigger_patterns: List[TriggerPatternResponse] = Field(
        default_factory=list, description="Detected trigger patterns"
    )
    indicators: List[PoisoningIndicatorResponse] = Field(
        default_factory=list, description="Poisoning indicators"
    )
    is_poisoned: bool = Field(..., description="True if poisoning_score > threshold")
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Analysis time in milliseconds")


class LabelFlipResponse(BaseModel):
    """Response schema for label-flip specific analysis."""

    label_flip_score: float = Field(..., ge=0.0, le=1.0, description="Label-flip detection score")
    affected_classes: List[str] = Field(
        default_factory=list, description="Classes with potential label-flip patterns"
    )
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Analysis time in milliseconds")


class ContaminationRequest(BaseModel):
    """Request schema for contamination check with optional dataset hashes."""

    dataset_hashes: Optional[List[str]] = Field(
        default=None, description="Optional list of expected dataset sample hashes"
    )
    expected_count: Optional[int] = Field(
        default=None, description="Expected number of samples (for integrity check)"
    )


class GradientPoisoningResponse(BaseModel):
    """Response schema for gradient poisoning detection."""

    detected: bool = Field(..., description="Whether gradient poisoning was detected")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    affected_layers: List[str] = Field(
        default_factory=list, description="Layers with suspicious patterns"
    )
    description: str = Field(..., description="Human-readable description")


class TrainingAnomalyResponse(BaseModel):
    """Response schema for a training anomaly."""

    anomaly_type: str = Field(..., description="Type of anomaly")
    severity: str = Field(..., description="Severity level")
    metric_name: str = Field(..., description="Affected metric")
    expected_range: List[float] = Field(..., description="Expected value range [min, max]")
    actual_value: float = Field(..., description="Actual observed value")


class KnownSignatureResponse(BaseModel):
    """Response schema for a matched known signature."""

    attack_name: str = Field(..., description="Name of the attack (BadNets, TrojanNN, etc.)")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Match confidence")
    technique_id: str = Field(..., description="MITRE ATLAS technique ID")
    references: List[str] = Field(default_factory=list, description="Reference URLs")


class ContaminationResultResponse(BaseModel):
    """Response schema for full contamination analysis."""

    gradient_poisoning: GradientPoisoningResponse = Field(
        ..., description="Gradient poisoning detection result"
    )
    training_anomalies: List[TrainingAnomalyResponse] = Field(
        default_factory=list, description="Detected training anomalies"
    )
    known_signatures: List[KnownSignatureResponse] = Field(
        default_factory=list, description="Matched known attack signatures"
    )
    integrity_valid: Optional[bool] = Field(
        default=None, description="Dataset integrity status (if hashes provided)"
    )
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Combined risk score")
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Analysis time in milliseconds")


class SignatureDefinitionResponse(BaseModel):
    """Response schema for a signature definition."""

    attack_name: str = Field(..., description="Name of the attack")
    technique_id: str = Field(..., description="MITRE ATLAS technique ID")
    pattern: str = Field(..., description="Pattern type")
    description: str = Field(..., description="Attack description")
    references: List[str] = Field(default_factory=list, description="Reference URLs")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/detect",
    response_model=PoisoningResultResponse,
    dependencies=[Depends(verify_api_key)],
)
async def detect_poisoning(
    file: UploadFile = File(...),
) -> PoisoningResultResponse:
    """
    Perform full poisoning analysis on a model file.

    Analyzes the model for:
    - Label-flip attack signatures
    - Backdoor trigger patterns
    - Training artifact anomalies

    Returns a comprehensive poisoning assessment with detailed findings.

    Supports:
    - Safetensors (.safetensors)
    - ONNX (.onnx)
    - PyTorch (.pt, .pth, .bin)
    """
    start_time = time.time()

    # Get file extension
    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    content = await file.read()

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        detector = get_poisoning_detector()
        result = detector.analyze_model(tmp_path)

        processing_time = time.time() - start_time

        # Convert to response format
        trigger_patterns = [
            TriggerPatternResponse(
                layer_name=t.layer_name,
                pattern_type=t.pattern_type,
                confidence=round(t.confidence, 4),
                description=t.description,
            )
            for t in result.trigger_patterns
        ]

        indicators = [
            PoisoningIndicatorResponse(
                indicator_type=i.indicator_type,
                severity=i.severity,
                evidence=i.evidence,
                recommendation=i.recommendation,
            )
            for i in result.indicators
        ]

        is_poisoned = result.poisoning_score > detector.threshold

        # Record metrics
        POISONING_SCAN_COUNTER.labels(
            detected=str(is_poisoned),
            scan_type="full",
        ).inc()
        POISONING_SCAN_LATENCY.observe(processing_time)

        logger.info(
            "Poisoning detection completed",
            file_name=file.filename,
            poisoning_score=round(result.poisoning_score, 4),
            is_poisoned=is_poisoned,
            analysis_time_ms=int(processing_time * 1000),
        )

        return PoisoningResultResponse(
            poisoning_score=round(result.poisoning_score, 4),
            label_flip_score=round(result.label_flip_score, 4),
            trigger_patterns=trigger_patterns,
            indicators=indicators,
            is_poisoned=is_poisoned,
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
        )

    except Exception as e:
        logger.error("Poisoning detection failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Poisoning detection failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/label-flip",
    response_model=LabelFlipResponse,
    dependencies=[Depends(verify_api_key)],
)
async def detect_label_flip(
    file: UploadFile = File(...),
) -> LabelFlipResponse:
    """
    Perform label-flip specific analysis on a model file.

    Label-flip attacks invert class labels during training, resulting in
    models that misclassify specific inputs. This endpoint specifically
    targets label-flip detection patterns.

    Returns:
    - label_flip_score: Likelihood of label-flip attack (0.0-1.0)
    - affected_classes: Classes showing inverted weight patterns

    Supports:
    - Safetensors (.safetensors)
    - ONNX (.onnx)
    - PyTorch (.pt, .pth, .bin)
    """
    start_time = time.time()

    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    content = await file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        detector = get_poisoning_detector()

        # Extract weights for direct label-flip analysis
        weights = detector._extract_weights(tmp_path)

        if weights is None:
            raise HTTPException(
                status_code=400,
                detail="Failed to extract weights from model file",
            )

        label_flip_score = detector.detect_label_flip_signature(weights)

        processing_time = time.time() - start_time

        # Record metrics
        POISONING_SCAN_COUNTER.labels(
            detected=str(label_flip_score > 0.5),
            scan_type="label_flip",
        ).inc()
        POISONING_SCAN_LATENCY.observe(processing_time)

        logger.info(
            "Label-flip detection completed",
            file_name=file.filename,
            label_flip_score=round(label_flip_score, 4),
            analysis_time_ms=int(processing_time * 1000),
        )

        return LabelFlipResponse(
            label_flip_score=round(label_flip_score, 4),
            affected_classes=[],  # Would need deeper analysis to identify specific classes
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Label-flip detection failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Label-flip detection failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/contamination",
    response_model=ContaminationResultResponse,
    dependencies=[Depends(verify_api_key)],
)
async def check_contamination(
    file: UploadFile = File(...),
    dataset_hashes: Optional[str] = Query(
        None, description="Comma-separated list of dataset sample hashes"
    ),
    expected_count: Optional[int] = Query(
        None, description="Expected number of samples"
    ),
) -> ContaminationResultResponse:
    """
    Check for data contamination in a model file.

    Analyzes for:
    - Gradient poisoning patterns
    - Known attack signatures (BadNets, TrojanNN, Clean-Label, Witches' Brew)
    - Dataset integrity (if hashes provided)

    Optionally validates dataset integrity by checking provided sample hashes
    against expected counts.

    Supports:
    - Safetensors (.safetensors)
    - ONNX (.onnx)
    - PyTorch (.pt, .pth, .bin)
    """
    start_time = time.time()

    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    content = await file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Get weights for contamination analysis
        poisoning_detector = get_poisoning_detector()
        weights = poisoning_detector._extract_weights(tmp_path)

        if weights is None:
            raise HTTPException(
                status_code=400,
                detail="Failed to extract weights from model file",
            )

        contamination_detector = get_contamination_detector()

        # Gradient poisoning detection
        gradient_result = contamination_detector.detect_gradient_poisoning(weights)

        # Known signature matching
        known_sigs = contamination_detector.match_known_signatures(weights)

        # Dataset integrity (if hashes provided)
        integrity_valid = None
        if dataset_hashes and expected_count:
            hash_list = [h.strip() for h in dataset_hashes.split(",")]
            integrity_result = contamination_detector.check_dataset_integrity(
                hash_list, expected_count
            )
            integrity_valid = integrity_result.valid

        processing_time = time.time() - start_time

        # Compute risk score
        risk_score = gradient_result.confidence * 0.4
        if known_sigs:
            max_sig_confidence = max(s.confidence for s in known_sigs)
            risk_score += max_sig_confidence * 0.6

        # Record metrics
        POISONING_SCAN_COUNTER.labels(
            detected=str(risk_score > 0.3),
            scan_type="contamination",
        ).inc()
        POISONING_SCAN_LATENCY.observe(processing_time)

        logger.info(
            "Contamination check completed",
            file_name=file.filename,
            risk_score=round(risk_score, 4),
            signatures_found=len(known_sigs),
            analysis_time_ms=int(processing_time * 1000),
        )

        return ContaminationResultResponse(
            gradient_poisoning=GradientPoisoningResponse(
                detected=gradient_result.detected,
                confidence=round(gradient_result.confidence, 4),
                affected_layers=gradient_result.affected_layers,
                description=gradient_result.description,
            ),
            training_anomalies=[],  # Would need training metadata
            known_signatures=[
                KnownSignatureResponse(
                    attack_name=s.attack_name,
                    confidence=round(s.confidence, 4),
                    technique_id=s.technique_id,
                    references=s.references,
                )
                for s in known_sigs
            ],
            integrity_valid=integrity_valid,
            risk_score=round(min(1.0, risk_score), 4),
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Contamination check failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Contamination check failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.get(
    "/signatures",
    response_model=List[SignatureDefinitionResponse],
    dependencies=[Depends(verify_api_key)],
)
async def list_signatures() -> List[SignatureDefinitionResponse]:
    """
    List all known poisoning attack signatures.

    Returns the database of known attack patterns including:
    - BadNets: Localized trigger patterns
    - TrojanNN: Weight perturbations
    - Clean-Label: Subtle boundary shifts
    - Witches' Brew: Gradient alignment

    Each signature includes MITRE ATLAS technique IDs for threat intelligence
    integration.
    """
    signatures = []

    for name, details in KNOWN_ATTACK_SIGNATURES.items():
        signatures.append(
            SignatureDefinitionResponse(
                attack_name=name,
                technique_id=details["technique_id"],
                pattern=details["pattern"],
                description=details["description"],
                references=details["references"],
            )
        )

    return signatures
