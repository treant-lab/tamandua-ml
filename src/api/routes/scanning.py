"""
Scanning and behavioral analysis endpoints.

Provides:
- POST /scan/binary    - Multi-format binary scan (PE/ELF/Mach-O/Script)
- POST /analyze/behavior - Behavioral API call sequence analysis
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, File, UploadFile
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram

from src.api.auth import verify_api_key
from src.behavioral.detector import BehavioralDetector, APICall, BehaviorAlert
from src.models.formats import (
    extract_features,
    detect_format,
    BinaryFormat,
    BinaryFeatures,
    calculate_entropy,
)

logger = structlog.get_logger()
router = APIRouter()

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

BINARY_SCAN_COUNTER = Counter(
    "tamandua_binary_scans_total",
    "Total number of multi-format binary scans",
    ["format", "result"],
)
BINARY_SCAN_LATENCY = Histogram(
    "tamandua_binary_scan_latency_seconds",
    "Multi-format binary scan latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
BEHAVIOR_ANALYSIS_COUNTER = Counter(
    "tamandua_behavior_analyses_total",
    "Total number of behavioral analyses",
    ["alerts_generated"],
)

# ---------------------------------------------------------------------------
# Module-level behavioral detector instance
# ---------------------------------------------------------------------------

_behavioral_detector: Optional[BehavioralDetector] = None


def get_behavioral_detector() -> BehavioralDetector:
    """Get or create the behavioral detector singleton."""
    global _behavioral_detector
    if _behavioral_detector is None:
        _behavioral_detector = BehavioralDetector(
            max_history_per_process=1000,
            window_seconds=60.0,
        )
    return _behavioral_detector


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class APICallRequest(BaseModel):
    """A single API call in a behavioral analysis request."""
    timestamp: float = Field(..., description="Unix timestamp of the API call")
    process_id: int = Field(..., description="Process ID that made the call")
    api_name: str = Field(..., description="Name of the API function called")
    args: Dict[str, str] = Field(default_factory=dict, description="API call arguments")
    return_value: Optional[int] = Field(default=None, description="Return value")
    success: bool = Field(default=True, description="Whether the call succeeded")


class BehaviorRequest(BaseModel):
    """Request for behavioral analysis of API call sequences."""
    calls: List[APICallRequest] = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Sequence of API calls to analyze",
    )


class BehaviorAlertResponse(BaseModel):
    """A single behavioral alert."""
    technique_id: str = Field(..., description="MITRE ATT&CK technique ID")
    technique_name: str = Field(..., description="Human-readable technique name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    process_id: int = Field(..., description="Process ID triggering the alert")
    description: str = Field(..., description="Detailed description")
    api_sequence: List[str] = Field(..., description="Matched API call sequence")
    timestamp: float = Field(..., description="Alert timestamp")


class BehaviorResponse(BaseModel):
    """Response from behavioral analysis."""
    alerts: List[BehaviorAlertResponse] = Field(
        default_factory=list, description="Generated alerts"
    )
    calls_processed: int = Field(..., description="Number of API calls processed")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    detector_stats: Dict[str, Any] = Field(
        default_factory=dict, description="Detector statistics"
    )


class SectionInfoResponse(BaseModel):
    """Information about a binary section/segment."""
    name: str
    offset: int
    size: int
    virtual_size: int
    entropy: float
    executable: bool
    writable: bool


class BinaryScanResponse(BaseModel):
    """Response from multi-format binary scanning."""
    format: str = Field(..., description="Detected format: pe, elf, macho, script, unknown")
    file_size: int = Field(..., description="File size in bytes")
    entry_point: int = Field(..., description="Entry point address")
    sections: List[SectionInfoResponse] = Field(
        default_factory=list, description="Binary sections/segments"
    )
    imports: List[str] = Field(default_factory=list, description="Imported symbols")
    exports: List[str] = Field(default_factory=list, description="Exported symbols")
    avg_entropy: float = Field(default=0.0, description="Average section entropy")
    max_entropy: float = Field(default=0.0, description="Maximum section entropy")
    is_packed: bool = Field(default=False, description="Whether the binary appears packed")
    has_overlay: bool = Field(default=False, description="Whether the binary has overlay data")
    script_type: Optional[str] = Field(
        default=None, description="Script language (for script format)"
    )
    suspicious_patterns: List[str] = Field(
        default_factory=list, description="Suspicious patterns found (scripts)"
    )
    risk_score: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Heuristic risk score based on structural features",
    )
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _compute_risk_score(features: BinaryFeatures) -> float:
    """Compute a heuristic risk score from extracted binary features."""
    score = 0.0

    # High entropy suggests packing/encryption
    if features.max_entropy > 7.5:
        score += 0.3
    elif features.max_entropy > 7.0:
        score += 0.15

    # Writable + executable sections are suspicious
    wx_sections = [s for s in features.sections if s.executable and s.writable]
    if wx_sections:
        score += 0.2

    # Packed binaries
    if features.is_packed:
        score += 0.2

    # Script-specific patterns
    if features.suspicious_patterns:
        pattern_score = min(len(features.suspicious_patterns) * 0.1, 0.5)
        score += pattern_score

    return min(score, 1.0)


def _features_to_response(
    features: BinaryFeatures, processing_time_ms: float
) -> BinaryScanResponse:
    """Convert internal BinaryFeatures to API response."""
    sections = [
        SectionInfoResponse(
            name=s.name,
            offset=s.offset,
            size=s.size,
            virtual_size=s.virtual_size,
            entropy=round(s.entropy, 4),
            executable=s.executable,
            writable=s.writable,
        )
        for s in features.sections
    ]

    risk_score = _compute_risk_score(features)

    return BinaryScanResponse(
        format=features.format.value,
        file_size=features.file_size,
        entry_point=features.entry_point,
        sections=sections,
        imports=features.imports,
        exports=features.exports,
        avg_entropy=round(features.avg_entropy, 4),
        max_entropy=round(features.max_entropy, 4),
        is_packed=features.is_packed,
        has_overlay=features.has_overlay,
        script_type=features.script_type,
        suspicious_patterns=features.suspicious_patterns,
        risk_score=round(risk_score, 4),
        processing_time_ms=round(processing_time_ms, 2),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/scan/binary",
    response_model=BinaryScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_binary(file: UploadFile = File(...)) -> BinaryScanResponse:
    """
    Scan a binary file of any format (PE/ELF/Mach-O/Script).

    Automatically detects the binary format and extracts structural features
    including sections, entropy measurements, packing detection, and script
    pattern analysis. Returns a heuristic risk score.

    Accepts file uploads up to 50MB.
    """
    start_time = time.time()

    # Read file content
    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    max_size = 50 * 1024 * 1024  # 50MB
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content)} bytes (max {max_size})",
        )

    logger.info(
        "Processing binary scan",
        filename=file.filename,
        size=len(content),
    )

    try:
        features = extract_features(content)
        processing_time = (time.time() - start_time) * 1000

        response = _features_to_response(features, processing_time)

        # Record metrics
        BINARY_SCAN_COUNTER.labels(
            format=features.format.value,
            result="packed" if features.is_packed else "normal",
        ).inc()
        BINARY_SCAN_LATENCY.observe(processing_time / 1000)

        logger.info(
            "Binary scan completed",
            filename=file.filename,
            format=features.format.value,
            sections=len(features.sections),
            risk_score=response.risk_score,
            processing_time_ms=round(processing_time, 2),
        )

        return response

    except Exception as e:
        logger.error(
            "Binary scan failed",
            filename=file.filename,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Binary scan failed: {str(e)}",
        )


@router.post(
    "/analyze/behavior",
    response_model=BehaviorResponse,
    dependencies=[Depends(verify_api_key)],
)
async def analyze_behavior(request: BehaviorRequest) -> BehaviorResponse:
    """
    Analyze a sequence of API calls for malicious behavioral patterns.

    Ingests API call sequences into the behavioral detection engine and checks
    for known attack patterns including:
    - Process injection (DLL injection, PE injection, hollowing, APC injection)
    - Credential dumping (LSASS memory access)
    - Defense evasion (AMSI bypass, ETW bypass, timestomping)
    - Persistence (registry Run keys, scheduled tasks)
    - Lateral movement (WMI execution)

    Each detected pattern includes a MITRE ATT&CK technique ID and confidence score.
    """
    start_time = time.time()
    detector = get_behavioral_detector()

    # Convert request to internal APICall objects
    calls = [
        APICall(
            timestamp=c.timestamp,
            process_id=c.process_id,
            api_name=c.api_name,
            args=c.args,
            return_value=c.return_value,
            success=c.success,
        )
        for c in request.calls
    ]

    logger.info(
        "Processing behavioral analysis",
        call_count=len(calls),
        process_ids=list(set(c.process_id for c in calls)),
    )

    try:
        alerts = detector.ingest_batch(calls)
        processing_time = (time.time() - start_time) * 1000

        alert_responses = [
            BehaviorAlertResponse(
                technique_id=a.technique_id,
                technique_name=a.technique_name,
                confidence=round(a.confidence, 4),
                process_id=a.process_id,
                description=a.description,
                api_sequence=a.api_sequence,
                timestamp=a.timestamp,
            )
            for a in alerts
        ]

        stats = detector.get_stats()

        # Record metrics
        BEHAVIOR_ANALYSIS_COUNTER.labels(
            alerts_generated=str(len(alerts)),
        ).inc()

        logger.info(
            "Behavioral analysis completed",
            calls_processed=len(calls),
            alerts_generated=len(alerts),
            techniques=[a.technique_id for a in alerts],
            processing_time_ms=round(processing_time, 2),
        )

        return BehaviorResponse(
            alerts=alert_responses,
            calls_processed=len(calls),
            processing_time_ms=round(processing_time, 2),
            detector_stats=stats,
        )

    except Exception as e:
        logger.error(
            "Behavioral analysis failed",
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Behavioral analysis failed: {str(e)}",
        )


@router.post(
    "/analyze/behavior/cleanup",
    dependencies=[Depends(verify_api_key)],
)
async def cleanup_process(process_id: int):
    """
    Clean up behavioral detection state for a terminated process.

    Should be called when the agent reports a process has exited, to free
    memory used for tracking that process's API call history.
    """
    detector = get_behavioral_detector()
    detector.cleanup_process(process_id)

    logger.info("Cleaned up behavioral state", process_id=process_id)
    return {"status": "ok", "process_id": process_id}


@router.get(
    "/analyze/behavior/stats",
    dependencies=[Depends(verify_api_key)],
)
async def behavior_stats():
    """
    Get behavioral detector statistics.

    Returns information about tracked processes, total events buffered,
    pattern count, and deduplication state.
    """
    detector = get_behavioral_detector()
    return detector.get_stats()
