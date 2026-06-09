"""
FastAPI endpoints for supply chain scanning and provenance tracking.

Provides:
- POST /supply-chain/scan       - Full supply chain scan
- POST /supply-chain/typosquat  - Typosquatting check
- POST /supply-chain/dependency-confusion - Dependency confusion check
- POST /provenance/create-entry - Create new provenance entry
- POST /provenance/verify       - Verify provenance chain
- POST /provenance/sign         - Sign a provenance entry
- GET  /provenance/chain/{model_id} - Get full provenance chain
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
from src.ai_security.supply_chain_scanner import (
    SupplyChainScanner,
    ConfusionFinding,
    TyposquatMatch,
    ScanResult,
)
from src.ai_security.provenance_chain import (
    ProvenanceChain,
    ProvenanceEntry,
    SignedEntry,
    VerificationResult,
    SLSALevel,
    VALID_EVENT_TYPES,
)

logger = structlog.get_logger()
router = APIRouter()

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

SUPPLY_CHAIN_SCAN_COUNTER = Counter(
    "tamandua_supply_chain_scans_total",
    "Total supply chain scans",
    ["scan_type", "has_findings"],
)
PROVENANCE_COUNTER = Counter(
    "tamandua_provenance_operations_total",
    "Total provenance operations",
    ["operation"],
)

# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

_supply_chain_scanner: Optional[SupplyChainScanner] = None
_provenance_chain: Optional[ProvenanceChain] = None


def get_supply_chain_scanner() -> SupplyChainScanner:
    """Get or create SupplyChainScanner singleton."""
    global _supply_chain_scanner
    if _supply_chain_scanner is None:
        _supply_chain_scanner = SupplyChainScanner()
    return _supply_chain_scanner


def get_provenance_chain() -> ProvenanceChain:
    """Get or create ProvenanceChain singleton."""
    global _provenance_chain
    if _provenance_chain is None:
        _provenance_chain = ProvenanceChain()
    return _provenance_chain


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

# Supply Chain Schemas
class TyposquatRequest(BaseModel):
    """Request for typosquatting check."""
    model_name: str = Field(..., description="Model name to check")


class TyposquatMatchResponse(BaseModel):
    """Response for a typosquatting match."""
    original_name: str
    similar_to: str
    similarity_score: float
    match_type: str
    is_suspicious: bool


class TyposquatResponse(BaseModel):
    """Response for typosquatting check."""
    matches: List[TyposquatMatchResponse]
    is_suspicious: bool
    analysis_time_ms: int


class DependencyConfusionRequest(BaseModel):
    """Request for dependency confusion check."""
    manifest: Dict[str, Any] = Field(..., description="Manifest with dependencies")


class ConfusionFindingResponse(BaseModel):
    """Response for a dependency confusion finding."""
    package_name: str
    internal_namespace: str
    public_registry: str
    risk_level: str
    description: str


class DependencyConfusionResponse(BaseModel):
    """Response for dependency confusion check."""
    findings: List[ConfusionFindingResponse]
    risk_level: str
    analysis_time_ms: int


class ScanRequest(BaseModel):
    """Request for full supply chain scan."""
    model_name: str = Field(..., description="Model name to scan")
    manifest_path: Optional[str] = Field(None, description="Optional path to manifest")


class ScanResultResponse(BaseModel):
    """Response for full supply chain scan."""
    findings: List[ConfusionFindingResponse]
    typosquat_matches: List[TyposquatMatchResponse]
    risk_score: float
    recommendations: List[str]
    scanned_files: List[str]
    analysis_time_ms: int


# Provenance Schemas
class ProvenanceEntryRequest(BaseModel):
    """Request for creating a provenance entry."""
    event_type: str = Field(..., description="Event type")
    subject: Dict[str, Any] = Field(..., description="Model subject {name, digest}")
    metadata: Dict[str, Any] = Field(default_factory=dict)
    builder: Optional[Dict[str, Any]] = Field(None)
    materials: Optional[List[Dict[str, Any]]] = Field(None)
    previous_hash: Optional[str] = Field(None)


class ProvenanceEntryResponse(BaseModel):
    """Response for provenance entry."""
    entry_id: str
    event_type: str
    timestamp: str
    previous_hash: Optional[str]
    subject: Dict[str, Any]
    builder: Dict[str, Any]
    metadata: Dict[str, Any]
    materials: List[Dict[str, Any]]


class SignedEntryResponse(BaseModel):
    """Response for signed provenance entry."""
    entry: ProvenanceEntryResponse
    entry_hash: str
    signature: Optional[str]
    signer_public_key: Optional[str]


class VerifyChainRequest(BaseModel):
    """Request for verifying provenance chain."""
    entries: List[SignedEntryResponse]


class VerificationResultResponse(BaseModel):
    """Response for chain verification."""
    valid: bool
    slsa_level: str
    entry_count: int
    issues: List[str]
    verified_at: str


class SLSALevelResponse(BaseModel):
    """Response for SLSA level."""
    level: int
    name: str
    description: str
    requirements_met: List[str]
    requirements_missing: List[str]


class ChainResponse(BaseModel):
    """Response for full provenance chain."""
    entries: List[SignedEntryResponse]
    slsa_level: str
    entry_count: int


# ---------------------------------------------------------------------------
# Supply Chain Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/supply-chain/typosquat",
    response_model=TyposquatResponse,
    dependencies=[Depends(verify_api_key)],
)
async def check_typosquatting(request: TyposquatRequest) -> TyposquatResponse:
    """Check model name for typosquatting against popular models."""
    start_time = time.time()

    scanner = get_supply_chain_scanner()
    matches = scanner.detect_typosquatting(request.model_name)

    processing_time = time.time() - start_time
    is_suspicious = any(m.is_suspicious for m in matches)

    SUPPLY_CHAIN_SCAN_COUNTER.labels(
        scan_type="typosquat",
        has_findings=str(len(matches) > 0),
    ).inc()

    logger.info(
        "Typosquatting check completed",
        model_name=request.model_name,
        match_count=len(matches),
        is_suspicious=is_suspicious,
    )

    return TyposquatResponse(
        matches=[
            TyposquatMatchResponse(
                original_name=m.original_name,
                similar_to=m.similar_to,
                similarity_score=m.similarity_score,
                match_type=m.match_type,
                is_suspicious=m.is_suspicious,
            )
            for m in matches
        ],
        is_suspicious=is_suspicious,
        analysis_time_ms=int(processing_time * 1000),
    )


@router.post(
    "/supply-chain/dependency-confusion",
    response_model=DependencyConfusionResponse,
    dependencies=[Depends(verify_api_key)],
)
async def check_dependency_confusion(
    request: DependencyConfusionRequest,
) -> DependencyConfusionResponse:
    """Check manifest for dependency confusion vulnerabilities."""
    start_time = time.time()

    scanner = get_supply_chain_scanner()
    findings = scanner.detect_dependency_confusion(request.manifest)

    processing_time = time.time() - start_time

    # Determine overall risk level
    risk_level = "low"
    if any(f.risk_level == "critical" for f in findings):
        risk_level = "critical"
    elif any(f.risk_level == "high" for f in findings):
        risk_level = "high"
    elif any(f.risk_level == "medium" for f in findings):
        risk_level = "medium"

    SUPPLY_CHAIN_SCAN_COUNTER.labels(
        scan_type="dependency_confusion",
        has_findings=str(len(findings) > 0),
    ).inc()

    return DependencyConfusionResponse(
        findings=[
            ConfusionFindingResponse(
                package_name=f.package_name,
                internal_namespace=f.internal_namespace,
                public_registry=f.public_registry,
                risk_level=f.risk_level,
                description=f.description,
            )
            for f in findings
        ],
        risk_level=risk_level,
        analysis_time_ms=int(processing_time * 1000),
    )


@router.post(
    "/supply-chain/scan",
    response_model=ScanResultResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_supply_chain(request: ScanRequest) -> ScanResultResponse:
    """Full supply chain scan including typosquatting and dependencies."""
    start_time = time.time()

    scanner = get_supply_chain_scanner()

    # Typosquatting check
    typosquat_matches = scanner.detect_typosquatting(request.model_name)

    # Manifest scan if provided
    findings = []
    scanned_files = []
    recommendations = []

    if request.manifest_path:
        result = scanner.scan_model_manifest(request.manifest_path)
        findings = result.findings
        scanned_files = result.scanned_files
        recommendations = result.recommendations

    # Add typosquatting recommendations
    if any(m.is_suspicious for m in typosquat_matches):
        recommendations.insert(0, "Model name is similar to popular models - verify authenticity")

    # Calculate risk score
    risk_score = min(1.0, len(findings) * 0.2 + len([m for m in typosquat_matches if m.is_suspicious]) * 0.3)

    processing_time = time.time() - start_time

    SUPPLY_CHAIN_SCAN_COUNTER.labels(
        scan_type="full",
        has_findings=str(len(findings) > 0 or len(typosquat_matches) > 0),
    ).inc()

    return ScanResultResponse(
        findings=[
            ConfusionFindingResponse(
                package_name=f.package_name,
                internal_namespace=f.internal_namespace,
                public_registry=f.public_registry,
                risk_level=f.risk_level,
                description=f.description,
            )
            for f in findings
        ],
        typosquat_matches=[
            TyposquatMatchResponse(
                original_name=m.original_name,
                similar_to=m.similar_to,
                similarity_score=m.similarity_score,
                match_type=m.match_type,
                is_suspicious=m.is_suspicious,
            )
            for m in typosquat_matches
        ],
        risk_score=round(risk_score, 4),
        recommendations=recommendations,
        scanned_files=scanned_files,
        analysis_time_ms=int(processing_time * 1000),
    )


# ---------------------------------------------------------------------------
# Provenance Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/provenance/create-entry",
    response_model=SignedEntryResponse,
    dependencies=[Depends(verify_api_key)],
)
async def create_provenance_entry(
    request: ProvenanceEntryRequest,
) -> SignedEntryResponse:
    """Create and sign a new provenance entry."""
    if request.event_type not in VALID_EVENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid event_type. Must be one of: {VALID_EVENT_TYPES}",
        )

    chain = get_provenance_chain()

    entry = chain.create_entry(
        event_type=request.event_type,
        metadata=request.metadata,
        subject=request.subject,
        previous_hash=request.previous_hash,
        builder=request.builder,
        materials=request.materials,
    )

    signed = chain.sign_entry(entry)

    PROVENANCE_COUNTER.labels(operation="create_entry").inc()

    logger.info(
        "Created provenance entry",
        entry_id=entry.entry_id,
        event_type=entry.event_type,
    )

    return _signed_entry_to_response(signed)


@router.post(
    "/provenance/sign",
    response_model=SignedEntryResponse,
    dependencies=[Depends(verify_api_key)],
)
async def sign_entry(request: ProvenanceEntryRequest) -> SignedEntryResponse:
    """Sign a provenance entry."""
    chain = get_provenance_chain()

    entry = chain.create_entry(
        event_type=request.event_type,
        metadata=request.metadata,
        subject=request.subject,
        previous_hash=request.previous_hash,
        builder=request.builder,
        materials=request.materials,
    )

    signed = chain.sign_entry(entry)

    PROVENANCE_COUNTER.labels(operation="sign").inc()

    return _signed_entry_to_response(signed)


@router.post(
    "/provenance/verify",
    response_model=VerificationResultResponse,
    dependencies=[Depends(verify_api_key)],
)
async def verify_chain(request: VerifyChainRequest) -> VerificationResultResponse:
    """Verify a provenance chain."""
    chain = get_provenance_chain()

    # Convert request entries to SignedEntry objects
    entries = [_response_to_signed_entry(e) for e in request.entries]

    result = chain.verify_chain(entries)

    PROVENANCE_COUNTER.labels(operation="verify").inc()

    logger.info(
        "Provenance chain verified",
        valid=result.valid,
        entry_count=result.entry_count,
        slsa_level=result.slsa_level,
    )

    return VerificationResultResponse(
        valid=result.valid,
        slsa_level=result.slsa_level,
        entry_count=result.entry_count,
        issues=result.issues,
        verified_at=result.verified_at.isoformat(),
    )


@router.get(
    "/provenance/chain/{model_id}",
    response_model=ChainResponse,
    dependencies=[Depends(verify_api_key)],
)
async def get_provenance_chain_endpoint(model_id: str) -> ChainResponse:
    """Get full provenance chain for a model."""
    # In a real implementation, this would fetch from database
    # For now, return empty chain
    chain = get_provenance_chain()

    PROVENANCE_COUNTER.labels(operation="get_chain").inc()

    return ChainResponse(
        entries=[],
        slsa_level="SLSA Build L0",
        entry_count=0,
    )


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _signed_entry_to_response(signed: SignedEntry) -> SignedEntryResponse:
    """Convert SignedEntry to response model."""
    return SignedEntryResponse(
        entry=ProvenanceEntryResponse(
            entry_id=signed.entry.entry_id,
            event_type=signed.entry.event_type,
            timestamp=signed.entry.timestamp.isoformat(),
            previous_hash=signed.entry.previous_hash,
            subject=signed.entry.subject,
            builder=signed.entry.builder,
            metadata=signed.entry.metadata,
            materials=signed.entry.materials,
        ),
        entry_hash=signed.entry_hash,
        signature=signed.signature,
        signer_public_key=signed.signer_public_key,
    )


def _response_to_signed_entry(response: SignedEntryResponse) -> SignedEntry:
    """Convert response model to SignedEntry."""
    entry = ProvenanceEntry(
        entry_id=response.entry.entry_id,
        event_type=response.entry.event_type,
        timestamp=datetime.fromisoformat(response.entry.timestamp),
        previous_hash=response.entry.previous_hash,
        subject=response.entry.subject,
        builder=response.entry.builder,
        metadata=response.entry.metadata,
        materials=response.entry.materials,
    )

    return SignedEntry(
        entry=entry,
        entry_hash=response.entry_hash,
        signature=response.signature,
        signer_public_key=response.signer_public_key,
    )
