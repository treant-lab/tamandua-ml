"""
API routes for STIX/TAXII threat intelligence operations.

Provides endpoints for:
- STIX bundle parsing
- TAXII server polling
- IOC extraction from STIX
- STIX bundle creation
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel, Field

from ...threat_intel.stix_parser import StixParser, StixBundle
from ...threat_intel.taxii_client import TaxiiClient, TaxiiServer

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/threat-intel", tags=["threat-intel"])


# ── Request/Response Models ─────────────────────────────────────────────


class StixBundleRequest(BaseModel):
    """Request model for STIX bundle parsing."""

    bundle: Dict[str, Any] = Field(..., description="STIX 2.1 bundle JSON")


class StixBundleResponse(BaseModel):
    """Response model for STIX bundle parsing."""

    iocs: List[Dict[str, Any]]
    context: Dict[str, Any]
    total_objects: int
    indicators_count: int
    malware_count: int
    threat_actors_count: int


class TaxiiPollRequest(BaseModel):
    """Request model for TAXII polling."""

    server_url: str = Field(..., description="TAXII server URL")
    api_root: str = Field(..., description="API root URL")
    collection_id: str = Field(..., description="Collection UUID")
    auth: Optional[Dict[str, Any]] = Field(None, description="Authentication config")
    added_after: Optional[datetime] = Field(
        None, description="Only fetch objects added after this time"
    )
    types: Optional[List[str]] = Field(
        None, description="Filter by STIX object types"
    )
    max_objects: Optional[int] = Field(
        1000, description="Maximum objects to retrieve"
    )


class TaxiiPollResponse(BaseModel):
    """Response model for TAXII polling."""

    objects: List[Dict[str, Any]]
    total_objects: int
    iocs_extracted: int


class TaxiiPublishRequest(BaseModel):
    """Request model for TAXII publishing."""

    server_url: str
    api_root: str
    collection_id: str
    bundle: Dict[str, Any]
    auth: Optional[Dict[str, Any]] = None


class TaxiiPublishResponse(BaseModel):
    """Response model for TAXII publishing."""

    status_id: str
    objects_published: int
    success: bool


class IOCToStixRequest(BaseModel):
    """Request model for converting IOCs to STIX."""

    iocs: List[Dict[str, Any]] = Field(..., description="List of IOCs to convert")


class IOCToStixResponse(BaseModel):
    """Response model for IOC to STIX conversion."""

    bundle: Dict[str, Any]
    indicators_created: int


# ── Endpoints ───────────────────────────────────────────────────────────


@router.post("/parse-bundle", response_model=StixBundleResponse)
async def parse_stix_bundle(request: StixBundleRequest):
    """
    Parse a STIX 2.1 bundle and extract IOCs with context.

    Extracts indicators, malware families, threat actors, campaigns,
    and MITRE ATT&CK techniques from the bundle.
    """
    try:
        # Parse bundle
        bundle = StixParser.parse_bundle(request.bundle)

        # Extract IOCs with context
        iocs, context = StixParser.extract_iocs_from_bundle(bundle)

        logger.info(
            "stix_bundle_parsed",
            total_objects=len(bundle.objects),
            iocs_extracted=len(iocs),
        )

        return StixBundleResponse(
            iocs=iocs,
            context=context,
            total_objects=len(bundle.objects),
            indicators_count=len(bundle.indicators),
            malware_count=len(bundle.malware),
            threat_actors_count=len(bundle.threat_actors),
        )

    except ValueError as e:
        logger.error("stix_bundle_parse_error", error=str(e))
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("stix_bundle_parse_exception", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to parse STIX bundle")


@router.post("/poll-taxii", response_model=TaxiiPollResponse)
async def poll_taxii_collection(request: TaxiiPollRequest):
    """
    Poll a TAXII 2.1 collection and extract STIX objects.

    Connects to the specified TAXII server, polls the collection,
    and returns all STIX objects with extracted IOCs.
    """
    try:
        async with TaxiiClient(
            server_url=request.server_url,
            auth=request.auth,
            timeout=60,
        ) as client:
            # Poll collection
            objects = await client.poll_all(
                api_root_url=request.api_root,
                collection_id=request.collection_id,
                added_after=request.added_after,
                types=request.types,
                max_objects=request.max_objects,
            )

            # Create bundle and extract IOCs
            bundle_data = {"type": "bundle", "id": "bundle--temp", "objects": objects}
            bundle = StixParser.parse_bundle(bundle_data)
            iocs, _ = StixParser.extract_iocs_from_bundle(bundle)

            logger.info(
                "taxii_poll_complete",
                server=request.server_url,
                collection=request.collection_id,
                objects=len(objects),
                iocs=len(iocs),
            )

            return TaxiiPollResponse(
                objects=objects,
                total_objects=len(objects),
                iocs_extracted=len(iocs),
            )

    except Exception as e:
        logger.error("taxii_poll_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"TAXII poll failed: {str(e)}")


@router.post("/publish-taxii", response_model=TaxiiPublishResponse)
async def publish_to_taxii(request: TaxiiPublishRequest):
    """
    Publish a STIX bundle to a TAXII 2.1 collection.

    Uploads the provided STIX bundle to the specified TAXII server
    and collection.
    """
    try:
        async with TaxiiClient(
            server_url=request.server_url,
            auth=request.auth,
            timeout=60,
        ) as client:
            result = await client.publish_bundle(
                api_root_url=request.api_root,
                collection_id=request.collection_id,
                bundle=request.bundle,
            )

            objects_count = len(request.bundle.get("objects", []))

            logger.info(
                "taxii_publish_complete",
                server=request.server_url,
                collection=request.collection_id,
                objects=objects_count,
            )

            return TaxiiPublishResponse(
                status_id=result.get("id", "unknown"),
                objects_published=objects_count,
                success=True,
            )

    except Exception as e:
        logger.error("taxii_publish_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"TAXII publish failed: {str(e)}")


@router.post("/iocs-to-stix", response_model=IOCToStixResponse)
async def convert_iocs_to_stix(request: IOCToStixRequest):
    """
    Convert internal IOCs to STIX 2.1 indicators.

    Creates a STIX bundle containing indicator objects for each IOC.
    """
    try:
        indicators = []

        for ioc in request.iocs:
            try:
                indicator = StixParser.create_indicator_from_ioc(ioc)
                indicators.append(indicator)
            except ValueError as e:
                logger.warning("ioc_conversion_failed", ioc=ioc, error=str(e))
                continue

        # Create bundle
        bundle = StixParser.create_bundle(indicators)

        logger.info("iocs_converted_to_stix", iocs=len(request.iocs), indicators=len(indicators))

        return IOCToStixResponse(
            bundle=bundle,
            indicators_created=len(indicators),
        )

    except Exception as e:
        logger.error("ioc_to_stix_error", error=str(e))
        raise HTTPException(status_code=500, detail="Failed to convert IOCs to STIX")


@router.get("/taxii-discovery")
async def taxii_discovery(
    server_url: str,
    auth_type: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    api_key: Optional[str] = None,
):
    """
    Discover TAXII 2.1 server API roots and collections.

    Performs TAXII discovery and returns available API roots.
    """
    try:
        # Build auth config
        auth = {}
        if auth_type == "basic" and username and password:
            auth = {"type": "basic", "username": username, "password": password}
        elif auth_type == "api_key" and api_key:
            auth = {"type": "api_key", "key": api_key}

        async with TaxiiClient(server_url=server_url, auth=auth) as client:
            discovery = await client.discover()

            # List collections from default API root
            collections = []
            if discovery.get("default"):
                try:
                    collections_list = await client.list_collections(discovery["default"])
                    collections = [
                        {
                            "id": c.id,
                            "title": c.title,
                            "can_read": c.can_read,
                            "can_write": c.can_write,
                        }
                        for c in collections_list
                    ]
                except Exception as e:
                    logger.warning("collection_list_failed", error=str(e))

            return {
                "title": discovery.get("title"),
                "description": discovery.get("description"),
                "api_roots": discovery.get("api_roots", []),
                "default": discovery.get("default"),
                "collections": collections,
            }

    except Exception as e:
        logger.error("taxii_discovery_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Discovery failed: {str(e)}")
