"""
FastAPI routes for ML-assisted threat hunting.

Provides endpoints for:
- Query suggestions (GPT-based)
- Behavioral clustering
- Suspiciousness ranking
- Hunt pivot recommendations
- Anomaly-driven hunt hypotheses
"""

import logging
from typing import List, Dict, Any, Optional

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field

from src.api.auth import verify_api_key
from src.hunting.cluster_analyzer import BehavioralClusterAnalyzer
from src.hunting.suspiciousness_ranker import SuspiciousnessRanker, PivotSuggester

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/hunting", dependencies=[Depends(verify_api_key)])

# Global instances
_cluster_analyzer: Optional[BehavioralClusterAnalyzer] = None
_suspiciousness_ranker: Optional[SuspiciousnessRanker] = None
_pivot_suggester: Optional[PivotSuggester] = None


def get_cluster_analyzer() -> BehavioralClusterAnalyzer:
    """Get cluster analyzer instance."""
    global _cluster_analyzer
    if _cluster_analyzer is None:
        _cluster_analyzer = BehavioralClusterAnalyzer(
            min_cluster_size=3, min_samples=2, outlier_threshold=0.05
        )
    return _cluster_analyzer


def get_ranker() -> SuspiciousnessRanker:
    """Get suspiciousness ranker instance."""
    global _suspiciousness_ranker
    if _suspiciousness_ranker is None:
        _suspiciousness_ranker = SuspiciousnessRanker()
    return _suspiciousness_ranker


def get_pivot_suggester() -> PivotSuggester:
    """Get pivot suggester instance."""
    global _pivot_suggester
    if _pivot_suggester is None:
        _pivot_suggester = PivotSuggester()
    return _pivot_suggester


# Request/Response Models


class ClusterRequest(BaseModel):
    """Request for behavioral clustering."""

    organization_id: str
    entity_type: str = Field(..., pattern="^(process|network|user)$")
    hours: int = Field(default=24, ge=1, le=168)
    min_cluster_size: int = Field(default=3, ge=2)


class ClusterResponse(BaseModel):
    """Response from clustering."""

    clusters: List[Dict[str, Any]]


class RankRequest(BaseModel):
    """Request for result ranking."""

    results: List[Dict[str, Any]]
    organization_id: str


class RankResponse(BaseModel):
    """Response from ranking."""

    ranked_results: List[Dict[str, Any]]


class QuerySuggestionRequest(BaseModel):
    """Request for query suggestions."""

    alert_title: Optional[str] = None
    alert_description: Optional[str] = None
    process_name: Optional[str] = None
    file_path: Optional[str] = None
    mitre_techniques: List[str] = Field(default_factory=list)
    organization_id: str


class QuerySuggestionResponse(BaseModel):
    """Response with query suggestions."""

    suggestions: List[Dict[str, Any]]


class PivotRequest(BaseModel):
    """Request for pivot suggestions."""

    hunt_results: List[Dict[str, Any]]
    original_query: str
    organization_id: str


class PivotResponse(BaseModel):
    """Response with pivot suggestions."""

    pivots: List[Dict[str, Any]]


# Endpoints


@router.post("/cluster", response_model=ClusterResponse)
async def cluster_entities(request: ClusterRequest):
    """
    Cluster behavioral entities to identify suspicious patterns.

    Supports clustering of:
    - process: Process behaviors
    - network: Network connection patterns
    - user: User activity patterns

    Returns clusters sorted by suspiciousness, with outlier clusters
    flagged as potentially malicious.
    """
    try:
        analyzer = get_cluster_analyzer()

        # In production, fetch actual telemetry from database
        # For now, return mock clusters for demonstration
        logger.info(
            f"Clustering {request.entity_type} entities for org {request.organization_id}"
        )

        # Mock data (in production, query from TamanduaServer database)
        mock_events = _generate_mock_events(
            request.entity_type, request.hours
        )

        # Cluster based on entity type
        if request.entity_type == "process":
            clusters = analyzer.cluster_processes(mock_events)
        elif request.entity_type == "network":
            clusters = analyzer.cluster_network_activity(mock_events)
        elif request.entity_type == "user":
            clusters = analyzer.cluster_user_behavior(mock_events)
        else:
            raise HTTPException(
                status_code=400, detail=f"Unknown entity type: {request.entity_type}"
            )

        # Convert to dict for JSON response
        cluster_dicts = [
            {
                "cluster_id": c.cluster_id,
                "entity_type": c.entity_type,
                "size": c.size,
                "is_outlier": c.is_outlier,
                "suspiciousness_score": c.suspiciousness_score,
                "representative_entities": c.representative_entities,
                "features": c.features,
            }
            for c in clusters
        ]

        return ClusterResponse(clusters=cluster_dicts)

    except Exception as e:
        logger.error(f"Clustering failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rank", response_model=RankResponse)
async def rank_hunt_results(request: RankRequest):
    """
    Rank hunt results by suspiciousness.

    Uses ensemble ML model to score results based on:
    - Rarity (uncommon = suspicious)
    - MITRE ATT&CK mapping
    - Behavioral indicators (obfuscation, evasion)
    - ML prediction

    Returns results sorted by suspiciousness score (highest first).
    """
    try:
        ranker = get_ranker()

        ranked = ranker.rank_results(request.results)

        # Convert to dict
        ranked_dicts = [
            {
                **r.original_result,
                "suspiciousness_score": r.suspiciousness_score,
                "ranking_factors": r.ranking_factors,
                "risk_level": r.risk_level,
            }
            for r in ranked
        ]

        return RankResponse(ranked_results=ranked_dicts)

    except Exception as e:
        logger.error(f"Ranking failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/suggest_queries", response_model=QuerySuggestionResponse)
async def suggest_hunt_queries(request: QuerySuggestionRequest):
    """
    Generate ML-assisted hunt query suggestions.

    Uses GPT-based model to suggest relevant hunt queries based on
    alert context, process information, and MITRE techniques.

    Returns list of suggested queries with reasoning.
    """
    try:
        # In production, this would call OpenAI API or local LLM
        # For now, return rule-based suggestions
        suggestions = _generate_rule_based_suggestions(request)

        return QuerySuggestionResponse(suggestions=suggestions)

    except Exception as e:
        logger.error(f"Query suggestion failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/pivot", response_model=PivotResponse)
async def suggest_hunt_pivots(request: PivotRequest):
    """
    Suggest next hunt pivot steps based on current results.

    Analyzes hunt results and recommends follow-up hunts to:
    - Investigate related entities (parent processes, users)
    - Expand scope (network, file activity)
    - Correlate temporal patterns

    Returns pivot suggestions with confidence scores.
    """
    try:
        suggester = get_pivot_suggester()

        pivots = suggester.suggest_pivots(
            request.hunt_results, request.original_query
        )

        return PivotResponse(pivots=pivots)

    except Exception as e:
        logger.error(f"Pivot suggestion failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# Helper Functions


def _generate_mock_events(
    entity_type: str, hours: int
) -> List[Dict[str, Any]]:
    """
    Generate mock events for demonstration.

    In production, this would query actual telemetry from database.
    """
    import random

    mock_events = []

    if entity_type == "process":
        # Generate mock process events
        processes = [
            "powershell.exe",
            "cmd.exe",
            "explorer.exe",
            "chrome.exe",
            "svchost.exe",
        ]
        for _ in range(50):
            mock_events.append(
                {
                    "process_name": random.choice(processes),
                    "command_line": "test command",
                    "parent_process_name": "explorer.exe",
                    "is_elevated": random.choice([True, False]),
                    "is_signed": random.choice([True, False, False]),
                    "lifetime_seconds": random.randint(1, 1000),
                    "network_connections": [],
                    "file_operations": [],
                    "registry_operations": [],
                    "child_process_count": random.randint(0, 5),
                }
            )

    elif entity_type == "network":
        # Generate mock network events
        for _ in range(50):
            mock_events.append(
                {
                    "dst_ip": f"192.168.1.{random.randint(1, 255)}",
                    "dst_port": random.choice([80, 443, 8080, 3389, 445]),
                    "protocol": random.choice(["tcp", "udp"]),
                    "bytes_sent": random.randint(100, 100000),
                    "bytes_received": random.randint(100, 100000),
                    "duration_seconds": random.randint(1, 300),
                    "hour_of_day": random.randint(0, 23),
                }
            )

    elif entity_type == "user":
        # Generate mock user events
        users = ["alice", "bob", "admin", "service_account"]
        for _ in range(50):
            mock_events.append(
                {
                    "username": random.choice(users),
                    "login_hour": random.randint(0, 23),
                    "resources_accessed": ["file1", "file2"],
                    "privilege_escalation_count": random.randint(0, 2),
                    "failed_auth_count": random.randint(0, 3),
                    "session_duration_minutes": random.randint(10, 480),
                    "location_anomaly": random.choice([True, False]),
                    "admin_action_count": random.randint(0, 5),
                }
            )

    return mock_events


def _generate_rule_based_suggestions(
    request: QuerySuggestionRequest,
) -> List[Dict[str, Any]]:
    """
    Generate rule-based query suggestions.

    In production, this would use GPT-4 or similar LLM.
    """
    suggestions = []

    # Suggestion based on process name
    if request.process_name:
        suggestions.append(
            {
                "title": f"Hunt for all {request.process_name} executions",
                "query": f"process.name:{request.process_name}",
                "description": f"Find all instances of {request.process_name} in the last 7 days",
                "confidence": 85,
                "mitre_ttps": request.mitre_techniques,
                "reasoning": "Direct process name match from alert",
            }
        )

        # Parent process suggestion
        suggestions.append(
            {
                "title": f"Investigate parent processes of {request.process_name}",
                "query": f"process.name:{request.process_name}",
                "description": "Find what spawned this process",
                "confidence": 75,
                "mitre_ttps": request.mitre_techniques,
                "reasoning": "Understanding process lineage helps identify attack chain",
            }
        )

    # Suggestion based on MITRE techniques
    if request.mitre_techniques:
        for technique in request.mitre_techniques[:2]:  # Top 2 techniques
            suggestions.append(
                {
                    "title": f"Hunt for {technique} technique",
                    "query": f"mitre.technique:{technique}",
                    "description": f"Find all events tagged with MITRE {technique}",
                    "confidence": 80,
                    "mitre_ttps": [technique],
                    "reasoning": f"Alert mapped to {technique}, hunt for related activity",
                }
            )

    # Credential access suggestion
    if "T1003" in str(request.mitre_techniques):
        suggestions.append(
            {
                "title": "Hunt for credential dumping tools",
                "query": "(process.name:mimikatz.exe OR process.name:procdump.exe) AND (file.path:*lsass* OR process.access_target:lsass.exe)",
                "description": "Search for common credential theft tools and LSASS access",
                "confidence": 90,
                "mitre_ttps": ["T1003.001", "T1003.002"],
                "reasoning": "Alert indicates credential access, hunt for related tools",
            }
        )

    # Lateral movement suggestion
    if "T1021" in str(request.mitre_techniques):
        suggestions.append(
            {
                "title": "Hunt for lateral movement activity",
                "query": "(network.port:(445 OR 3389 OR 5985) AND network.direction:outbound) OR (process.name:(psexec.exe OR wmic.exe OR winrs.exe))",
                "description": "Search for SMB, RDP, WinRM connections and remote execution tools",
                "confidence": 85,
                "mitre_ttps": ["T1021.001", "T1021.002", "T1021.006"],
                "reasoning": "Alert suggests lateral movement, hunt for typical lateral movement patterns",
            }
        )

    # Generic suggestion
    if not suggestions:
        suggestions.append(
            {
                "title": "Hunt for similar suspicious activity",
                "query": "*",
                "description": "Broad hunt for unusual patterns",
                "confidence": 50,
                "mitre_ttps": [],
                "reasoning": "General hunt suggestion",
            }
        )

    return suggestions[:5]  # Return top 5 suggestions
