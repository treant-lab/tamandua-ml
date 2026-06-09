"""
FastAPI routes for alert similarity detection.

Endpoints:
- POST /api/v1/similarity/embed - Generate embeddings for alerts
- POST /api/v1/similarity/compute - Compute similarity between alerts
- POST /api/v1/similarity/cluster - Cluster similar alerts
- POST /api/v1/similarity/duplicates - Detect duplicate alerts
- POST /api/v1/similarity/find-similar - Find similar alerts to a query
- GET /api/v1/similarity/visualization - Generate 2D visualization data
"""

from typing import Dict, List, Optional

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.similarity.alert_embedder import AlertEmbedder
from src.similarity.similarity_calculator import SimilarityCalculator
from src.similarity.clusterer import AlertClusterer
from src.similarity.duplicate_detector import DuplicateDetector

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1/similarity")

# Global instances (initialized on first use)
_embedder: Optional[AlertEmbedder] = None
_similarity_calc: Optional[SimilarityCalculator] = None
_clusterer: Optional[AlertClusterer] = None
_duplicate_detector: Optional[DuplicateDetector] = None


def get_embedder() -> AlertEmbedder:
    """Get or initialize the alert embedder."""
    global _embedder
    if _embedder is None:
        logger.info("Initializing alert embedder")
        _embedder = AlertEmbedder()
    return _embedder


def get_similarity_calculator() -> SimilarityCalculator:
    """Get or initialize the similarity calculator."""
    global _similarity_calc
    if _similarity_calc is None:
        logger.info("Initializing similarity calculator")
        _similarity_calc = SimilarityCalculator()
    return _similarity_calc


def get_clusterer() -> AlertClusterer:
    """Get or initialize the alert clusterer."""
    global _clusterer
    if _clusterer is None:
        logger.info("Initializing alert clusterer")
        _clusterer = AlertClusterer()
    return _clusterer


def get_duplicate_detector() -> DuplicateDetector:
    """Get or initialize the duplicate detector."""
    global _duplicate_detector
    if _duplicate_detector is None:
        logger.info("Initializing duplicate detector")
        _duplicate_detector = DuplicateDetector()
    return _duplicate_detector


# ==================== Request/Response Models ====================


class AlertInput(BaseModel):
    """Alert input for embedding."""

    id: str = Field(..., description="Alert UUID")
    title: str = Field(..., description="Alert title")
    description: str = Field(default="", description="Alert description")
    severity: str = Field(default="medium", description="Severity level")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Detection confidence")
    threat_score: float = Field(default=0.5, description="Threat score (0-100 or 0-1)")
    mitre_tactics: List[str] = Field(default_factory=list, description="MITRE ATT&CK tactics")
    mitre_techniques: List[str] = Field(default_factory=list, description="MITRE ATT&CK techniques")
    agent_id: str = Field(default="", description="Agent ID")
    inserted_at: str = Field(..., description="Alert timestamp (ISO format)")
    enrichment: Dict = Field(default_factory=dict, description="Alert enrichment data")


class EmbedRequest(BaseModel):
    """Request to embed alerts."""

    alerts: List[AlertInput] = Field(..., description="List of alerts to embed")


class EmbedResponse(BaseModel):
    """Response with alert embeddings."""

    embeddings: List[List[float]] = Field(..., description="Alert embeddings [num_alerts, 768]")
    alert_ids: List[str] = Field(..., description="Alert IDs")
    num_alerts: int = Field(..., description="Number of alerts")


class SimilarityRequest(BaseModel):
    """Request to compute similarity."""

    embeddings: List[List[float]] = Field(..., description="Alert embeddings [num_alerts, 768]")
    metric: str = Field(default="cosine", description="Similarity metric (cosine/l2/manhattan)")


class SimilarityResponse(BaseModel):
    """Response with similarity matrix."""

    similarity_matrix: List[List[float]] = Field(..., description="Pairwise similarity matrix")
    statistics: Dict = Field(..., description="Similarity statistics")


class ClusterRequest(BaseModel):
    """Request to cluster alerts."""

    embeddings: List[List[float]] = Field(..., description="Alert embeddings [num_alerts, 768]")
    alert_ids: List[str] = Field(..., description="Alert IDs")
    alert_timestamps: Optional[List[str]] = Field(default=None, description="Alert timestamps")
    min_cluster_size: int = Field(default=2, ge=2, description="Minimum cluster size")


class ClusterResponse(BaseModel):
    """Response with clustering results."""

    cluster_labels: List[int] = Field(..., description="Cluster ID for each alert (-1 = noise)")
    cluster_info: Dict = Field(..., description="Cluster statistics")
    cluster_leaders: Dict[int, int] = Field(..., description="Cluster leaders (cluster_id -> alert_index)")
    cluster_summaries: List[Dict] = Field(..., description="Cluster summaries")


class DuplicateRequest(BaseModel):
    """Request to detect duplicates."""

    alerts: List[AlertInput] = Field(..., description="List of alerts")
    embeddings: Optional[List[List[float]]] = Field(default=None, description="Pre-computed embeddings")


class DuplicateResponse(BaseModel):
    """Response with duplicate detection results."""

    exact_duplicates: Dict[int, List[int]] = Field(..., description="Exact duplicate mapping")
    near_duplicates: Dict[int, List[int]] = Field(..., description="Near-duplicate mapping")
    statistics: Dict = Field(..., description="Duplicate statistics")
    marked_alerts: List[Dict] = Field(..., description="Alerts with duplicate metadata")


class FindSimilarRequest(BaseModel):
    """Request to find similar alerts."""

    query_alert: AlertInput = Field(..., description="Query alert")
    candidate_alerts: List[AlertInput] = Field(..., description="Candidate alerts")
    top_k: int = Field(default=10, ge=1, le=100, description="Number of similar alerts to return")
    threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="Similarity threshold")


class FindSimilarResponse(BaseModel):
    """Response with similar alerts."""

    similar_alerts: List[Dict] = Field(..., description="Similar alerts with scores")
    query_embedding: List[float] = Field(..., description="Query alert embedding")


class VisualizationRequest(BaseModel):
    """Request for visualization data."""

    embeddings: List[List[float]] = Field(..., description="Alert embeddings [num_alerts, 768]")
    alert_ids: List[str] = Field(..., description="Alert IDs")
    cluster_labels: Optional[List[int]] = Field(default=None, description="Cluster labels")
    method: str = Field(default="tsne", description="Projection method (tsne/umap)")


class VisualizationResponse(BaseModel):
    """Response with visualization data."""

    coordinates: List[List[float]] = Field(..., description="2D coordinates [num_alerts, 2]")
    alert_ids: List[str] = Field(..., description="Alert IDs")
    cluster_labels: Optional[List[int]] = Field(default=None, description="Cluster labels")


# ==================== Endpoints ====================


@router.post("/embed", response_model=EmbedResponse)
async def embed_alerts(request: EmbedRequest):
    """
    Generate embeddings for alerts.

    Returns 768-dimensional embeddings combining:
    - BERT text embeddings (title + description)
    - Numeric features (severity, confidence, threat_score)
    - Categorical features (MITRE tactics)
    """
    try:
        embedder = get_embedder()

        # Convert Pydantic models to dicts
        alerts = [alert.model_dump() for alert in request.alerts]

        # Generate embeddings
        embeddings = embedder.embed_alerts_batch(alerts)

        # Extract alert IDs
        alert_ids = [alert.id for alert in request.alerts]

        return EmbedResponse(
            embeddings=embeddings.tolist(),
            alert_ids=alert_ids,
            num_alerts=len(alerts),
        )

    except Exception as e:
        logger.error("Failed to embed alerts", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to embed alerts: {str(e)}")


@router.post("/compute", response_model=SimilarityResponse)
async def compute_similarity(request: SimilarityRequest):
    """
    Compute pairwise similarity matrix for alert embeddings.

    Supports:
    - Cosine similarity (default, 0-1 range)
    - L2 distance (Euclidean)
    - Manhattan distance
    """
    try:
        import numpy as np

        similarity_calc = get_similarity_calculator()

        embeddings = np.array(request.embeddings)

        # Compute pairwise similarity
        similarity_matrix = similarity_calc.compute_pairwise_similarity(
            embeddings,
            metric=request.metric,
        )

        # Compute statistics
        statistics = similarity_calc.compute_similarity_statistics(embeddings)

        return SimilarityResponse(
            similarity_matrix=similarity_matrix.tolist(),
            statistics=statistics,
        )

    except Exception as e:
        logger.error("Failed to compute similarity", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to compute similarity: {str(e)}")


@router.post("/cluster", response_model=ClusterResponse)
async def cluster_alerts(request: ClusterRequest):
    """
    Cluster similar alerts using HDBSCAN.

    Returns:
    - Cluster labels for each alert (-1 = noise)
    - Cluster leaders (representative alerts)
    - Cluster summaries
    """
    try:
        import numpy as np

        clusterer = AlertClusterer(min_cluster_size=request.min_cluster_size)

        embeddings = np.array(request.embeddings)

        # Cluster alerts
        cluster_labels, cluster_info = clusterer.cluster_alerts(embeddings)

        # Select cluster leaders
        cluster_leaders = clusterer.select_cluster_leaders(
            embeddings,
            cluster_labels,
            alert_timestamps=request.alert_timestamps,
        )

        # Get cluster summaries
        cluster_summaries = clusterer.get_cluster_summary(
            cluster_labels,
            cluster_leaders,
            alert_ids=request.alert_ids,
        )

        return ClusterResponse(
            cluster_labels=cluster_labels.tolist(),
            cluster_info=cluster_info,
            cluster_leaders={k: int(v) for k, v in cluster_leaders.items()},
            cluster_summaries=cluster_summaries,
        )

    except Exception as e:
        logger.error("Failed to cluster alerts", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to cluster alerts: {str(e)}")


@router.post("/duplicates", response_model=DuplicateResponse)
async def detect_duplicates(request: DuplicateRequest):
    """
    Detect exact and near-duplicate alerts.

    Criteria:
    - Exact duplicates: Same hash (title + agent + techniques + IOCs) within 1 hour
    - Near-duplicates: High similarity (>0.95) + same agent + within 1 hour
    """
    try:
        import numpy as np

        embedder = get_embedder()
        similarity_calc = get_similarity_calculator()
        duplicate_detector = get_duplicate_detector()

        # Convert alerts to dicts
        alerts = [alert.model_dump() for alert in request.alerts]

        # Generate embeddings if not provided
        if request.embeddings:
            embeddings = np.array(request.embeddings)
        else:
            embeddings = embedder.embed_alerts_batch(alerts)

        # Compute alert hashes
        alert_hashes = [embedder.compute_alert_hash(alert) for alert in alerts]

        # Extract metadata
        alert_timestamps = [alert.get("inserted_at", "") for alert in alerts]
        agent_ids = [alert.get("agent_id", "") for alert in alerts]

        # Find exact duplicates
        exact_duplicates = duplicate_detector.find_exact_duplicates(
            alert_hashes,
            alert_timestamps,
        )

        # Compute similarity matrix for near-duplicates
        similarity_matrix = similarity_calc.compute_pairwise_similarity(embeddings, metric="cosine")

        # Find near-duplicates
        near_duplicates = duplicate_detector.find_near_duplicates(
            similarity_matrix,
            alert_timestamps,
            agent_ids,
        )

        # Mark alerts
        marked_alerts = duplicate_detector.mark_duplicates(
            alerts,
            exact_duplicates,
            near_duplicates,
        )

        # Get statistics
        statistics = duplicate_detector.get_duplicate_statistics(
            exact_duplicates,
            near_duplicates,
            len(alerts),
        )

        return DuplicateResponse(
            exact_duplicates={str(k): v for k, v in exact_duplicates.items()},
            near_duplicates={str(k): v for k, v in near_duplicates.items()},
            statistics=statistics,
            marked_alerts=marked_alerts,
        )

    except Exception as e:
        logger.error("Failed to detect duplicates", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to detect duplicates: {str(e)}")


@router.post("/find-similar", response_model=FindSimilarResponse)
async def find_similar_alerts(request: FindSimilarRequest):
    """
    Find similar alerts to a query alert.

    Returns top-K most similar alerts above threshold.
    """
    try:
        import numpy as np

        embedder = get_embedder()
        similarity_calc = get_similarity_calculator()

        # Convert to dicts
        query_alert = request.query_alert.model_dump()
        candidate_alerts = [alert.model_dump() for alert in request.candidate_alerts]

        # Generate embeddings
        query_embedding = embedder.embed_alert(query_alert)
        candidate_embeddings = embedder.embed_alerts_batch(candidate_alerts)

        # Find similar alerts
        similar_indices_scores = similarity_calc.find_similar_alerts(
            query_embedding,
            candidate_embeddings,
            top_k=request.top_k,
            threshold=request.threshold,
        )

        # Build response
        similar_alerts = [
            {
                "alert_id": request.candidate_alerts[idx].id,
                "alert": candidate_alerts[idx],
                "similarity": float(score),
                "index": idx,
            }
            for idx, score in similar_indices_scores
        ]

        return FindSimilarResponse(
            similar_alerts=similar_alerts,
            query_embedding=query_embedding.tolist(),
        )

    except Exception as e:
        logger.error("Failed to find similar alerts", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to find similar alerts: {str(e)}")


@router.post("/visualization", response_model=VisualizationResponse)
async def generate_visualization(request: VisualizationRequest):
    """
    Generate 2D visualization coordinates for alerts.

    Uses t-SNE or UMAP to project high-dimensional embeddings to 2D.
    """
    try:
        import numpy as np

        clusterer = get_clusterer()

        embeddings = np.array(request.embeddings)

        # Project to 2D
        coordinates = clusterer.project_2d(
            embeddings,
            method=request.method,
        )

        return VisualizationResponse(
            coordinates=coordinates.tolist(),
            alert_ids=request.alert_ids,
            cluster_labels=request.cluster_labels,
        )

    except Exception as e:
        logger.error("Failed to generate visualization", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to generate visualization: {str(e)}")
