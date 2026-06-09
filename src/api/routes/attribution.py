"""
Attribution API Routes

FastAPI routes for threat actor attribution service.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ...attribution.feature_extractor import AttributionFeatureExtractor
from ...attribution.ttp_embedder import TTPEmbedder
from ...attribution.classifier import AttributionClassifier
from ...attribution.explainer import AttributionExplainer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/attribution", tags=["attribution"])

# Global model instances (loaded once at startup)
feature_extractor: Optional[AttributionFeatureExtractor] = None
ttp_embedder: Optional[TTPEmbedder] = None
classifier: Optional[AttributionClassifier] = None
explainer: Optional[AttributionExplainer] = None


# Request/Response Models

class AlertFeatures(BaseModel):
    """Alert features for attribution"""
    ttps: List[str] = Field(default_factory=list)
    mitre_techniques: List[str] = Field(default_factory=list)
    tools: List[str] = Field(default_factory=list)
    process_name: Optional[str] = None
    command_line: Optional[str] = None
    target_industry: Optional[str] = None
    target_region: Optional[str] = None
    organization_size: int = 1
    timestamp: Optional[str] = None
    src_ip: Optional[str] = None
    dst_ip: Optional[str] = None
    domain: Optional[str] = None
    file_path: Optional[str] = None
    file_hash: Optional[str] = None
    file_size: int = 0
    entropy: float = 0.0
    is_signed: bool = False
    signature_valid: bool = False
    registry_key: Optional[str] = None
    kill_chain_stage: Optional[str] = None
    protocol: Optional[str] = None
    bytes_sent: int = 0
    bytes_received: int = 0
    beaconing: bool = False
    malware_family: Optional[str] = None
    metadata: Dict = Field(default_factory=dict)


class AttributionRequest(BaseModel):
    """Attribution analysis request"""
    features: AlertFeatures
    type: str = "alert"  # alert or campaign
    top_k: int = 3


class CampaignFeatures(BaseModel):
    """Campaign features for attribution"""
    ttps: List[str] = Field(default_factory=list)
    tools: List[str] = Field(default_factory=list)
    target_industries: List[str] = Field(default_factory=list)
    target_regions: List[str] = Field(default_factory=list)
    malware_families: List[str] = Field(default_factory=list)
    infrastructure: Dict = Field(default_factory=dict)
    behavior_patterns: Dict = Field(default_factory=dict)
    c2_protocols: List[str] = Field(default_factory=list)
    alert_count: int = 0


class AttributionResponse(BaseModel):
    """Attribution analysis response"""
    primary_attribution: Dict
    alternative_attributions: List[Dict]
    processing_time_ms: float


class FeedbackRequest(BaseModel):
    """Analyst feedback on attribution"""
    alert_id: str
    attribution_id: str
    feedback: Dict


class FeedbackResponse(BaseModel):
    """Feedback submission response"""
    success: bool
    message: str


# Initialization

def load_models(model_path: str = "models/attribution"):
    """Load attribution models at startup"""
    global feature_extractor, ttp_embedder, classifier, explainer

    try:
        model_dir = Path(model_path)

        if not model_dir.exists():
            logger.warning(f"Model directory {model_path} not found, using untrained models")

            # Initialize with defaults
            feature_extractor = AttributionFeatureExtractor()
            ttp_embedder = TTPEmbedder()
            classifier = AttributionClassifier(
                feature_dim=feature_extractor.get_total_feature_count()
            )
            explainer = AttributionExplainer(
                classifier=classifier,
                feature_names=feature_extractor.get_feature_names()
            )

            return

        logger.info(f"Loading attribution models from {model_path}")

        # Load components
        feature_extractor = AttributionFeatureExtractor()
        ttp_embedder = TTPEmbedder()

        # Load trained classifier
        classifier = AttributionClassifier(
            feature_dim=feature_extractor.get_total_feature_count()
        )
        classifier.load(str(model_dir))

        # Initialize explainer
        explainer = AttributionExplainer(
            classifier=classifier,
            feature_names=feature_extractor.get_feature_names()
        )

        logger.info("Attribution models loaded successfully")

    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise


# Routes

@router.on_event("startup")
async def startup_event():
    """Load models on startup"""
    load_models()


@router.post("/analyze", response_model=AttributionResponse)
async def analyze_attribution(request: AttributionRequest):
    """
    Analyze alert or campaign for threat actor attribution

    Returns primary attribution with confidence and alternatives.
    """
    if not classifier or not classifier.is_trained:
        raise HTTPException(
            status_code=503,
            detail="Attribution model not trained"
        )

    try:
        start_time = datetime.now()

        # Extract features
        features_dict = feature_extractor.extract_features(
            request.features.dict(),
            campaign_context=None  # TODO: Add campaign context
        )

        # Flatten features
        features_flat = np.concatenate([
            features_dict["ttp"],
            features_dict["tool"],
            features_dict["malware"],
            features_dict["target"],
            features_dict["timing"],
            features_dict["infrastructure"],
            features_dict["behavior"],
            features_dict["artifact"],
            features_dict["communication"],
        ])

        # Predict
        predictions = classifier.predict(
            features_flat.reshape(1, -1),
            top_k=request.top_k,
            confidence_threshold=0.05
        )[0]

        if not predictions:
            raise HTTPException(
                status_code=200,
                detail="No confident attribution found"
            )

        # Get explanation for primary
        primary = predictions[0]
        explanation = explainer.explain_prediction(
            features_flat,
            primary,
            top_k_features=10
        )

        # Format response
        primary_attribution = {
            "threat_actor": primary[0],
            "confidence": float(primary[1]),
            "explanation": explanation["explanation"],
            "feature_contributions": explanation["feature_contributions"]
        }

        alternative_attributions = [
            {
                "threat_actor": actor,
                "confidence": float(conf)
            }
            for actor, conf in predictions[1:]
        ]

        processing_time = (datetime.now() - start_time).total_seconds() * 1000

        return AttributionResponse(
            primary_attribution=primary_attribution,
            alternative_attributions=alternative_attributions,
            processing_time_ms=processing_time
        )

    except Exception as e:
        logger.error(f"Attribution analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(request: FeedbackRequest):
    """
    Submit analyst feedback on attribution

    Used for continuous learning and model improvement.
    """
    try:
        # Store feedback for later model retraining
        feedback_data = {
            "alert_id": request.alert_id,
            "attribution_id": request.attribution_id,
            "feedback": request.feedback,
            "timestamp": datetime.utcnow().isoformat()
        }

        # Save to feedback database/file
        feedback_dir = Path("data/feedback")
        feedback_dir.mkdir(parents=True, exist_ok=True)

        feedback_file = feedback_dir / f"{request.attribution_id}.json"
        with open(feedback_file, "w") as f:
            import json
            json.dump(feedback_data, f, indent=2)

        logger.info(f"Feedback received for attribution {request.attribution_id}")

        return FeedbackResponse(
            success=True,
            message="Feedback recorded successfully"
        )

    except Exception as e:
        logger.error(f"Failed to process feedback: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/info")
async def get_model_info():
    """Get information about loaded attribution models"""
    if not classifier:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded"
        )

    try:
        info = {
            "classifier": classifier.get_model_info(),
            "feature_count": feature_extractor.get_total_feature_count(),
            "ttp_embedding_dim": ttp_embedder.get_embedding_dimension(),
            "threat_actors": len(classifier.THREAT_ACTORS),
            "is_trained": classifier.is_trained
        }

        return info

    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/models/reload")
async def reload_models(model_path: str = "models/attribution"):
    """Reload attribution models from disk"""
    try:
        load_models(model_path)

        return {
            "success": True,
            "message": "Models reloaded successfully"
        }

    except Exception as e:
        logger.error(f"Failed to reload models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/actors")
async def list_threat_actors():
    """List all known threat actors"""
    if not classifier:
        raise HTTPException(status_code=503, detail="Models not loaded")

    return {
        "threat_actors": classifier.THREAT_ACTORS,
        "count": len(classifier.THREAT_ACTORS)
    }


@router.get("/actors/{actor_name}/profile")
async def get_actor_profile(actor_name: str):
    """Get threat actor profile information"""
    if actor_name not in classifier.THREAT_ACTORS:
        raise HTTPException(
            status_code=404,
            detail=f"Threat actor '{actor_name}' not found"
        )

    # Return profile (would load from database in production)
    profile = {
        "name": actor_name,
        "aliases": [],
        "description": f"Threat actor profile for {actor_name}",
        "attribution_count": 0,
        "avg_confidence": 0.0,
        "common_ttps": [],
        "common_tools": [],
        "target_sectors": [],
        "target_regions": []
    }

    return profile


@router.get("/stats")
async def get_attribution_stats():
    """Get attribution service statistics"""
    # Would load from database in production
    stats = {
        "total_attributions": 0,
        "attributions_today": 0,
        "top_actors": [],
        "avg_confidence": 0.0,
        "feedback_count": 0
    }

    return stats


@router.post("/ttp/embed")
async def embed_ttps(ttps: List[str]):
    """
    Get embeddings for MITRE ATT&CK techniques

    Returns 768-dimensional semantic embeddings.
    """
    if not ttp_embedder:
        raise HTTPException(status_code=503, detail="TTP embedder not loaded")

    try:
        embeddings = ttp_embedder.embed_techniques(ttps)

        return {
            "ttps": ttps,
            "embeddings": embeddings.tolist(),
            "dimension": embeddings.shape[1]
        }

    except Exception as e:
        logger.error(f"TTP embedding failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ttp/similar")
async def find_similar_ttps(technique_id: str, top_k: int = 5):
    """Find similar MITRE ATT&CK techniques"""
    if not ttp_embedder:
        raise HTTPException(status_code=503, detail="TTP embedder not loaded")

    try:
        similar = ttp_embedder.find_similar_techniques(technique_id, top_k=top_k)

        return {
            "query": technique_id,
            "similar": [
                {"technique": tid, "similarity": float(sim)}
                for tid, sim in similar
            ]
        }

    except Exception as e:
        logger.error(f"Similar TTP search failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": classifier is not None,
        "models_trained": classifier.is_trained if classifier else False
    }
