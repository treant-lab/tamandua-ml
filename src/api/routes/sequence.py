"""
FastAPI routes for sequence-based behavioral detection.

Endpoints:
- POST /sequence/predict - Predict on a single event sequence
- POST /sequence/predict/batch - Predict on batch of sequences
- GET /sequence/models - List available sequence models
- GET /sequence/attention - Get attention weights for sequence
"""

import time
from typing import List, Dict, Any, Optional
from pathlib import Path

import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

try:
    import structlog
    logger = structlog.get_logger()
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from src.models.sequence import (
    SequenceEncoder,
    LSTMSequenceClassifier,
    TransformerSequenceClassifier,
)

router = APIRouter(prefix="/sequence", tags=["Sequence Detection"])


# ============================================================================
# Global model registry
# ============================================================================

_sequence_models: Dict[str, Any] = {}
_sequence_encoder: Optional[SequenceEncoder] = None


def load_sequence_models(models_dir: str = "models/sequence"):
    """
    Load trained sequence models from disk.

    Called during application startup.
    """
    global _sequence_models, _sequence_encoder

    models_path = Path(models_dir)
    if not models_path.exists():
        logger.warning("Sequence models directory not found", path=str(models_path))
        return

    # Create encoder
    _sequence_encoder = SequenceEncoder(max_sequence_length=50, feature_dim=60)

    # Load LSTM model
    lstm_path = models_path / "lstm_best.pt"
    if lstm_path.exists():
        try:
            checkpoint = torch.load(lstm_path, map_location="cpu")
            lstm_model = LSTMSequenceClassifier(
                input_dim=60,
                hidden_dim=128,
                num_layers=2,
                dropout=0.3,
                bidirectional=True,
                use_attention=True,
            )
            lstm_model.load_state_dict(checkpoint["model_state_dict"])
            lstm_model.eval()

            _sequence_models["lstm"] = {
                "model": lstm_model,
                "config": checkpoint.get("config", {}),
                "val_f1": checkpoint.get("val_f1", 0.0),
                "epoch": checkpoint.get("epoch", 0),
            }

            logger.info(
                "Loaded LSTM sequence model",
                path=str(lstm_path),
                val_f1=checkpoint.get("val_f1", 0.0),
            )
        except Exception as e:
            logger.error("Failed to load LSTM model", error=str(e))

    # Load Transformer model
    transformer_path = models_path / "transformer_best.pt"
    if transformer_path.exists():
        try:
            checkpoint = torch.load(transformer_path, map_location="cpu")
            transformer_model = TransformerSequenceClassifier(
                input_dim=60,
                d_model=256,
                nhead=8,
                num_layers=4,
                dim_feedforward=512,
                dropout=0.1,
                max_seq_len=50,
            )
            transformer_model.load_state_dict(checkpoint["model_state_dict"])
            transformer_model.eval()

            _sequence_models["transformer"] = {
                "model": transformer_model,
                "config": checkpoint.get("config", {}),
                "val_f1": checkpoint.get("val_f1", 0.0),
                "epoch": checkpoint.get("epoch", 0),
            }

            logger.info(
                "Loaded Transformer sequence model",
                path=str(transformer_path),
                val_f1=checkpoint.get("val_f1", 0.0),
            )
        except Exception as e:
            logger.error("Failed to load Transformer model", error=str(e))

    if not _sequence_models:
        logger.warning("No sequence models loaded")


# ============================================================================
# Schemas
# ============================================================================


class SequencePredictRequest(BaseModel):
    """Request schema for sequence prediction."""

    events: List[Dict[str, Any]] = Field(
        ...,
        description="List of telemetry events (10-50 events)",
        min_length=1,
        max_length=100,
    )
    model: str = Field(
        default="transformer",
        description="Model to use: 'lstm' or 'transformer'",
    )
    return_attention: bool = Field(
        default=False,
        description="Return attention weights for visualization",
    )


class SequencePredictResponse(BaseModel):
    """Response schema for sequence prediction."""

    prediction: str = Field(..., description="'benign' or 'malicious'")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    probabilities: Dict[str, float] = Field(
        ..., description="{'benign': 0.x, 'malicious': 0.x}"
    )
    sequence_length: int = Field(..., description="Number of events in sequence")
    model_used: str = Field(..., description="Model used for prediction")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    attention_weights: Optional[List[float]] = Field(
        default=None, description="Attention weights per event (if requested)"
    )


class BatchSequencePredictRequest(BaseModel):
    """Request schema for batch sequence prediction."""

    sequences: List[List[Dict[str, Any]]] = Field(
        ...,
        description="List of event sequences",
        min_length=1,
        max_length=100,
    )
    model: str = Field(
        default="transformer",
        description="Model to use: 'lstm' or 'transformer'",
    )


class BatchSequencePredictResponse(BaseModel):
    """Response schema for batch prediction."""

    predictions: List[SequencePredictResponse]
    total_processing_time_ms: float


class ModelInfo(BaseModel):
    """Information about a loaded sequence model."""

    name: str
    type: str
    val_f1: float
    epoch: int
    num_parameters: int
    available: bool


class ModelsListResponse(BaseModel):
    """Response schema for listing models."""

    models: List[ModelInfo]
    encoder_loaded: bool


class AttentionRequest(BaseModel):
    """Request schema for attention visualization."""

    events: List[Dict[str, Any]] = Field(..., min_length=1, max_length=100)
    model: str = Field(default="transformer")


class AttentionResponse(BaseModel):
    """Response schema for attention weights."""

    attention_weights: List[float]
    event_types: List[str]
    timestamps: List[int]
    top_events: List[Dict[str, Any]] = Field(
        ..., description="Top 5 most attended events"
    )


# ============================================================================
# Endpoints
# ============================================================================


@router.post("/predict", response_model=SequencePredictResponse)
async def predict_sequence(request: SequencePredictRequest):
    """
    Predict whether an event sequence is benign or malicious.

    Uses LSTM or Transformer model to analyze behavioral patterns.
    """
    if not _sequence_models:
        raise HTTPException(
            status_code=501,
            detail=(
                "Sequence heads UNTRAINED / not shipped. No lstm_best.pt or "
                "transformer_best.pt checkpoints are present, so the behavioral "
                "sequence path is not implemented in this deployment. The "
                "production ensemble runs smell + transformer only."
            ),
        )

    if _sequence_encoder is None:
        raise HTTPException(
            status_code=503,
            detail="Sequence encoder not initialized. Run training first.",
        )

    if request.model not in _sequence_models:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' not available. Available: {list(_sequence_models.keys())}",
        )

    start_time = time.time()

    try:
        # Encode sequence
        features, mask, _ = _sequence_encoder.encode_sequence(request.events, label=None)

        # Get model
        model_info = _sequence_models[request.model]
        model = model_info["model"]

        # Predict
        with torch.no_grad():
            if request.return_attention:
                output = model.forward(
                    features.unsqueeze(0),
                    mask.unsqueeze(0),
                    return_attention=True,
                )
                attention = output.get("attention_weights")
                attention_list = (
                    attention[0].cpu().tolist() if attention is not None else None
                )
            else:
                prediction, confidence, probs = model.predict(features, mask)
                attention_list = None

            if request.return_attention:
                prediction = output["prediction"][0].item()
                confidence = output["confidence"][0].item()
                probs = output["probabilities"][0]

        processing_time = (time.time() - start_time) * 1000

        return SequencePredictResponse(
            prediction="malicious" if prediction == 1 else "benign",
            confidence=confidence,
            probabilities={
                "benign": probs[0].item(),
                "malicious": probs[1].item(),
            },
            sequence_length=len(request.events),
            model_used=request.model,
            processing_time_ms=processing_time,
            attention_weights=attention_list,
        )

    except Exception as e:
        logger.error("Sequence prediction failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/predict/batch", response_model=BatchSequencePredictResponse)
async def predict_batch(request: BatchSequencePredictRequest):
    """
    Predict on a batch of sequences.

    More efficient than calling /predict multiple times.
    """
    if not _sequence_models:
        raise HTTPException(
            status_code=501,
            detail=(
                "Sequence heads UNTRAINED / not shipped. No lstm_best.pt or "
                "transformer_best.pt checkpoints are present. The production "
                "ensemble runs smell + transformer only."
            ),
        )

    if _sequence_encoder is None:
        raise HTTPException(status_code=503, detail="Sequence encoder not initialized")

    if request.model not in _sequence_models:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' not available",
        )

    start_time = time.time()

    try:
        model_info = _sequence_models[request.model]
        model = model_info["model"]

        predictions = []

        for events in request.sequences:
            # Encode
            features, mask, _ = _sequence_encoder.encode_sequence(events, label=None)

            # Predict
            with torch.no_grad():
                prediction, confidence, probs = model.predict(features, mask)

            predictions.append(
                SequencePredictResponse(
                    prediction="malicious" if prediction == 1 else "benign",
                    confidence=confidence,
                    probabilities={
                        "benign": probs[0].item(),
                        "malicious": probs[1].item(),
                    },
                    sequence_length=len(events),
                    model_used=request.model,
                    processing_time_ms=0.0,  # Set later
                )
            )

        total_time = (time.time() - start_time) * 1000

        return BatchSequencePredictResponse(
            predictions=predictions,
            total_processing_time_ms=total_time,
        )

    except Exception as e:
        logger.error("Batch prediction failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models", response_model=ModelsListResponse)
async def list_models():
    """List available sequence models and their metadata."""
    models = []

    for name, info in _sequence_models.items():
        model = info["model"]
        models.append(
            ModelInfo(
                name=name,
                type=name,  # lstm or transformer
                val_f1=info.get("val_f1", 0.0),
                epoch=info.get("epoch", 0),
                num_parameters=model.count_parameters(),
                available=True,
            )
        )

    return ModelsListResponse(
        models=models,
        encoder_loaded=_sequence_encoder is not None,
    )


@router.post("/attention", response_model=AttentionResponse)
async def get_attention(request: AttentionRequest):
    """
    Get attention weights for a sequence (for visualization).

    Shows which events the model focuses on when making predictions.
    """
    if not _sequence_models:
        raise HTTPException(
            status_code=501,
            detail=(
                "Sequence heads UNTRAINED / not shipped. No lstm_best.pt or "
                "transformer_best.pt checkpoints are present. The production "
                "ensemble runs smell + transformer only."
            ),
        )

    if _sequence_encoder is None:
        raise HTTPException(status_code=503, detail="Encoder not initialized")

    if request.model not in _sequence_models:
        raise HTTPException(status_code=400, detail=f"Model '{request.model}' not available")

    model_info = _sequence_models[request.model]
    model = model_info["model"]

    # Encode
    features, mask, _ = _sequence_encoder.encode_sequence(request.events, label=None)

    # Get attention weights
    with torch.no_grad():
        attn_weights = model.get_attention_weights(
            features.unsqueeze(0),
            mask.unsqueeze(0),
        )

    if attn_weights is None:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{request.model}' does not support attention visualization",
        )

    weights_list = attn_weights.cpu().tolist()

    # Extract event types and timestamps
    event_types = [e.get("event_type", "unknown") for e in request.events]
    timestamps = [e.get("timestamp", 0) for e in request.events]

    # Get top 5 most attended events
    valid_len = len(request.events)
    valid_weights = weights_list[:valid_len]

    sorted_indices = sorted(
        range(valid_len),
        key=lambda i: valid_weights[i],
        reverse=True,
    )[:5]

    top_events = [
        {
            "index": idx,
            "event_type": event_types[idx],
            "timestamp": timestamps[idx],
            "attention_weight": valid_weights[idx],
            "event": request.events[idx],
        }
        for idx in sorted_indices
    ]

    return AttentionResponse(
        attention_weights=weights_list,
        event_types=event_types,
        timestamps=timestamps,
        top_events=top_events,
    )
