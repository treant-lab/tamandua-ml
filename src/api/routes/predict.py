"""
Prediction endpoints for Malware-SMELL and ensemble analysis.
"""

import hashlib
import time
from typing import List

import structlog
from fastapi import APIRouter, Depends, HTTPException
from prometheus_client import Counter, Histogram

from src.api.schemas import (
    PredictionRequest,
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    SimilarSample,
    TransformerPredictionResponse,
    EnsemblePredictRequest,
    EnsemblePredictResponse,
    EnsemblePrediction,
    EnsembleBatchPredictRequest,
    EnsembleBatchPredictResponse,
    ModelPrediction,
    ModelsStatusResponse,
)
from src.api.auth import verify_api_key
from src.models.malware_smell import MalwareSMELLModel
from src.models.ensemble import EnsemblePredictor

logger = structlog.get_logger()
router = APIRouter()

# Prometheus metrics
PREDICTION_COUNTER = Counter(
    "tamandua_predictions_total",
    "Total number of predictions",
    ["result", "file_type"],
)
PREDICTION_LATENCY = Histogram(
    "tamandua_prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
TRANSFORMER_PREDICTION_COUNTER = Counter(
    "tamandua_transformer_predictions_total",
    "Total number of ByteTransformer predictions",
    ["result"],
)
TRANSFORMER_PREDICTION_LATENCY = Histogram(
    "tamandua_transformer_prediction_latency_seconds",
    "ByteTransformer prediction latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
ENSEMBLE_PREDICTION_COUNTER = Counter(
    "tamandua_ensemble_predictions_total",
    "Total number of ensemble predictions",
    ["result", "strategy"],
)
ENSEMBLE_PREDICTION_LATENCY = Histogram(
    "tamandua_ensemble_prediction_latency_seconds",
    "Ensemble prediction latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)


async def get_model():
    """Dependency to get the SMELL model instance."""
    from src.api.server import get_model
    return get_model()


async def _get_ensemble():
    """Dependency to get the ensemble predictor instance."""
    from src.api.server import get_ensemble
    return get_ensemble()


# -----------------------------------------------------------------------
# Existing SMELL-only endpoints (unchanged, backward compatible)
# -----------------------------------------------------------------------


@router.post("/predict", response_model=PredictionResponse, dependencies=[Depends(verify_api_key)])
async def predict_single(
    request: PredictionRequest,
    model: MalwareSMELLModel = Depends(get_model),
) -> PredictionResponse:
    """
    Analyze a single binary sample using Malware-SMELL.

    Pipeline:
    1. Convert binary to 64x64 grayscale image
    2. Pass through VGG-19 encoder -> latent space
    3. Calculate S-vector from latent representation
    4. Compute distance to similarity/dissimilarity markers
    5. KNN classification in S-space

    Returns prediction with confidence score.
    """
    start_time = time.time()

    try:
        logger.info(
            "Processing prediction request",
            sha256=request.sha256[:16] + "...",
            file_type=request.file_type,
            content_size=len(request.binary_content),
        )

        # Get binary bytes
        binary_data = request.get_binary_bytes()

        # Run prediction
        result = model.predict(
            binary_data=binary_data,
            file_type=request.file_type,
            entropy=request.entropy,
        )

        processing_time = (time.time() - start_time) * 1000

        # Record metrics
        PREDICTION_COUNTER.labels(
            result=result["prediction"],
            file_type=request.file_type,
        ).inc()
        PREDICTION_LATENCY.observe(processing_time / 1000)

        response = PredictionResponse(
            sha256=request.sha256,
            prediction=result["prediction"],
            confidence=result["confidence"],
            malware_family=result.get("malware_family"),
            s_space_distance=result["s_space_distance"],
            similar_samples=[
                SimilarSample(**s) for s in result.get("similar_samples", [])
            ],
            processing_time_ms=processing_time,
            model_version=model.version,
        )

        logger.info(
            "Prediction completed",
            sha256=request.sha256[:16] + "...",
            prediction=response.prediction,
            confidence=round(response.confidence, 3),
            processing_time_ms=round(processing_time, 2),
        )

        return response

    except Exception as e:
        logger.error(
            "Prediction failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
        )
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/predict/batch", response_model=BatchPredictionResponse, dependencies=[Depends(verify_api_key)])
async def predict_batch(
    request: BatchPredictionRequest,
    model: MalwareSMELLModel = Depends(get_model),
) -> BatchPredictionResponse:
    """
    Batch prediction for multiple samples.

    More efficient for bulk analysis as it batches the neural network
    forward passes.
    """
    start_time = time.time()
    predictions: List[PredictionResponse] = []

    logger.info(
        "Processing batch prediction",
        batch_size=len(request.samples),
    )

    try:
        # Prepare batch data
        batch_data = [
            {
                "sha256": sample.sha256,
                "binary_data": sample.get_binary_bytes(),
                "file_type": sample.file_type,
                "entropy": sample.entropy,
            }
            for sample in request.samples
        ]

        # Run batch prediction
        results = model.predict_batch(batch_data)

        batch_end_time = time.time()

        # Build responses
        for sample, result in zip(request.samples, results):
            predictions.append(
                PredictionResponse(
                    sha256=sample.sha256,
                    prediction=result["prediction"],
                    confidence=result["confidence"],
                    malware_family=result.get("malware_family"),
                    s_space_distance=result["s_space_distance"],
                    similar_samples=[
                        SimilarSample(**s) for s in result.get("similar_samples", [])
                    ],
                    processing_time_ms=result.get("processing_time_ms", 0),
                    model_version=model.version,
                )
            )

            # Record metrics
            PREDICTION_COUNTER.labels(
                result=result["prediction"],
                file_type=sample.file_type,
            ).inc()

        total_time = (batch_end_time - start_time) * 1000

        logger.info(
            "Batch prediction completed",
            batch_size=len(predictions),
            total_time_ms=round(total_time, 2),
        )

        return BatchPredictionResponse(
            predictions=predictions,
            total_processing_time_ms=total_time,
        )

    except Exception as e:
        logger.error("Batch prediction failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


# -----------------------------------------------------------------------
# ByteTransformer-only endpoint
# -----------------------------------------------------------------------


@router.post("/predict/transformer", response_model=TransformerPredictionResponse, dependencies=[Depends(verify_api_key)])
async def predict_transformer(
    request: PredictionRequest,
) -> TransformerPredictionResponse:
    """
    Analyze a single binary sample using the ByteTransformer model only.

    Pipeline:
    1. Byte-level tokenization (sliding window for large files)
    2. Transformer encoder with relative positional encoding
    3. Classification head on [CLS] token
    4. Per-window score aggregation

    Returns prediction with confidence, per-window scores, and class probs.
    """
    from src.api.server import get_transformer_model

    start_time = time.time()

    transformer = get_transformer_model()
    if transformer is None:
        raise HTTPException(
            status_code=503,
            detail="ByteTransformer model not loaded",
        )

    try:
        logger.info(
            "Processing transformer prediction",
            sha256=request.sha256[:16] + "...",
            file_type=request.file_type,
            content_size=len(request.binary_content),
        )

        binary_data = request.get_binary_bytes()
        result = transformer.predict(binary_data)

        processing_time = (time.time() - start_time) * 1000

        # Record metrics
        TRANSFORMER_PREDICTION_COUNTER.labels(
            result=result["prediction"],
        ).inc()
        TRANSFORMER_PREDICTION_LATENCY.observe(processing_time / 1000)

        response = TransformerPredictionResponse(
            sha256=request.sha256,
            prediction=result["prediction"],
            confidence=result["confidence"],
            label=result.get("label", 0),
            class_probabilities=result.get("class_probabilities", []),
            per_window_scores=result.get("per_window_scores", []),
            processing_time_ms=processing_time,
            model_version=transformer.version,
        )

        logger.info(
            "Transformer prediction completed",
            sha256=request.sha256[:16] + "...",
            prediction=response.prediction,
            confidence=round(response.confidence, 3),
            windows=len(response.per_window_scores),
            processing_time_ms=round(processing_time, 2),
        )

        return response

    except Exception as e:
        logger.error(
            "Transformer prediction failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
        )
        raise HTTPException(
            status_code=500, detail=f"Transformer prediction failed: {str(e)}"
        )


# -----------------------------------------------------------------------
# Ensemble endpoints (new)
# -----------------------------------------------------------------------


@router.post("/predict/ensemble", response_model=EnsemblePredictResponse, dependencies=[Depends(verify_api_key)])
async def predict_ensemble(
    request: EnsemblePredictRequest,
    ensemble: EnsemblePredictor = Depends(_get_ensemble),
) -> EnsemblePredictResponse:
    """
    Ensemble prediction using all available models.

    Combines Malware-SMELL (VGG-19 CNN) and ByteTransformer predictions
    using the configured strategy (weighted_average, max_confidence,
    voting, stacking, or cascading).

    Falls back to single-model prediction if only one model is loaded.
    """
    try:
        logger.info(
            "Processing ensemble prediction",
            sha256=request.sha256[:16] + "...",
            file_type=request.file_type,
        )

        binary_data = request.get_binary_bytes()
        result = ensemble.predict(binary_data)

        # Record metrics
        ENSEMBLE_PREDICTION_COUNTER.labels(
            result=result.prediction,
            strategy=result.strategy,
        ).inc()
        ENSEMBLE_PREDICTION_LATENCY.observe(result.ensemble_latency_ms / 1000)

        # Convert internal results to response schema.
        model_predictions = [
            ModelPrediction(
                model_name=m.model_name,
                prediction=m.prediction,
                confidence=m.confidence,
                latency_ms=m.latency_ms,
                details=m.details,
            )
            for m in result.models
        ]

        response = EnsemblePredictResponse(
            ensemble=EnsemblePrediction(
                prediction=result.prediction,
                confidence=result.confidence,
                strategy=result.strategy,
                models=model_predictions,
                agreement=result.agreement,
                ensemble_latency_ms=result.ensemble_latency_ms,
            ),
            sample_sha256=request.sha256,
            file_size=len(binary_data),
        )

        logger.info(
            "Ensemble prediction completed",
            sha256=request.sha256[:16] + "...",
            prediction=result.prediction,
            confidence=round(result.confidence, 3),
            strategy=result.strategy,
            agreement=result.agreement,
            models_used=[m.model_name for m in result.models],
            latency_ms=round(result.ensemble_latency_ms, 2),
        )

        return response

    except Exception as e:
        logger.error(
            "Ensemble prediction failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
        )
        raise HTTPException(
            status_code=500, detail=f"Ensemble prediction failed: {str(e)}"
        )


@router.post("/predict/ensemble/batch", response_model=EnsembleBatchPredictResponse, dependencies=[Depends(verify_api_key)])
async def predict_ensemble_batch(
    request: EnsembleBatchPredictRequest,
    ensemble: EnsemblePredictor = Depends(_get_ensemble),
) -> EnsembleBatchPredictResponse:
    """
    Batch ensemble prediction for multiple samples.
    """
    start_time = time.time()

    logger.info(
        "Processing ensemble batch prediction",
        batch_size=len(request.samples),
    )

    try:
        responses: List[EnsemblePredictResponse] = []

        for sample in request.samples:
            binary_data = sample.get_binary_bytes()
            result = ensemble.predict(binary_data)

            model_predictions = [
                ModelPrediction(
                    model_name=m.model_name,
                    prediction=m.prediction,
                    confidence=m.confidence,
                    latency_ms=m.latency_ms,
                    details=m.details,
                )
                for m in result.models
            ]

            responses.append(
                EnsemblePredictResponse(
                    ensemble=EnsemblePrediction(
                        prediction=result.prediction,
                        confidence=result.confidence,
                        strategy=result.strategy,
                        models=model_predictions,
                        agreement=result.agreement,
                        ensemble_latency_ms=result.ensemble_latency_ms,
                    ),
                    sample_sha256=sample.sha256,
                    file_size=len(binary_data),
                )
            )

            # Record metrics
            ENSEMBLE_PREDICTION_COUNTER.labels(
                result=result.prediction,
                strategy=result.strategy,
            ).inc()

        total_time = (time.time() - start_time) * 1000

        logger.info(
            "Ensemble batch prediction completed",
            batch_size=len(responses),
            total_time_ms=round(total_time, 2),
        )

        return EnsembleBatchPredictResponse(
            predictions=responses,
            total_processing_time_ms=total_time,
        )

    except Exception as e:
        logger.error("Ensemble batch prediction failed", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Ensemble batch prediction failed: {str(e)}",
        )


@router.get("/predict/models", response_model=ModelsStatusResponse)
async def list_models() -> ModelsStatusResponse:
    """
    List available models and their status.

    Returns information about each loaded model and the ensemble configuration.
    """
    from src.api.server import _model, _transformer_model, _ensemble

    models_info = {
        "smell": {
            "loaded": _model is not None,
            "type": "CNN/VGG-19",
            "description": "Malware-SMELL zero-shot learning model",
            "version": _model.version if _model else None,
            "training_samples": _model.training_samples if _model else 0,
            "device": str(_model.device) if _model else None,
        },
        "transformer": {
            "loaded": _transformer_model is not None,
            "type": "ByteTransformer",
            "description": "Byte-level transformer for raw binary analysis",
            "version": _transformer_model.version if _transformer_model else None,
            "device": str(_transformer_model.device) if _transformer_model else None,
        },
    }

    ensemble_info = {
        "strategy": _ensemble.strategy if _ensemble else None,
        "weights": _ensemble.weights if _ensemble else None,
        "available_models": _ensemble.available_models if _ensemble else [],
        "model_count": _ensemble.model_count if _ensemble else 0,
    }

    return ModelsStatusResponse(
        models=models_info,
        ensemble=ensemble_info,
    )
