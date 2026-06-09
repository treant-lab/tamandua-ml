"""
Anomaly detection endpoints for unsupervised malware detection.

Provides endpoints for anomaly-based detection using Isolation Forest,
VAE, and One-Class SVM models trained on benign-only data.
"""

import time
from typing import Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException
from prometheus_client import Counter, Histogram

from src.api.schemas import (
    PredictionRequest,
    EnsemblePredictRequest,
)
from src.api.auth import verify_api_key
from src.preprocessing.binary_to_image import binary_to_image

logger = structlog.get_logger()
router = APIRouter()

# Prometheus metrics
ANOMALY_PREDICTION_COUNTER = Counter(
    "tamandua_anomaly_predictions_total",
    "Total number of anomaly predictions",
    ["result", "model"],
)
ANOMALY_PREDICTION_LATENCY = Histogram(
    "tamandua_anomaly_prediction_latency_seconds",
    "Anomaly prediction latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)


# Global anomaly detector instances (loaded on startup)
_anomaly_ensemble: Optional["AnomalyEnsemble"] = None
_isolation_forest: Optional["IsolationForestDetector"] = None
_vae: Optional["VAEDetector"] = None
_svm: Optional["OneClassSVMDetector"] = None


def get_anomaly_ensemble():
    """Dependency to get anomaly ensemble."""
    if _anomaly_ensemble is None:
        raise HTTPException(
            status_code=503,
            detail="Anomaly ensemble not loaded",
        )
    return _anomaly_ensemble


def get_isolation_forest():
    """Dependency to get Isolation Forest detector."""
    if _isolation_forest is None:
        raise HTTPException(
            status_code=503,
            detail="Isolation Forest detector not loaded",
        )
    return _isolation_forest


def get_vae():
    """Dependency to get VAE detector."""
    if _vae is None:
        raise HTTPException(
            status_code=503,
            detail="VAE detector not loaded",
        )
    return _vae


def get_svm():
    """Dependency to get SVM detector."""
    if _svm is None:
        raise HTTPException(
            status_code=503,
            detail="One-Class SVM detector not loaded",
        )
    return _svm


@router.post(
    "/api/v1/ml/anomaly",
    dependencies=[Depends(verify_api_key)],
)
async def predict_anomaly_ensemble(
    request: EnsemblePredictRequest,
    ensemble=Depends(get_anomaly_ensemble),
):
    """
    Ensemble anomaly detection using IF + VAE + SVM.

    Trained only on benign samples, detects malware as anomalies.
    Returns combined anomaly score and individual model scores.

    Pipeline:
    1. Convert binary to 64x64 grayscale image
    2. Extract flattened features (4096-dim vector)
    3. Run through all three models:
       - Isolation Forest: Tree-based anomaly detection
       - VAE: Reconstruction error + KL divergence
       - One-Class SVM: Boundary-based detection
    4. Weighted voting to produce final anomaly score
    """
    try:
        logger.info(
            "Processing anomaly ensemble prediction",
            sha256=request.sha256[:16] + "...",
        )

        # Get binary data and convert to image
        binary_data = request.get_binary_bytes()
        image = binary_to_image(binary_data, size=64)
        features = image.reshape(-1)  # Flatten to 4096-dim vector

        # Run ensemble prediction
        result = ensemble.predict(features=features, image=image)

        # Record metrics
        ANOMALY_PREDICTION_COUNTER.labels(
            result=result["prediction"],
            model="ensemble",
        ).inc()
        ANOMALY_PREDICTION_LATENCY.observe(result["latency_ms"] / 1000)

        logger.info(
            "Anomaly ensemble prediction completed",
            sha256=request.sha256[:16] + "...",
            prediction=result["prediction"],
            ensemble_score=round(result["ensemble_anomaly_score"], 3),
            agreement=result["agreement"],
            latency_ms=round(result["latency_ms"], 2),
        )

        return {
            "sha256": request.sha256,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "ensemble_anomaly_score": result["ensemble_anomaly_score"],
            "agreement": result["agreement"],
            "individual_scores": result["individual_scores"],
            "individual_results": result["individual_results"],
            "latency_ms": result["latency_ms"],
            "model_type": "anomaly_ensemble",
            "file_size": len(binary_data),
        }

    except Exception as e:
        logger.error(
            "Anomaly ensemble prediction failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Anomaly ensemble prediction failed: {str(e)}",
        )


@router.post(
    "/api/v1/ml/anomaly/isolation-forest",
    dependencies=[Depends(verify_api_key)],
)
async def predict_isolation_forest(
    request: PredictionRequest,
    detector=Depends(get_isolation_forest),
):
    """
    Isolation Forest anomaly detection.

    Fast tree-based anomaly detection with feature importance.
    """
    try:
        logger.info(
            "Processing Isolation Forest prediction",
            sha256=request.sha256[:16] + "...",
        )

        # Get binary data and convert to features
        binary_data = request.get_binary_bytes()
        image = binary_to_image(binary_data, size=64)
        features = image.reshape(-1)

        # Run prediction
        result = detector.predict(features)

        # Record metrics
        ANOMALY_PREDICTION_COUNTER.labels(
            result=result["prediction"],
            model="isolation_forest",
        ).inc()
        ANOMALY_PREDICTION_LATENCY.observe(result["latency_ms"] / 1000)

        logger.info(
            "Isolation Forest prediction completed",
            sha256=request.sha256[:16] + "...",
            prediction=result["prediction"],
            anomaly_score=round(result["anomaly_score"], 3),
            latency_ms=round(result["latency_ms"], 2),
        )

        return {
            "sha256": request.sha256,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "anomaly_score": result["anomaly_score"],
            "is_anomaly": result["is_anomaly"],
            "decision_score": result["decision_score"],
            "latency_ms": result["latency_ms"],
            "model_type": "isolation_forest",
        }

    except Exception as e:
        logger.error(
            "Isolation Forest prediction failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Isolation Forest prediction failed: {str(e)}",
        )


@router.post(
    "/api/v1/ml/anomaly/vae",
    dependencies=[Depends(verify_api_key)],
)
async def predict_vae(
    request: PredictionRequest,
    detector=Depends(get_vae),
):
    """
    VAE anomaly detection.

    Uses reconstruction error and KL divergence as anomaly indicators.
    """
    try:
        logger.info(
            "Processing VAE prediction",
            sha256=request.sha256[:16] + "...",
        )

        # Get binary data and convert to image
        binary_data = request.get_binary_bytes()
        image = binary_to_image(binary_data, size=64)

        # Run prediction
        result = detector.predict(image)

        # Record metrics
        ANOMALY_PREDICTION_COUNTER.labels(
            result=result["prediction"],
            model="vae",
        ).inc()
        ANOMALY_PREDICTION_LATENCY.observe(result["latency_ms"] / 1000)

        logger.info(
            "VAE prediction completed",
            sha256=request.sha256[:16] + "...",
            prediction=result["prediction"],
            anomaly_score=round(result["anomaly_score"], 3),
            recon_loss=round(result["reconstruction_loss"], 4),
            kl_div=round(result["kl_divergence"], 4),
            latency_ms=round(result["latency_ms"], 2),
        )

        return {
            "sha256": request.sha256,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "anomaly_score": result["anomaly_score"],
            "reconstruction_loss": result["reconstruction_loss"],
            "kl_divergence": result["kl_divergence"],
            "latency_ms": result["latency_ms"],
            "model_type": "vae",
        }

    except Exception as e:
        logger.error(
            "VAE prediction failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"VAE prediction failed: {str(e)}",
        )


@router.post(
    "/api/v1/ml/anomaly/svm",
    dependencies=[Depends(verify_api_key)],
)
async def predict_svm(
    request: PredictionRequest,
    detector=Depends(get_svm),
):
    """
    One-Class SVM anomaly detection.

    Learns a tight boundary around benign samples using RBF kernel.
    """
    try:
        logger.info(
            "Processing One-Class SVM prediction",
            sha256=request.sha256[:16] + "...",
        )

        # Get binary data and convert to features
        binary_data = request.get_binary_bytes()
        image = binary_to_image(binary_data, size=64)
        features = image.reshape(-1)

        # Run prediction
        result = detector.predict(features)

        # Record metrics
        ANOMALY_PREDICTION_COUNTER.labels(
            result=result["prediction"],
            model="svm",
        ).inc()
        ANOMALY_PREDICTION_LATENCY.observe(result["latency_ms"] / 1000)

        logger.info(
            "One-Class SVM prediction completed",
            sha256=request.sha256[:16] + "...",
            prediction=result["prediction"],
            anomaly_score=round(result["anomaly_score"], 3),
            latency_ms=round(result["latency_ms"], 2),
        )

        return {
            "sha256": request.sha256,
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "anomaly_score": result["anomaly_score"],
            "is_anomaly": result["is_anomaly"],
            "decision_score": result["decision_score"],
            "latency_ms": result["latency_ms"],
            "model_type": "one_class_svm",
        }

    except Exception as e:
        logger.error(
            "One-Class SVM prediction failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"One-Class SVM prediction failed: {str(e)}",
        )


@router.get("/api/v1/ml/anomaly/status")
async def anomaly_models_status():
    """
    Get status of anomaly detection models.

    Returns which models are loaded and their training statistics.
    """
    status = {
        "isolation_forest": {
            "loaded": _isolation_forest is not None,
            "trained": _isolation_forest.is_fitted if _isolation_forest else False,
            "training_samples": (
                _isolation_forest.training_samples if _isolation_forest else 0
            ),
        },
        "vae": {
            "loaded": _vae is not None,
            "trained": _vae.is_fitted if _vae else False,
            "training_samples": _vae.training_samples if _vae else 0,
            "latent_dim": _vae.latent_dim if _vae else None,
        },
        "svm": {
            "loaded": _svm is not None,
            "trained": _svm.is_fitted if _svm else False,
            "training_samples": _svm.training_samples if _svm else 0,
            "support_vectors": (
                _svm.n_support_vectors_ if _svm else 0
            ),
        },
        "ensemble": {
            "loaded": _anomaly_ensemble is not None,
            "trained": _anomaly_ensemble.is_fitted if _anomaly_ensemble else False,
            "available_models": (
                _anomaly_ensemble.available_models if _anomaly_ensemble else []
            ),
            "weights": _anomaly_ensemble.weights if _anomaly_ensemble else None,
        },
    }

    return status


def load_anomaly_models(models_dir: str = "models/anomaly"):
    """
    Load anomaly detection models on startup.

    Called from server.py lifespan handler.

    Args:
        models_dir: Directory containing trained models
    """
    global _anomaly_ensemble, _isolation_forest, _vae, _svm

    from pathlib import Path
    from src.models.anomaly import (
        AnomalyEnsemble,
        IsolationForestDetector,
        VAEDetector,
        OneClassSVMDetector,
    )

    models_path = Path(models_dir)

    # Try to load ensemble (preferred)
    try:
        logger.info("Loading anomaly ensemble", path=str(models_path))
        _anomaly_ensemble = AnomalyEnsemble()
        _anomaly_ensemble.load(models_path)

        # Extract individual models from ensemble
        _isolation_forest = _anomaly_ensemble.isolation_forest
        _vae = _anomaly_ensemble.vae
        _svm = _anomaly_ensemble.svm

        logger.info(
            "Anomaly ensemble loaded successfully",
            models=_anomaly_ensemble.available_models,
            training_samples=_anomaly_ensemble.training_samples,
        )
        return

    except FileNotFoundError:
        logger.warning(
            "Anomaly ensemble not found, trying individual models",
            path=str(models_path),
        )

    # Try to load individual models
    try:
        _isolation_forest = IsolationForestDetector()
        _isolation_forest.load(models_path)
        logger.info("Isolation Forest loaded", samples=_isolation_forest.training_samples)
    except FileNotFoundError:
        logger.warning("Isolation Forest model not found")

    try:
        _vae = VAEDetector()
        _vae.load(models_path)
        logger.info("VAE loaded", samples=_vae.training_samples)
    except FileNotFoundError:
        logger.warning("VAE model not found")

    try:
        _svm = OneClassSVMDetector()
        _svm.load(models_path)
        logger.info("One-Class SVM loaded", samples=_svm.training_samples)
    except FileNotFoundError:
        logger.warning("One-Class SVM model not found")

    if not any([_isolation_forest, _vae, _svm]):
        logger.warning(
            "No anomaly models loaded. Train models with scripts/train_anomaly_models.py"
        )
