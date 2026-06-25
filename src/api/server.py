"""
FastAPI server for Tamandua ML Service.

Provides endpoints for:
- Binary sample prediction (Malware-SMELL)
- Ensemble prediction (SMELL + ByteTransformer)
- Batch predictions
- Model management
- Training job management (start, status, cancel, metrics)
- Dataset management (list, stats, validate, split)
- Health checks
"""

import time
from contextlib import asynccontextmanager
from typing import Optional

import structlog
import torch
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app

from src.api.routes import predict, health, model, training, datasets, scanning
from src.api.routes import model_management
from src.api.routes import ai_security as ai_security_routes
from src.api.routes import anomaly
from src.api.routes import explainability
from src.api.routes import sequence
from src.api.routes import rule_generation
from src.api.routes import threat_intel
from src.api.routes import hunting
from src.api.routes import similarity
from src.api.routes import prompt_injection
from src.api.routes import output_validation
from src.api.routes import llm_drift
from src.api.routes import adversarial
from src.api.routes import mia_detection
from src.api.routes import drift_root_cause
from src.api.routes import fingerprinting
from src.api.routes import ood
from src.api.routes import cache_poisoning
from src.api.auth import setup_default_keys
from src.models.malware_smell import MalwareSMELLModel
from src.models.ensemble import EnsemblePredictor
from src.utils.config import Settings
from src.tracing import init_tracing, shutdown_tracing

logger = structlog.get_logger()
settings = Settings()


def configure_torch_cpu_backend() -> None:
    """Use conservative CPU kernels for older lab hosts."""
    try:
        torch.backends.mkldnn.enabled = False
    except Exception:
        pass

    try:
        torch.backends.nnpack.enabled = False
    except Exception:
        pass

    try:
        torch.set_num_threads(max(1, min(settings.intra_op_threads, 2)))
    except Exception:
        pass


configure_torch_cpu_backend()


# Global model instances
_model: Optional[MalwareSMELLModel] = None
_transformer_model = None  # ByteTransformerInference (loaded dynamically)
_static_latent_model = None  # StaticLatentScorer (OPTIONAL, OFF by default)
_ensemble: Optional[EnsemblePredictor] = None
_onnx_engine = None  # ONNXRuntimeEngine (if use_onnx=True)


class _TransformerWeightsMissing(Exception):
    """Internal sentinel: trained ByteTransformer checkpoint absent on disk.

    Used to intentionally exclude the transformer from the production ensemble
    (rather than silently serving a randomly-initialized model). Subclasses the
    bare ``Exception`` only as a control-flow signal handled directly in the
    lifespan loader.
    """


def get_model() -> MalwareSMELLModel:
    """Get the loaded SMELL model instance."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _model


def get_ensemble() -> EnsemblePredictor:
    """Get the loaded ensemble predictor instance."""
    if _ensemble is None:
        raise HTTPException(status_code=503, detail="Ensemble not initialized")
    return _ensemble


def get_transformer_model():
    """Get the loaded ByteTransformer model instance (may be None)."""
    return _transformer_model


def get_static_latent_model():
    """Get the loaded static-latent SECONDARY leg instance (may be None).

    None unless settings.static_latent_enabled is True AND a probe checkpoint
    is present on disk. This is a support signal (held-out recall ~0.59).
    """
    return _static_latent_model


def get_onnx_engine():
    """Get the loaded ONNX Runtime engine instance (may be None)."""
    return _onnx_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Loads all models on startup and cleans up on shutdown.
    """
    global _model, _transformer_model, _static_latent_model, _ensemble, _onnx_engine

    logger.info("Starting Tamandua ML Service", version="0.2.0")

    # ---- Initialize distributed tracing ----
    try:
        init_tracing(
            service_name="tamandua-ml",
            service_version="0.2.0",
            otlp_endpoint=settings.otlp_endpoint,
            sample_rate_success=settings.trace_sample_rate,
            always_sample_errors=True,
        )
        logger.info("Distributed tracing initialized")
    except Exception as e:
        logger.warning("Failed to initialize distributed tracing", error=str(e))

    # ---- Load ONNX Runtime model (if enabled) ----
    if settings.use_onnx:
        try:
            from src.inference.onnx_runtime import ONNXRuntimeEngine

            logger.info(
                "Loading ONNX Runtime model",
                model_path=settings.onnx_model_path,
                providers=settings.onnx_providers or "auto-select",
            )
            start_time = time.time()

            # Determine session options
            session_options = {}
            if settings.onnx_graph_optimization_level != "none":
                import onnxruntime as ort
                level_map = {
                    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                }
                session_options["graph_optimization_level"] = level_map.get(
                    settings.onnx_graph_optimization_level,
                    ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                )

            session_options["intra_op_num_threads"] = settings.intra_op_threads
            session_options["inter_op_num_threads"] = settings.inter_op_threads

            _onnx_engine = ONNXRuntimeEngine(
                model_path=settings.onnx_model_path,
                providers=settings.onnx_providers,
                session_options=session_options,
                enable_profiling=settings.enable_profiling,
            )

            # Warmup
            _onnx_engine.warmup(num_iterations=10)

            load_time = time.time() - start_time
            logger.info(
                "ONNX Runtime model loaded successfully",
                load_time_seconds=round(load_time, 2),
                provider=_onnx_engine.session.get_providers()[0],
            )

        except FileNotFoundError:
            logger.warning(
                "ONNX model not found, falling back to PyTorch",
                model_path=settings.onnx_model_path,
            )
            settings.use_onnx = False

        except Exception as e:
            logger.error(
                "Failed to load ONNX Runtime model, falling back to PyTorch",
                error=str(e),
                exc_info=True,
            )
            settings.use_onnx = False

    # ---- Load Malware-SMELL model (existing, unless ONNX-only) ----
    if not settings.use_onnx:
        try:
            logger.info("Loading Malware-SMELL model", model_path=settings.model_path)
            start_time = time.time()

            _model = MalwareSMELLModel(
                model_path=settings.model_path,
                device=settings.device,
                latent_dim=settings.latent_dim,
                num_similarity_markers=settings.num_similarity_markers,
                num_dissimilarity_markers=settings.num_dissimilarity_markers,
            )
            _model.load()

            load_time = time.time() - start_time
            logger.info(
                "SMELL model loaded successfully",
                load_time_seconds=round(load_time, 2),
                device=str(_model.device),
                training_samples=_model.training_samples,
            )

        except FileNotFoundError as e:
            logger.warning(
                "Model files not found, starting with untrained model",
                error=str(e),
                model_path=settings.model_path,
            )
            _model = MalwareSMELLModel(
                model_path=settings.model_path,
                device=settings.device,
                latent_dim=settings.latent_dim,
                num_similarity_markers=settings.num_similarity_markers,
                num_dissimilarity_markers=settings.num_dissimilarity_markers,
            )
            _model._initialize_untrained()

        except Exception as e:
            logger.error("Failed to load SMELL model", error=str(e), exc_info=True)
            try:
                _model = MalwareSMELLModel(
                    model_path=settings.model_path,
                    device=settings.device,
                    latent_dim=settings.latent_dim,
                    num_similarity_markers=settings.num_similarity_markers,
                    num_dissimilarity_markers=settings.num_dissimilarity_markers,
                )
                _model._initialize_untrained()
                logger.warning("Initialized untrained SMELL model as fallback")
            except Exception as fallback_error:
                logger.error("Failed to initialize fallback model", error=str(fallback_error))
                raise

    # ---- Load ByteTransformer model (new) ----
    try:
        from pathlib import Path

        from src.models.byte_transformer.inference import ByteTransformerInference

        # Gate inclusion of the transformer on the ACTUAL EXISTENCE of trained
        # weights on disk. ByteTransformerInference.load() silently falls back to
        # random initialization when no checkpoint is found, which would otherwise
        # cause the production ensemble to blend a randomly-initialized model into
        # every prediction. The wrapper resolves a ``.pt`` model_path directly as
        # the weights file, so we check that exact path here.
        transformer_weights = Path(settings.transformer_model_path)
        if transformer_weights.is_dir():
            transformer_weights = transformer_weights / "byte_transformer.pt"

        if not transformer_weights.exists():
            logger.warning(
                "ByteTransformer EXCLUDED from production ensemble: no trained "
                "checkpoint found on disk. Serving SMELL-only rather than blending "
                "a randomly-initialized transformer.",
                expected_weights_path=str(transformer_weights),
            )
            _transformer_model = None
            raise _TransformerWeightsMissing()

        logger.info(
            "Loading ByteTransformer model",
            model_path=settings.transformer_model_path,
            config_size=settings.transformer_config_size,
        )
        bt_start = time.time()

        _transformer_model = ByteTransformerInference(
            model_path=settings.transformer_model_path,
            device=settings.device,
            config_size=settings.transformer_config_size,
        )
        _transformer_model.load()

        bt_load_time = time.time() - bt_start
        logger.info(
            "ByteTransformer model loaded successfully",
            load_time_seconds=round(bt_load_time, 2),
        )

    except _TransformerWeightsMissing:
        # Already logged above; transformer intentionally excluded.
        _transformer_model = None

    except ImportError:
        logger.warning(
            "ByteTransformer module not available (src.models.byte_transformer not found)",
        )
        _transformer_model = None

    except FileNotFoundError:
        logger.warning(
            "ByteTransformer model file not found, skipping",
            model_path=settings.transformer_model_path,
        )
        _transformer_model = None

    except Exception as e:
        logger.warning(
            "ByteTransformer failed to load, continuing without it",
            error=str(e),
        )
        _transformer_model = None

    # ---- Load static-latent SECONDARY leg (OPTIONAL, OFF by default) ----
    #
    # This is a SUPPORT leg, not a primary detector: the held-out static-latent
    # ablation measured ROC-AUC ~0.78 but recall only ~0.59. It is loaded ONLY
    # when explicitly enabled via settings.static_latent_enabled AND a trained
    # downstream probe checkpoint exists on disk. When disabled (default) it is
    # never imported/loaded and adds zero latency or effect — the default
    # production ensemble (smell + transformer) is byte-for-byte unchanged.
    if settings.static_latent_enabled:
        try:
            from src.models.static_latent import (
                StaticLatentScorer,
                StaticLatentProbeMissing,
            )

            logger.info(
                "Static-latent SECONDARY leg enabled; attempting to load probe",
                probe_path=settings.static_latent_probe_path,
                weight=settings.static_latent_weight,
            )
            sl_model = StaticLatentScorer(
                encoder_path=settings.static_latent_encoder_path,
                probe_path=settings.static_latent_probe_path,
                device=settings.device,
                latent_dim=settings.latent_dim,
                image_size=settings.image_size,
            )
            sl_model.load()
            _static_latent_model = sl_model
            logger.info(
                "Static-latent SECONDARY leg loaded (support signal, "
                "held-out recall ~0.59 — not a primary detector)",
            )
        except StaticLatentProbeMissing as e:
            logger.warning(
                "Static-latent leg ENABLED but probe checkpoint missing; "
                "leg DISABLED. Export a probe from the static-latent ablation "
                "to activate this support signal.",
                error=str(e),
            )
            _static_latent_model = None
        except Exception as e:
            logger.warning(
                "Static-latent leg failed to load; continuing without it",
                error=str(e),
            )
            _static_latent_model = None
    else:
        _static_latent_model = None

    # ---- Create Ensemble Predictor ----
    models = {}
    ensemble_weights = dict(settings.ensemble_weights)
    if _model is not None:
        models["smell"] = _model
    if _transformer_model is not None:
        models["transformer"] = _transformer_model
    if _static_latent_model is not None:
        # Small secondary weight so a 0.59-recall leg cannot dominate the
        # weighted-average blend.
        models["static_latent"] = _static_latent_model
        ensemble_weights["static_latent"] = settings.static_latent_weight

    _ensemble = EnsemblePredictor(
        models=models,
        strategy=settings.ensemble_strategy,
        weights=ensemble_weights,
        cascade_uncertainty_low=settings.cascade_uncertainty_low,
        cascade_uncertainty_high=settings.cascade_uncertainty_high,
    )

    logger.info(
        "Ensemble predictor ready",
        available_models=_ensemble.available_models,
        strategy=settings.ensemble_strategy,
        weights=settings.ensemble_weights,
    )

    # ---- Set up API authentication keys ----
    setup_default_keys()
    logger.info("API authentication initialized")

    # ---- Load anomaly detection models ----
    try:
        logger.info("Loading anomaly detection models")
        anomaly.load_anomaly_models(models_dir=settings.anomaly_models_path)
    except Exception as e:
        logger.warning(
            "Anomaly models not loaded (train with scripts/train_anomaly_models.py)",
            error=str(e),
        )

    # ---- Load sequence detection models ----
    try:
        logger.info("Loading sequence detection models")
        sequence.load_sequence_models(models_dir="models/sequence")
    except Exception as e:
        logger.warning(
            "Sequence models not loaded (train with scripts/train_sequence_models.py)",
            error=str(e),
        )

    yield

    # Cleanup
    logger.info("Shutting down Tamandua ML Service")

    # Shutdown tracing
    try:
        shutdown_tracing()
        logger.info("Distributed tracing shutdown complete")
    except Exception as e:
        logger.warning("Error shutting down tracing", error=str(e))

    _model = None
    _transformer_model = None
    _static_latent_model = None
    _ensemble = None
    _onnx_engine = None


# Create FastAPI app
app = FastAPI(
    title="Tamandua ML Service",
    description="Malware detection using Malware-SMELL + ByteTransformer ensemble",
    version="0.2.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Prometheus metrics
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Include routers
app.include_router(health.router, tags=["Health"])
app.include_router(predict.router, tags=["Prediction"])
app.include_router(model.router, prefix="/model", tags=["Model"])
app.include_router(training.router, tags=["Training"])
app.include_router(training.compat_router, tags=["Training Compatibility"])
app.include_router(datasets.router, tags=["Datasets"])
app.include_router(model_management.router, tags=["Model Management"])
app.include_router(scanning.router, tags=["Scanning & Behavioral"])
app.include_router(ai_security_routes.router, tags=["AI Security"])
app.include_router(anomaly.router, tags=["Anomaly Detection"])
app.include_router(explainability.router, tags=["Explainability"])
app.include_router(sequence.router, tags=["Sequence Detection"])
app.include_router(rule_generation.router, prefix="/api/v1/rule-generation", tags=["Rule Generation"])
app.include_router(threat_intel.router, tags=["Threat Intelligence"])
app.include_router(hunting.router, tags=["ML-Assisted Hunting"])
app.include_router(similarity.router, tags=["Alert Similarity"])
app.include_router(prompt_injection.router, tags=["Prompt Injection"])
app.include_router(output_validation.router, tags=["Output Validation"])
app.include_router(llm_drift.router, tags=["LLM Drift"])
app.include_router(adversarial.router, tags=["Adversarial Detection"])
app.include_router(mia_detection.router, tags=["MIA Detection"])
app.include_router(drift_root_cause.router, tags=["Drift Root Cause"])
app.include_router(fingerprinting.router, tags=["Model Fingerprinting"])
app.include_router(ood.router, tags=["OOD Detection"])
app.include_router(cache_poisoning.router, tags=["Cache Poisoning"])


# Dependency injection for model
app.dependency_overrides[MalwareSMELLModel] = get_model


@app.get("/")
async def root():
    """Root endpoint."""
    model_status, model_trained, training_samples = health._model_training_state(_model)

    return {
        "service": "Tamandua ML Service",
        "version": "0.2.0",
        "status": "running",
        "model_status": model_status,
        "model_loaded": _model is not None,
        "model_trained": model_trained,
        "training_samples": training_samples,
        "onnx_loaded": _onnx_engine is not None,
        "onnx_provider": _onnx_engine.session.get_providers()[0] if _onnx_engine else None,
        "transformer_loaded": _transformer_model is not None,
        "static_latent_loaded": _static_latent_model is not None,
        "ensemble_models": _ensemble.available_models if _ensemble else [],
        "ensemble_strategy": _ensemble.strategy if _ensemble else None,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        workers=1 if settings.debug else settings.workers,
    )
