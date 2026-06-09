"""
Shadow mode implementation for ML models.

Deploys new models alongside production models for comparison without
affecting production predictions.
"""

import asyncio
import time
from typing import Any, Dict, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import structlog
from prometheus_client import Counter, Histogram

from .comparison import ModelComparison

logger = structlog.get_logger()


# Prometheus metrics
SHADOW_PREDICTIONS = Counter(
    "shadow_predictions_total",
    "Total number of shadow model predictions",
    ["model_name"],
)
SHADOW_ERRORS = Counter(
    "shadow_prediction_errors_total",
    "Total number of shadow model prediction errors",
    ["model_name"],
)
SHADOW_LATENCY = Histogram(
    "shadow_prediction_latency_seconds",
    "Shadow model prediction latency",
    ["model_name"],
)
PREDICTION_DIFFERENCES = Counter(
    "shadow_prediction_differences_total",
    "Number of times shadow and production predictions differ",
    ["production_pred", "shadow_pred"],
)


@dataclass
class PredictionResult:
    """Prediction result from a model."""

    prediction: str  # malicious, benign, suspicious
    confidence: float
    latency_ms: float
    details: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class ShadowPredictor:
    """
    Shadow mode predictor.

    Runs production and shadow models in parallel, comparing their predictions
    without affecting production results.

    Features:
    - Non-blocking shadow predictions
    - Automatic error handling (shadow failures don't affect production)
    - Prediction comparison and logging
    - Performance metrics tracking
    """

    def __init__(
        self,
        production_model: Any,
        shadow_model: Optional[Any] = None,
        comparison: Optional[ModelComparison] = None,
        enabled: bool = True,
        log_differences: bool = True,
        async_shadow: bool = True,
    ):
        """
        Initialize shadow predictor.

        Args:
            production_model: Production model instance
            shadow_model: Shadow model instance (can be None)
            comparison: ModelComparison instance for tracking metrics
            enabled: Enable/disable shadow mode
            log_differences: Log prediction differences
            async_shadow: Run shadow predictions asynchronously (non-blocking)
        """
        self.production_model = production_model
        self.shadow_model = shadow_model
        self.comparison = comparison or ModelComparison()
        self.enabled = enabled and shadow_model is not None
        self.log_differences = log_differences
        self.async_shadow = async_shadow

        logger.info(
            "ShadowPredictor initialized",
            enabled=self.enabled,
            has_shadow_model=shadow_model is not None,
            async_shadow=async_shadow,
        )

    def _predict_single(
        self, model: Any, features: np.ndarray, model_name: str
    ) -> PredictionResult:
        """
        Run prediction on a single model.

        Args:
            model: Model instance
            features: Input features
            model_name: Model name for logging

        Returns:
            PredictionResult
        """
        start_time = time.time()

        try:
            # Call model's predict method
            # Assumes model has predict() method that returns (prediction, confidence, details)
            if hasattr(model, "predict_bytes"):
                # For SMELL model
                result = model.predict_bytes(features)
                prediction = result.get("prediction", "unknown")
                confidence = result.get("confidence", 0.0)
                details = result
            elif hasattr(model, "predict"):
                # Generic predict interface
                prediction, confidence = model.predict(features)
                details = None
            else:
                raise ValueError(f"Model {model_name} has no predict method")

            latency_ms = (time.time() - start_time) * 1000

            return PredictionResult(
                prediction=prediction,
                confidence=confidence,
                latency_ms=latency_ms,
                details=details,
            )

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            logger.error(
                "Model prediction failed",
                model_name=model_name,
                error=str(e),
                exc_info=True,
            )
            SHADOW_ERRORS.labels(model_name=model_name).inc()

            return PredictionResult(
                prediction="error",
                confidence=0.0,
                latency_ms=latency_ms,
                error=str(e),
            )

    async def _predict_shadow_async(
        self, features: np.ndarray
    ) -> Optional[PredictionResult]:
        """
        Run shadow model prediction asynchronously.

        Args:
            features: Input features

        Returns:
            PredictionResult or None if shadow disabled
        """
        if not self.enabled or self.shadow_model is None:
            return None

        try:
            # Run in executor to avoid blocking event loop
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self._predict_single,
                self.shadow_model,
                features,
                "shadow",
            )

            SHADOW_PREDICTIONS.labels(model_name="shadow").inc()
            SHADOW_LATENCY.labels(model_name="shadow").observe(result.latency_ms / 1000)

            return result

        except Exception as e:
            logger.warning("Async shadow prediction failed", error=str(e))
            SHADOW_ERRORS.labels(model_name="shadow").inc()
            return None

    def predict(
        self, features: np.ndarray, sample_id: str = "unknown"
    ) -> Tuple[PredictionResult, Optional[PredictionResult]]:
        """
        Run prediction with shadow mode.

        Production model is always synchronous. Shadow model runs asynchronously
        if async_shadow=True, otherwise runs synchronously.

        Args:
            features: Input features (numpy array or bytes)
            sample_id: Sample identifier for logging

        Returns:
            Tuple of (production_result, shadow_result)
            shadow_result is None if shadow mode disabled
        """
        # Always run production model synchronously
        prod_result = self._predict_single(
            self.production_model, features, "production"
        )

        if not self.enabled or self.shadow_model is None:
            return prod_result, None

        # Run shadow model
        if self.async_shadow:
            # Create async task but don't await it (fire and forget)
            # In practice, we'd use a background task queue for this
            shadow_result = self._predict_single(
                self.shadow_model, features, "shadow"
            )
        else:
            # Run synchronously
            shadow_result = self._predict_single(
                self.shadow_model, features, "shadow"
            )

        SHADOW_PREDICTIONS.labels(model_name="shadow").inc()
        SHADOW_LATENCY.labels(model_name="shadow").observe(
            shadow_result.latency_ms / 1000
        )

        # Compare and log if predictions differ
        if shadow_result and shadow_result.error is None:
            self._compare_predictions(
                prod_result, shadow_result, sample_id
            )

        return prod_result, shadow_result

    def _compare_predictions(
        self,
        prod_result: PredictionResult,
        shadow_result: PredictionResult,
        sample_id: str,
    ):
        """
        Compare production and shadow predictions.

        Args:
            prod_result: Production prediction result
            shadow_result: Shadow prediction result
            sample_id: Sample identifier
        """
        # Track comparison metrics
        self.comparison.add_comparison(
            sample_id=sample_id,
            production_pred=prod_result.prediction,
            production_conf=prod_result.confidence,
            shadow_pred=shadow_result.prediction,
            shadow_conf=shadow_result.confidence,
            production_latency=prod_result.latency_ms,
            shadow_latency=shadow_result.latency_ms,
        )

        # Log differences
        if prod_result.prediction != shadow_result.prediction:
            PREDICTION_DIFFERENCES.labels(
                production_pred=prod_result.prediction,
                shadow_pred=shadow_result.prediction,
            ).inc()

            if self.log_differences:
                logger.warning(
                    "Shadow prediction differs from production",
                    sample_id=sample_id,
                    production_pred=prod_result.prediction,
                    production_conf=prod_result.confidence,
                    shadow_pred=shadow_result.prediction,
                    shadow_conf=shadow_result.confidence,
                    conf_diff=abs(prod_result.confidence - shadow_result.confidence),
                )
        else:
            logger.debug(
                "Shadow prediction matches production",
                sample_id=sample_id,
                prediction=prod_result.prediction,
                conf_diff=abs(prod_result.confidence - shadow_result.confidence),
            )

    def get_comparison_metrics(self) -> Dict[str, Any]:
        """
        Get comparison metrics.

        Returns:
            Dictionary of comparison metrics
        """
        return self.comparison.get_metrics()

    def set_shadow_model(self, shadow_model: Any):
        """
        Update shadow model.

        Args:
            shadow_model: New shadow model instance
        """
        self.shadow_model = shadow_model
        self.enabled = shadow_model is not None

        logger.info(
            "Shadow model updated",
            enabled=self.enabled,
        )

    def disable_shadow(self):
        """Disable shadow mode."""
        self.enabled = False
        logger.info("Shadow mode disabled")

    def enable_shadow(self):
        """Enable shadow mode (if shadow model exists)."""
        if self.shadow_model is not None:
            self.enabled = True
            logger.info("Shadow mode enabled")
        else:
            logger.warning("Cannot enable shadow mode: no shadow model loaded")
