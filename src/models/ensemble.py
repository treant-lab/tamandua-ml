"""
Ensemble Predictor for combining multiple malware detection models.

Combines predictions from the Malware-SMELL (VGG-19 CNN) model and the
ByteTransformer model for superior malware detection. Supports multiple
combination strategies:

- weighted_average: Weighted average of confidence scores (default weights
  favor ByteTransformer 0.6 for zero-day strength, SMELL 0.4 for known family).
- max_confidence: Take the prediction with the highest confidence.
- voting: Majority vote (useful with 3+ models).
- stacking: Meta-learner trained on model outputs (requires calibration data).
- cascading: Fast model first, expensive model only if uncertain.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import structlog

logger = structlog.get_logger()


@dataclass
class ModelPredictionResult:
    """Result from a single model's prediction."""

    model_name: str
    prediction: str  # "malicious" | "benign" | "suspicious"
    confidence: float
    latency_ms: float
    details: Optional[Dict[str, Any]] = None


@dataclass
class EnsemblePredictionResult:
    """Combined result from the ensemble."""

    prediction: str
    confidence: float
    strategy: str
    models: List[ModelPredictionResult] = field(default_factory=list)
    agreement: bool = True
    ensemble_latency_ms: float = 0.0


class ModelAdapter:
    """
    Adapter that normalizes different model interfaces to a common predict API.

    Each model in the ensemble may have a slightly different interface.  This
    adapter wraps them so the EnsemblePredictor can call them uniformly.
    """

    def __init__(self, name: str, model: Any, model_type: str = "smell"):
        self.name = name
        self.model = model
        self.model_type = model_type
        # Running average latency for adaptive weighting.
        self._latency_ema_ms: float = 0.0
        self._latency_alpha: float = 0.1  # EMA smoothing factor

    def predict(self, raw_bytes: bytes) -> ModelPredictionResult:
        """Run prediction and return a normalized result."""
        start = time.time()

        if self.model_type == "smell":
            result = self._predict_smell(raw_bytes)
        elif self.model_type == "transformer":
            result = self._predict_transformer(raw_bytes)
        # OPTIONAL SECONDARY leg (OFF by default). The StaticLatentScorer
        # already returns a {prediction, confidence, ...} dict, so it reuses
        # the generic passthrough normalizer. Recall ~0.59: support only.
        elif self.model_type == "static_latent":
            result = self._predict_passthrough(raw_bytes)
        # --- DORMANT / EXPERIMENTAL adapters (NOT production) -----------------
        # The "malconv2" and "ember" branches below are retained for optionality
        # but are NOT part of the production ensemble. The production ensemble
        # (api/server.py) instantiates ONLY {smell, transformer}; these branches
        # are never reached in production and have zero test coverage.
        #   - malconv2: measured 38% recall (concept drift). Intentionally
        #     excluded until an explicit false-positive budget justifies it.
        #   - ember: raw-byte prediction is currently BLOCKED — the EMBER wrapper
        #     relies on an sklearn string-feature extractor, so it cannot run
        #     end-to-end from raw bytes. Do not enable without fixing that path.
        # Keep these branches (do not delete) but treat them as dead code.
        elif self.model_type == "malconv2":
            result = self._predict_passthrough(raw_bytes)
        elif self.model_type == "ember":
            result = self._predict_passthrough(raw_bytes)
        # ---------------------------------------------------------------------
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        latency_ms = (time.time() - start) * 1000
        self._update_latency(latency_ms)
        result.latency_ms = latency_ms
        return result

    @property
    def avg_latency_ms(self) -> float:
        return self._latency_ema_ms

    def _predict_smell(self, raw_bytes: bytes) -> ModelPredictionResult:
        """Normalize SMELL model output."""
        result = self.model.predict(binary_data=raw_bytes)
        return ModelPredictionResult(
            model_name=self.name,
            prediction=result["prediction"],
            confidence=result["confidence"],
            latency_ms=0.0,  # filled by caller
            details={
                "s_space_distance": result.get("s_space_distance"),
                "similarity_score": result.get("similarity_score"),
                "dissimilarity_score": result.get("dissimilarity_score"),
                "malware_family": result.get("malware_family"),
                "similar_samples": result.get("similar_samples", []),
            },
        )

    def _predict_transformer(self, raw_bytes: bytes) -> ModelPredictionResult:
        """Normalize ByteTransformer model output."""
        result = self.model.predict(raw_bytes)
        return ModelPredictionResult(
            model_name=self.name,
            prediction=result["prediction"],
            confidence=result["confidence"],
            latency_ms=0.0,  # filled by caller
            details={
                "label": result.get("label"),
                "per_window_scores": result.get("per_window_scores"),
            },
        )

    def _predict_passthrough(self, raw_bytes: bytes) -> ModelPredictionResult:
        """Normalize any model exposing ``predict(raw_bytes) -> dict``.

        Used by external adapters (MalConv2, EMBER LightGBM) whose wrappers
        already return a dict with the expected ``prediction`` / ``confidence``
        keys. The full dict is preserved under ``details`` for downstream
        introspection (logits, scores, per-window arrays).
        """
        result = self.model.predict(raw_bytes)
        return ModelPredictionResult(
            model_name=self.name,
            prediction=result["prediction"],
            confidence=result["confidence"],
            latency_ms=0.0,  # filled by caller
            details={k: v for k, v in result.items() if k not in ("prediction", "confidence")},
        )

    def _update_latency(self, latency_ms: float) -> None:
        if self._latency_ema_ms == 0.0:
            self._latency_ema_ms = latency_ms
        else:
            self._latency_ema_ms = (
                self._latency_alpha * latency_ms
                + (1 - self._latency_alpha) * self._latency_ema_ms
            )


class EnsemblePredictor:
    """
    Combines predictions from SMELL (CNN) and ByteTransformer models.

    Strategies:
    - weighted_average: Weighted average of confidence scores.
    - max_confidence: Take the prediction with highest confidence.
    - voting: Majority vote (useful with 3+ models).
    - stacking: Meta-learner trained on model outputs (requires calibration).
    - cascading: Fast model first, expensive model only if uncertain.
    """

    VALID_STRATEGIES = {
        "weighted_average",
        "max_confidence",
        "voting",
        "stacking",
        "cascading",
    }

    def __init__(
        self,
        models: Dict[str, Any],
        strategy: str = "weighted_average",
        weights: Optional[Dict[str, float]] = None,
        cascade_uncertainty_low: float = 0.3,
        cascade_uncertainty_high: float = 0.7,
    ):
        """
        Initialize the ensemble predictor.

        Args:
            models: Dict of {name: model_instance}. Expected keys are "smell"
                    and/or "transformer".
            strategy: Combination strategy.
            weights: Dict of {name: weight} for weighted_average strategy.
                     Default: {"smell": 0.4, "transformer": 0.6}.
            cascade_uncertainty_low: Lower bound of uncertain range for cascading.
            cascade_uncertainty_high: Upper bound of uncertain range for cascading.
        """
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy '{strategy}'. Valid: {self.VALID_STRATEGIES}"
            )

        self.strategy = strategy
        self.cascade_uncertainty_low = cascade_uncertainty_low
        self.cascade_uncertainty_high = cascade_uncertainty_high

        # Default weights favor transformer for zero-day detection.
        self.weights = weights or {"smell": 0.4, "transformer": 0.6}

        # Wrap each model in an adapter. Default mapping: name == "smell" or
        # name in {"malconv2","ember"} maps directly; anything else falls back
        # to the transformer adapter for backwards compatibility.
        _NAME_TYPE_MAP = {
            "smell": "smell",
            "transformer": "transformer",
            # OPTIONAL SECONDARY leg, OFF by default (see api/server.py +
            # Settings.static_latent_enabled). Scores the frozen VGG-19 static
            # latent via a pre-trained probe. Held-out recall ~0.59, so it is a
            # support signal only and is wired in with a small weight. Uses the
            # generic passthrough adapter (it returns prediction/confidence).
            "static_latent": "static_latent",
            # DORMANT / EXPERIMENTAL — NOT part of the production ensemble.
            # api/server.py instantiates ONLY {smell, transformer}; the entries
            # below are never instantiated in production and have zero test
            # coverage. Retained for optionality, not production-readiness:
            #   - malconv2: measured 38% recall (concept drift); intentionally
            #     excluded until an explicit false-positive budget justifies it.
            #   - ember: raw-byte prediction is BLOCKED (sklearn string-feature
            #     extractor), so it cannot be used end-to-end.
            # Do not delete these entries; treat them as dead mappings.
            "malconv2": "malconv2",
            "ember": "ember",
        }
        self._adapters: Dict[str, ModelAdapter] = {}
        for name, model in models.items():
            model_type = _NAME_TYPE_MAP.get(name, "transformer")
            self._adapters[name] = ModelAdapter(name, model, model_type)

        # Temperature scaling parameters (per-model), initialized to 1.0.
        self._temperatures: Dict[str, float] = {
            name: 1.0 for name in self._adapters
        }

        # Stacking meta-learner weights (learned via calibrate()).
        self._stacking_weights: Optional[np.ndarray] = None
        self._stacking_bias: float = 0.0

        logger.info(
            "Ensemble predictor initialized",
            strategy=strategy,
            models=list(self._adapters.keys()),
            weights=self.weights,
        )

    @property
    def available_models(self) -> List[str]:
        """Names of loaded models."""
        return list(self._adapters.keys())

    @property
    def model_count(self) -> int:
        return len(self._adapters)

    def predict(self, raw_bytes: bytes) -> EnsemblePredictionResult:
        """
        Run all models and combine predictions.

        Falls back to single-model prediction when only one model is loaded.
        """
        ensemble_start = time.time()

        if not self._adapters:
            return EnsemblePredictionResult(
                prediction="unknown",
                confidence=0.0,
                strategy=self.strategy,
                models=[],
                agreement=True,
                ensemble_latency_ms=0.0,
            )

        # Single model fallback.
        if len(self._adapters) == 1:
            adapter = next(iter(self._adapters.values()))
            model_result = self._safe_predict(adapter, raw_bytes)
            if model_result is None:
                return self._error_result(ensemble_start)

            return EnsemblePredictionResult(
                prediction=model_result.prediction,
                confidence=model_result.confidence,
                strategy="single_model",
                models=[model_result],
                agreement=True,
                ensemble_latency_ms=(time.time() - ensemble_start) * 1000,
            )

        # Multi-model: choose strategy.
        if self.strategy == "cascading":
            return self._predict_cascading(raw_bytes, ensemble_start)

        # For all other strategies, run all models.
        model_results = self._run_all_models(raw_bytes)
        if not model_results:
            return self._error_result(ensemble_start)

        if self.strategy == "weighted_average":
            result = self._combine_weighted_average(model_results)
        elif self.strategy == "max_confidence":
            result = self._combine_max_confidence(model_results)
        elif self.strategy == "voting":
            result = self._combine_voting(model_results)
        elif self.strategy == "stacking":
            result = self._combine_stacking(model_results)
        else:
            result = self._combine_weighted_average(model_results)

        result.ensemble_latency_ms = (time.time() - ensemble_start) * 1000
        return result

    def predict_batch(
        self, samples: List[bytes]
    ) -> List[EnsemblePredictionResult]:
        """Batch ensemble prediction."""
        return [self.predict(sample) for sample in samples]

    def calibrate(
        self,
        validation_set: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Calibrate model weights using validation data.

        Uses temperature scaling per model to calibrate confidence scores,
        and optionally learns stacking meta-learner weights.

        Args:
            validation_set: List of dicts with keys:
                - "raw_bytes": bytes
                - "label": str ("malicious" or "benign")

        Returns:
            Dict with calibration statistics.
        """
        if not validation_set:
            logger.warning("Empty validation set, skipping calibration")
            return {"status": "skipped", "reason": "empty validation set"}

        logger.info(
            "Starting ensemble calibration",
            validation_samples=len(validation_set),
        )

        # Collect per-model predictions on validation set.
        per_model_confs: Dict[str, List[float]] = {
            name: [] for name in self._adapters
        }
        per_model_correct: Dict[str, List[bool]] = {
            name: [] for name in self._adapters
        }
        true_labels: List[int] = []  # 1 = malicious, 0 = benign
        all_features: List[List[float]] = []

        for sample in validation_set:
            raw_bytes = sample["raw_bytes"]
            label = sample["label"]
            is_malicious = 1 if label == "malicious" else 0
            true_labels.append(is_malicious)

            feature_row: List[float] = []
            for name, adapter in self._adapters.items():
                result = self._safe_predict(adapter, raw_bytes)
                if result is None:
                    per_model_confs[name].append(0.5)
                    per_model_correct[name].append(False)
                    feature_row.append(0.5)
                else:
                    pred_malicious = result.prediction == "malicious"
                    correct = pred_malicious == bool(is_malicious)
                    per_model_confs[name].append(result.confidence)
                    per_model_correct[name].append(correct)

                    # For stacking, use malicious probability.
                    if result.prediction == "malicious":
                        feature_row.append(result.confidence)
                    else:
                        feature_row.append(1.0 - result.confidence)

            all_features.append(feature_row)

        # Temperature scaling per model.
        # Simple approach: if model is overconfident, increase temperature.
        for name in self._adapters:
            confs = np.array(per_model_confs[name])
            corrects = np.array(per_model_correct[name])
            if len(confs) == 0:
                continue

            # Expected calibration error proxy.
            avg_conf = float(np.mean(confs))
            accuracy = float(np.mean(corrects))

            if avg_conf > accuracy + 0.05:
                # Overconfident: raise temperature.
                self._temperatures[name] = min(
                    3.0, 1.0 + (avg_conf - accuracy)
                )
            elif avg_conf < accuracy - 0.05:
                # Underconfident: lower temperature.
                self._temperatures[name] = max(
                    0.5, 1.0 - (accuracy - avg_conf)
                )
            else:
                self._temperatures[name] = 1.0

            logger.info(
                "Model calibrated",
                model=name,
                avg_confidence=round(avg_conf, 3),
                accuracy=round(accuracy, 3),
                temperature=round(self._temperatures[name], 3),
            )

        # Stacking: fit simple logistic-regression-style weights.
        if len(self._adapters) >= 2 and len(all_features) >= 10:
            self._fit_stacking_weights(
                np.array(all_features), np.array(true_labels)
            )

        # Update adaptive weights based on per-model accuracy.
        accuracies = {
            name: float(np.mean(per_model_correct[name]))
            for name in self._adapters
        }
        total_acc = sum(accuracies.values()) or 1.0
        new_weights = {
            name: acc / total_acc for name, acc in accuracies.items()
        }
        self.weights.update(new_weights)

        logger.info(
            "Calibration complete",
            temperatures=self._temperatures,
            new_weights=self.weights,
        )

        return {
            "status": "completed",
            "temperatures": dict(self._temperatures),
            "weights": dict(self.weights),
            "per_model_accuracy": accuracies,
            "validation_samples": len(validation_set),
        }

    # -----------------------------------------------------------------
    # Strategy implementations
    # -----------------------------------------------------------------

    def _predict_cascading(
        self, raw_bytes: bytes, ensemble_start: float
    ) -> EnsemblePredictionResult:
        """
        Cascading strategy: run the fast model (SMELL/CNN) first.
        Only invoke the expensive model (Transformer) if the fast model's
        confidence falls in the uncertain range [low, high].
        """
        # Determine cascade order: SMELL is the fast model.
        fast_name = "smell" if "smell" in self._adapters else None
        slow_name = "transformer" if "transformer" in self._adapters else None

        # If only one model type is available, fall back.
        if fast_name is None and slow_name is None:
            return self._error_result(ensemble_start)

        if fast_name is None:
            fast_name = slow_name
            slow_name = None
        elif slow_name is None:
            pass  # Only fast model available.

        fast_adapter = self._adapters[fast_name]
        fast_result = self._safe_predict(fast_adapter, raw_bytes)

        if fast_result is None:
            if slow_name and slow_name in self._adapters:
                slow_adapter = self._adapters[slow_name]
                slow_result = self._safe_predict(slow_adapter, raw_bytes)
                if slow_result is not None:
                    return EnsemblePredictionResult(
                        prediction=slow_result.prediction,
                        confidence=slow_result.confidence,
                        strategy="cascading_fallback",
                        models=[slow_result],
                        agreement=True,
                        ensemble_latency_ms=(time.time() - ensemble_start) * 1000,
                    )
            return self._error_result(ensemble_start)

        # Check if fast model is confident enough.
        is_uncertain = (
            self.cascade_uncertainty_low
            <= fast_result.confidence
            <= self.cascade_uncertainty_high
        )

        if not is_uncertain or slow_name is None:
            # Fast model is confident or no slow model available.
            return EnsemblePredictionResult(
                prediction=fast_result.prediction,
                confidence=fast_result.confidence,
                strategy="cascading_fast_only",
                models=[fast_result],
                agreement=True,
                ensemble_latency_ms=(time.time() - ensemble_start) * 1000,
            )

        # Uncertain: also run the slow model.
        slow_adapter = self._adapters[slow_name]
        slow_result = self._safe_predict(slow_adapter, raw_bytes)

        if slow_result is None:
            # Slow model failed; use fast result.
            return EnsemblePredictionResult(
                prediction=fast_result.prediction,
                confidence=fast_result.confidence,
                strategy="cascading_slow_failed",
                models=[fast_result],
                agreement=True,
                ensemble_latency_ms=(time.time() - ensemble_start) * 1000,
            )

        # Combine both results with weighted average.
        combined = self._combine_weighted_average([fast_result, slow_result])
        combined.strategy = "cascading_both"
        combined.ensemble_latency_ms = (time.time() - ensemble_start) * 1000
        return combined

    def _combine_weighted_average(
        self, results: List[ModelPredictionResult]
    ) -> EnsemblePredictionResult:
        """Weighted average of model confidence scores."""
        # Normalize weights for available models.
        total_weight = sum(
            self.weights.get(r.model_name, 1.0 / len(results)) for r in results
        )
        if total_weight == 0:
            total_weight = 1.0

        # Convert each prediction to a malicious probability.
        weighted_malicious_prob = 0.0
        for r in results:
            w = self.weights.get(r.model_name, 1.0 / len(results)) / total_weight
            temp = self._temperatures.get(r.model_name, 1.0)

            if r.prediction in ("malicious", "suspicious"):
                mal_prob = r.confidence
            else:
                mal_prob = 1.0 - r.confidence

            # Apply temperature scaling.
            if temp != 1.0:
                mal_prob = self._apply_temperature(mal_prob, temp)

            weighted_malicious_prob += w * mal_prob

        # Determine final prediction.
        if weighted_malicious_prob >= 0.6:
            prediction = "malicious"
            confidence = weighted_malicious_prob
        elif weighted_malicious_prob >= 0.4:
            prediction = "suspicious"
            confidence = weighted_malicious_prob
        else:
            prediction = "benign"
            confidence = 1.0 - weighted_malicious_prob

        agreement = len(set(r.prediction for r in results)) == 1

        return EnsemblePredictionResult(
            prediction=prediction,
            confidence=min(1.0, max(0.0, confidence)),
            strategy="weighted_average",
            models=results,
            agreement=agreement,
        )

    def _combine_max_confidence(
        self, results: List[ModelPredictionResult]
    ) -> EnsemblePredictionResult:
        """Take the prediction with the highest confidence."""
        best = max(results, key=lambda r: r.confidence)
        agreement = len(set(r.prediction for r in results)) == 1

        return EnsemblePredictionResult(
            prediction=best.prediction,
            confidence=best.confidence,
            strategy="max_confidence",
            models=results,
            agreement=agreement,
        )

    def _combine_voting(
        self, results: List[ModelPredictionResult]
    ) -> EnsemblePredictionResult:
        """Majority vote among model predictions."""
        votes: Dict[str, float] = {}
        for r in results:
            w = self.weights.get(r.model_name, 1.0)
            votes[r.prediction] = votes.get(r.prediction, 0.0) + w

        winning_pred = max(votes, key=lambda k: votes[k])

        # Confidence: average confidence of models that voted for the winner.
        winning_confs = [
            r.confidence for r in results if r.prediction == winning_pred
        ]
        avg_conf = sum(winning_confs) / len(winning_confs) if winning_confs else 0.5
        agreement = len(set(r.prediction for r in results)) == 1

        return EnsemblePredictionResult(
            prediction=winning_pred,
            confidence=min(1.0, max(0.0, avg_conf)),
            strategy="voting",
            models=results,
            agreement=agreement,
        )

    def _combine_stacking(
        self, results: List[ModelPredictionResult]
    ) -> EnsemblePredictionResult:
        """
        Meta-learner stacking. If calibrated, uses learned weights;
        otherwise falls back to weighted average.
        """
        if self._stacking_weights is None:
            logger.debug("Stacking not calibrated, falling back to weighted_average")
            result = self._combine_weighted_average(results)
            result.strategy = "stacking_uncalibrated"
            return result

        # Build feature vector: malicious probability from each model.
        features = []
        for r in results:
            if r.prediction in ("malicious", "suspicious"):
                features.append(r.confidence)
            else:
                features.append(1.0 - r.confidence)

        x = np.array(features)
        logit = float(np.dot(self._stacking_weights, x) + self._stacking_bias)

        # Sigmoid to get probability.
        mal_prob = 1.0 / (1.0 + np.exp(-logit))

        if mal_prob >= 0.6:
            prediction = "malicious"
            confidence = mal_prob
        elif mal_prob >= 0.4:
            prediction = "suspicious"
            confidence = mal_prob
        else:
            prediction = "benign"
            confidence = 1.0 - mal_prob

        agreement = len(set(r.prediction for r in results)) == 1

        return EnsemblePredictionResult(
            prediction=prediction,
            confidence=min(1.0, max(0.0, float(confidence))),
            strategy="stacking",
            models=results,
            agreement=agreement,
        )

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _run_all_models(
        self, raw_bytes: bytes
    ) -> List[ModelPredictionResult]:
        """Run all models and collect results, skipping failures."""
        results: List[ModelPredictionResult] = []
        for adapter in self._adapters.values():
            r = self._safe_predict(adapter, raw_bytes)
            if r is not None:
                results.append(r)
        return results

    def _safe_predict(
        self, adapter: ModelAdapter, raw_bytes: bytes
    ) -> Optional[ModelPredictionResult]:
        """Run prediction with error handling."""
        try:
            return adapter.predict(raw_bytes)
        except Exception as e:
            logger.error(
                "Model prediction failed",
                model=adapter.name,
                error=str(e),
            )
            return None

    def _error_result(self, start_time: float) -> EnsemblePredictionResult:
        return EnsemblePredictionResult(
            prediction="unknown",
            confidence=0.0,
            strategy=self.strategy,
            models=[],
            agreement=True,
            ensemble_latency_ms=(time.time() - start_time) * 1000,
        )

    @staticmethod
    def _apply_temperature(prob: float, temperature: float) -> float:
        """Apply temperature scaling to a probability."""
        if temperature <= 0:
            return prob
        # Convert to logit, scale, convert back.
        eps = 1e-7
        prob = max(eps, min(1.0 - eps, prob))
        logit = np.log(prob / (1.0 - prob))
        scaled_logit = logit / temperature
        return float(1.0 / (1.0 + np.exp(-scaled_logit)))

    def _fit_stacking_weights(
        self, features: np.ndarray, labels: np.ndarray
    ) -> None:
        """
        Fit simple logistic regression stacking weights.

        Uses basic gradient descent to avoid importing sklearn.
        """
        n_features = features.shape[1]
        weights = np.zeros(n_features)
        bias = 0.0
        lr = 0.1

        for _ in range(100):
            logits = features @ weights + bias
            preds = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
            error = preds - labels

            grad_w = (features.T @ error) / len(labels)
            grad_b = float(np.mean(error))

            weights -= lr * grad_w
            bias -= lr * grad_b

        self._stacking_weights = weights
        self._stacking_bias = bias

        logger.info(
            "Stacking meta-learner fitted",
            weights=weights.tolist(),
            bias=round(bias, 4),
        )
