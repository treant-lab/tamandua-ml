"""
SHAP (SHapley Additive exPlanations) explainer for model transparency.

Provides model-agnostic and model-specific explanations:
- KernelSHAP: Model-agnostic for any black-box model
- DeepSHAP: Optimized for neural networks
- Global feature importance across all predictions
- Local explanations for individual predictions
"""

import time
from typing import Dict, List, Optional, Any, Tuple
from functools import lru_cache

import numpy as np
import torch
import structlog
from cachetools import TTLCache

logger = structlog.get_logger()


class SHAPExplainer:
    """
    SHAP explainer for Malware-SMELL and ByteTransformer models.

    Uses different SHAP variants based on model architecture:
    - DeepSHAP for neural networks (VGG-19, ByteTransformer)
    - KernelSHAP for ensemble predictions

    Caches SHAP values for performance.
    """

    def __init__(
        self,
        model: Any,
        model_type: str = "smell",
        background_samples: int = 50,
        cache_size: int = 100,
        cache_ttl: int = 3600,
    ):
        """
        Initialize SHAP explainer.

        Args:
            model: Model instance (MalwareSMELLModel or ByteTransformerInference)
            model_type: Type of model ("smell", "transformer", "ensemble")
            background_samples: Number of background samples for SHAP
            cache_size: Number of SHAP explanations to cache
            cache_ttl: Cache TTL in seconds (default 1 hour)
        """
        self.model = model
        self.model_type = model_type
        self.background_samples = background_samples

        # Cache for SHAP values (key: binary_hash -> SHAP values)
        self.shap_cache: TTLCache = TTLCache(maxsize=cache_size, ttl=cache_ttl)

        # Background dataset for SHAP (will be populated lazily)
        self.background_data: Optional[np.ndarray] = None
        self.background_embeddings: Optional[np.ndarray] = None

        # SHAP explainer instances (created lazily)
        self._deep_explainer = None
        self._kernel_explainer = None

        logger.info(
            "SHAP explainer initialized",
            model_type=model_type,
            background_samples=background_samples,
            cache_size=cache_size,
        )

    def explain(
        self,
        binary_data: bytes,
        method: str = "auto",
        timeout: float = 60.0,
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a binary sample.

        Args:
            binary_data: Raw binary content
            method: SHAP method ("auto", "deep", "kernel")
            timeout: Maximum time in seconds for explanation

        Returns:
            Dictionary with SHAP values and feature importance
        """
        import hashlib

        start_time = time.time()

        # Check cache
        binary_hash = hashlib.sha256(binary_data).hexdigest()
        if binary_hash in self.shap_cache:
            logger.debug("SHAP values found in cache", hash=binary_hash[:16])
            cached = self.shap_cache[binary_hash]
            cached["from_cache"] = True
            return cached

        try:
            # Select method
            if method == "auto":
                method = "deep" if self.model_type in ["smell", "transformer"] else "kernel"

            logger.info(
                "Generating SHAP explanation",
                method=method,
                model_type=self.model_type,
                binary_size=len(binary_data),
            )

            # Generate explanation
            if method == "deep":
                shap_values, base_value = self._explain_deep(binary_data, timeout)
            elif method == "kernel":
                shap_values, base_value = self._explain_kernel(binary_data, timeout)
            else:
                raise ValueError(f"Unknown SHAP method: {method}")

            # Calculate feature importance
            feature_importance = self._calculate_feature_importance(shap_values)

            # Get top contributing features
            top_features = self._get_top_features(shap_values, top_k=20)

            elapsed = time.time() - start_time

            result = {
                "shap_values": shap_values.tolist() if isinstance(shap_values, np.ndarray) else shap_values,
                "base_value": float(base_value) if isinstance(base_value, (np.ndarray, np.float32, np.float64)) else base_value,
                "feature_importance": feature_importance,
                "top_features": top_features,
                "method": method,
                "model_type": self.model_type,
                "computation_time_ms": elapsed * 1000,
                "from_cache": False,
            }

            # Cache result
            self.shap_cache[binary_hash] = result

            logger.info(
                "SHAP explanation generated",
                method=method,
                computation_time_ms=round(elapsed * 1000, 2),
            )

            return result

        except TimeoutError:
            logger.warning("SHAP explanation timed out", timeout=timeout)
            raise
        except Exception as e:
            logger.error("SHAP explanation failed", error=str(e), exc_info=True)
            raise

    def _explain_deep(
        self,
        binary_data: bytes,
        timeout: float,
    ) -> Tuple[np.ndarray, float]:
        """
        Generate DeepSHAP explanation for neural network models.

        Uses gradient-based approximation for efficient computation.
        """
        try:
            import shap
        except ImportError:
            raise ImportError(
                "SHAP library not installed. Install with: pip install shap"
            )

        # Ensure background data is initialized
        if self.background_embeddings is None:
            self._initialize_background_data()

        # Get model prediction function
        if self.model_type == "smell":
            predict_fn = self._smell_predict_fn
        elif self.model_type == "transformer":
            predict_fn = self._transformer_predict_fn
        else:
            raise ValueError(f"DeepSHAP not supported for model type: {self.model_type}")

        # Create DeepExplainer (using background embeddings)
        if self._deep_explainer is None:
            logger.debug("Creating DeepSHAP explainer")
            # Use background embeddings as reference
            self._deep_explainer = shap.DeepExplainer(
                predict_fn,
                torch.tensor(self.background_embeddings[:10], dtype=torch.float32).to(self.model.device),
            )

        # Get embedding for this sample
        embedding = self._get_embedding(binary_data)

        # Calculate SHAP values
        start = time.time()
        embedding_tensor = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0).to(self.model.device)

        with torch.no_grad():
            shap_values = self._deep_explainer.shap_values(embedding_tensor)

        if time.time() - start > timeout:
            raise TimeoutError("DeepSHAP computation exceeded timeout")

        # Extract values
        if isinstance(shap_values, list):
            shap_values = shap_values[0]  # Take first class (malicious)

        if isinstance(shap_values, torch.Tensor):
            shap_values = shap_values.cpu().numpy()

        shap_values = shap_values.flatten()

        # Base value (expected prediction on background)
        base_value = self._calculate_base_value(predict_fn)

        return shap_values, base_value

    def _explain_kernel(
        self,
        binary_data: bytes,
        timeout: float,
    ) -> Tuple[np.ndarray, float]:
        """
        Generate KernelSHAP explanation (model-agnostic).

        Works for any model but slower than DeepSHAP.
        Uses perturbation-based approximation.
        """
        try:
            import shap
        except ImportError:
            raise ImportError(
                "SHAP library not installed. Install with: pip install shap"
            )

        # Ensure background data is initialized
        if self.background_data is None:
            self._initialize_background_data()

        # Get prediction function
        predict_fn = self._get_predict_fn()

        # Create KernelExplainer
        if self._kernel_explainer is None:
            logger.debug("Creating KernelSHAP explainer")
            self._kernel_explainer = shap.KernelExplainer(
                predict_fn,
                self.background_data[:20],  # Use subset for speed
            )

        # Convert binary to feature vector
        features = self._binary_to_features(binary_data)

        # Calculate SHAP values
        start = time.time()
        shap_values = self._kernel_explainer.shap_values(
            features.reshape(1, -1),
            nsamples=100,  # Number of perturbations
        )

        if time.time() - start > timeout:
            raise TimeoutError("KernelSHAP computation exceeded timeout")

        # Extract values
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values = shap_values.flatten()

        # Base value
        base_value = self._kernel_explainer.expected_value
        if isinstance(base_value, list):
            base_value = base_value[0]

        return shap_values, base_value

    def _get_embedding(self, binary_data: bytes) -> np.ndarray:
        """Get latent embedding for binary sample."""
        from src.preprocessing.binary_to_image import binary_to_image

        if self.model_type == "smell":
            # Convert to image and encode
            image = binary_to_image(binary_data, size=self.model.image_size)
            embedding = self.model._encode_image(image)
            return embedding
        elif self.model_type == "transformer":
            # Get transformer embedding
            # Note: ByteTransformer uses byte sequences, not embeddings
            # For SHAP, we'll use byte-level features
            return self._binary_to_features(binary_data)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _binary_to_features(self, binary_data: bytes, max_bytes: int = 4096) -> np.ndarray:
        """
        Convert binary to feature vector.

        Uses first N bytes as features (normalized).
        """
        # Take first max_bytes
        byte_array = np.frombuffer(binary_data[:max_bytes], dtype=np.uint8)

        # Pad if needed
        if len(byte_array) < max_bytes:
            byte_array = np.pad(byte_array, (0, max_bytes - len(byte_array)), constant_values=0)

        # Normalize to [0, 1]
        return byte_array.astype(np.float32) / 255.0

    def _smell_predict_fn(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Prediction function for SMELL model (operates on embeddings)."""
        with torch.no_grad():
            # embeddings: [batch_size, latent_dim]
            outputs = []
            for emb in embeddings:
                emb_np = emb.cpu().numpy()
                sim_score, dissim_score = self.model._calculate_s_space_scores(emb_np)
                # Return probability of malicious
                outputs.append(dissim_score)

            return torch.tensor(outputs, dtype=torch.float32)

    def _transformer_predict_fn(self, byte_sequences: torch.Tensor) -> torch.Tensor:
        """Prediction function for ByteTransformer model."""
        with torch.no_grad():
            # byte_sequences: [batch_size, seq_len]
            # Convert to bytes and predict
            outputs = []
            for seq in byte_sequences:
                seq_np = (seq.cpu().numpy() * 255).astype(np.uint8)
                binary_data = seq_np.tobytes()
                result = self.model.predict(binary_data)
                outputs.append(result["confidence"])

            return torch.tensor(outputs, dtype=torch.float32)

    def _get_predict_fn(self):
        """Get model-agnostic prediction function for KernelSHAP."""
        def predict(features: np.ndarray) -> np.ndarray:
            """Predict function that takes feature vectors."""
            predictions = []
            for feature_vec in features:
                # Convert features back to bytes
                byte_data = (feature_vec * 255).astype(np.uint8).tobytes()

                # Get prediction
                if self.model_type == "smell":
                    result = self.model.predict(byte_data)
                elif self.model_type == "transformer":
                    result = self.model.predict(byte_data)
                else:
                    raise ValueError(f"Unknown model type: {self.model_type}")

                # Return probability of malicious
                if result["prediction"] == "malicious":
                    predictions.append(result["confidence"])
                else:
                    predictions.append(1.0 - result["confidence"])

            return np.array(predictions)

        return predict

    def _initialize_background_data(self):
        """Initialize background dataset for SHAP."""
        logger.info("Initializing background data for SHAP")

        # Generate synthetic background samples
        # In production, would use actual benign samples
        np.random.seed(42)

        if self.model_type == "smell":
            # Use reference embeddings if available
            if hasattr(self.model, "reference_embeddings") and self.model.reference_embeddings is not None:
                self.background_embeddings = self.model.reference_embeddings[:self.background_samples]
                logger.info(
                    "Using reference embeddings as background",
                    count=len(self.background_embeddings),
                )
            else:
                # Generate random embeddings in latent space
                self.background_embeddings = np.random.randn(
                    self.background_samples,
                    self.model.latent_dim,
                ).astype(np.float32)
                logger.warning("Using random embeddings as background (no reference data)")

        # Also create background byte features for KernelSHAP
        self.background_data = np.random.rand(self.background_samples, 4096).astype(np.float32)

    def _calculate_base_value(self, predict_fn) -> float:
        """Calculate base value (expected prediction on background)."""
        if self.background_embeddings is None:
            return 0.5

        # Average prediction on background samples
        with torch.no_grad():
            bg_tensor = torch.tensor(
                self.background_embeddings[:10],
                dtype=torch.float32,
            ).to(self.model.device)
            predictions = predict_fn(bg_tensor)
            return float(predictions.mean().cpu())

    def _calculate_feature_importance(self, shap_values: np.ndarray) -> Dict[str, float]:
        """
        Calculate global feature importance from SHAP values.

        Returns importance scores for feature groups.
        """
        # Take absolute values
        abs_shap = np.abs(shap_values)

        # For SMELL model, features are latent dimensions
        if self.model_type == "smell":
            return {
                "mean_importance": float(abs_shap.mean()),
                "max_importance": float(abs_shap.max()),
                "total_importance": float(abs_shap.sum()),
                "std_importance": float(abs_shap.std()),
            }

        # For byte-level models, group by byte ranges
        total = abs_shap.sum()
        if total == 0:
            total = 1.0

        n = len(abs_shap)
        chunk_size = max(1, n // 8)  # Divide into 8 regions

        importance = {}
        for i in range(0, n, chunk_size):
            chunk = abs_shap[i:i + chunk_size]
            chunk_name = f"bytes_{i}_{i + chunk_size}"
            importance[chunk_name] = float(chunk.sum() / total)

        return importance

    def _get_top_features(
        self,
        shap_values: np.ndarray,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Get top contributing features.

        Returns list of features with their SHAP values.
        """
        # Get top k by absolute value
        abs_values = np.abs(shap_values)
        top_indices = np.argsort(abs_values)[-top_k:][::-1]

        top_features = []
        for idx in top_indices:
            top_features.append({
                "feature_index": int(idx),
                "shap_value": float(shap_values[idx]),
                "absolute_value": float(abs_values[idx]),
                "direction": "positive" if shap_values[idx] > 0 else "negative",
            })

        return top_features

    def global_feature_importance(
        self,
        samples: List[bytes],
        max_samples: int = 100,
    ) -> Dict[str, Any]:
        """
        Calculate global feature importance across multiple samples.

        Args:
            samples: List of binary samples
            max_samples: Maximum number of samples to analyze

        Returns:
            Dictionary with aggregated feature importance
        """
        logger.info(
            "Calculating global feature importance",
            num_samples=min(len(samples), max_samples),
        )

        all_shap_values = []

        for i, binary_data in enumerate(samples[:max_samples]):
            try:
                result = self.explain(binary_data, method="auto")
                all_shap_values.append(np.array(result["shap_values"]))
            except Exception as e:
                logger.warning(f"Failed to explain sample {i}", error=str(e))
                continue

        if not all_shap_values:
            return {"error": "No samples could be explained"}

        # Stack all SHAP values
        stacked = np.stack(all_shap_values)  # [n_samples, n_features]

        # Calculate mean absolute SHAP values
        mean_abs_shap = np.abs(stacked).mean(axis=0)

        # Calculate feature importance
        total = mean_abs_shap.sum()
        feature_importance = mean_abs_shap / total if total > 0 else mean_abs_shap

        # Get top features
        top_k = 30
        top_indices = np.argsort(feature_importance)[-top_k:][::-1]

        top_features = [
            {
                "feature_index": int(idx),
                "importance": float(feature_importance[idx]),
                "mean_shap_value": float(stacked[:, idx].mean()),
                "std_shap_value": float(stacked[:, idx].std()),
            }
            for idx in top_indices
        ]

        return {
            "num_samples": len(all_shap_values),
            "num_features": len(feature_importance),
            "top_features": top_features,
            "overall_importance": {
                "mean": float(mean_abs_shap.mean()),
                "max": float(mean_abs_shap.max()),
                "std": float(mean_abs_shap.std()),
            },
        }

    def clear_cache(self):
        """Clear SHAP value cache."""
        self.shap_cache.clear()
        logger.info("SHAP cache cleared")
