"""
LIME (Local Interpretable Model-agnostic Explanations) explainer.

Provides interpretable explanations for binary malware classification:
- Image-based LIME for visualizing malicious regions
- Superpixel segmentation for binary images
- Perturbation-based local linear approximation
- Byte-range importance analysis
"""

import time
from typing import Dict, List, Optional, Any, Tuple
from functools import lru_cache

import numpy as np
import structlog
from cachetools import TTLCache

logger = structlog.get_logger()


class LIMEExplainer:
    """
    LIME explainer for binary malware classification.

    Uses image-based LIME to explain which regions of the binary
    (visualized as image) contribute most to the malicious classification.
    """

    def __init__(
        self,
        model: Any,
        model_type: str = "smell",
        num_samples: int = 1000,
        num_features: int = 10,
        cache_size: int = 50,
        cache_ttl: int = 1800,
    ):
        """
        Initialize LIME explainer.

        Args:
            model: Model instance
            model_type: Type of model ("smell", "transformer", "ensemble")
            num_samples: Number of perturbed samples for LIME
            num_features: Number of features to explain
            cache_size: Number of explanations to cache
            cache_ttl: Cache TTL in seconds (default 30 minutes)
        """
        self.model = model
        self.model_type = model_type
        self.num_samples = num_samples
        self.num_features = num_features

        # Cache for LIME explanations
        self.lime_cache: TTLCache = TTLCache(maxsize=cache_size, ttl=cache_ttl)

        logger.info(
            "LIME explainer initialized",
            model_type=model_type,
            num_samples=num_samples,
            num_features=num_features,
        )

    def explain(
        self,
        binary_data: bytes,
        num_superpixels: int = 64,
        timeout: float = 60.0,
    ) -> Dict[str, Any]:
        """
        Generate LIME explanation for a binary sample.

        Args:
            binary_data: Raw binary content
            num_superpixels: Number of superpixels for segmentation
            timeout: Maximum time in seconds

        Returns:
            Dictionary with LIME explanation and visualization data
        """
        import hashlib

        start_time = time.time()

        # Check cache
        binary_hash = hashlib.sha256(binary_data).hexdigest()
        cache_key = f"{binary_hash}_{num_superpixels}"

        if cache_key in self.lime_cache:
            logger.debug("LIME explanation found in cache", hash=binary_hash[:16])
            cached = self.lime_cache[cache_key]
            cached["from_cache"] = True
            return cached

        try:
            logger.info(
                "Generating LIME explanation",
                binary_size=len(binary_data),
                num_superpixels=num_superpixels,
            )

            # Convert binary to image
            from src.preprocessing.binary_to_image import binary_to_image

            image = binary_to_image(binary_data, size=64)

            # Segment image into superpixels
            segments = self._segment_image(image, num_superpixels)

            # Get base prediction
            base_prediction = self._predict_binary(binary_data)

            # Perturb and predict
            feature_weights = self._explain_instance(
                binary_data,
                image,
                segments,
                timeout,
            )

            # Get top features
            top_features = self._get_top_features(feature_weights)

            # Create explanation mask
            explanation_mask = self._create_explanation_mask(
                segments,
                feature_weights,
            )

            elapsed = time.time() - start_time

            result = {
                "feature_weights": feature_weights,
                "top_features": top_features,
                "explanation_mask": explanation_mask.tolist(),
                "segments": segments.tolist(),
                "num_superpixels": num_superpixels,
                "base_prediction": base_prediction,
                "computation_time_ms": elapsed * 1000,
                "from_cache": False,
            }

            # Cache result
            self.lime_cache[cache_key] = result

            logger.info(
                "LIME explanation generated",
                num_features=len(top_features),
                computation_time_ms=round(elapsed * 1000, 2),
            )

            return result

        except TimeoutError:
            logger.warning("LIME explanation timed out", timeout=timeout)
            raise
        except Exception as e:
            logger.error("LIME explanation failed", error=str(e), exc_info=True)
            raise

    def _segment_image(
        self,
        image: np.ndarray,
        num_segments: int,
    ) -> np.ndarray:
        """
        Segment image into superpixels.

        Uses quickshift or SLIC algorithm for superpixel segmentation.
        Falls back to grid-based segmentation if scikit-image not available.
        """
        try:
            from skimage.segmentation import quickshift

            # Normalize image for segmentation
            if image.max() <= 1.0:
                image_uint8 = (image * 255).astype(np.uint8)
            else:
                image_uint8 = image.astype(np.uint8)

            # Expand to 3 channels if grayscale
            if len(image_uint8.shape) == 2:
                image_rgb = np.stack([image_uint8] * 3, axis=-1)
            else:
                image_rgb = image_uint8

            # Quickshift segmentation
            segments = quickshift(
                image_rgb,
                kernel_size=3,
                max_dist=6,
                ratio=0.5,
            )

            return segments

        except ImportError:
            logger.warning(
                "scikit-image not available, using grid segmentation"
            )
            return self._grid_segmentation(image, num_segments)

    def _grid_segmentation(
        self,
        image: np.ndarray,
        num_segments: int,
    ) -> np.ndarray:
        """
        Fallback grid-based segmentation.

        Divides image into regular grid cells.
        """
        height, width = image.shape[:2]

        # Calculate grid size
        grid_size = int(np.sqrt(num_segments))
        cell_h = height // grid_size
        cell_w = width // grid_size

        segments = np.zeros((height, width), dtype=np.int32)

        segment_id = 0
        for i in range(grid_size):
            for j in range(grid_size):
                y_start = i * cell_h
                y_end = (i + 1) * cell_h if i < grid_size - 1 else height
                x_start = j * cell_w
                x_end = (j + 1) * cell_w if j < grid_size - 1 else width

                segments[y_start:y_end, x_start:x_end] = segment_id
                segment_id += 1

        return segments

    def _explain_instance(
        self,
        binary_data: bytes,
        image: np.ndarray,
        segments: np.ndarray,
        timeout: float,
    ) -> Dict[int, float]:
        """
        Explain instance by perturbing superpixels.

        Creates perturbed versions by masking out different superpixel
        combinations and observing prediction changes.
        """
        start_time = time.time()

        # Get unique segment IDs
        unique_segments = np.unique(segments)
        num_segments = len(unique_segments)

        # Generate perturbations (binary vector indicating which segments to keep)
        np.random.seed(42)
        perturbations = np.random.randint(
            0, 2,
            size=(self.num_samples, num_segments),
        )

        # Always include original (all segments present)
        perturbations[0] = np.ones(num_segments, dtype=int)

        # Get predictions for perturbed samples
        predictions = []
        distances = []

        for i, perturbation in enumerate(perturbations):
            if time.time() - start_time > timeout:
                raise TimeoutError("LIME perturbation exceeded timeout")

            # Create perturbed image
            perturbed_image = self._apply_perturbation(
                image,
                segments,
                perturbation,
                unique_segments,
            )

            # Convert back to binary (approximate)
            perturbed_binary = self._image_to_binary(perturbed_image, len(binary_data))

            # Get prediction
            pred = self._predict_binary(perturbed_binary)

            predictions.append(pred["malicious_prob"])

            # Calculate distance from original (hamming distance)
            distance = np.sum(perturbation != 1) / num_segments
            distances.append(distance)

        # Fit local linear model
        feature_weights = self._fit_linear_model(
            perturbations,
            predictions,
            distances,
        )

        return feature_weights

    def _apply_perturbation(
        self,
        image: np.ndarray,
        segments: np.ndarray,
        perturbation: np.ndarray,
        unique_segments: np.ndarray,
    ) -> np.ndarray:
        """
        Apply perturbation mask to image.

        Masks out (sets to zero) segments where perturbation is 0.
        """
        perturbed = image.copy()

        for seg_idx, keep in enumerate(perturbation):
            if keep == 0:
                # Mask out this segment
                segment_id = unique_segments[seg_idx]
                mask = segments == segment_id
                perturbed[mask] = 0.0

        return perturbed

    def _image_to_binary(
        self,
        image: np.ndarray,
        target_length: int,
    ) -> bytes:
        """
        Convert image back to binary approximation.

        Note: This is an approximation since the original binary structure
        is not preserved. Used for perturbation analysis.
        """
        # Denormalize
        if image.max() <= 1.0:
            byte_array = (image * 255).astype(np.uint8)
        else:
            byte_array = image.astype(np.uint8)

        # Flatten
        byte_array = byte_array.flatten()

        # Truncate or pad to target length
        if len(byte_array) > target_length:
            byte_array = byte_array[:target_length]
        elif len(byte_array) < target_length:
            byte_array = np.pad(
                byte_array,
                (0, target_length - len(byte_array)),
                constant_values=0,
            )

        return byte_array.tobytes()

    def _predict_binary(self, binary_data: bytes) -> Dict[str, float]:
        """
        Get prediction for binary sample.

        Returns probabilities for both classes.
        """
        if self.model_type == "smell":
            result = self.model.predict(binary_data)
            confidence = result["confidence"]
            prediction = result["prediction"]

            if prediction == "malicious":
                malicious_prob = confidence
                benign_prob = 1.0 - confidence
            else:
                benign_prob = confidence
                malicious_prob = 1.0 - confidence

        elif self.model_type == "transformer":
            result = self.model.predict(binary_data)
            if "class_probabilities" in result:
                benign_prob = result["class_probabilities"][0]
                malicious_prob = result["class_probabilities"][1]
            else:
                confidence = result["confidence"]
                if result["prediction"] == "malicious":
                    malicious_prob = confidence
                    benign_prob = 1.0 - confidence
                else:
                    benign_prob = confidence
                    malicious_prob = 1.0 - confidence
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        return {
            "benign_prob": benign_prob,
            "malicious_prob": malicious_prob,
        }

    def _fit_linear_model(
        self,
        perturbations: np.ndarray,
        predictions: np.ndarray,
        distances: np.ndarray,
    ) -> Dict[int, float]:
        """
        Fit local linear model using ridge regression.

        Fits a linear model weighted by distance to original sample.
        """
        from sklearn.linear_model import Ridge

        # Convert to numpy arrays
        X = np.array(perturbations)
        y = np.array(predictions)
        distances = np.array(distances)

        # Calculate sample weights (exponential kernel)
        kernel_width = 0.25
        sample_weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

        # Fit ridge regression
        model = Ridge(alpha=1.0)
        model.fit(X, y, sample_weight=sample_weights)

        # Get feature weights (coefficients)
        coefficients = model.coef_

        # Convert to dictionary
        feature_weights = {
            i: float(coef)
            for i, coef in enumerate(coefficients)
        }

        return feature_weights

    def _get_top_features(
        self,
        feature_weights: Dict[int, float],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Get top contributing features by absolute weight.
        """
        if top_k is None:
            top_k = self.num_features

        # Sort by absolute weight
        sorted_features = sorted(
            feature_weights.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        top_features = []
        for feature_id, weight in sorted_features[:top_k]:
            top_features.append({
                "feature_id": feature_id,
                "weight": weight,
                "direction": "positive" if weight > 0 else "negative",
                "contribution": "malicious" if weight > 0 else "benign",
            })

        return top_features

    def _create_explanation_mask(
        self,
        segments: np.ndarray,
        feature_weights: Dict[int, float],
    ) -> np.ndarray:
        """
        Create explanation mask for visualization.

        Returns heatmap where each superpixel is colored by its weight.
        """
        mask = np.zeros(segments.shape, dtype=np.float32)

        for feature_id, weight in feature_weights.items():
            # Find pixels belonging to this segment
            segment_mask = segments == feature_id
            mask[segment_mask] = weight

        return mask

    def explain_byte_ranges(
        self,
        binary_data: bytes,
        chunk_size: int = 256,
    ) -> Dict[str, Any]:
        """
        Explain importance of byte ranges in the binary.

        Divides binary into chunks and measures importance of each chunk.

        Args:
            binary_data: Raw binary content
            chunk_size: Size of each byte chunk

        Returns:
            Dictionary with byte range importance scores
        """
        logger.info(
            "Explaining byte ranges",
            binary_size=len(binary_data),
            chunk_size=chunk_size,
        )

        # Get base prediction
        base_pred = self._predict_binary(binary_data)
        base_score = base_pred["malicious_prob"]

        # Divide into chunks
        num_chunks = (len(binary_data) + chunk_size - 1) // chunk_size
        chunk_importance = []

        for i in range(num_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, len(binary_data))

            # Create modified version with chunk zeroed out
            modified = bytearray(binary_data)
            modified[start:end] = bytes(end - start)

            # Get prediction
            perturbed_pred = self._predict_binary(bytes(modified))
            perturbed_score = perturbed_pred["malicious_prob"]

            # Calculate importance (change in prediction)
            importance = base_score - perturbed_score

            chunk_importance.append({
                "byte_range": [start, end],
                "importance": float(importance),
                "direction": "malicious" if importance > 0 else "benign",
            })

        # Sort by absolute importance
        chunk_importance.sort(key=lambda x: abs(x["importance"]), reverse=True)

        return {
            "base_prediction": base_pred,
            "chunk_size": chunk_size,
            "num_chunks": num_chunks,
            "chunk_importance": chunk_importance,
            "top_malicious_ranges": [
                c for c in chunk_importance if c["importance"] > 0
            ][:10],
            "top_benign_ranges": [
                c for c in chunk_importance if c["importance"] < 0
            ][:10],
        }

    def clear_cache(self):
        """Clear LIME explanation cache."""
        self.lime_cache.clear()
        logger.info("LIME cache cleared")
