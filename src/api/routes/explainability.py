"""
API routes for model explainability.

Provides endpoints for:
- SHAP explanations (single sample)
- LIME explanations (single sample)
- Byte-level importance analysis
- Comprehensive HTML reports
- Global feature importance
"""

import time
import hashlib
from typing import Optional, Dict, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
import base64

from src.api.auth import verify_api_key
from src.explainability import (
    SHAPExplainer,
    LIMEExplainer,
    ByteImportanceAnalyzer,
    ExplainabilityVisualizer,
)

logger = structlog.get_logger()
router = APIRouter(prefix="/api/v1/ml/explain")

# Global explainer instances (initialized lazily)
_shap_explainer: Optional[SHAPExplainer] = None
_lime_explainer: Optional[LIMEExplainer] = None
_byte_analyzer: Optional[ByteImportanceAnalyzer] = None
_visualizer: Optional[ExplainabilityVisualizer] = None


# -----------------------------------------------------------------------
# Schemas
# -----------------------------------------------------------------------


class ExplainRequest(BaseModel):
    """Request for model explanation."""

    sha256: str = Field(..., description="SHA256 hash of the binary")
    binary_content: str = Field(..., description="Base64 encoded binary content")
    model_version: Optional[str] = Field(
        default=None,
        description="Specific model version to use (default: latest)",
    )
    methods: list[str] = Field(
        default=["shap", "lime"],
        description="Explanation methods to use",
    )
    generate_visualizations: bool = Field(
        default=True,
        description="Generate visualization images",
    )
    generate_html_report: bool = Field(
        default=False,
        description="Generate comprehensive HTML report",
    )

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        v = v.lower().strip()
        if len(v) != 64:
            raise ValueError("SHA256 must be 64 characters")
        try:
            bytes.fromhex(v)
        except ValueError:
            raise ValueError("SHA256 must be valid hex string")
        return v

    @field_validator("binary_content")
    @classmethod
    def validate_binary_content(cls, v: str) -> str:
        try:
            base64.b64decode(v)
        except Exception:
            raise ValueError("binary_content must be valid base64")
        return v

    def get_binary_bytes(self) -> bytes:
        """Decode and return binary content as bytes."""
        return base64.b64decode(self.binary_content)


class ExplainResponse(BaseModel):
    """Response with model explanations."""

    sha256: str
    prediction: str
    confidence: float
    shap_explanation: Optional[Dict[str, Any]] = None
    lime_explanation: Optional[Dict[str, Any]] = None
    byte_analysis: Optional[Dict[str, Any]] = None
    visualizations: Optional[Dict[str, str]] = None
    html_report: Optional[str] = None
    computation_time_ms: float
    from_cache: bool = Field(
        default=False,
        description="Whether result was retrieved from cache",
    )


# -----------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------


async def _get_model():
    """Get the active model instance."""
    from src.api.server import get_model
    return get_model()


async def _get_explainers(model):
    """Initialize and get explainer instances."""
    global _shap_explainer, _lime_explainer, _byte_analyzer, _visualizer

    if _shap_explainer is None:
        logger.info("Initializing SHAP explainer")
        _shap_explainer = SHAPExplainer(
            model=model,
            model_type="smell",
            background_samples=50,
            cache_size=100,
        )

    if _lime_explainer is None:
        logger.info("Initializing LIME explainer")
        _lime_explainer = LIMEExplainer(
            model=model,
            model_type="smell",
            num_samples=1000,
            num_features=10,
            cache_size=50,
        )

    if _byte_analyzer is None:
        logger.info("Initializing byte importance analyzer")
        _byte_analyzer = ByteImportanceAnalyzer(model=model)

    if _visualizer is None:
        logger.info("Initializing visualizer")
        _visualizer = ExplainabilityVisualizer()

    return _shap_explainer, _lime_explainer, _byte_analyzer, _visualizer


# -----------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------


@router.post("", response_model=ExplainResponse, dependencies=[Depends(verify_api_key)])
async def explain_prediction(
    request: ExplainRequest,
    model=Depends(_get_model),
) -> ExplainResponse:
    """
    Generate comprehensive explanation for a binary sample prediction.

    Combines SHAP, LIME, and byte-level analysis to provide interpretable
    insights into why the model classified the sample as malicious or benign.

    Methods:
    - SHAP: Feature importance using Shapley values
    - LIME: Local interpretable model-agnostic explanations
    - Byte analysis: Identifies suspicious byte regions and strings

    Optional visualizations include force plots, waterfall plots, heatmaps,
    and annotated hex dumps.
    """
    start_time = time.time()

    try:
        logger.info(
            "Processing explainability request",
            sha256=request.sha256[:16] + "...",
            methods=request.methods,
            visualizations=request.generate_visualizations,
        )

        # Get binary data
        binary_data = request.get_binary_bytes()

        # Get prediction first
        prediction_result = model.predict(binary_data)

        # Initialize explainers
        shap_explainer, lime_explainer, byte_analyzer, visualizer = await _get_explainers(model)

        # Generate explanations
        shap_explanation = None
        lime_explanation = None
        byte_analysis = None

        # SHAP explanation
        if "shap" in request.methods:
            try:
                logger.info("Generating SHAP explanation")
                shap_explanation = shap_explainer.explain(
                    binary_data,
                    method="auto",
                    timeout=60.0,
                )
            except Exception as e:
                logger.warning(f"SHAP explanation failed: {e}")
                shap_explanation = {"error": str(e)}

        # LIME explanation
        if "lime" in request.methods:
            try:
                logger.info("Generating LIME explanation")
                lime_explanation = lime_explainer.explain(
                    binary_data,
                    num_superpixels=64,
                    timeout=60.0,
                )
            except Exception as e:
                logger.warning(f"LIME explanation failed: {e}")
                lime_explanation = {"error": str(e)}

        # Byte analysis (always included)
        try:
            logger.info("Analyzing byte-level importance")

            # Extract SHAP values and LIME weights if available
            import numpy as np

            shap_values = None
            if shap_explanation and "shap_values" in shap_explanation:
                shap_values = np.array(shap_explanation["shap_values"])

            lime_weights = None
            if lime_explanation and "feature_weights" in lime_explanation:
                lime_weights = lime_explanation["feature_weights"]

            byte_analysis = byte_analyzer.analyze(
                binary_data,
                shap_values=shap_values,
                lime_weights=lime_weights,
            )
        except Exception as e:
            logger.warning(f"Byte analysis failed: {e}")
            byte_analysis = {"error": str(e)}

        # Generate visualizations
        visualizations = {}
        if request.generate_visualizations:
            try:
                logger.info("Generating visualizations")

                # SHAP visualizations
                if shap_explanation and "shap_values" in shap_explanation:
                    import numpy as np

                    shap_vals = np.array(shap_explanation["shap_values"])
                    base_val = shap_explanation.get("base_value", 0.5)

                    visualizations["force_plot"] = visualizer.create_force_plot(
                        shap_vals,
                        base_val,
                        prediction=prediction_result["prediction"],
                    )

                    visualizations["waterfall_plot"] = visualizer.create_waterfall_plot(
                        shap_vals,
                        base_val,
                    )

                # LIME visualizations
                if lime_explanation and "explanation_mask" in lime_explanation:
                    from src.preprocessing.binary_to_image import binary_to_image
                    import numpy as np

                    image = binary_to_image(binary_data, size=64)
                    mask = np.array(lime_explanation["explanation_mask"])

                    visualizations["lime_heatmap"] = visualizer.create_lime_heatmap(
                        image,
                        mask,
                    )

                # Byte importance hex dump
                if byte_analysis and "byte_scores" in byte_analysis:
                    import numpy as np

                    byte_scores = np.array(byte_analysis["byte_scores"])
                    if len(byte_scores) < len(binary_data):
                        # Pad to full length
                        byte_scores = np.pad(
                            byte_scores,
                            (0, len(binary_data) - len(byte_scores)),
                            constant_values=0,
                        )

                    visualizations["hex_dump"] = visualizer.create_byte_importance_hexdump(
                        binary_data,
                        byte_scores,
                        max_bytes=512,
                    )

                # Entropy visualization
                if byte_analysis and "entropy_map" in byte_analysis:
                    visualizations["entropy_plot"] = visualizer.create_entropy_visualization(
                        byte_analysis["entropy_map"],
                    )

            except Exception as e:
                logger.warning(f"Visualization generation failed: {e}")

        # Generate HTML report
        html_report = None
        if request.generate_html_report:
            try:
                logger.info("Generating HTML report")

                sample_info = {
                    "sha256": request.sha256,
                    "prediction": prediction_result["prediction"],
                    "confidence": prediction_result["confidence"],
                    "file_size": len(binary_data),
                }

                html_report = visualizer.create_html_report(
                    sample_info,
                    shap_explanation or {},
                    lime_explanation or {},
                    byte_analysis or {},
                    visualizations,
                )
            except Exception as e:
                logger.warning(f"HTML report generation failed: {e}")

        elapsed = time.time() - start_time

        # Check if any results were from cache
        from_cache = (
            (shap_explanation and shap_explanation.get("from_cache", False))
            or (lime_explanation and lime_explanation.get("from_cache", False))
        )

        response = ExplainResponse(
            sha256=request.sha256,
            prediction=prediction_result["prediction"],
            confidence=prediction_result["confidence"],
            shap_explanation=shap_explanation,
            lime_explanation=lime_explanation,
            byte_analysis=byte_analysis,
            visualizations=visualizations if request.generate_visualizations else None,
            html_report=html_report,
            computation_time_ms=elapsed * 1000,
            from_cache=from_cache,
        )

        logger.info(
            "Explainability request completed",
            sha256=request.sha256[:16] + "...",
            methods=request.methods,
            computation_time_ms=round(elapsed * 1000, 2),
            from_cache=from_cache,
        )

        return response

    except Exception as e:
        logger.error(
            "Explainability request failed",
            sha256=request.sha256[:16] + "...",
            error=str(e),
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail=f"Explainability generation failed: {str(e)}",
        )


@router.get("/methods")
async def list_explanation_methods():
    """
    List available explanation methods and their descriptions.
    """
    return {
        "methods": [
            {
                "name": "shap",
                "description": "SHAP (SHapley Additive exPlanations) - Game theory-based feature importance",
                "variants": ["deep", "kernel"],
                "suitable_for": ["neural_networks", "any_model"],
                "computation_time": "medium",
            },
            {
                "name": "lime",
                "description": "LIME (Local Interpretable Model-agnostic Explanations) - Local linear approximation",
                "variants": ["image", "byte_range"],
                "suitable_for": ["any_model"],
                "computation_time": "high",
            },
            {
                "name": "byte_analysis",
                "description": "Byte-level importance analysis - Identifies suspicious bytes and regions",
                "variants": ["gradient", "perturbation"],
                "suitable_for": ["binary_classification"],
                "computation_time": "medium",
            },
        ],
        "visualizations": [
            "force_plot",
            "waterfall_plot",
            "summary_plot",
            "lime_heatmap",
            "entropy_plot",
            "hex_dump",
        ],
    }


@router.post("/shap", dependencies=[Depends(verify_api_key)])
async def explain_shap(
    request: ExplainRequest,
    method: str = Query("auto", description="SHAP method: auto, deep, kernel"),
    model=Depends(_get_model),
):
    """
    Generate SHAP explanation only.

    Faster than full explanation if you only need SHAP values.
    """
    try:
        binary_data = request.get_binary_bytes()

        shap_explainer, _, _, _ = await _get_explainers(model)

        shap_explanation = shap_explainer.explain(
            binary_data,
            method=method,
            timeout=60.0,
        )

        return {
            "sha256": request.sha256,
            "shap_explanation": shap_explanation,
        }

    except Exception as e:
        logger.error(f"SHAP explanation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/lime", dependencies=[Depends(verify_api_key)])
async def explain_lime(
    request: ExplainRequest,
    num_superpixels: int = Query(64, description="Number of superpixels for segmentation"),
    model=Depends(_get_model),
):
    """
    Generate LIME explanation only.

    Faster than full explanation if you only need LIME results.
    """
    try:
        binary_data = request.get_binary_bytes()

        _, lime_explainer, _, _ = await _get_explainers(model)

        lime_explanation = lime_explainer.explain(
            binary_data,
            num_superpixels=num_superpixels,
            timeout=60.0,
        )

        return {
            "sha256": request.sha256,
            "lime_explanation": lime_explanation,
        }

    except Exception as e:
        logger.error(f"LIME explanation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/byte-importance", dependencies=[Depends(verify_api_key)])
async def analyze_byte_importance(
    request: ExplainRequest,
    model=Depends(_get_model),
):
    """
    Analyze byte-level importance.

    Identifies suspicious bytes, regions, strings, and PE features.
    """
    try:
        binary_data = request.get_binary_bytes()

        _, _, byte_analyzer, _ = await _get_explainers(model)

        byte_analysis = byte_analyzer.analyze(binary_data)

        return {
            "sha256": request.sha256,
            "byte_analysis": byte_analysis,
        }

    except Exception as e:
        logger.error(f"Byte analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/cache", dependencies=[Depends(verify_api_key)])
async def clear_cache(
    model=Depends(_get_model),
):
    """
    Clear explainability caches.

    Useful for freeing memory or forcing fresh explanations.
    """
    try:
        shap_explainer, lime_explainer, _, _ = await _get_explainers(model)

        shap_explainer.clear_cache()
        lime_explainer.clear_cache()

        logger.info("Explainability caches cleared")

        return {
            "status": "success",
            "message": "Caches cleared",
        }

    except Exception as e:
        logger.error(f"Cache clearing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def get_explainability_stats(model=Depends(_get_model)):
    """
    Get statistics about explainability module.

    Returns cache sizes, hit rates, and performance metrics.
    """
    try:
        shap_explainer, lime_explainer, _, _ = await _get_explainers(model)

        return {
            "shap": {
                "cache_size": len(shap_explainer.shap_cache),
                "cache_max_size": shap_explainer.shap_cache.maxsize,
                "background_samples": shap_explainer.background_samples,
            },
            "lime": {
                "cache_size": len(lime_explainer.lime_cache),
                "cache_max_size": lime_explainer.lime_cache.maxsize,
                "num_samples": lime_explainer.num_samples,
            },
        }

    except Exception as e:
        logger.error(f"Stats retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
