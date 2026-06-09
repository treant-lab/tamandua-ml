"""
API endpoints for adversarial input detection.

Provides multi-layer adversarial detection for ML inference:
- Layer 1 (bounds): <5ms fast rejection
- Layer 2 (anomaly): <50ms feature anomaly
- Layer 3 (signature): <200ms perturbation detection
"""

from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.ai_security import (
    AdversarialDetector,
    AdversarialConfig,
)
from src.monitoring import BaselineManager

router = APIRouter(prefix="/adversarial", tags=["adversarial"])

# Global instances
_detector: Optional[AdversarialDetector] = None
_baseline_manager: Optional[BaselineManager] = None


class AdversarialCheckRequest(BaseModel):
    """Request to check for adversarial input."""

    features: List[float] = Field(..., description="Input feature vector")
    reference_features: Optional[List[float]] = Field(
        None, description="Clean reference for perturbation detection"
    )
    run_all_layers: bool = Field(
        False, description="Run all detection layers"
    )


class AdversarialCheckResponse(BaseModel):
    """Response from adversarial check."""

    is_adversarial: bool
    adversarial_type: str
    confidence: float
    detection_layer: str
    latency_ms: float
    details: dict


class BatchCheckRequest(BaseModel):
    """Request to check multiple inputs."""

    requests: List[AdversarialCheckRequest]


class ConfigUpdateRequest(BaseModel):
    """Request to update detection config."""

    bounds_enabled: Optional[bool] = None
    bounds_margin: Optional[float] = None
    anomaly_enabled: Optional[bool] = None
    zscore_threshold: Optional[float] = None
    anomaly_feature_threshold: Optional[float] = None
    signature_enabled: Optional[bool] = None
    linf_epsilon: Optional[float] = None
    sparsity_threshold: Optional[float] = None
    uniformity_threshold: Optional[float] = None


def init_adversarial_detector(baseline_dir: str = "baselines") -> None:
    """Initialize adversarial detector with baselines."""
    global _detector, _baseline_manager

    _baseline_manager = BaselineManager(baseline_dir=baseline_dir)
    _baseline_manager.load_all()

    _detector = AdversarialDetector(
        feature_baselines=_baseline_manager.feature_baselines
    )


@router.post("/check", response_model=AdversarialCheckResponse)
async def check_adversarial(request: AdversarialCheckRequest) -> AdversarialCheckResponse:
    """
    Check if input is adversarial.

    Runs multi-layer detection:
    - Layer 1 (bounds): <5ms
    - Layer 2 (anomaly): <50ms
    - Layer 3 (signature): <200ms
    """
    if _detector is None:
        init_adversarial_detector()

    import numpy as np

    features = np.array(request.features)
    reference = np.array(request.reference_features) if request.reference_features else None

    result = _detector.detect(
        input_features=features,
        reference_input=reference,
        run_all_layers=request.run_all_layers,
    )

    return AdversarialCheckResponse(
        is_adversarial=result.is_adversarial,
        adversarial_type=result.adversarial_type.value,
        confidence=result.confidence,
        detection_layer=result.detection_layer.value,
        latency_ms=result.latency_ms,
        details=result.details,
    )


@router.post("/batch-check")
async def batch_check(request: BatchCheckRequest) -> List[AdversarialCheckResponse]:
    """Check multiple inputs for adversarial patterns."""
    if _detector is None:
        init_adversarial_detector()

    import numpy as np

    results = []
    for req in request.requests:
        features = np.array(req.features)
        reference = np.array(req.reference_features) if req.reference_features else None

        result = _detector.detect(features, reference, req.run_all_layers)

        results.append(AdversarialCheckResponse(
            is_adversarial=result.is_adversarial,
            adversarial_type=result.adversarial_type.value,
            confidence=result.confidence,
            detection_layer=result.detection_layer.value,
            latency_ms=result.latency_ms,
            details=result.details,
        ))

    return results


@router.get("/statistics")
async def get_statistics() -> dict:
    """Get adversarial detection statistics."""
    if _detector is None:
        return {"status": "not_initialized"}

    return _detector.stats


@router.post("/config")
async def update_config(request: ConfigUpdateRequest) -> dict:
    """Update adversarial detection configuration."""
    if _detector is None:
        init_adversarial_detector()

    config = _detector.config

    if request.bounds_enabled is not None:
        config.bounds_enabled = request.bounds_enabled
    if request.bounds_margin is not None:
        config.bounds_margin = request.bounds_margin
    if request.anomaly_enabled is not None:
        config.anomaly_enabled = request.anomaly_enabled
    if request.zscore_threshold is not None:
        config.zscore_threshold = request.zscore_threshold
    if request.anomaly_feature_threshold is not None:
        config.anomaly_feature_threshold = request.anomaly_feature_threshold
    if request.signature_enabled is not None:
        config.signature_enabled = request.signature_enabled
    if request.linf_epsilon is not None:
        config.linf_epsilon = request.linf_epsilon
    if request.sparsity_threshold is not None:
        config.sparsity_threshold = request.sparsity_threshold
    if request.uniformity_threshold is not None:
        config.uniformity_threshold = request.uniformity_threshold

    return {
        "status": "updated",
        "config": {
            "bounds_enabled": config.bounds_enabled,
            "bounds_margin": config.bounds_margin,
            "anomaly_enabled": config.anomaly_enabled,
            "zscore_threshold": config.zscore_threshold,
            "anomaly_feature_threshold": config.anomaly_feature_threshold,
            "signature_enabled": config.signature_enabled,
            "linf_epsilon": config.linf_epsilon,
            "sparsity_threshold": config.sparsity_threshold,
            "uniformity_threshold": config.uniformity_threshold,
        }
    }


@router.get("/config")
async def get_config() -> dict:
    """Get current adversarial detection configuration."""
    if _detector is None:
        init_adversarial_detector()

    config = _detector.config
    return {
        "bounds_enabled": config.bounds_enabled,
        "bounds_margin": config.bounds_margin,
        "anomaly_enabled": config.anomaly_enabled,
        "zscore_threshold": config.zscore_threshold,
        "anomaly_feature_threshold": config.anomaly_feature_threshold,
        "signature_enabled": config.signature_enabled,
        "linf_epsilon": config.linf_epsilon,
        "sparsity_threshold": config.sparsity_threshold,
        "uniformity_threshold": config.uniformity_threshold,
    }


@router.post("/baselines/reload")
async def reload_baselines() -> dict:
    """Reload feature baselines from disk."""
    if _baseline_manager is None or _detector is None:
        init_adversarial_detector()
        return {"status": "initialized"}

    _baseline_manager.load_all()
    _detector.set_baselines(_baseline_manager.feature_baselines)

    return {
        "status": "reloaded",
        "features_loaded": len(_baseline_manager.feature_baselines),
    }
