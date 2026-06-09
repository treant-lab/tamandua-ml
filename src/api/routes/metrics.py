"""
Metrics endpoint for Prometheus scraping
"""

from fastapi import APIRouter, Response
from src.metrics import get_metrics, get_content_type, update_system_metrics, update_gpu_metrics

router = APIRouter()


@router.get("/metrics")
async def prometheus_metrics():
    """
    Prometheus metrics endpoint

    Returns metrics in Prometheus text format for scraping.

    **Example Response:**
    ```
    # HELP tamandua_ml_inference_requests_total Total ML inference requests
    # TYPE tamandua_ml_inference_requests_total counter
    tamandua_ml_inference_requests_total{model_type="malware_smell",endpoint="/predict"} 12345.0
    ...
    ```
    """
    # Update system and GPU metrics before export
    update_system_metrics()
    update_gpu_metrics()

    return Response(
        content=get_metrics(),
        media_type=get_content_type(),
    )


@router.get("/health")
async def health_check():
    """
    Health check endpoint

    Returns 200 OK if service is healthy.
    """
    return {"status": "ok"}
