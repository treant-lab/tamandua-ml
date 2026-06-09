"""
Model information and management endpoints.
"""

from fastapi import APIRouter, Depends

from src.api.auth import verify_api_key
from src.api.schemas import ModelInfo
from src.models.malware_smell import MalwareSMELLModel

router = APIRouter()


async def get_model():
    """Dependency to get the model instance."""
    from src.api.server import get_model
    return get_model()


@router.get("/info", response_model=ModelInfo, dependencies=[Depends(verify_api_key)])
async def model_info(
    model: MalwareSMELLModel = Depends(get_model),
) -> ModelInfo:
    """
    Get information about the loaded model.
    """
    return ModelInfo(
        model_version=model.version,
        encoder=model.encoder_name,
        latent_dim=model.latent_dim,
        similarity_markers=model.num_similarity_markers,
        dissimilarity_markers=model.num_dissimilarity_markers,
        training_samples=model.training_samples,
        accuracy=model.accuracy,
        zsl_recall=model.zsl_recall,
        device=str(model.device),
    )


@router.post("/reload", dependencies=[Depends(verify_api_key)])
async def reload_model(
    model: MalwareSMELLModel = Depends(get_model),
):
    """
    Reload the model from disk.

    Useful after model updates without restarting the service.
    """
    model.load()
    return {"status": "reloaded", "version": model.version}
