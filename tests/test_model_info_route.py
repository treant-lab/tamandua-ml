from types import SimpleNamespace

import pytest

from src.api.routes.model import model_info


@pytest.mark.asyncio
async def test_model_info_defaults_missing_metric_metadata_to_zero() -> None:
    model = SimpleNamespace(
        version="1.0.0",
        encoder_name="VGG-19",
        latent_dim=256,
        num_similarity_markers=3,
        num_dissimilarity_markers=2,
        training_samples=1000,
        accuracy=None,
        zsl_recall=None,
        device="cpu",
    )

    response = await model_info(model=model)

    assert response.accuracy == 0.0
    assert response.zsl_recall == 0.0
    assert response.training_samples == 1000
    assert response.encoder == "VGG-19"
