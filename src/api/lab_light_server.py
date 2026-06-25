"""
Lightweight ML API for lab-light/devnet deployments.

This keeps the Tamandua server ML client healthy without importing the full
training/scanning stack, which is too heavy for the small public lab VM.
"""

import hashlib
import time
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(title="Tamandua ML Lab-Light", version="0.1.0")
_STARTED_AT = time.time()


class PredictionRequest(BaseModel):
    sha256: str = Field(default="")
    binary_content: str = Field(default="")
    file_type: str = Field(default="unknown")
    entropy: float = Field(default=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BatchPredictionRequest(BaseModel):
    samples: list[PredictionRequest] = Field(default_factory=list)


def _predict(sample: PredictionRequest) -> dict[str, Any]:
    started = time.time()
    sha256 = sample.sha256 or hashlib.sha256(sample.binary_content.encode()).hexdigest()
    suspicious_hint = sample.entropy >= 7.2 or sample.metadata.get("suspicious") is True

    return {
        "sha256": sha256,
        "prediction": "suspicious" if suspicious_hint else "benign",
        "confidence": 0.62 if suspicious_hint else 0.51,
        "malware_family": None,
        "s_space_distance": 0.38 if suspicious_hint else 0.74,
        "similarity_score": 0.44 if suspicious_hint else 0.18,
        "dissimilarity_score": 0.28 if suspicious_hint else 0.61,
        "similar_samples": [],
        "processing_time_ms": round((time.time() - started) * 1000, 3),
        "model_version": "lab-light-devnet",
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "model_status": "lab_light",
        "model_loaded": True,
        "model_trained": False,
        "training_samples": 0,
        "transformer_loaded": False,
        "version": "lab-light-devnet",
        "uptime_seconds": round(time.time() - _STARTED_AT, 2),
    }


@app.get("/ready")
async def ready() -> dict[str, str]:
    return {"status": "ready"}


@app.get("/live")
async def live() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/model/info")
async def model_info() -> dict[str, Any]:
    return {
        "model_version": "lab-light-devnet",
        "encoder": "lab-light",
        "latent_dim": 4,
        "similarity_markers": 0,
        "dissimilarity_markers": 0,
        "training_samples": 0,
        "accuracy": 0.0,
        "zsl_recall": 0.0,
        "device": "cpu",
    }


@app.post("/predict")
async def predict(sample: PredictionRequest) -> dict[str, Any]:
    return _predict(sample)


@app.post("/predict/batch")
async def predict_batch(request: BatchPredictionRequest) -> dict[str, Any]:
    started = time.time()
    predictions = [_predict(sample) for sample in request.samples]
    return {
        "predictions": predictions,
        "total_processing_time_ms": round((time.time() - started) * 1000, 3),
    }


@app.get("/training/status/{job_id}")
async def training_status(job_id: str) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "status": "not_started",
        "progress": 0,
        "message": "Training is not enabled in lab-light devnet mode.",
    }


@app.post("/{path:path}")
async def generic_post(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"status": "accepted", "path": path, "lab_light": True, "echo": body or {}}
