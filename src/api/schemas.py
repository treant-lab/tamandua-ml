"""
Pydantic schemas for API request/response validation.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator
import base64


class PredictionRequest(BaseModel):
    """Request schema for single sample prediction."""

    sha256: str = Field(..., description="SHA256 hash of the binary (hex string)")
    binary_content: str = Field(
        ..., description="Base64 encoded binary content (full or first N bytes)"
    )
    file_type: str = Field(
        default="unknown", description="File type: pe, elf, script, unknown"
    )
    entropy: float = Field(default=0.0, ge=0.0, le=8.0, description="Pre-calculated entropy")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Additional metadata"
    )

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, v: str) -> str:
        """Validate SHA256 is valid hex string."""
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
        """Validate binary content is valid base64."""
        try:
            base64.b64decode(v)
        except Exception:
            raise ValueError("binary_content must be valid base64")
        return v

    def get_binary_bytes(self) -> bytes:
        """Decode and return binary content as bytes."""
        return base64.b64decode(self.binary_content)


class SimilarSample(BaseModel):
    """Information about a similar sample found in the database."""

    sha256: str
    family: Optional[str] = None
    similarity: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """Response schema for prediction result."""

    sha256: str
    prediction: str = Field(..., description="Prediction: malicious, benign, suspicious")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    malware_family: Optional[str] = Field(
        default=None, description="Predicted malware family (if malicious)"
    )
    s_space_distance: float = Field(
        ..., description="Distance in similarity space"
    )
    similar_samples: List[SimilarSample] = Field(
        default_factory=list, description="Similar samples found"
    )
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    model_version: str = Field(default="1.0.0", description="Model version used")


class BatchPredictionRequest(BaseModel):
    """Request schema for batch prediction."""

    samples: List[PredictionRequest] = Field(
        ..., min_length=1, max_length=100, description="List of samples to analyze"
    )


class BatchPredictionResponse(BaseModel):
    """Response schema for batch prediction."""

    predictions: List[PredictionResponse]
    total_processing_time_ms: float


class ModelInfo(BaseModel):
    """Information about the loaded model."""

    model_version: str
    encoder: str
    latent_dim: int
    similarity_markers: int
    dissimilarity_markers: int
    training_samples: int
    accuracy: float
    zsl_recall: float
    device: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_status: str
    model_loaded: bool
    model_trained: bool
    training_samples: int
    version: str
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str
    detail: Optional[str] = None
    status_code: int


# ---------------------------------------------------------------------------
# ByteTransformer schemas
# ---------------------------------------------------------------------------


class TransformerPredictionResponse(BaseModel):
    """Response schema for ByteTransformer-only prediction."""

    sha256: str
    prediction: str = Field(..., description="Prediction: malicious, benign")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    label: int = Field(..., description="Numeric label: 0=benign, 1=malicious")
    class_probabilities: List[float] = Field(
        default_factory=list, description="Per-class probabilities [benign, malicious]"
    )
    per_window_scores: List[Dict[str, Any]] = Field(
        default_factory=list, description="Per sliding-window prediction breakdown"
    )
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    model_version: str = Field(default="0.0.0", description="ByteTransformer model version")


# ---------------------------------------------------------------------------
# Ensemble schemas
# ---------------------------------------------------------------------------


class ModelPrediction(BaseModel):
    """Prediction result from a single model within the ensemble."""

    model_name: str = Field(..., description="Name of the model (e.g. 'smell', 'transformer')")
    prediction: str = Field(..., description="Prediction: malicious, benign, suspicious")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    latency_ms: float = Field(..., description="Model inference latency in milliseconds")
    details: Optional[Dict[str, Any]] = Field(
        default=None, description="Model-specific details (s-space distances, per-window scores, etc.)"
    )


class EnsemblePrediction(BaseModel):
    """Combined prediction from the ensemble of models."""

    prediction: str = Field(..., description="Final ensemble prediction: malicious, benign, suspicious")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Combined confidence score")
    strategy: str = Field(..., description="Ensemble strategy used (weighted_average, max_confidence, voting, stacking, cascading)")
    models: List[ModelPrediction] = Field(
        default_factory=list, description="Per-model prediction results"
    )
    agreement: bool = Field(
        default=True, description="True if all models agree on the prediction"
    )
    ensemble_latency_ms: float = Field(
        ..., description="Total ensemble prediction latency in milliseconds"
    )


class EnsemblePredictRequest(BaseModel):
    """Request schema for ensemble prediction."""

    sha256: str = Field(..., description="SHA256 hash of the binary (hex string)")
    binary_content: str = Field(
        ..., description="Base64 encoded binary content"
    )
    file_type: str = Field(
        default="unknown", description="File type: pe, elf, script, unknown"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="Additional metadata"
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


class EnsemblePredictResponse(BaseModel):
    """Response schema for ensemble prediction result."""

    ensemble: EnsemblePrediction
    sample_sha256: str
    file_size: int


class EnsembleBatchPredictRequest(BaseModel):
    """Request schema for batch ensemble prediction."""

    samples: List[EnsemblePredictRequest] = Field(
        ..., min_length=1, max_length=100, description="List of samples to analyze"
    )


class EnsembleBatchPredictResponse(BaseModel):
    """Response schema for batch ensemble prediction."""

    predictions: List[EnsemblePredictResponse]
    total_processing_time_ms: float


class ModelsStatusResponse(BaseModel):
    """Response schema for listing available models and ensemble status."""

    models: Dict[str, Any] = Field(
        ..., description="Per-model status information"
    )
    ensemble: Dict[str, Any] = Field(
        ..., description="Ensemble configuration and status"
    )
