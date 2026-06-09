"""
Configuration management for Tamandua ML Service.
"""

from typing import Dict, List, Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Service
    service_name: str = "tamandua-ml"
    debug: bool = False
    workers: int = 1
    log_level: str = "INFO"

    # SMELL Model (VGG-19 CNN)
    model_path: str = "models"
    device: str = "auto"  # auto, cuda, cpu
    latent_dim: int = 256
    num_similarity_markers: int = 3
    num_dissimilarity_markers: int = 2
    image_size: int = 64

    # ByteTransformer Model
    transformer_model_path: str = "models/byte_transformer.pt"
    transformer_config_size: str = "base"  # "small" or "base"

    # Anomaly Detection Models
    anomaly_models_path: str = "models/anomaly"

    # Static-latent SECONDARY leg (OFF by default).
    #
    # Optional support leg that scores the frozen VGG-19 static latent
    # (encoder.pt) via a pre-trained downstream probe. Held-out ablation:
    # ROC-AUC ~0.78 but recall only ~0.59 -> it is a SECONDARY signal, never
    # a primary detector. Default production behavior (smell + transformer)
    # is unchanged unless this flag is explicitly enabled AND the probe
    # checkpoint exists on disk.
    static_latent_enabled: bool = False
    static_latent_probe_path: str = "models/static_latent_probe.pkl"
    static_latent_encoder_path: str = "models/encoder.pt"
    # Small secondary weight: a 0.59-recall leg must NOT dominate the
    # weighted-average ensemble. Tune via TAMANDUA_ML_STATIC_LATENT_WEIGHT.
    static_latent_weight: float = 0.15

    # EMBER external model (DORMANT/BLOCKED, OFF by default).
    #
    # FROZEN: The upstream 'ember' package (0.1.x) targets an older sklearn
    # FeatureHasher(input_type="string") API that changed in sklearn >= 0.22.
    # A compat shim exists (ember_lightgbm.py:_ensure_extractor) but EMBER
    # raw-byte prediction remains BLOCKED until dataset validation confirms
    # the shim produces correct features. See ROADMAP.md "Strategic Decisions"
    # and CLAUDE.md for full rationale.
    #
    # Two fences (both default-off):
    #   1. Import-guard: src/models/external/__init__.py:62-70 raises ImportError
    #      unless TAMANDUA_ALLOW_DORMANT_EXTERNAL=1.
    #   2. This config flag: even if imported, EMBER is not loaded into the
    #      ensemble unless ember_enabled=True.
    ember_enabled: bool = False

    # Ensemble settings
    ensemble_strategy: str = "cascading"  # weighted_average, max_confidence, voting, stacking, cascading
    ensemble_weights: Dict[str, float] = {"smell": 0.4, "transformer": 0.6}
    cascade_uncertainty_low: float = 0.3
    cascade_uncertainty_high: float = 0.7

    # Inference
    batch_size: int = 32
    max_binary_size: int = 50_000_000  # 50MB
    prediction_cache_ttl: int = 86400  # 24 hours

    # ONNX Runtime Configuration
    use_onnx: bool = False  # Use ONNX Runtime instead of PyTorch
    onnx_model_path: str = "models/malware_smell.onnx"
    onnx_providers: Optional[List[str]] = None  # Auto-select if None
    onnx_graph_optimization_level: str = "all"  # none, basic, extended, all
    intra_op_threads: int = 4  # Threads per operator
    inter_op_threads: int = 4  # Parallel operators
    enable_profiling: bool = False  # Enable ONNX Runtime profiling

    # Redis (for caching)
    redis_url: Optional[str] = None

    # Prediction Caching
    cache_enabled: bool = True
    cache_ttl: int = 86400  # 24 hours
    cache_key_prefix: str = "tamandua:prediction"

    # Shadow Mode
    shadow_enabled: bool = False
    shadow_model_path: Optional[str] = None
    shadow_log_differences: bool = True
    shadow_async: bool = True
    shadow_max_comparison_records: int = 10000

    # Gradual Rollout
    rollout_enabled: bool = False
    rollout_initial_percentage: int = 5
    rollout_increase_step: int = 20
    rollout_increase_interval_seconds: int = 3600  # 1 hour
    rollout_threshold: float = 0.05  # 5% accuracy drop
    rollout_min_samples: int = 100
    rollout_max_error_rate: float = 0.10  # 10% error rate
    rollout_automatic_increase: bool = True

    # A/B Testing
    ab_test_enabled: bool = False
    ab_test_traffic_split: int = 10  # % to model A

    # CORS
    cors_origins: List[str] = ["*"]

    # Metrics
    metrics_enabled: bool = True
    metrics_port: int = 9090

    # Distributed Tracing (OpenTelemetry)
    tracing_enabled: bool = True
    otlp_endpoint: str = "http://localhost:4317"
    trace_sample_rate: float = 0.01  # 1% sampling for success

    class Config:
        env_prefix = "TAMANDUA_ML_"
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
