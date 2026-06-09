"""
Tests for the Settings configuration class.

Covers:
- Default values
- Environment variable overrides (using TAMANDUA_ML_ prefix)
- Type coercion
- Invalid configuration handling
- All configuration fields
"""

import os
from unittest.mock import patch

import pytest


# ===========================================================================
# Default settings
# ===========================================================================


class TestDefaultSettings:
    """Tests that verify default values when no env vars are set."""

    def test_service_name(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.service_name == "tamandua-ml"

    def test_debug_default_false(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.debug is False

    def test_workers_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.workers == 1

    def test_log_level_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.log_level == "INFO"

    def test_model_path_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.model_path == "models"

    def test_device_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.device == "auto"

    def test_latent_dim_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.latent_dim == 256

    def test_similarity_markers_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.num_similarity_markers == 3

    def test_dissimilarity_markers_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.num_dissimilarity_markers == 2

    def test_image_size_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.image_size == 64

    def test_transformer_model_path_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.transformer_model_path == "models/byte_transformer.pt"

    def test_transformer_config_size_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.transformer_config_size == "base"

    def test_ensemble_strategy_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.ensemble_strategy == "cascading"

    def test_ensemble_weights_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.ensemble_weights == {"smell": 0.4, "transformer": 0.6}

    def test_cascade_uncertainty_low(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.cascade_uncertainty_low == 0.3

    def test_cascade_uncertainty_high(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.cascade_uncertainty_high == 0.7

    def test_batch_size_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.batch_size == 32

    def test_max_binary_size_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.max_binary_size == 50_000_000

    def test_prediction_cache_ttl(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.prediction_cache_ttl == 86400

    def test_redis_url_default_none(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.redis_url is None

    def test_cors_origins_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.cors_origins == ["*"]

    def test_metrics_enabled_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.metrics_enabled is True

    def test_metrics_port_default(self):
        from src.utils.config import Settings
        s = Settings()
        assert s.metrics_port == 9090


# ===========================================================================
# Environment variable overrides
# ===========================================================================


class TestEnvOverrides:
    """Tests that environment variables with TAMANDUA_ML_ prefix override defaults."""

    def test_override_debug(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_DEBUG": "true"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.debug is True

    def test_override_workers(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_WORKERS": "4"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.workers == 4

    def test_override_log_level(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_LOG_LEVEL": "DEBUG"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.log_level == "DEBUG"

    def test_override_model_path(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_MODEL_PATH": "/opt/models"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.model_path == "/opt/models"

    def test_override_device(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_DEVICE": "cpu"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.device == "cpu"

    def test_override_latent_dim(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_LATENT_DIM": "128"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.latent_dim == 128

    def test_override_batch_size(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_BATCH_SIZE": "64"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.batch_size == 64

    def test_override_redis_url(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_REDIS_URL": "redis://myhost:6379"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.redis_url == "redis://myhost:6379"

    def test_override_ensemble_strategy(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_ENSEMBLE_STRATEGY": "voting"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.ensemble_strategy == "voting"

    def test_override_max_binary_size(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_MAX_BINARY_SIZE": "1000000"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.max_binary_size == 1_000_000

    def test_override_transformer_config_size(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_TRANSFORMER_CONFIG_SIZE": "small"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.transformer_config_size == "small"

    def test_override_metrics_port(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_METRICS_PORT": "9191"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.metrics_port == 9191


# ===========================================================================
# Case insensitivity
# ===========================================================================


class TestCaseInsensitivity:
    """The Settings config specifies case_sensitive = False."""

    def test_lowercase_env_var(self):
        """Lowercase env var should also be recognized."""
        with patch.dict(os.environ, {"tamandua_ml_debug": "true"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.debug is True


# ===========================================================================
# Type coercion
# ===========================================================================


class TestTypeCoercion:
    """Tests that env var strings are correctly coerced to the target types."""

    def test_bool_coercion_true(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_METRICS_ENABLED": "true"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.metrics_enabled is True

    def test_bool_coercion_false(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_METRICS_ENABLED": "false"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.metrics_enabled is False

    def test_int_coercion(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_LATENT_DIM": "512"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.latent_dim == 512
            assert isinstance(s.latent_dim, int)

    def test_float_coercion(self):
        with patch.dict(os.environ, {"TAMANDUA_ML_CASCADE_UNCERTAINTY_LOW": "0.25"}):
            from src.utils.config import Settings
            s = Settings()
            assert s.cascade_uncertainty_low == 0.25
            assert isinstance(s.cascade_uncertainty_low, float)


# ===========================================================================
# Global settings instance
# ===========================================================================


class TestGlobalSettings:
    """Tests for the module-level `settings` instance."""

    def test_global_settings_exists(self):
        from src.utils.config import settings
        assert settings is not None

    def test_global_settings_is_settings_instance(self):
        from src.utils.config import settings, Settings
        assert isinstance(settings, Settings)


# ===========================================================================
# Config class metadata
# ===========================================================================


class TestConfigMeta:
    """Tests for the inner Config class."""

    def test_env_prefix(self):
        from src.utils.config import Settings
        # pydantic-settings v2 translates class Config -> model_config dict
        prefix = Settings.model_config.get("env_prefix", "")
        assert prefix.upper() == "TAMANDUA_ML_"

    def test_env_file(self):
        from src.utils.config import Settings
        env_file = Settings.model_config.get("env_file", "")
        assert env_file == ".env"
