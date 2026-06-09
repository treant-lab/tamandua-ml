"""
Tests for anomaly detection models.
"""

import numpy as np
import pytest
from pathlib import Path
import tempfile

from src.models.anomaly import (
    IsolationForestDetector,
    VAEDetector,
    OneClassSVMDetector,
    AnomalyEnsemble,
)


@pytest.fixture
def goodware_features():
    """Generate synthetic goodware features (normal distribution)."""
    np.random.seed(42)
    n_samples = 200
    n_features = 4096

    # Normal distribution centered around 0.5
    features = np.random.normal(0.5, 0.1, size=(n_samples, n_features))
    features = np.clip(features, 0, 1)

    return features


@pytest.fixture
def goodware_images():
    """Generate synthetic goodware images."""
    np.random.seed(42)
    n_samples = 200

    # Normal distribution with some structure
    images = np.random.normal(0.5, 0.1, size=(n_samples, 64, 64))
    images = np.clip(images, 0, 1)

    return images


@pytest.fixture
def malware_features():
    """Generate synthetic malware features (different distribution)."""
    np.random.seed(123)
    n_samples = 50
    n_features = 4096

    # Different distribution (higher mean, higher variance)
    features = np.random.normal(0.7, 0.2, size=(n_samples, n_features))
    features = np.clip(features, 0, 1)

    return features


@pytest.fixture
def malware_images():
    """Generate synthetic malware images."""
    np.random.seed(123)
    n_samples = 50

    # Different distribution
    images = np.random.normal(0.7, 0.2, size=(n_samples, 64, 64))
    images = np.clip(images, 0, 1)

    return images


class TestIsolationForest:
    """Test Isolation Forest detector."""

    def test_init(self):
        """Test detector initialization."""
        detector = IsolationForestDetector(
            n_estimators=100,
            contamination=0.05,
        )
        assert detector.n_estimators == 100
        assert detector.contamination == 0.05
        assert not detector.is_fitted

    def test_train(self, goodware_features):
        """Test training on goodware."""
        detector = IsolationForestDetector(n_estimators=50)
        stats = detector.train(goodware_features)

        assert detector.is_fitted
        assert detector.training_samples == len(goodware_features)
        assert "n_samples" in stats
        assert "training_time_seconds" in stats
        assert stats["n_estimators"] == 50

    def test_predict_single(self, goodware_features):
        """Test single sample prediction."""
        detector = IsolationForestDetector(n_estimators=50)
        detector.train(goodware_features)

        # Test on goodware (should be low anomaly score)
        result = detector.predict(goodware_features[0])

        assert "prediction" in result
        assert "anomaly_score" in result
        assert "confidence" in result
        assert 0 <= result["anomaly_score"] <= 1
        assert 0 <= result["confidence"] <= 1

    def test_predict_batch(self, goodware_features, malware_features):
        """Test batch prediction."""
        detector = IsolationForestDetector(n_estimators=50)
        detector.train(goodware_features)

        # Test on malware batch
        result = detector.predict(malware_features)

        assert "predictions" in result
        assert len(result["predictions"]) == len(malware_features)
        assert "latency_ms" in result

        # Malware should have higher anomaly scores on average
        anomaly_scores = [p["anomaly_score"] for p in result["predictions"]]
        assert np.mean(anomaly_scores) > 0.3  # At least somewhat anomalous

    def test_save_load(self, goodware_features, tmp_path):
        """Test model persistence."""
        detector = IsolationForestDetector(n_estimators=50)
        detector.train(goodware_features)

        # Save
        detector.save(tmp_path)

        # Load
        detector2 = IsolationForestDetector()
        detector2.load(tmp_path)

        assert detector2.is_fitted
        assert detector2.training_samples == detector.training_samples
        assert detector2.n_estimators == detector.n_estimators

        # Same predictions
        result1 = detector.predict(goodware_features[0])
        result2 = detector2.predict(goodware_features[0])

        assert abs(result1["anomaly_score"] - result2["anomaly_score"]) < 0.01


class TestVAE:
    """Test VAE detector."""

    def test_init(self):
        """Test detector initialization."""
        detector = VAEDetector(latent_dim=64, learning_rate=1e-3)
        assert detector.latent_dim == 64
        assert detector.learning_rate == 1e-3
        assert not detector.is_fitted

    def test_train(self, goodware_images):
        """Test training on goodware."""
        detector = VAEDetector(latent_dim=64)
        stats = detector.train(goodware_images, epochs=5, batch_size=32)

        assert detector.is_fitted
        assert detector.training_samples == len(goodware_images)
        assert "n_samples" in stats
        assert "epochs" in stats
        assert "final_loss" in stats
        assert len(detector.train_loss_history) == 5

    def test_predict_single(self, goodware_images):
        """Test single sample prediction."""
        detector = VAEDetector(latent_dim=64)
        detector.train(goodware_images, epochs=5)

        # Test on goodware (should be low anomaly score)
        result = detector.predict(goodware_images[0])

        assert "prediction" in result
        assert "anomaly_score" in result
        assert "reconstruction_loss" in result
        assert "kl_divergence" in result
        assert 0 <= result["anomaly_score"] <= 1

    def test_predict_batch(self, goodware_images, malware_images):
        """Test batch prediction."""
        detector = VAEDetector(latent_dim=64)
        detector.train(goodware_images, epochs=5)

        # Test on malware batch
        result = detector.predict(malware_images)

        assert "predictions" in result
        assert len(result["predictions"]) == len(malware_images)

        # Malware should have higher anomaly scores
        anomaly_scores = [p["anomaly_score"] for p in result["predictions"]]
        assert np.mean(anomaly_scores) > 0.3

    def test_save_load(self, goodware_images, tmp_path):
        """Test model persistence."""
        detector = VAEDetector(latent_dim=64)
        detector.train(goodware_images, epochs=3)

        # Save
        detector.save(tmp_path)

        # Load
        detector2 = VAEDetector()
        detector2.load(tmp_path)

        assert detector2.is_fitted
        assert detector2.training_samples == detector.training_samples
        assert detector2.latent_dim == detector.latent_dim

        # Similar predictions
        result1 = detector.predict(goodware_images[0])
        result2 = detector2.predict(goodware_images[0])

        assert abs(result1["anomaly_score"] - result2["anomaly_score"]) < 0.1


class TestOneClassSVM:
    """Test One-Class SVM detector."""

    def test_init(self):
        """Test detector initialization."""
        detector = OneClassSVMDetector(nu=0.05, kernel="rbf")
        assert detector.nu == 0.05
        assert detector.kernel == "rbf"
        assert not detector.is_fitted

    def test_train(self, goodware_features):
        """Test training on goodware."""
        # Use subset for faster SVM training
        features_subset = goodware_features[:100]
        detector = OneClassSVMDetector(nu=0.05)
        stats = detector.train(features_subset)

        assert detector.is_fitted
        assert detector.training_samples == len(features_subset)
        assert "n_support_vectors" in stats
        assert "training_time_seconds" in stats

    def test_predict_single(self, goodware_features):
        """Test single sample prediction."""
        features_subset = goodware_features[:100]
        detector = OneClassSVMDetector(nu=0.05)
        detector.train(features_subset)

        # Test on goodware
        result = detector.predict(goodware_features[0])

        assert "prediction" in result
        assert "anomaly_score" in result
        assert "is_anomaly" in result
        assert 0 <= result["anomaly_score"] <= 1

    def test_predict_batch(self, goodware_features, malware_features):
        """Test batch prediction."""
        features_subset = goodware_features[:100]
        detector = OneClassSVMDetector(nu=0.05)
        detector.train(features_subset)

        # Test on malware
        malware_subset = malware_features[:20]
        result = detector.predict(malware_subset)

        assert "predictions" in result
        assert len(result["predictions"]) == len(malware_subset)

    def test_save_load(self, goodware_features, tmp_path):
        """Test model persistence."""
        features_subset = goodware_features[:100]
        detector = OneClassSVMDetector(nu=0.05)
        detector.train(features_subset)

        # Save
        detector.save(tmp_path)

        # Load
        detector2 = OneClassSVMDetector()
        detector2.load(tmp_path)

        assert detector2.is_fitted
        assert detector2.training_samples == detector.training_samples

        # Same predictions
        result1 = detector.predict(goodware_features[0])
        result2 = detector2.predict(goodware_features[0])

        assert abs(result1["anomaly_score"] - result2["anomaly_score"]) < 0.01


class TestAnomalyEnsemble:
    """Test anomaly ensemble."""

    def test_init(self):
        """Test ensemble initialization."""
        ensemble = AnomalyEnsemble(
            weights={"isolation_forest": 0.4, "vae": 0.4, "svm": 0.2}
        )
        assert ensemble.weights["isolation_forest"] == 0.4
        assert ensemble.weights["vae"] == 0.4
        assert ensemble.weights["svm"] == 0.2
        assert not ensemble.is_fitted

    def test_train(self, goodware_images, goodware_features):
        """Test ensemble training."""
        # Use smaller datasets for faster training
        images_subset = goodware_images[:100]
        features_subset = goodware_features[:100]

        ensemble = AnomalyEnsemble()
        stats = ensemble.train(
            features=features_subset,
            images=images_subset,
            if_params={"n_estimators": 50},
            vae_params={"latent_dim": 64},
            svm_params={"nu": 0.05},
        )

        assert ensemble.is_fitted
        assert ensemble.training_samples == len(images_subset)
        assert "isolation_forest" in stats
        assert "vae" in stats
        assert "svm" in stats

    def test_predict(self, goodware_images, goodware_features):
        """Test ensemble prediction."""
        images_subset = goodware_images[:100]
        features_subset = goodware_features[:100]

        ensemble = AnomalyEnsemble()
        ensemble.train(
            features=features_subset,
            images=images_subset,
            if_params={"n_estimators": 30},
            vae_params={"latent_dim": 64},
            svm_params={"nu": 0.05},
        )

        # Predict on single sample
        result = ensemble.predict(
            features=goodware_features[0],
            image=goodware_images[0],
        )

        assert "prediction" in result
        assert "ensemble_anomaly_score" in result
        assert "individual_scores" in result
        assert "agreement" in result
        assert 0 <= result["ensemble_anomaly_score"] <= 1

        # Check individual scores
        assert "isolation_forest" in result["individual_scores"]
        assert "vae" in result["individual_scores"]
        assert "svm" in result["individual_scores"]

    def test_calibrate(
        self,
        goodware_images,
        goodware_features,
        malware_images,
        malware_features,
    ):
        """Test ensemble calibration."""
        # Train on subset
        images_train = goodware_images[:100]
        features_train = goodware_features[:100]

        ensemble = AnomalyEnsemble()
        ensemble.train(
            features=features_train,
            images=images_train,
            if_params={"n_estimators": 30},
            vae_params={"latent_dim": 64},
            svm_params={"nu": 0.05},
        )

        # Calibrate on mixed validation set
        val_images = np.vstack([goodware_images[100:120], malware_images[:20]])
        val_features = np.vstack([goodware_features[100:120], malware_features[:20]])
        val_labels = np.array([0] * 20 + [1] * 20)

        cal_stats = ensemble.calibrate(
            features_val=val_features,
            images_val=val_images,
            labels_val=val_labels,
        )

        assert "old_weights" in cal_stats
        assert "new_weights" in cal_stats
        assert "accuracy" in cal_stats
        assert "f1_score" in cal_stats

    def test_save_load(self, goodware_images, goodware_features, tmp_path):
        """Test ensemble persistence."""
        images_subset = goodware_images[:80]
        features_subset = goodware_features[:80]

        ensemble = AnomalyEnsemble()
        ensemble.train(
            features=features_subset,
            images=images_subset,
            if_params={"n_estimators": 30},
            vae_params={"latent_dim": 64},
            svm_params={"nu": 0.05},
        )

        # Save
        ensemble.save(tmp_path)

        # Load
        ensemble2 = AnomalyEnsemble()
        ensemble2.load(tmp_path)

        assert ensemble2.is_fitted
        assert ensemble2.training_samples == ensemble.training_samples
        assert ensemble2.weights == ensemble.weights
        assert len(ensemble2.available_models) == len(ensemble.available_models)

        # Similar predictions
        result1 = ensemble.predict(
            features=goodware_features[0],
            image=goodware_images[0],
        )
        result2 = ensemble2.predict(
            features=goodware_features[0],
            image=goodware_images[0],
        )

        assert abs(
            result1["ensemble_anomaly_score"] - result2["ensemble_anomaly_score"]
        ) < 0.1


class TestAnomalyDetection:
    """Integration tests for anomaly detection."""

    def test_goodware_vs_malware_discrimination(
        self,
        goodware_images,
        goodware_features,
        malware_images,
        malware_features,
    ):
        """Test that ensemble can discriminate between goodware and malware."""
        # Train on goodware
        ensemble = AnomalyEnsemble()
        ensemble.train(
            features=goodware_features[:150],
            images=goodware_images[:150],
            if_params={"n_estimators": 50},
            vae_params={"latent_dim": 64},
            svm_params={"nu": 0.05},
        )

        # Test on goodware (should be mostly benign/suspicious)
        goodware_scores = []
        for i in range(10):
            result = ensemble.predict(
                features=goodware_features[150 + i],
                image=goodware_images[150 + i],
            )
            goodware_scores.append(result["ensemble_anomaly_score"])

        # Test on malware (should be mostly suspicious/malicious)
        malware_scores = []
        for i in range(10):
            result = ensemble.predict(
                features=malware_features[i],
                image=malware_images[i],
            )
            malware_scores.append(result["ensemble_anomaly_score"])

        # Malware should have significantly higher anomaly scores
        assert np.mean(malware_scores) > np.mean(goodware_scores)
        assert np.mean(malware_scores) > 0.4  # At least somewhat anomalous
