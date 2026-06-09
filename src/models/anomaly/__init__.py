"""
Unsupervised anomaly detection models for ML-assisted malware scoring.

This module provides three complementary anomaly detection approaches:
- Isolation Forest: Tree-based anomaly detection
- Variational Autoencoder (VAE): Deep learning-based reconstruction
- One-Class SVM: Support vector-based boundary detection

These models are designed to train on benign samples (goodware) and score
malware-like anomalies/outliers from the normal distribution. Production
detection claims require governed benchmark evidence.
"""

from src.models.anomaly.isolation_forest import IsolationForestDetector
from src.models.anomaly.autoencoder import VAEDetector
from src.models.anomaly.one_class_svm import OneClassSVMDetector
from src.models.anomaly.ensemble import AnomalyEnsemble

__all__ = [
    "IsolationForestDetector",
    "VAEDetector",
    "OneClassSVMDetector",
    "AnomalyEnsemble",
]
