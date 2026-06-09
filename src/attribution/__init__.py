"""
Threat Actor Attribution System

Experimental ML-assisted attribution engine for correlating threat actors with
TTPs, infrastructure, targets, and behavioral patterns. Production claims require
governed benchmark evidence.
"""

from .feature_extractor import AttributionFeatureExtractor
from .ttp_embedder import TTPEmbedder
from .classifier import AttributionClassifier
from .explainer import AttributionExplainer

__all__ = [
    "AttributionFeatureExtractor",
    "TTPEmbedder",
    "AttributionClassifier",
    "AttributionExplainer",
]
