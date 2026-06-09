"""
Alert similarity detection using BERT embeddings and clustering.

This module provides ML-based alert similarity detection for Tamandua EDR:
- BERT embeddings for text fields (title, description)
- Cosine similarity calculation
- HDBSCAN clustering for automatic grouping
- Duplicate detection
- Alert fatigue reduction
"""

from .alert_embedder import AlertEmbedder
from .similarity_calculator import SimilarityCalculator
from .clusterer import AlertClusterer
from .duplicate_detector import DuplicateDetector

__all__ = [
    "AlertEmbedder",
    "SimilarityCalculator",
    "AlertClusterer",
    "DuplicateDetector",
]
