"""
Similarity calculator for alert embeddings.

Provides:
- Cosine similarity calculation
- Distance metrics (L2, Manhattan)
- Pairwise similarity matrix computation
- Top-K similar alerts retrieval
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog
from scipy.spatial.distance import cdist

logger = structlog.get_logger()


class SimilarityCalculator:
    """
    Calculate similarity between alert embeddings.

    Supports multiple similarity metrics:
    - Cosine similarity (default, 0-1 range, 1 = identical)
    - L2 distance (Euclidean)
    - Manhattan distance (L1)
    """

    def __init__(self, similarity_threshold: float = 0.8):
        """
        Initialize similarity calculator.

        Args:
            similarity_threshold: Cosine similarity threshold for "similar" alerts (default: 0.8)
        """
        self.similarity_threshold = similarity_threshold

        logger.info(
            "Similarity calculator initialized",
            similarity_threshold=similarity_threshold,
        )

    def cosine_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding [dim]
            embedding2: Second embedding [dim]

        Returns:
            Cosine similarity (0-1, 1 = identical)
        """
        # Normalize embeddings
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        # Compute cosine similarity
        similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)

        # Clamp to [0, 1] (in case of numerical errors)
        return float(np.clip(similarity, 0.0, 1.0))

    def l2_distance(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Compute L2 (Euclidean) distance between two embeddings.

        Args:
            embedding1: First embedding [dim]
            embedding2: Second embedding [dim]

        Returns:
            L2 distance (lower = more similar)
        """
        return float(np.linalg.norm(embedding1 - embedding2))

    def manhattan_distance(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Compute Manhattan (L1) distance between two embeddings.

        Args:
            embedding1: First embedding [dim]
            embedding2: Second embedding [dim]

        Returns:
            Manhattan distance (lower = more similar)
        """
        return float(np.sum(np.abs(embedding1 - embedding2)))

    def compute_pairwise_similarity(
        self,
        embeddings: np.ndarray,
        metric: str = "cosine",
    ) -> np.ndarray:
        """
        Compute pairwise similarity matrix for a set of embeddings.

        Args:
            embeddings: Alert embeddings [num_alerts, dim]
            metric: Similarity metric (cosine/l2/manhattan)

        Returns:
            Pairwise similarity/distance matrix [num_alerts, num_alerts]
        """
        num_alerts = embeddings.shape[0]

        if metric == "cosine":
            # Normalize embeddings
            normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-9)

            # Compute cosine similarity via matrix multiplication
            similarity_matrix = np.dot(normalized, normalized.T)

            # Clamp to [0, 1]
            similarity_matrix = np.clip(similarity_matrix, 0.0, 1.0)

            return similarity_matrix

        elif metric == "l2":
            # Compute L2 distance matrix
            return cdist(embeddings, embeddings, metric="euclidean")

        elif metric == "manhattan":
            # Compute Manhattan distance matrix
            return cdist(embeddings, embeddings, metric="cityblock")

        else:
            raise ValueError(f"Unknown metric: {metric}")

    def find_similar_alerts(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        top_k: int = 10,
        threshold: Optional[float] = None,
    ) -> List[Tuple[int, float]]:
        """
        Find top-K similar alerts to a query alert.

        Args:
            query_embedding: Query alert embedding [dim]
            candidate_embeddings: Candidate alert embeddings [num_candidates, dim]
            top_k: Number of similar alerts to return
            threshold: Similarity threshold (default: self.similarity_threshold)

        Returns:
            List of (index, similarity) tuples, sorted by similarity (descending)
        """
        threshold = threshold or self.similarity_threshold

        # Normalize query
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-9)

        # Normalize candidates
        candidate_norms = candidate_embeddings / (
            np.linalg.norm(candidate_embeddings, axis=1, keepdims=True) + 1e-9
        )

        # Compute similarities
        similarities = np.dot(candidate_norms, query_norm)

        # Clamp to [0, 1]
        similarities = np.clip(similarities, 0.0, 1.0)

        # Filter by threshold
        above_threshold = similarities >= threshold

        # Get indices and similarities
        indices = np.where(above_threshold)[0]
        scores = similarities[above_threshold]

        # Sort by similarity (descending)
        sorted_indices = np.argsort(-scores)

        # Return top-K
        results = [
            (int(indices[i]), float(scores[i]))
            for i in sorted_indices[:top_k]
        ]

        return results

    def compute_similarity_graph(
        self,
        embeddings: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Dict[int, List[Tuple[int, float]]]:
        """
        Compute similarity graph (adjacency list) for all alerts.

        Args:
            embeddings: Alert embeddings [num_alerts, dim]
            threshold: Similarity threshold (default: self.similarity_threshold)

        Returns:
            Similarity graph as adjacency list:
            {alert_idx: [(similar_alert_idx, similarity), ...]}
        """
        threshold = threshold or self.similarity_threshold

        # Compute pairwise similarity matrix
        similarity_matrix = self.compute_pairwise_similarity(embeddings, metric="cosine")

        # Build adjacency list
        graph = {}
        num_alerts = embeddings.shape[0]

        for i in range(num_alerts):
            # Find alerts above threshold (excluding self)
            similar_indices = np.where(
                (similarity_matrix[i] >= threshold) & (np.arange(num_alerts) != i)
            )[0]

            # Get similarities
            similarities = similarity_matrix[i, similar_indices]

            # Sort by similarity (descending)
            sorted_indices = np.argsort(-similarities)

            # Store as list of (index, similarity) tuples
            graph[i] = [
                (int(similar_indices[j]), float(similarities[j]))
                for j in sorted_indices
            ]

        return graph

    def compute_similarity_statistics(
        self,
        embeddings: np.ndarray,
    ) -> Dict:
        """
        Compute similarity statistics for a set of alerts.

        Args:
            embeddings: Alert embeddings [num_alerts, dim]

        Returns:
            Statistics dictionary with:
            - num_alerts: Total number of alerts
            - mean_similarity: Mean pairwise similarity
            - median_similarity: Median pairwise similarity
            - std_similarity: Standard deviation of pairwise similarity
            - min_similarity: Minimum pairwise similarity
            - max_similarity: Maximum pairwise similarity
            - num_similar_pairs: Number of alert pairs above threshold
        """
        num_alerts = embeddings.shape[0]

        if num_alerts < 2:
            return {
                "num_alerts": num_alerts,
                "mean_similarity": 0.0,
                "median_similarity": 0.0,
                "std_similarity": 0.0,
                "min_similarity": 0.0,
                "max_similarity": 0.0,
                "num_similar_pairs": 0,
            }

        # Compute pairwise similarity matrix
        similarity_matrix = self.compute_pairwise_similarity(embeddings, metric="cosine")

        # Extract upper triangle (exclude diagonal and duplicates)
        upper_triangle_indices = np.triu_indices(num_alerts, k=1)
        similarities = similarity_matrix[upper_triangle_indices]

        # Compute statistics
        return {
            "num_alerts": num_alerts,
            "mean_similarity": float(np.mean(similarities)),
            "median_similarity": float(np.median(similarities)),
            "std_similarity": float(np.std(similarities)),
            "min_similarity": float(np.min(similarities)),
            "max_similarity": float(np.max(similarities)),
            "num_similar_pairs": int(np.sum(similarities >= self.similarity_threshold)),
        }
