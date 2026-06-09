"""
Alert clusterer using HDBSCAN for automatic similarity grouping.

Provides:
- HDBSCAN clustering for alerts
- Automatic cluster detection
- Group leader selection
- Cluster visualization (2D projection with t-SNE/UMAP)
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog
from sklearn.cluster import HDBSCAN
from sklearn.manifold import TSNE

logger = structlog.get_logger()


class AlertClusterer:
    """
    Cluster similar alerts using HDBSCAN.

    HDBSCAN advantages:
    - Automatic cluster detection (no need to specify K)
    - Handles noise (outliers get cluster_id = -1)
    - Density-based (works well with varying cluster sizes)
    - Hierarchical (can extract multiple granularities)
    """

    def __init__(
        self,
        min_cluster_size: int = 2,
        min_samples: int = 1,
        metric: str = "euclidean",
        cluster_selection_method: str = "eom",
    ):
        """
        Initialize alert clusterer.

        Args:
            min_cluster_size: Minimum alerts in a cluster (default: 2)
            min_samples: Minimum samples in neighborhood (default: 1)
            metric: Distance metric (euclidean/cosine/manhattan)
            cluster_selection_method: 'eom' (Excess of Mass) or 'leaf'
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self.cluster_selection_method = cluster_selection_method

        logger.info(
            "Alert clusterer initialized",
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
        )

    def cluster_alerts(
        self,
        embeddings: np.ndarray,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Cluster alerts using HDBSCAN.

        Args:
            embeddings: Alert embeddings [num_alerts, dim]

        Returns:
            Tuple of:
            - cluster_labels: Cluster ID for each alert [num_alerts]
              (-1 = noise/outlier, 0+ = cluster ID)
            - cluster_info: Dictionary with cluster statistics
        """
        num_alerts = embeddings.shape[0]

        if num_alerts < self.min_cluster_size:
            logger.warning(
                "Not enough alerts to cluster",
                num_alerts=num_alerts,
                min_cluster_size=self.min_cluster_size,
            )
            # Return all alerts as noise
            return np.full(num_alerts, -1, dtype=np.int32), {
                "num_clusters": 0,
                "num_noise": num_alerts,
                "cluster_sizes": {},
            }

        # Run HDBSCAN
        clusterer = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
            cluster_selection_method=self.cluster_selection_method,
        )

        cluster_labels = clusterer.fit_predict(embeddings)

        # Compute cluster statistics
        unique_labels = np.unique(cluster_labels)
        num_clusters = len(unique_labels[unique_labels >= 0])
        num_noise = np.sum(cluster_labels == -1)

        cluster_sizes = {}
        for label in unique_labels:
            if label >= 0:
                cluster_sizes[int(label)] = int(np.sum(cluster_labels == label))

        cluster_info = {
            "num_clusters": num_clusters,
            "num_noise": num_noise,
            "cluster_sizes": cluster_sizes,
            "probabilities": clusterer.probabilities_.tolist() if hasattr(clusterer, "probabilities_") else [],
        }

        logger.info(
            "Alerts clustered",
            num_alerts=num_alerts,
            num_clusters=num_clusters,
            num_noise=num_noise,
            cluster_sizes=cluster_sizes,
        )

        return cluster_labels, cluster_info

    def select_cluster_leaders(
        self,
        embeddings: np.ndarray,
        cluster_labels: np.ndarray,
        alert_timestamps: Optional[List[str]] = None,
    ) -> Dict[int, int]:
        """
        Select a representative "leader" alert for each cluster.

        Leader selection strategy:
        1. If timestamps provided: select earliest alert in cluster
        2. Otherwise: select alert closest to cluster centroid

        Args:
            embeddings: Alert embeddings [num_alerts, dim]
            cluster_labels: Cluster ID for each alert [num_alerts]
            alert_timestamps: Optional list of timestamps (ISO format)

        Returns:
            Dictionary mapping cluster_id -> leader_alert_index
        """
        cluster_leaders = {}

        unique_labels = np.unique(cluster_labels)

        for label in unique_labels:
            if label == -1:
                # Skip noise
                continue

            # Get alerts in this cluster
            cluster_indices = np.where(cluster_labels == label)[0]

            if len(cluster_indices) == 0:
                continue

            if alert_timestamps and len(alert_timestamps) == len(embeddings):
                # Select earliest alert
                cluster_timestamps = [alert_timestamps[i] for i in cluster_indices]
                earliest_idx = cluster_indices[np.argmin(cluster_timestamps)]
                leader_idx = int(earliest_idx)
            else:
                # Select alert closest to centroid
                cluster_embeddings = embeddings[cluster_indices]
                centroid = np.mean(cluster_embeddings, axis=0)

                # Compute distances to centroid
                distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)

                # Select closest alert
                closest_idx = cluster_indices[np.argmin(distances)]
                leader_idx = int(closest_idx)

            cluster_leaders[int(label)] = leader_idx

        return cluster_leaders

    def project_2d(
        self,
        embeddings: np.ndarray,
        method: str = "tsne",
        random_state: int = 42,
    ) -> np.ndarray:
        """
        Project embeddings to 2D for visualization.

        Args:
            embeddings: Alert embeddings [num_alerts, dim]
            method: Projection method (tsne/umap)
            random_state: Random seed for reproducibility

        Returns:
            2D coordinates [num_alerts, 2]
        """
        num_alerts = embeddings.shape[0]

        if num_alerts < 2:
            logger.warning("Not enough alerts to project", num_alerts=num_alerts)
            return np.zeros((num_alerts, 2))

        if method == "tsne":
            # t-SNE projection
            projector = TSNE(
                n_components=2,
                random_state=random_state,
                perplexity=min(30, num_alerts - 1),
                n_iter=1000,
            )
            coords_2d = projector.fit_transform(embeddings)

        elif method == "umap":
            try:
                import umap

                # UMAP projection (requires umap-learn package)
                projector = umap.UMAP(
                    n_components=2,
                    random_state=random_state,
                    n_neighbors=min(15, num_alerts - 1),
                )
                coords_2d = projector.fit_transform(embeddings)

            except ImportError:
                logger.warning("UMAP not available, falling back to t-SNE")
                return self.project_2d(embeddings, method="tsne", random_state=random_state)

        else:
            raise ValueError(f"Unknown projection method: {method}")

        return coords_2d

    def get_cluster_summary(
        self,
        cluster_labels: np.ndarray,
        cluster_leaders: Dict[int, int],
        alert_ids: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Get summary of all clusters.

        Args:
            cluster_labels: Cluster ID for each alert [num_alerts]
            cluster_leaders: Mapping cluster_id -> leader_alert_index
            alert_ids: Optional list of alert IDs

        Returns:
            List of cluster summaries:
            [
                {
                    "cluster_id": 0,
                    "size": 5,
                    "leader_index": 2,
                    "leader_alert_id": "uuid-...",
                    "member_indices": [0, 1, 2, 3, 4],
                    "member_alert_ids": ["uuid-...", ...],
                },
                ...
            ]
        """
        summaries = []

        unique_labels = np.unique(cluster_labels)

        for label in unique_labels:
            if label == -1:
                # Skip noise
                continue

            # Get cluster members
            member_indices = np.where(cluster_labels == label)[0].tolist()

            # Get leader
            leader_index = cluster_leaders.get(int(label))

            summary = {
                "cluster_id": int(label),
                "size": len(member_indices),
                "leader_index": leader_index,
                "member_indices": member_indices,
            }

            # Add alert IDs if provided
            if alert_ids and len(alert_ids) == len(cluster_labels):
                summary["leader_alert_id"] = alert_ids[leader_index] if leader_index is not None else None
                summary["member_alert_ids"] = [alert_ids[i] for i in member_indices]

            summaries.append(summary)

        # Sort by cluster size (descending)
        summaries.sort(key=lambda x: x["size"], reverse=True)

        return summaries
