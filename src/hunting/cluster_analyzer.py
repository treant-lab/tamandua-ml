"""
Behavioral cluster analyzer for threat hunting.

Uses HDBSCAN to cluster similar behaviors and identify outlier clusters
that may indicate malicious activity.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


@dataclass
class Cluster:
    """Represents a behavioral cluster."""

    cluster_id: int
    entity_type: str
    size: int
    is_outlier: bool
    suspiciousness_score: float
    representative_entities: List[Dict[str, Any]]
    features: Dict[str, float]


class BehavioralClusterAnalyzer:
    """
    Clusters similar behaviors to identify suspicious patterns.

    Supports clustering of:
    - Process behaviors (command line, parent, network activity, file access)
    - Network behaviors (destination IPs, ports, protocols, data transfer)
    - User behaviors (login patterns, access patterns, resource usage)
    """

    def __init__(
        self,
        min_cluster_size: int = 3,
        min_samples: int = 2,
        outlier_threshold: float = 0.05,
    ):
        """
        Initialize cluster analyzer.

        Args:
            min_cluster_size: Minimum size for a cluster
            min_samples: Minimum samples for core point
            outlier_threshold: Fraction threshold for outlier clusters
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.outlier_threshold = outlier_threshold
        self.scaler = StandardScaler()
        self.pca: Optional[PCA] = None

    def cluster_processes(
        self, process_events: List[Dict[str, Any]]
    ) -> List[Cluster]:
        """
        Cluster process behaviors.

        Features:
        - Parent process frequency
        - Command line length
        - Number of network connections
        - Number of file operations
        - Elevation status
        - Signature status
        - Process lifetime
        """
        if len(process_events) < self.min_cluster_size:
            logger.warning(
                f"Insufficient process events for clustering: {len(process_events)}"
            )
            return []

        # Extract features
        features, feature_names = self._extract_process_features(process_events)

        # Cluster
        cluster_labels, outlier_scores = self._cluster_features(features)

        # Build cluster objects
        clusters = self._build_clusters(
            cluster_labels=cluster_labels,
            outlier_scores=outlier_scores,
            entities=process_events,
            features=features,
            feature_names=feature_names,
            entity_type="process",
        )

        return clusters

    def cluster_network_activity(
        self, network_events: List[Dict[str, Any]]
    ) -> List[Cluster]:
        """
        Cluster network connection behaviors.

        Features:
        - Destination IP rarity
        - Port frequency
        - Protocol distribution
        - Bytes sent/received
        - Connection duration
        - Time of day
        """
        if len(network_events) < self.min_cluster_size:
            logger.warning(
                f"Insufficient network events for clustering: {len(network_events)}"
            )
            return []

        features, feature_names = self._extract_network_features(network_events)
        cluster_labels, outlier_scores = self._cluster_features(features)

        clusters = self._build_clusters(
            cluster_labels=cluster_labels,
            outlier_scores=outlier_scores,
            entities=network_events,
            features=features,
            feature_names=feature_names,
            entity_type="network",
        )

        return clusters

    def cluster_user_behavior(
        self, user_events: List[Dict[str, Any]]
    ) -> List[Cluster]:
        """
        Cluster user behaviors.

        Features:
        - Login time patterns
        - Resource access frequency
        - Privilege escalation count
        - Failed authentication count
        - Session duration
        - Geographic location consistency
        """
        if len(user_events) < self.min_cluster_size:
            logger.warning(
                f"Insufficient user events for clustering: {len(user_events)}"
            )
            return []

        features, feature_names = self._extract_user_features(user_events)
        cluster_labels, outlier_scores = self._cluster_features(features)

        clusters = self._build_clusters(
            cluster_labels=cluster_labels,
            outlier_scores=outlier_scores,
            entities=user_events,
            features=features,
            feature_names=feature_names,
            entity_type="user",
        )

        return clusters

    def _extract_process_features(
        self, process_events: List[Dict[str, Any]]
    ) -> tuple[np.ndarray, List[str]]:
        """Extract numerical features from process events."""
        feature_vectors = []

        for event in process_events:
            features = [
                # Command line complexity
                len(event.get("command_line", "")),
                # Parent process rarity (0-1)
                self._calculate_rarity(
                    event.get("parent_process_name"), process_events, "parent_process_name"
                ),
                # Network connections count
                len(event.get("network_connections", [])),
                # File operations count
                len(event.get("file_operations", [])),
                # Elevated (1) or not (0)
                1.0 if event.get("is_elevated") else 0.0,
                # Signed (0) or unsigned (1)
                0.0 if event.get("is_signed") else 1.0,
                # Process lifetime (seconds)
                event.get("lifetime_seconds", 0),
                # Child process count
                event.get("child_process_count", 0),
                # External connections (suspicious)
                sum(
                    1
                    for conn in event.get("network_connections", [])
                    if self._is_external_ip(conn.get("dst_ip"))
                ),
                # Registry modifications
                len(event.get("registry_operations", [])),
            ]

            feature_vectors.append(features)

        feature_names = [
            "command_line_length",
            "parent_rarity",
            "network_conn_count",
            "file_op_count",
            "is_elevated",
            "is_unsigned",
            "lifetime_seconds",
            "child_count",
            "external_conn_count",
            "registry_op_count",
        ]

        return np.array(feature_vectors), feature_names

    def _extract_network_features(
        self, network_events: List[Dict[str, Any]]
    ) -> tuple[np.ndarray, List[str]]:
        """Extract numerical features from network events."""
        feature_vectors = []

        for event in network_events:
            features = [
                # Destination IP rarity
                self._calculate_rarity(
                    event.get("dst_ip"), network_events, "dst_ip"
                ),
                # Port rarity
                self._calculate_rarity(
                    event.get("dst_port"), network_events, "dst_port"
                ),
                # Bytes sent
                np.log1p(event.get("bytes_sent", 0)),
                # Bytes received
                np.log1p(event.get("bytes_received", 0)),
                # Connection duration
                event.get("duration_seconds", 0),
                # Time of day (0-23)
                event.get("hour_of_day", 12),
                # Is external IP
                1.0 if self._is_external_ip(event.get("dst_ip")) else 0.0,
                # Protocol (TCP=0, UDP=1, other=2)
                {"tcp": 0.0, "udp": 1.0}.get(
                    event.get("protocol", "").lower(), 2.0
                ),
                # Non-standard port
                1.0 if event.get("dst_port", 0) > 1024 else 0.0,
            ]

            feature_vectors.append(features)

        feature_names = [
            "dst_ip_rarity",
            "dst_port_rarity",
            "log_bytes_sent",
            "log_bytes_received",
            "duration_seconds",
            "hour_of_day",
            "is_external",
            "protocol_type",
            "is_non_standard_port",
        ]

        return np.array(feature_vectors), feature_names

    def _extract_user_features(
        self, user_events: List[Dict[str, Any]]
    ) -> tuple[np.ndarray, List[str]]:
        """Extract numerical features from user behavior events."""
        feature_vectors = []

        for event in user_events:
            features = [
                # Login hour
                event.get("login_hour", 12),
                # Resource access count
                len(event.get("resources_accessed", [])),
                # Privilege escalation count
                event.get("privilege_escalation_count", 0),
                # Failed auth count
                event.get("failed_auth_count", 0),
                # Session duration (minutes)
                event.get("session_duration_minutes", 0),
                # Unusual hour (outside 8am-6pm)
                1.0 if event.get("login_hour", 12) < 8 or event.get("login_hour", 12) > 18 else 0.0,
                # Geographic anomaly
                1.0 if event.get("location_anomaly", False) else 0.0,
                # Administrative actions
                event.get("admin_action_count", 0),
            ]

            feature_vectors.append(features)

        feature_names = [
            "login_hour",
            "resource_access_count",
            "privilege_escalation_count",
            "failed_auth_count",
            "session_duration_minutes",
            "unusual_hour",
            "location_anomaly",
            "admin_action_count",
        ]

        return np.array(feature_vectors), feature_names

    def _cluster_features(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Cluster features using HDBSCAN.

        Returns:
            cluster_labels: Cluster ID for each sample (-1 = noise)
            outlier_scores: Outlier score for each sample
        """
        try:
            import hdbscan
        except ImportError:
            logger.warning(
                "HDBSCAN not available, falling back to simple distance-based clustering"
            )
            return self._fallback_clustering(features)

        # Normalize features
        features_scaled = self.scaler.fit_transform(features)

        # Apply PCA for dimensionality reduction if needed
        if features_scaled.shape[1] > 10:
            self.pca = PCA(n_components=10)
            features_scaled = self.pca.fit_transform(features_scaled)

        # Cluster with HDBSCAN
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            cluster_selection_method="eom",  # Excess of Mass
            prediction_data=True,
        )

        cluster_labels = clusterer.fit_predict(features_scaled)
        outlier_scores = clusterer.outlier_scores_

        logger.info(
            f"Clustering complete: {len(set(cluster_labels))} clusters, "
            f"{sum(cluster_labels == -1)} noise points"
        )

        return cluster_labels, outlier_scores

    def _fallback_clustering(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simple distance-based clustering fallback."""
        from sklearn.cluster import DBSCAN

        features_scaled = self.scaler.fit_transform(features)

        clusterer = DBSCAN(eps=0.5, min_samples=self.min_samples)
        cluster_labels = clusterer.fit_predict(features_scaled)

        # Calculate simple outlier scores based on distance to cluster center
        outlier_scores = np.zeros(len(features))
        for cluster_id in set(cluster_labels):
            if cluster_id == -1:
                continue
            mask = cluster_labels == cluster_id
            cluster_points = features_scaled[mask]
            center = np.mean(cluster_points, axis=0)
            distances = np.linalg.norm(cluster_points - center, axis=1)
            outlier_scores[mask] = distances / (np.max(distances) + 1e-10)

        return cluster_labels, outlier_scores

    def _build_clusters(
        self,
        cluster_labels: np.ndarray,
        outlier_scores: np.ndarray,
        entities: List[Dict[str, Any]],
        features: np.ndarray,
        feature_names: List[str],
        entity_type: str,
    ) -> List[Cluster]:
        """Build Cluster objects from clustering results."""
        clusters = []
        unique_labels = set(cluster_labels)

        total_entities = len(entities)

        for cluster_id in unique_labels:
            if cluster_id == -1:  # Noise points
                continue

            mask = cluster_labels == cluster_id
            cluster_size = sum(mask)

            # Calculate if this is an outlier cluster
            cluster_fraction = cluster_size / total_entities
            is_outlier = cluster_fraction < self.outlier_threshold

            # Calculate suspiciousness score
            avg_outlier_score = np.mean(outlier_scores[mask])
            suspiciousness = self._calculate_cluster_suspiciousness(
                cluster_size=cluster_size,
                total_entities=total_entities,
                avg_outlier_score=avg_outlier_score,
                is_outlier=is_outlier,
            )

            # Get representative entities (up to 5)
            cluster_entities = [
                entities[i] for i in range(len(entities)) if mask[i]
            ]
            representative = cluster_entities[:5]

            # Calculate cluster feature summary
            cluster_features_array = features[mask]
            feature_summary = {
                feature_names[i]: float(np.mean(cluster_features_array[:, i]))
                for i in range(len(feature_names))
            }

            cluster = Cluster(
                cluster_id=int(cluster_id),
                entity_type=entity_type,
                size=cluster_size,
                is_outlier=is_outlier,
                suspiciousness_score=suspiciousness,
                representative_entities=representative,
                features=feature_summary,
            )

            clusters.append(cluster)

        # Sort by suspiciousness
        clusters.sort(key=lambda c: c.suspiciousness_score, reverse=True)

        return clusters

    def _calculate_cluster_suspiciousness(
        self,
        cluster_size: int,
        total_entities: int,
        avg_outlier_score: float,
        is_outlier: bool,
    ) -> float:
        """
        Calculate suspiciousness score for a cluster.

        Factors:
        - Size (smaller = more suspicious)
        - Outlier score (higher = more suspicious)
        - Outlier status (outlier clusters = more suspicious)
        """
        score = 0.0

        # Size factor (small clusters are suspicious)
        size_fraction = cluster_size / total_entities
        if size_fraction < 0.01:
            score += 40
        elif size_fraction < 0.05:
            score += 30
        elif size_fraction < 0.10:
            score += 20

        # Outlier score factor (0-40 points)
        score += avg_outlier_score * 40

        # Outlier cluster bonus
        if is_outlier:
            score += 20

        return min(100, score)

    def _calculate_rarity(
        self, value: Any, all_events: List[Dict[str, Any]], field: str
    ) -> float:
        """Calculate rarity score (0=common, 1=rare) for a value."""
        if value is None:
            return 0.5

        count = sum(1 for event in all_events if event.get(field) == value)
        frequency = count / len(all_events)

        # Rarity = 1 - frequency
        return 1.0 - frequency

    def _is_external_ip(self, ip: Optional[str]) -> bool:
        """Check if IP is external (not private RFC1918)."""
        if not ip:
            return False

        return not (
            ip.startswith("10.")
            or ip.startswith("172.16.")
            or ip.startswith("192.168.")
            or ip.startswith("127.")
        )
