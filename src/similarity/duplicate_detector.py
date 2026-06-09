"""
Duplicate alert detector.

Provides:
- Exact duplicate detection (same IOCs, same host, similar time)
- Near-duplicate detection (high similarity + temporal proximity)
- Auto-close duplicate alerts
- Link to original alert
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import structlog

logger = structlog.get_logger()


class DuplicateDetector:
    """
    Detect duplicate and near-duplicate alerts.

    Duplicate criteria:
    1. Exact duplicate:
       - Same alert hash (title + agent_id + techniques + IOC hashes)
       - Within time window (default: 1 hour)

    2. Near-duplicate:
       - High similarity (>0.95)
       - Same agent
       - Within time window (default: 1 hour)
    """

    def __init__(
        self,
        exact_duplicate_window_minutes: int = 60,
        near_duplicate_window_minutes: int = 60,
        near_duplicate_similarity_threshold: float = 0.95,
    ):
        """
        Initialize duplicate detector.

        Args:
            exact_duplicate_window_minutes: Time window for exact duplicates (default: 60 min)
            near_duplicate_window_minutes: Time window for near-duplicates (default: 60 min)
            near_duplicate_similarity_threshold: Similarity threshold for near-duplicates (default: 0.95)
        """
        self.exact_duplicate_window = timedelta(minutes=exact_duplicate_window_minutes)
        self.near_duplicate_window = timedelta(minutes=near_duplicate_window_minutes)
        self.near_duplicate_similarity_threshold = near_duplicate_similarity_threshold

        logger.info(
            "Duplicate detector initialized",
            exact_duplicate_window_minutes=exact_duplicate_window_minutes,
            near_duplicate_window_minutes=near_duplicate_window_minutes,
            near_duplicate_similarity_threshold=near_duplicate_similarity_threshold,
        )

    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """
        Parse ISO timestamp string to datetime.

        Args:
            timestamp_str: ISO format timestamp

        Returns:
            datetime object
        """
        # Handle various ISO formats
        for fmt in [
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
        ]:
            try:
                return datetime.strptime(timestamp_str, fmt)
            except ValueError:
                continue

        # Fallback: try parsing as ISO format
        try:
            return datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        except Exception as e:
            logger.warning("Failed to parse timestamp", timestamp=timestamp_str, error=str(e))
            return datetime.utcnow()

    def find_exact_duplicates(
        self,
        alert_hashes: List[str],
        alert_timestamps: List[str],
    ) -> Dict[int, List[int]]:
        """
        Find exact duplicate alerts based on hash.

        Args:
            alert_hashes: List of alert hashes (from AlertEmbedder.compute_alert_hash)
            alert_timestamps: List of alert timestamps (ISO format)

        Returns:
            Dictionary mapping original_index -> [duplicate_indices]
        """
        duplicates = {}

        # Build hash -> [(index, timestamp)] mapping
        hash_map = {}
        for i, (hash_val, timestamp_str) in enumerate(zip(alert_hashes, alert_timestamps)):
            timestamp = self._parse_timestamp(timestamp_str)

            if hash_val not in hash_map:
                hash_map[hash_val] = []

            hash_map[hash_val].append((i, timestamp))

        # Find duplicates within time window
        for hash_val, entries in hash_map.items():
            if len(entries) < 2:
                continue

            # Sort by timestamp
            entries.sort(key=lambda x: x[1])

            # First entry is the original
            original_idx, original_timestamp = entries[0]

            # Check subsequent entries
            duplicate_indices = []
            for idx, timestamp in entries[1:]:
                time_diff = abs((timestamp - original_timestamp).total_seconds() / 60)

                if time_diff <= self.exact_duplicate_window.total_seconds() / 60:
                    duplicate_indices.append(idx)

            if duplicate_indices:
                duplicates[original_idx] = duplicate_indices

        return duplicates

    def find_near_duplicates(
        self,
        similarity_matrix: "np.ndarray",
        alert_timestamps: List[str],
        agent_ids: List[str],
    ) -> Dict[int, List[int]]:
        """
        Find near-duplicate alerts based on similarity + temporal proximity.

        Args:
            similarity_matrix: Pairwise similarity matrix [num_alerts, num_alerts]
            alert_timestamps: List of alert timestamps (ISO format)
            agent_ids: List of agent IDs

        Returns:
            Dictionary mapping original_index -> [near_duplicate_indices]
        """
        import numpy as np

        num_alerts = similarity_matrix.shape[0]
        near_duplicates = {}

        # Parse all timestamps
        timestamps = [self._parse_timestamp(ts) for ts in alert_timestamps]

        # Find near-duplicates
        for i in range(num_alerts):
            near_duplicate_indices = []

            for j in range(i + 1, num_alerts):
                # Check similarity threshold
                if similarity_matrix[i, j] < self.near_duplicate_similarity_threshold:
                    continue

                # Check same agent
                if agent_ids[i] != agent_ids[j]:
                    continue

                # Check time window
                time_diff = abs((timestamps[j] - timestamps[i]).total_seconds() / 60)
                if time_diff > self.near_duplicate_window.total_seconds() / 60:
                    continue

                near_duplicate_indices.append(j)

            if near_duplicate_indices:
                near_duplicates[i] = near_duplicate_indices

        return near_duplicates

    def mark_duplicates(
        self,
        alerts: List[Dict],
        exact_duplicates: Dict[int, List[int]],
        near_duplicates: Dict[int, List[int]],
    ) -> List[Dict]:
        """
        Mark alerts as duplicates and link to originals.

        Args:
            alerts: List of alert dictionaries
            exact_duplicates: Exact duplicate mapping (original -> duplicates)
            near_duplicates: Near-duplicate mapping (original -> near-duplicates)

        Returns:
            Updated alerts with duplicate metadata:
            - is_duplicate: bool
            - duplicate_type: "exact" or "near"
            - original_alert_id: str (UUID of original alert)
            - duplicate_of_index: int (index of original alert)
        """
        # Create a copy to avoid modifying original
        updated_alerts = [alert.copy() for alert in alerts]

        # Mark exact duplicates
        for original_idx, duplicate_indices in exact_duplicates.items():
            original_id = alerts[original_idx].get("id", f"alert_{original_idx}")

            for dup_idx in duplicate_indices:
                updated_alerts[dup_idx]["is_duplicate"] = True
                updated_alerts[dup_idx]["duplicate_type"] = "exact"
                updated_alerts[dup_idx]["original_alert_id"] = original_id
                updated_alerts[dup_idx]["duplicate_of_index"] = original_idx

        # Mark near-duplicates (only if not already marked as exact duplicate)
        for original_idx, near_dup_indices in near_duplicates.items():
            original_id = alerts[original_idx].get("id", f"alert_{original_idx}")

            for dup_idx in near_dup_indices:
                # Skip if already marked as exact duplicate
                if updated_alerts[dup_idx].get("is_duplicate"):
                    continue

                updated_alerts[dup_idx]["is_duplicate"] = True
                updated_alerts[dup_idx]["duplicate_type"] = "near"
                updated_alerts[dup_idx]["original_alert_id"] = original_id
                updated_alerts[dup_idx]["duplicate_of_index"] = original_idx

        return updated_alerts

    def get_duplicate_statistics(
        self,
        exact_duplicates: Dict[int, List[int]],
        near_duplicates: Dict[int, List[int]],
        num_alerts: int,
    ) -> Dict:
        """
        Compute duplicate detection statistics.

        Args:
            exact_duplicates: Exact duplicate mapping
            near_duplicates: Near-duplicate mapping
            num_alerts: Total number of alerts

        Returns:
            Statistics dictionary
        """
        num_exact_duplicates = sum(len(dups) for dups in exact_duplicates.values())
        num_near_duplicates = sum(len(dups) for dups in near_duplicates.values())

        # Count unique alerts (alerts that are not duplicates)
        duplicate_indices = set()
        for dups in exact_duplicates.values():
            duplicate_indices.update(dups)
        for dups in near_duplicates.values():
            duplicate_indices.update(dups)

        num_unique_alerts = num_alerts - len(duplicate_indices)

        return {
            "num_alerts": num_alerts,
            "num_unique_alerts": num_unique_alerts,
            "num_exact_duplicates": num_exact_duplicates,
            "num_near_duplicates": num_near_duplicates,
            "duplicate_rate": len(duplicate_indices) / num_alerts if num_alerts > 0 else 0.0,
            "num_duplicate_groups": len(exact_duplicates) + len(near_duplicates),
        }
