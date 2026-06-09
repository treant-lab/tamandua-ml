"""
Feature extraction from threat hunting findings.

Analyzes successful hunt findings and extracts common behavioral patterns
that can be used to generate detection rules.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Set, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import DBSCAN
import structlog

logger = structlog.get_logger()


@dataclass
class ExtractedFeatures:
    """Features extracted from hunt findings."""

    # Process patterns
    process_names: List[Tuple[str, float]]  # (name, frequency)
    process_paths: List[Tuple[str, float]]
    command_line_patterns: List[Tuple[str, float]]
    parent_child_relationships: List[Tuple[str, str, float]]  # (parent, child, frequency)

    # Network patterns
    ip_addresses: List[Tuple[str, float]]
    domains: List[Tuple[str, float]]
    ports: List[Tuple[int, float]]
    user_agents: List[Tuple[str, float]]

    # File patterns
    file_paths: List[Tuple[str, float]]
    file_extensions: List[Tuple[str, float]]
    file_hashes: List[Tuple[str, float]]
    registry_keys: List[Tuple[str, float]]

    # Behavioral patterns
    api_call_sequences: List[Tuple[List[str], float]]
    registry_operations: List[Tuple[str, str, float]]  # (operation, key, frequency)
    network_behaviors: List[Tuple[str, float]]  # (behavior description, frequency)

    # Statistical features
    temporal_patterns: Dict[str, Any]  # Time-based patterns
    clusters: List[Dict[str, Any]]  # Clustered similar findings

    # Metadata
    finding_count: int
    time_range: Tuple[float, float]  # (start, end)
    mitre_techniques: List[Tuple[str, float]]  # (technique_id, frequency)


class FeatureExtractor:
    """
    Extracts features from threat hunting findings to identify patterns
    suitable for rule generation.
    """

    def __init__(
        self,
        min_frequency_threshold: float = 0.3,
        max_features: int = 50,
        clustering_eps: float = 0.3,
        min_cluster_size: int = 2
    ):
        """
        Initialize the feature extractor.

        Args:
            min_frequency_threshold: Minimum frequency (0-1) for a pattern to be considered
            max_features: Maximum number of features per category
            clustering_eps: DBSCAN epsilon for clustering similar findings
            min_cluster_size: Minimum cluster size for DBSCAN
        """
        self.min_freq = min_frequency_threshold
        self.max_features = max_features
        self.clustering_eps = clustering_eps
        self.min_cluster_size = min_cluster_size

    def extract(self, findings: List[Dict[str, Any]]) -> ExtractedFeatures:
        """
        Extract features from a list of hunt findings.

        Args:
            findings: List of finding dictionaries with telemetry events

        Returns:
            ExtractedFeatures object with all extracted patterns
        """
        logger.info("Extracting features from hunt findings", count=len(findings))

        if not findings:
            return self._empty_features()

        total = len(findings)

        # Extract process features
        process_names = self._extract_frequency_patterns(
            findings, ["event", "process", "name"], total
        )
        process_paths = self._extract_frequency_patterns(
            findings, ["event", "process", "path"], total
        )
        command_lines = self._extract_command_line_patterns(findings, total)
        parent_child = self._extract_parent_child_relationships(findings, total)

        # Extract network features
        ips = self._extract_frequency_patterns(
            findings, ["event", "network", "dst_ip"], total
        )
        domains = self._extract_frequency_patterns(
            findings, ["event", "network", "domain"], total
        )
        ports = self._extract_numeric_patterns(
            findings, ["event", "network", "dst_port"], total
        )
        user_agents = self._extract_frequency_patterns(
            findings, ["event", "network", "user_agent"], total
        )

        # Extract file features
        file_paths = self._extract_frequency_patterns(
            findings, ["event", "file", "path"], total
        )
        file_exts = self._extract_file_extensions(findings, total)
        file_hashes = self._extract_frequency_patterns(
            findings, ["event", "file", "hash"], total
        )
        registry_keys = self._extract_frequency_patterns(
            findings, ["event", "registry", "key"], total
        )

        # Extract behavioral patterns
        api_sequences = self._extract_api_sequences(findings, total)
        registry_ops = self._extract_registry_operations(findings, total)
        network_behaviors = self._extract_network_behaviors(findings, total)

        # Extract temporal patterns
        temporal = self._extract_temporal_patterns(findings)

        # Cluster similar findings
        clusters = self._cluster_findings(findings)

        # Extract MITRE techniques
        mitre_techniques = self._extract_mitre_techniques(findings, total)

        # Compute time range
        timestamps = [f.get("timestamp", 0) for f in findings]
        time_range = (min(timestamps) if timestamps else 0, max(timestamps) if timestamps else 0)

        logger.info(
            "Feature extraction completed",
            process_patterns=len(process_names),
            network_patterns=len(ips) + len(domains),
            file_patterns=len(file_paths),
            clusters=len(clusters)
        )

        return ExtractedFeatures(
            process_names=process_names,
            process_paths=process_paths,
            command_line_patterns=command_lines,
            parent_child_relationships=parent_child,
            ip_addresses=ips,
            domains=domains,
            ports=ports,
            user_agents=user_agents,
            file_paths=file_paths,
            file_extensions=file_exts,
            file_hashes=file_hashes,
            registry_keys=registry_keys,
            api_call_sequences=api_sequences,
            registry_operations=registry_ops,
            network_behaviors=network_behaviors,
            temporal_patterns=temporal,
            clusters=clusters,
            finding_count=total,
            time_range=time_range,
            mitre_techniques=mitre_techniques
        )

    def _extract_frequency_patterns(
        self, findings: List[Dict], path: List[str], total: int
    ) -> List[Tuple[str, float]]:
        """Extract and count string patterns at a specific path in the findings."""
        values = []
        for finding in findings:
            value = self._get_nested_value(finding, path)
            if value and isinstance(value, str):
                values.append(value)

        counter = Counter(values)
        patterns = [
            (value, count / total)
            for value, count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_numeric_patterns(
        self, findings: List[Dict], path: List[str], total: int
    ) -> List[Tuple[int, float]]:
        """Extract numeric patterns (e.g., ports)."""
        values = []
        for finding in findings:
            value = self._get_nested_value(finding, path)
            if value is not None and isinstance(value, (int, float)):
                values.append(int(value))

        counter = Counter(values)
        patterns = [
            (value, count / total)
            for value, count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_command_line_patterns(
        self, findings: List[Dict], total: int
    ) -> List[Tuple[str, float]]:
        """Extract command line patterns using regex to generalize arguments."""
        command_lines = []
        for finding in findings:
            cmd = self._get_nested_value(finding, ["event", "process", "command_line"])
            if cmd:
                command_lines.append(cmd)

        if not command_lines:
            return []

        # Generalize command lines
        generalized = []
        for cmd in command_lines:
            # Replace file paths with placeholder
            cmd = re.sub(r'[A-Za-z]:\\[^\s]+', '<PATH>', cmd)
            cmd = re.sub(r'/[^\s]+', '<PATH>', cmd)
            # Replace IPs
            cmd = re.sub(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '<IP>', cmd)
            # Replace UUIDs
            cmd = re.sub(r'\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b', '<UUID>', cmd)
            # Replace long hex strings
            cmd = re.sub(r'\b[0-9a-f]{16,}\b', '<HEX>', cmd)
            generalized.append(cmd)

        counter = Counter(generalized)
        patterns = [
            (value, count / total)
            for value, count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_parent_child_relationships(
        self, findings: List[Dict], total: int
    ) -> List[Tuple[str, str, float]]:
        """Extract parent-child process relationships."""
        relationships = []
        for finding in findings:
            parent = self._get_nested_value(finding, ["event", "process", "parent_name"])
            child = self._get_nested_value(finding, ["event", "process", "name"])
            if parent and child:
                relationships.append((parent, child))

        counter = Counter(relationships)
        patterns = [
            (parent, child, count / total)
            for (parent, child), count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_file_extensions(
        self, findings: List[Dict], total: int
    ) -> List[Tuple[str, float]]:
        """Extract file extensions from file paths."""
        extensions = []
        for finding in findings:
            path = self._get_nested_value(finding, ["event", "file", "path"])
            if path and isinstance(path, str):
                ext = path.split('.')[-1].lower() if '.' in path else ''
                if ext:
                    extensions.append(ext)

        counter = Counter(extensions)
        patterns = [
            (ext, count / total)
            for ext, count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_api_sequences(
        self, findings: List[Dict], total: int
    ) -> List[Tuple[List[str], float]]:
        """Extract common API call sequences."""
        sequences = []
        for finding in findings:
            api_calls = self._get_nested_value(finding, ["event", "api_calls"])
            if api_calls and isinstance(api_calls, list):
                # Extract sequences of 3-5 calls
                for length in [3, 4, 5]:
                    for i in range(len(api_calls) - length + 1):
                        seq = tuple(api_calls[i:i+length])
                        sequences.append(seq)

        counter = Counter(sequences)
        patterns = [
            (list(seq), count / total)
            for seq, count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_registry_operations(
        self, findings: List[Dict], total: int
    ) -> List[Tuple[str, str, float]]:
        """Extract registry operations (read/write/delete on specific keys)."""
        operations = []
        for finding in findings:
            op = self._get_nested_value(finding, ["event", "registry", "operation"])
            key = self._get_nested_value(finding, ["event", "registry", "key"])
            if op and key:
                # Generalize registry paths
                key = re.sub(r'\\[0-9a-f-]{36}', '\\<GUID>', key)
                operations.append((op, key))

        counter = Counter(operations)
        patterns = [
            (op, key, count / total)
            for (op, key), count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_network_behaviors(
        self, findings: List[Dict], total: int
    ) -> List[Tuple[str, float]]:
        """Extract high-level network behavior descriptions."""
        behaviors = []
        for finding in findings:
            event = finding.get("event", {})
            network = event.get("network", {})

            # Classify behavior
            if network.get("protocol") == "dns":
                behaviors.append("DNS query")
            elif network.get("protocol") in ["http", "https"]:
                method = network.get("method", "")
                if method:
                    behaviors.append(f"HTTP {method}")
            elif network.get("dst_port") == 445:
                behaviors.append("SMB connection")
            elif network.get("dst_port") == 3389:
                behaviors.append("RDP connection")
            elif network.get("direction") == "outbound":
                behaviors.append("Outbound connection")

        counter = Counter(behaviors)
        patterns = [
            (behavior, count / total)
            for behavior, count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _extract_temporal_patterns(self, findings: List[Dict]) -> Dict[str, Any]:
        """Extract temporal patterns (time of day, day of week, etc.)."""
        import datetime

        timestamps = [f.get("timestamp", 0) for f in findings if f.get("timestamp")]
        if not timestamps:
            return {}

        datetimes = [datetime.datetime.fromtimestamp(ts) for ts in timestamps]

        # Hour of day distribution
        hours = [dt.hour for dt in datetimes]
        hour_dist = Counter(hours)

        # Day of week distribution
        weekdays = [dt.weekday() for dt in datetimes]
        weekday_dist = Counter(weekdays)

        # Time between events
        sorted_times = sorted(timestamps)
        intervals = [sorted_times[i+1] - sorted_times[i] for i in range(len(sorted_times)-1)]

        return {
            "hour_distribution": dict(hour_dist),
            "weekday_distribution": dict(weekday_dist),
            "mean_interval_seconds": np.mean(intervals) if intervals else 0,
            "median_interval_seconds": np.median(intervals) if intervals else 0,
        }

    def _cluster_findings(self, findings: List[Dict]) -> List[Dict[str, Any]]:
        """Cluster similar findings using DBSCAN."""
        if len(findings) < self.min_cluster_size:
            return []

        # Create text representation of each finding for clustering
        texts = []
        for finding in findings:
            text_parts = []
            event = finding.get("event", {})

            # Include key fields
            for key in ["process", "network", "file", "registry"]:
                if key in event and event[key]:
                    text_parts.append(str(event[key]))

            texts.append(" ".join(text_parts))

        if not texts or all(not t for t in texts):
            return []

        # Vectorize
        try:
            vectorizer = TfidfVectorizer(max_features=100, min_df=1)
            X = vectorizer.fit_transform(texts)

            # Cluster
            clustering = DBSCAN(eps=self.clustering_eps, min_samples=self.min_cluster_size, metric='cosine')
            labels = clustering.fit_predict(X.toarray())

            # Group by cluster
            clusters = defaultdict(list)
            for idx, label in enumerate(labels):
                if label != -1:  # Ignore noise
                    clusters[label].append(findings[idx])

            # Return cluster summaries
            result = []
            for cluster_id, cluster_findings in clusters.items():
                result.append({
                    "cluster_id": int(cluster_id),
                    "size": len(cluster_findings),
                    "findings": cluster_findings[:10]  # Sample
                })

            return result
        except Exception as e:
            logger.warning("Clustering failed", error=str(e))
            return []

    def _extract_mitre_techniques(
        self, findings: List[Dict], total: int
    ) -> List[Tuple[str, float]]:
        """Extract MITRE ATT&CK techniques from findings."""
        techniques = []
        for finding in findings:
            technique = finding.get("mitre_technique")
            if technique:
                techniques.append(technique)

        counter = Counter(techniques)
        patterns = [
            (technique, count / total)
            for technique, count in counter.most_common(self.max_features)
            if count / total >= self.min_freq
        ]

        return patterns

    def _get_nested_value(self, data: Dict, path: List[str]) -> Any:
        """Get value from nested dictionary using path."""
        current = data
        for key in path:
            if isinstance(current, dict):
                current = current.get(key)
                if current is None:
                    return None
            else:
                return None
        return current

    def _empty_features(self) -> ExtractedFeatures:
        """Return empty features object."""
        return ExtractedFeatures(
            process_names=[],
            process_paths=[],
            command_line_patterns=[],
            parent_child_relationships=[],
            ip_addresses=[],
            domains=[],
            ports=[],
            user_agents=[],
            file_paths=[],
            file_extensions=[],
            file_hashes=[],
            registry_keys=[],
            api_call_sequences=[],
            registry_operations=[],
            network_behaviors=[],
            temporal_patterns={},
            clusters=[],
            finding_count=0,
            time_range=(0, 0),
            mitre_techniques=[]
        )
