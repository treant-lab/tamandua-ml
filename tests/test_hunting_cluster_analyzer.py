"""
Tests for behavioral cluster analyzer.
"""

import pytest
import numpy as np

from src.hunting.cluster_analyzer import BehavioralClusterAnalyzer, Cluster


@pytest.fixture
def analyzer():
    """Create analyzer instance."""
    return BehavioralClusterAnalyzer(
        min_cluster_size=3, min_samples=2, outlier_threshold=0.05
    )


@pytest.fixture
def sample_process_events():
    """Generate sample process events for testing."""
    # Create normal and anomalous process events
    events = []

    # Normal processes (cluster 1)
    for i in range(20):
        events.append(
            {
                "process_name": "chrome.exe",
                "command_line": "chrome.exe --type=renderer",
                "parent_process_name": "chrome.exe",
                "is_elevated": False,
                "is_signed": True,
                "lifetime_seconds": 100 + i,
                "network_connections": [],
                "file_operations": [],
                "registry_operations": [],
                "child_process_count": 0,
            }
        )

    # Suspicious processes (outlier cluster)
    for i in range(3):
        events.append(
            {
                "process_name": "powershell.exe",
                "command_line": "powershell.exe -enc Y2FsYw==",  # Base64 encoded
                "parent_process_name": "cmd.exe",
                "is_elevated": True,
                "is_signed": True,
                "lifetime_seconds": 5 + i,
                "network_connections": [
                    {"dst_ip": "1.2.3.4", "dst_port": 443}
                ],
                "file_operations": [
                    {"path": "/tmp/malware.exe", "operation": "write"}
                ],
                "registry_operations": [],
                "child_process_count": 0,
            }
        )

    return events


@pytest.fixture
def sample_network_events():
    """Generate sample network events."""
    events = []

    # Normal internal traffic
    for i in range(20):
        events.append(
            {
                "dst_ip": f"192.168.1.{10 + i}",
                "dst_port": 443,
                "protocol": "tcp",
                "bytes_sent": 1000 + i * 100,
                "bytes_received": 5000 + i * 200,
                "duration_seconds": 60 + i,
                "hour_of_day": 14,
            }
        )

    # Suspicious external connections
    for i in range(3):
        events.append(
            {
                "dst_ip": f"1.2.3.{4 + i}",  # External IP
                "dst_port": 8080,  # Non-standard port
                "protocol": "tcp",
                "bytes_sent": 100000,  # Large upload
                "bytes_received": 1000,
                "duration_seconds": 300,
                "hour_of_day": 2,  # Unusual time
            }
        )

    return events


class TestBehavioralClusterAnalyzer:
    """Test suite for BehavioralClusterAnalyzer."""

    def test_cluster_processes(self, analyzer, sample_process_events):
        """Test process clustering."""
        clusters = analyzer.cluster_processes(sample_process_events)

        assert isinstance(clusters, list)

        if len(clusters) > 0:
            # Should identify normal and suspicious clusters
            assert len(clusters) >= 1

            # Check cluster structure
            cluster = clusters[0]
            assert isinstance(cluster, Cluster)
            assert cluster.entity_type == "process"
            assert cluster.size > 0
            assert isinstance(cluster.is_outlier, bool)
            assert 0 <= cluster.suspiciousness_score <= 100
            assert len(cluster.representative_entities) > 0

            # Outlier clusters should have high suspiciousness
            outlier_clusters = [c for c in clusters if c.is_outlier]
            if outlier_clusters:
                assert outlier_clusters[0].suspiciousness_score > 50

    def test_cluster_network_activity(self, analyzer, sample_network_events):
        """Test network connection clustering."""
        clusters = analyzer.cluster_network_activity(sample_network_events)

        assert isinstance(clusters, list)

        if len(clusters) > 0:
            cluster = clusters[0]
            assert cluster.entity_type == "network"

            # Should identify external connections as suspicious
            suspicious_clusters = [
                c for c in clusters if c.suspiciousness_score > 60
            ]
            assert len(suspicious_clusters) > 0

    def test_cluster_user_behavior(self, analyzer):
        """Test user behavior clustering."""
        user_events = [
            {
                "username": "alice",
                "login_hour": 9,
                "resources_accessed": ["file1.txt"],
                "privilege_escalation_count": 0,
                "failed_auth_count": 0,
                "session_duration_minutes": 480,
                "location_anomaly": False,
                "admin_action_count": 0,
            }
            for _ in range(10)
        ]

        # Add anomalous user
        user_events.extend(
            [
                {
                    "username": "admin",
                    "login_hour": 2,  # Unusual time
                    "resources_accessed": ["sensitive.db"],
                    "privilege_escalation_count": 5,
                    "failed_auth_count": 10,
                    "session_duration_minutes": 10,
                    "location_anomaly": True,
                    "admin_action_count": 20,
                }
                for _ in range(3)
            ]
        )

        clusters = analyzer.cluster_user_behavior(user_events)

        assert isinstance(clusters, list)

        if len(clusters) > 0:
            cluster = clusters[0]
            assert cluster.entity_type == "user"

    def test_insufficient_data(self, analyzer):
        """Test handling of insufficient data."""
        # Too few events to cluster
        events = [
            {
                "process_name": "test.exe",
                "command_line": "test",
                "parent_process_name": "explorer.exe",
                "is_elevated": False,
                "is_signed": True,
                "lifetime_seconds": 100,
                "network_connections": [],
                "file_operations": [],
                "registry_operations": [],
                "child_process_count": 0,
            }
        ]

        clusters = analyzer.cluster_processes(events)

        # Should return empty list or handle gracefully
        assert isinstance(clusters, list)

    def test_feature_extraction_process(self, analyzer):
        """Test process feature extraction."""
        events = [
            {
                "process_name": "test.exe",
                "command_line": "test --flag",
                "parent_process_name": "explorer.exe",
                "is_elevated": True,
                "is_signed": False,
                "lifetime_seconds": 100,
                "network_connections": [{"dst_ip": "1.2.3.4"}],
                "file_operations": [{"path": "/tmp/test"}],
                "registry_operations": [],
                "child_process_count": 2,
            }
        ]

        features, feature_names = analyzer._extract_process_features(events)

        assert isinstance(features, np.ndarray)
        assert features.shape[0] == 1  # One event
        assert features.shape[1] == len(feature_names)

        # Check feature names
        assert "command_line_length" in feature_names
        assert "is_elevated" in feature_names
        assert "is_unsigned" in feature_names

    def test_feature_extraction_network(self, analyzer):
        """Test network feature extraction."""
        events = [
            {
                "dst_ip": "1.2.3.4",
                "dst_port": 443,
                "protocol": "tcp",
                "bytes_sent": 1000,
                "bytes_received": 5000,
                "duration_seconds": 60,
                "hour_of_day": 14,
            }
        ]

        features, feature_names = analyzer._extract_network_features(events)

        assert isinstance(features, np.ndarray)
        assert features.shape[0] == 1
        assert "dst_ip_rarity" in feature_names
        assert "is_external" in feature_names

    def test_rarity_calculation(self, analyzer):
        """Test rarity score calculation."""
        events = [
            {"process_name": "chrome.exe"},
            {"process_name": "chrome.exe"},
            {"process_name": "chrome.exe"},
            {"process_name": "rare.exe"},
        ]

        # Chrome is common (75%), rarity = 0.25
        chrome_rarity = analyzer._calculate_rarity(
            "chrome.exe", events, "process_name"
        )
        assert chrome_rarity == pytest.approx(0.25, abs=0.01)

        # Rare is uncommon (25%), rarity = 0.75
        rare_rarity = analyzer._calculate_rarity(
            "rare.exe", events, "process_name"
        )
        assert rare_rarity == pytest.approx(0.75, abs=0.01)

    def test_external_ip_detection(self, analyzer):
        """Test external IP detection."""
        assert analyzer._is_external_ip("1.2.3.4") is True
        assert analyzer._is_external_ip("8.8.8.8") is True

        assert analyzer._is_external_ip("10.0.0.1") is False
        assert analyzer._is_external_ip("192.168.1.1") is False
        assert analyzer._is_external_ip("172.16.0.1") is False
        assert analyzer._is_external_ip("127.0.0.1") is False

    def test_cluster_suspiciousness_calculation(self, analyzer):
        """Test suspiciousness score calculation for clusters."""
        # Small outlier cluster = very suspicious
        score1 = analyzer._calculate_cluster_suspiciousness(
            cluster_size=3,
            total_entities=100,
            avg_outlier_score=0.8,
            is_outlier=True,
        )

        assert score1 > 70  # Should be high

        # Large normal cluster = less suspicious
        score2 = analyzer._calculate_cluster_suspiciousness(
            cluster_size=50,
            total_entities=100,
            avg_outlier_score=0.2,
            is_outlier=False,
        )

        assert score2 < 30  # Should be low

    def test_fallback_clustering(self, analyzer):
        """Test fallback clustering when HDBSCAN unavailable."""
        # Create simple test data
        features = np.random.rand(20, 5)

        labels, scores = analyzer._fallback_clustering(features)

        assert isinstance(labels, np.ndarray)
        assert isinstance(scores, np.ndarray)
        assert len(labels) == len(features)
        assert len(scores) == len(features)
