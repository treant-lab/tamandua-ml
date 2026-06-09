"""
Tests for alert similarity detection.

Tests:
- Alert embedding generation
- Similarity calculation
- Clustering
- Duplicate detection
"""

import numpy as np
import pytest

from src.similarity.alert_embedder import AlertEmbedder
from src.similarity.similarity_calculator import SimilarityCalculator
from src.similarity.clusterer import AlertClusterer
from src.similarity.duplicate_detector import DuplicateDetector


# ==================== Test Data ====================


@pytest.fixture
def sample_alerts():
    """Sample alerts for testing."""
    return [
        {
            "id": "alert-1",
            "title": "Malware detected on endpoint",
            "description": "Suspicious executable found in temp directory",
            "severity": "high",
            "confidence": 0.9,
            "threat_score": 85.0,
            "mitre_tactics": ["execution", "persistence"],
            "mitre_techniques": ["T1059", "T1547"],
            "agent_id": "agent-1",
            "inserted_at": "2024-01-15T10:00:00Z",
            "enrichment": {
                "iocs": {
                    "md5": "abc123",
                    "sha256": "def456"
                }
            }
        },
        {
            "id": "alert-2",
            "title": "Malware detected on endpoint",
            "description": "Suspicious executable found in downloads folder",
            "severity": "high",
            "confidence": 0.85,
            "threat_score": 80.0,
            "mitre_tactics": ["execution", "persistence"],
            "mitre_techniques": ["T1059", "T1547"],
            "agent_id": "agent-1",
            "inserted_at": "2024-01-15T10:05:00Z",
            "enrichment": {
                "iocs": {
                    "md5": "abc123",
                    "sha256": "def456"
                }
            }
        },
        {
            "id": "alert-3",
            "title": "Ransomware activity detected",
            "description": "Mass file encryption observed",
            "severity": "critical",
            "confidence": 0.95,
            "threat_score": 95.0,
            "mitre_tactics": ["impact"],
            "mitre_techniques": ["T1486"],
            "agent_id": "agent-2",
            "inserted_at": "2024-01-15T11:00:00Z",
            "enrichment": {}
        },
        {
            "id": "alert-4",
            "title": "Suspicious network connection",
            "description": "Connection to known C2 server",
            "severity": "medium",
            "confidence": 0.7,
            "threat_score": 60.0,
            "mitre_tactics": ["command_and_control"],
            "mitre_techniques": ["T1071"],
            "agent_id": "agent-3",
            "inserted_at": "2024-01-15T12:00:00Z",
            "enrichment": {}
        }
    ]


# ==================== Alert Embedder Tests ====================


def test_alert_embedder_initialization():
    """Test alert embedder initialization."""
    embedder = AlertEmbedder()

    assert embedder.model is not None
    assert embedder.tokenizer is not None
    assert embedder.target_dim == 768


def test_embed_single_alert(sample_alerts):
    """Test embedding a single alert."""
    embedder = AlertEmbedder()
    alert = sample_alerts[0]

    embedding = embedder.embed_alert(alert)

    assert embedding.shape == (768,)
    assert np.isfinite(embedding).all()
    # Embedding should be normalized
    assert np.abs(np.linalg.norm(embedding) - 1.0) < 0.01


def test_embed_batch_alerts(sample_alerts):
    """Test embedding multiple alerts."""
    embedder = AlertEmbedder()

    embeddings = embedder.embed_alerts_batch(sample_alerts)

    assert embeddings.shape == (4, 768)
    assert np.isfinite(embeddings).all()


def test_similar_alerts_have_similar_embeddings(sample_alerts):
    """Test that similar alerts have similar embeddings."""
    embedder = AlertEmbedder()

    # Alerts 1 and 2 are very similar (same malware, same host)
    emb1 = embedder.embed_alert(sample_alerts[0])
    emb2 = embedder.embed_alert(sample_alerts[1])

    # Alert 3 is different (ransomware vs malware)
    emb3 = embedder.embed_alert(sample_alerts[2])

    # Cosine similarity
    sim_1_2 = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    sim_1_3 = np.dot(emb1, emb3) / (np.linalg.norm(emb1) * np.linalg.norm(emb3))

    # Similar alerts should have higher similarity
    assert sim_1_2 > sim_1_3
    assert sim_1_2 > 0.8  # Should be quite similar


def test_compute_alert_hash(sample_alerts):
    """Test alert hash computation."""
    embedder = AlertEmbedder()

    hash1 = embedder.compute_alert_hash(sample_alerts[0])
    hash2 = embedder.compute_alert_hash(sample_alerts[1])

    # Same IOCs and techniques -> same hash
    assert hash1 == hash2
    assert len(hash1) == 64  # SHA256 hex digest


# ==================== Similarity Calculator Tests ====================


def test_similarity_calculator_initialization():
    """Test similarity calculator initialization."""
    calc = SimilarityCalculator(similarity_threshold=0.8)

    assert calc.similarity_threshold == 0.8


def test_cosine_similarity():
    """Test cosine similarity calculation."""
    calc = SimilarityCalculator()

    vec1 = np.array([1.0, 0.0, 0.0])
    vec2 = np.array([1.0, 0.0, 0.0])
    vec3 = np.array([0.0, 1.0, 0.0])

    # Identical vectors
    assert calc.cosine_similarity(vec1, vec2) == 1.0

    # Orthogonal vectors
    assert calc.cosine_similarity(vec1, vec3) == 0.0


def test_compute_pairwise_similarity():
    """Test pairwise similarity matrix computation."""
    calc = SimilarityCalculator()

    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])

    similarity_matrix = calc.compute_pairwise_similarity(embeddings, metric="cosine")

    assert similarity_matrix.shape == (3, 3)
    # Diagonal should be 1.0
    assert np.allclose(np.diag(similarity_matrix), 1.0)
    # First two vectors are identical
    assert similarity_matrix[0, 1] == 1.0
    # First and third are orthogonal
    assert similarity_matrix[0, 2] == 0.0


def test_find_similar_alerts():
    """Test finding similar alerts."""
    calc = SimilarityCalculator(similarity_threshold=0.8)

    query = np.array([1.0, 0.0, 0.0])
    candidates = np.array([
        [1.0, 0.0, 0.0],  # Identical
        [0.9, 0.1, 0.0],  # Very similar
        [0.0, 1.0, 0.0],  # Orthogonal
    ])

    similar = calc.find_similar_alerts(query, candidates, top_k=5, threshold=0.8)

    # Should find 2 similar alerts
    assert len(similar) == 2
    assert similar[0][0] == 0  # First candidate (identical)
    assert similar[0][1] >= 0.99


# ==================== Clusterer Tests ====================


def test_clusterer_initialization():
    """Test clusterer initialization."""
    clusterer = AlertClusterer(min_cluster_size=2)

    assert clusterer.min_cluster_size == 2


def test_cluster_alerts():
    """Test alert clustering."""
    clusterer = AlertClusterer(min_cluster_size=2)

    # Create embeddings with clear clusters
    embeddings = np.array([
        [0.0, 0.0],  # Cluster 1
        [0.1, 0.1],  # Cluster 1
        [0.0, 0.1],  # Cluster 1
        [10.0, 10.0],  # Cluster 2
        [10.1, 10.0],  # Cluster 2
        [5.0, 5.0],  # Noise (if min_cluster_size=3)
    ])

    cluster_labels, cluster_info = clusterer.cluster_alerts(embeddings)

    assert len(cluster_labels) == 6
    # Should have at least 1 cluster
    assert cluster_info["num_clusters"] >= 1


def test_select_cluster_leaders():
    """Test cluster leader selection."""
    clusterer = AlertClusterer()

    embeddings = np.array([
        [0.0, 0.0],
        [0.1, 0.1],
        [10.0, 10.0],
        [10.1, 10.0],
    ])

    cluster_labels = np.array([0, 0, 1, 1])

    leaders = clusterer.select_cluster_leaders(embeddings, cluster_labels)

    assert len(leaders) == 2  # Two clusters
    assert 0 in leaders  # Cluster 0 has a leader
    assert 1 in leaders  # Cluster 1 has a leader


def test_project_2d():
    """Test 2D projection."""
    clusterer = AlertClusterer()

    # High-dimensional embeddings
    embeddings = np.random.randn(10, 768)

    coords_2d = clusterer.project_2d(embeddings, method="tsne")

    assert coords_2d.shape == (10, 2)
    assert np.isfinite(coords_2d).all()


# ==================== Duplicate Detector Tests ====================


def test_duplicate_detector_initialization():
    """Test duplicate detector initialization."""
    detector = DuplicateDetector(
        exact_duplicate_window_minutes=60,
        near_duplicate_similarity_threshold=0.95
    )

    assert detector.near_duplicate_similarity_threshold == 0.95


def test_find_exact_duplicates(sample_alerts):
    """Test exact duplicate detection."""
    detector = DuplicateDetector()
    embedder = AlertEmbedder()

    # Compute hashes
    hashes = [embedder.compute_alert_hash(alert) for alert in sample_alerts]
    timestamps = [alert["inserted_at"] for alert in sample_alerts]

    exact_duplicates = detector.find_exact_duplicates(hashes, timestamps)

    # Alerts 1 and 2 should be detected as exact duplicates (same hash)
    assert 0 in exact_duplicates
    assert 1 in exact_duplicates[0]


def test_find_near_duplicates(sample_alerts):
    """Test near-duplicate detection."""
    detector = DuplicateDetector()
    embedder = AlertEmbedder()
    calc = SimilarityCalculator()

    # Generate embeddings
    embeddings = embedder.embed_alerts_batch(sample_alerts)

    # Compute similarity matrix
    similarity_matrix = calc.compute_pairwise_similarity(embeddings)

    timestamps = [alert["inserted_at"] for alert in sample_alerts]
    agent_ids = [alert["agent_id"] for alert in sample_alerts]

    near_duplicates = detector.find_near_duplicates(
        similarity_matrix,
        timestamps,
        agent_ids
    )

    # Should detect some near-duplicates
    assert isinstance(near_duplicates, dict)


def test_mark_duplicates(sample_alerts):
    """Test marking alerts as duplicates."""
    detector = DuplicateDetector()

    exact_duplicates = {0: [1]}
    near_duplicates = {}

    marked_alerts = detector.mark_duplicates(sample_alerts, exact_duplicates, near_duplicates)

    # Alert 2 should be marked as duplicate
    assert marked_alerts[1]["is_duplicate"] is True
    assert marked_alerts[1]["duplicate_type"] == "exact"
    assert marked_alerts[1]["original_alert_id"] == "alert-1"


# ==================== Integration Tests ====================


def test_end_to_end_similarity_detection(sample_alerts):
    """Test end-to-end similarity detection pipeline."""
    embedder = AlertEmbedder()
    calc = SimilarityCalculator()
    clusterer = AlertClusterer(min_cluster_size=2)

    # 1. Generate embeddings
    embeddings = embedder.embed_alerts_batch(sample_alerts)
    assert embeddings.shape[0] == len(sample_alerts)

    # 2. Compute similarity
    similarity_matrix = calc.compute_pairwise_similarity(embeddings)
    assert similarity_matrix.shape == (len(sample_alerts), len(sample_alerts))

    # 3. Cluster alerts
    cluster_labels, cluster_info = clusterer.cluster_alerts(embeddings)
    assert len(cluster_labels) == len(sample_alerts)

    # 4. Select leaders
    leaders = clusterer.select_cluster_leaders(embeddings, cluster_labels)
    assert isinstance(leaders, dict)

    # 5. Generate visualization
    coords_2d = clusterer.project_2d(embeddings)
    assert coords_2d.shape == (len(sample_alerts), 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
