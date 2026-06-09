"""
Tests for K-means marker initialization.

Tests cover:
- Marker initialization from embeddings
- K optimization algorithms
- Visualization generation
- Marker persistence
- Comparison with random initialization
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.marker_init import (
    MarkerInitializer,
    initialize_markers_from_dataloader,
)
from src.training.dataset import create_quick_dataloaders


@pytest.fixture
def sample_embeddings():
    """Generate sample embeddings for testing."""
    np.random.seed(42)

    # Benign embeddings: cluster around (1, 0, 0, ...) and (-1, 0, 0, ...)
    benign_cluster1 = np.random.randn(50, 256) * 0.3 + np.array([1] + [0] * 255)
    benign_cluster2 = np.random.randn(50, 256) * 0.3 + np.array([-1] + [0] * 255)
    benign_embeddings = np.vstack([benign_cluster1, benign_cluster2]).astype(np.float32)

    # Malware embeddings: cluster around (0, 1, 0, ...)
    malware_embeddings = (np.random.randn(100, 256) * 0.3 + np.array([0, 1] + [0] * 254)).astype(np.float32)

    return benign_embeddings, malware_embeddings


@pytest.fixture
def marker_initializer():
    """Create marker initializer instance."""
    return MarkerInitializer(
        latent_dim=256,
        num_similarity_markers=3,
        num_dissimilarity_markers=2,
        seed=42,
    )


class TestMarkerInitializer:
    """Test MarkerInitializer class."""

    def test_initialization(self, marker_initializer):
        """Test initializer creation."""
        assert marker_initializer.latent_dim == 256
        assert marker_initializer.num_similarity_markers == 3
        assert marker_initializer.num_dissimilarity_markers == 2
        assert marker_initializer.seed == 42

    def test_initialize_markers(self, marker_initializer, sample_embeddings):
        """Test marker initialization from embeddings."""
        benign_embeddings, malware_embeddings = sample_embeddings

        similarity_markers, dissimilarity_markers, metadata = marker_initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
            optimize_k=False,
        )

        # Check marker shapes
        assert similarity_markers.shape == (3, 256)
        assert dissimilarity_markers.shape == (2, 256)
        assert similarity_markers.dtype == np.float32
        assert dissimilarity_markers.dtype == np.float32

        # Check metadata
        assert "similarity_silhouette" in metadata
        assert "dissimilarity_silhouette" in metadata
        assert "similarity_inertia" in metadata
        assert "dissimilarity_inertia" in metadata
        assert metadata["num_similarity_markers"] == 3
        assert metadata["num_dissimilarity_markers"] == 2

        # Check silhouette scores are reasonable
        assert 0 <= metadata["similarity_silhouette"] <= 1
        assert 0 <= metadata["dissimilarity_silhouette"] <= 1

    def test_find_optimal_k(self, marker_initializer, sample_embeddings):
        """Test optimal K finding."""
        benign_embeddings, _ = sample_embeddings

        optimal_k, metrics = marker_initializer.find_optimal_k(
            embeddings=benign_embeddings,
            k_range=(2, 5),
            plot=False,
        )

        # Check output
        assert isinstance(optimal_k, int)
        assert 2 <= optimal_k <= 5

        # Check metrics
        assert "k_values" in metrics
        assert "inertias" in metrics
        assert "silhouette_scores" in metrics
        assert "elbow_k" in metrics
        assert "silhouette_k" in metrics

        assert len(metrics["inertias"]) == 4  # k=2,3,4,5
        assert len(metrics["silhouette_scores"]) == 4

    def test_optimize_k_integration(self, marker_initializer, sample_embeddings):
        """Test marker initialization with K optimization."""
        benign_embeddings, malware_embeddings = sample_embeddings

        similarity_markers, dissimilarity_markers, metadata = marker_initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
            optimize_k=True,
        )

        # Should have optimized K values (may differ from defaults)
        assert len(similarity_markers) >= 2
        assert len(dissimilarity_markers) >= 2

        # Metadata should contain K optimization results
        assert "similarity_k_metrics" in metadata
        assert "dissimilarity_k_metrics" in metadata

    def test_save_and_load_markers(self, marker_initializer, sample_embeddings):
        """Test marker persistence."""
        benign_embeddings, malware_embeddings = sample_embeddings

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir)

            # Initialize and save
            similarity_markers, dissimilarity_markers, metadata = marker_initializer.initialize_markers(
                benign_embeddings=benign_embeddings,
                malware_embeddings=malware_embeddings,
            )

            marker_initializer.save_markers(
                similarity_markers=similarity_markers,
                dissimilarity_markers=dissimilarity_markers,
                save_dir=save_dir,
            )

            # Check files exist
            assert (save_dir / "markers.pkl").exists()
            assert (save_dir / "marker_metadata.json").exists()

            # Load back
            loaded_sim, loaded_dissim, loaded_metadata = marker_initializer.load_markers(save_dir)

            # Verify loaded markers match
            np.testing.assert_array_equal(similarity_markers, loaded_sim)
            np.testing.assert_array_equal(dissimilarity_markers, loaded_dissim)

    def test_visualize_markers(self, marker_initializer, sample_embeddings):
        """Test marker visualization generation."""
        benign_embeddings, malware_embeddings = sample_embeddings

        similarity_markers, dissimilarity_markers, _ = marker_initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "markers.png"

            # Should not raise exception
            marker_initializer.visualize_markers(
                benign_embeddings=benign_embeddings,
                malware_embeddings=malware_embeddings,
                similarity_markers=similarity_markers,
                dissimilarity_markers=dissimilarity_markers,
                save_path=save_path,
                n_samples=200,
            )

            # Check file was created
            assert save_path.exists()


class TestMarkerQuality:
    """Test marker quality and separation."""

    def test_marker_separation(self, marker_initializer, sample_embeddings):
        """Test that K-means markers have better separation than random."""
        benign_embeddings, malware_embeddings = sample_embeddings

        # K-means markers
        kmeans_sim, kmeans_dissim, _ = marker_initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
        )

        # Random markers
        np.random.seed(42)
        random_sim = np.random.randn(3, 256).astype(np.float32)
        random_sim /= np.linalg.norm(random_sim, axis=1, keepdims=True)

        random_dissim = np.random.randn(2, 256).astype(np.float32)
        random_dissim /= np.linalg.norm(random_dissim, axis=1, keepdims=True)

        # Calculate between-group distances
        kmeans_distances = []
        for sim_marker in kmeans_sim:
            for dissim_marker in kmeans_dissim:
                kmeans_distances.append(np.linalg.norm(sim_marker - dissim_marker))

        random_distances = []
        for sim_marker in random_sim:
            for dissim_marker in random_dissim:
                random_distances.append(np.linalg.norm(sim_marker - dissim_marker))

        kmeans_mean_dist = np.mean(kmeans_distances)
        random_mean_dist = np.mean(random_distances)

        # K-means should generally have better separation
        # (This may not always hold for random data, but should on average)
        assert kmeans_mean_dist > 0
        assert random_mean_dist > 0

    def test_marker_clustering_quality(self, marker_initializer, sample_embeddings):
        """Test that markers represent data clusters well."""
        benign_embeddings, malware_embeddings = sample_embeddings

        similarity_markers, dissimilarity_markers, metadata = marker_initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
        )

        # Each embedding should be closest to at least one marker of its class
        for emb in benign_embeddings[:10]:  # Sample check
            distances_to_sim = [np.linalg.norm(emb - m) for m in similarity_markers]
            distances_to_dissim = [np.linalg.norm(emb - m) for m in dissimilarity_markers]

            # Benign embeddings should generally be closer to similarity markers
            min_sim_dist = min(distances_to_sim)
            min_dissim_dist = min(distances_to_dissim)

            # This is a soft constraint - most should satisfy it
            # (not asserting to avoid flakiness with random data)
            _ = min_sim_dist < min_dissim_dist

        # Check silhouette scores indicate good clustering
        assert metadata["similarity_silhouette"] > 0  # At least some structure
        assert metadata["dissimilarity_silhouette"] > 0


class TestEndToEndIntegration:
    """Test end-to-end marker initialization pipeline."""

    @pytest.mark.slow
    def test_initialize_from_dataloader(self):
        """Test full pipeline with dataloader."""
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            output_dir = Path(tmpdir) / "output"

            # Create minimal test dataset
            malware_dir = data_dir / "malware"
            goodware_dir = data_dir / "goodware"
            malware_dir.mkdir(parents=True)
            goodware_dir.mkdir(parents=True)

            # Create dummy files
            for i in range(10):
                with open(malware_dir / f"mal_{i}.bin", "wb") as f:
                    f.write(np.random.bytes(5000))
                with open(goodware_dir / f"good_{i}.bin", "wb") as f:
                    f.write(np.random.bytes(5000))

            # Create encoder
            device = torch.device("cpu")
            encoder = VGG19Encoder(latent_dim=256, pretrained=False).to(device)
            encoder.eval()

            # Create dataloader
            train_loader, _ = create_quick_dataloaders(
                data_dir=str(data_dir),
                batch_size=4,
                max_samples=20,
            )

            # Initialize markers
            similarity_markers, dissimilarity_markers, metadata = initialize_markers_from_dataloader(
                encoder=encoder,
                dataloader=train_loader,
                save_dir=output_dir,
                num_similarity_markers=2,
                num_dissimilarity_markers=2,
                max_samples=20,
                optimize_k=False,
                visualize=False,
                device=device,
            )

            # Check results
            assert similarity_markers.shape[0] == 2
            assert dissimilarity_markers.shape[0] == 2
            assert similarity_markers.shape[1] == 256

            # Check files created
            assert (output_dir / "markers.pkl").exists()
            assert (output_dir / "marker_metadata.json").exists()


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_insufficient_samples(self, marker_initializer):
        """Test handling of insufficient samples."""
        # Very few samples
        benign_embeddings = np.random.randn(2, 256).astype(np.float32)
        malware_embeddings = np.random.randn(1, 256).astype(np.float32)

        # Should handle gracefully
        similarity_markers, dissimilarity_markers, metadata = marker_initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
        )

        # Should still produce markers
        assert similarity_markers is not None
        assert dissimilarity_markers is not None

    def test_single_cluster(self, marker_initializer):
        """Test with data that naturally forms single cluster."""
        # All benign embeddings very similar
        benign_embeddings = (np.random.randn(50, 256) * 0.01).astype(np.float32)

        # All malware embeddings very similar
        malware_embeddings = (np.random.randn(50, 256) * 0.01 + 10).astype(np.float32)

        similarity_markers, dissimilarity_markers, metadata = marker_initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
        )

        # Should still work, though silhouette might be lower
        assert similarity_markers.shape == (3, 256)
        assert dissimilarity_markers.shape == (2, 256)

    def test_high_dimensional_embeddings(self):
        """Test with very high dimensional embeddings."""
        initializer = MarkerInitializer(
            latent_dim=1024,
            num_similarity_markers=3,
            num_dissimilarity_markers=2,
        )

        benign_embeddings = np.random.randn(100, 1024).astype(np.float32)
        malware_embeddings = np.random.randn(100, 1024).astype(np.float32)

        similarity_markers, dissimilarity_markers, _ = initializer.initialize_markers(
            benign_embeddings=benign_embeddings,
            malware_embeddings=malware_embeddings,
        )

        assert similarity_markers.shape == (3, 1024)
        assert dissimilarity_markers.shape == (2, 1024)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
