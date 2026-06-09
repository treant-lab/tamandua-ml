#!/usr/bin/env python3
"""
Marker Analysis and Visualization Script.

This script provides tools for:
- Analyzing trained markers
- Comparing random vs K-means initialization
- Visualizing marker positions and sample distributions
- Generating reports on marker quality
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import pairwise_distances
import structlog

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.marker_init import MarkerInitializer
from src.training.dataset import get_dataloaders

logger = structlog.get_logger()
sns.set_style("whitegrid")


def load_markers(markers_path: Path) -> Dict[str, np.ndarray]:
    """Load markers from pickle file."""
    import pickle

    with open(markers_path, "rb") as f:
        data = pickle.load(f)

    return {
        "similarity_markers": data["similarity_markers"],
        "dissimilarity_markers": data["dissimilarity_markers"],
    }


def analyze_marker_separation(
    similarity_markers: np.ndarray,
    dissimilarity_markers: np.ndarray,
) -> Dict[str, float]:
    """
    Analyze separation between similarity and dissimilarity markers.

    Args:
        similarity_markers: Similarity marker positions [w, d]
        dissimilarity_markers: Dissimilarity marker positions [k, d]

    Returns:
        Dictionary with separation metrics
    """
    # Compute pairwise distances
    all_markers = np.vstack([similarity_markers, dissimilarity_markers])
    distances = pairwise_distances(all_markers, metric='euclidean')

    w = len(similarity_markers)
    k = len(dissimilarity_markers)

    # Within-group distances
    sim_within = distances[:w, :w]
    sim_within_mean = np.mean(sim_within[np.triu_indices(w, k=1)])

    dissim_within = distances[w:, w:]
    dissim_within_mean = np.mean(dissim_within[np.triu_indices(k, k=1)]) if k > 1 else 0.0

    # Between-group distances
    between = distances[:w, w:]
    between_mean = np.mean(between)
    between_min = np.min(between)
    between_max = np.max(between)

    # Separation ratio (higher is better)
    separation_ratio = between_mean / (sim_within_mean + 1e-8)

    metrics = {
        "similarity_within_mean": float(sim_within_mean),
        "dissimilarity_within_mean": float(dissim_within_mean),
        "between_mean": float(between_mean),
        "between_min": float(between_min),
        "between_max": float(between_max),
        "separation_ratio": float(separation_ratio),
    }

    logger.info("Marker separation analysis", **metrics)

    return metrics


def plot_marker_distances(
    similarity_markers: np.ndarray,
    dissimilarity_markers: np.ndarray,
    save_path: Optional[Path] = None,
) -> None:
    """
    Visualize pairwise distances between markers.

    Args:
        similarity_markers: Similarity marker positions [w, d]
        dissimilarity_markers: Dissimilarity marker positions [k, d]
        save_path: Path to save plot
    """
    all_markers = np.vstack([similarity_markers, dissimilarity_markers])
    distances = pairwise_distances(all_markers, metric='euclidean')

    w = len(similarity_markers)
    k = len(dissimilarity_markers)

    # Create labels
    labels = [f'S{i+1}' for i in range(w)] + [f'D{i+1}' for i in range(k)]

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(
        distances,
        annot=True,
        fmt='.2f',
        cmap='YlOrRd',
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar_kws={'label': 'Euclidean Distance'},
    )

    ax.set_title(
        'Pairwise Distances Between Markers',
        fontsize=14,
        fontweight='bold',
    )

    # Add dividing lines
    ax.axhline(y=w, color='blue', linewidth=2)
    ax.axvline(x=w, color='blue', linewidth=2)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info("Marker distance plot saved", path=str(save_path))

    plt.close()


def compare_initialization_methods(
    encoder: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    output_dir: Path,
    num_similarity_markers: int = 3,
    num_dissimilarity_markers: int = 2,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Compare random vs K-means marker initialization.

    Args:
        encoder: VGG19Encoder model
        dataloader: Training data loader
        output_dir: Directory to save results
        num_similarity_markers: Number of similarity markers
        num_dissimilarity_markers: Number of dissimilarity markers
        device: Device to run on

    Returns:
        Dictionary with comparison results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Comparing initialization methods")

    # Initialize marker initializer
    initializer = MarkerInitializer(
        latent_dim=encoder.latent_dim,
        num_similarity_markers=num_similarity_markers,
        num_dissimilarity_markers=num_dissimilarity_markers,
    )

    # Collect embeddings
    benign_embeddings, malware_embeddings = initializer.collect_embeddings(
        encoder=encoder,
        dataloader=dataloader,
        max_samples=5000,
        device=device,
    )

    # Random initialization
    logger.info("Testing random initialization")
    np.random.seed(42)
    random_sim = np.random.randn(num_similarity_markers, encoder.latent_dim).astype(np.float32)
    random_sim /= np.linalg.norm(random_sim, axis=1, keepdims=True)

    random_dissim = np.random.randn(num_dissimilarity_markers, encoder.latent_dim).astype(np.float32)
    random_dissim /= np.linalg.norm(random_dissim, axis=1, keepdims=True)

    random_metrics = analyze_marker_separation(random_sim, random_dissim)

    # K-means initialization
    logger.info("Testing K-means initialization")
    kmeans_sim, kmeans_dissim, kmeans_metadata = initializer.initialize_markers(
        benign_embeddings=benign_embeddings,
        malware_embeddings=malware_embeddings,
        optimize_k=False,
    )

    kmeans_metrics = analyze_marker_separation(kmeans_sim, kmeans_dissim)

    # Compare
    comparison = {
        "random": random_metrics,
        "kmeans": kmeans_metrics,
        "improvement": {
            "separation_ratio": (
                kmeans_metrics["separation_ratio"] / random_metrics["separation_ratio"] - 1.0
            ) * 100,
            "between_mean": (
                kmeans_metrics["between_mean"] / random_metrics["between_mean"] - 1.0
            ) * 100,
        },
    }

    logger.info(
        "Initialization method comparison complete",
        separation_improvement=f"{comparison['improvement']['separation_ratio']:.2f}%",
    )

    # Save comparison results
    comparison_path = output_dir / "initialization_comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)

    logger.info("Comparison results saved", path=str(comparison_path))

    # Create visualization
    plot_comparison(comparison, output_dir / "initialization_comparison.png")

    return comparison


def plot_comparison(
    comparison: Dict[str, Any],
    save_path: Path,
) -> None:
    """Plot comparison between initialization methods."""
    metrics_to_plot = [
        "similarity_within_mean",
        "dissimilarity_within_mean",
        "between_mean",
        "separation_ratio",
    ]

    random_values = [comparison["random"][m] for m in metrics_to_plot]
    kmeans_values = [comparison["kmeans"][m] for m in metrics_to_plot]

    x = np.arange(len(metrics_to_plot))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(x - width/2, random_values, width, label='Random', color='lightcoral')
    bars2 = ax.bar(x + width/2, kmeans_values, width, label='K-means', color='lightblue')

    ax.set_xlabel('Metric', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.set_title(
        'Random vs K-means Marker Initialization',
        fontsize=14,
        fontweight='bold',
    )
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics_to_plot], rotation=15, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{height:.2f}',
                ha='center',
                va='bottom',
                fontsize=9,
            )

    autolabel(bars1)
    autolabel(bars2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info("Comparison plot saved", path=str(save_path))
    plt.close()


def generate_marker_report(
    markers_dir: Path,
    output_path: Optional[Path] = None,
) -> str:
    """
    Generate a markdown report on marker quality.

    Args:
        markers_dir: Directory containing markers and metadata
        output_path: Path to save report (optional)

    Returns:
        Markdown report as string
    """
    # Load markers
    markers = load_markers(markers_dir / "markers.pkl")

    # Load metadata
    metadata_path = markers_dir / "marker_metadata.json"
    if metadata_path.exists():
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
    else:
        metadata = {}

    # Analyze separation
    separation = analyze_marker_separation(
        markers["similarity_markers"],
        markers["dissimilarity_markers"],
    )

    # Generate report
    report_lines = [
        "# Malware-SMELL Marker Analysis Report",
        "",
        "## Marker Configuration",
        "",
        f"- **Latent Dimension**: {metadata.get('latent_dim', 'N/A')}",
        f"- **Similarity Markers**: {metadata.get('num_similarity_markers', 'N/A')}",
        f"- **Dissimilarity Markers**: {metadata.get('num_dissimilarity_markers', 'N/A')}",
        f"- **Initialization Method**: {metadata.get('initialization_method', 'N/A')}",
        f"- **Version**: {metadata.get('version', 'N/A')}",
        "",
        "## Training Data",
        "",
        f"- **Benign Samples**: {metadata.get('benign_samples', 'N/A')}",
        f"- **Malware Samples**: {metadata.get('malware_samples', 'N/A')}",
        "",
        "## Clustering Quality",
        "",
        "### Similarity Markers (Benign)",
        "",
        f"- **Inertia**: {metadata.get('similarity_inertia', 'N/A'):.4f}",
        f"- **Silhouette Score**: {metadata.get('similarity_silhouette', 'N/A'):.4f}",
        f"- **Cluster Sizes**: {metadata.get('similarity_cluster_sizes', 'N/A')}",
        "",
        "### Dissimilarity Markers (Malware)",
        "",
        f"- **Inertia**: {metadata.get('dissimilarity_inertia', 'N/A'):.4f}",
        f"- **Silhouette Score**: {metadata.get('dissimilarity_silhouette', 'N/A'):.4f}",
        f"- **Cluster Sizes**: {metadata.get('dissimilarity_cluster_sizes', 'N/A')}",
        "",
        "## Marker Separation Analysis",
        "",
        f"- **Similarity Within-Group Mean Distance**: {separation['similarity_within_mean']:.4f}",
        f"- **Dissimilarity Within-Group Mean Distance**: {separation['dissimilarity_within_mean']:.4f}",
        f"- **Between-Group Mean Distance**: {separation['between_mean']:.4f}",
        f"- **Between-Group Min Distance**: {separation['between_min']:.4f}",
        f"- **Between-Group Max Distance**: {separation['between_max']:.4f}",
        f"- **Separation Ratio**: {separation['separation_ratio']:.4f}",
        "",
        "## Interpretation",
        "",
        "- **Silhouette Score**: Ranges from -1 to 1, higher is better. > 0.5 is good clustering.",
        "- **Separation Ratio**: Ratio of between-group to within-group distance. Higher indicates better separation.",
        "- **Inertia**: Lower is better (tighter clusters).",
        "",
    ]

    report = "\n".join(report_lines)

    if output_path:
        with open(output_path, "w") as f:
            f.write(report)
        logger.info("Marker report saved", path=str(output_path))

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Analyze and visualize Malware-SMELL markers"
    )
    parser.add_argument(
        "--markers_dir",
        type=Path,
        default=Path("models"),
        help="Directory containing markers.pkl and metadata",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("analysis_output"),
        help="Directory to save analysis results",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare random vs K-means initialization",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data"),
        help="Data directory (required for --compare)",
    )
    parser.add_argument(
        "--encoder_path",
        type=Path,
        help="Path to encoder weights (required for --compare)",
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=256,
        help="Latent dimension",
    )

    args = parser.parse_args()

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Basic analysis
    logger.info("Generating marker report")

    markers = load_markers(args.markers_dir / "markers.pkl")

    # Plot marker distances
    plot_marker_distances(
        similarity_markers=markers["similarity_markers"],
        dissimilarity_markers=markers["dissimilarity_markers"],
        save_path=args.output_dir / "marker_distances.png",
    )

    # Generate report
    report = generate_marker_report(
        markers_dir=args.markers_dir,
        output_path=args.output_dir / "marker_report.md",
    )

    print("\n" + report)

    # Comparison (if requested)
    if args.compare:
        if not args.encoder_path or not args.encoder_path.exists():
            logger.error("Encoder path required for comparison")
            return

        logger.info("Running initialization method comparison")

        # Load encoder
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder = VGG19Encoder(latent_dim=args.latent_dim, pretrained=True).to(device)

        if args.encoder_path.exists():
            encoder.load_state_dict(torch.load(args.encoder_path, map_location=device))
            logger.info("Loaded encoder weights", path=str(args.encoder_path))

        encoder.eval()

        # Get dataloader
        train_loader, _, _ = get_dataloaders(
            root_dir=str(args.data_dir),
            batch_size=32,
            num_workers=0,
            max_samples_per_class=2500,
        )

        # Run comparison
        comparison = compare_initialization_methods(
            encoder=encoder,
            dataloader=train_loader,
            output_dir=args.output_dir,
            device=device,
        )

        print("\n## Initialization Method Comparison")
        print(f"\nSeparation Ratio Improvement: {comparison['improvement']['separation_ratio']:.2f}%")
        print(f"Between-Group Distance Improvement: {comparison['improvement']['between_mean']:.2f}%")

    logger.info("Analysis complete", output_dir=str(args.output_dir))


if __name__ == "__main__":
    main()
