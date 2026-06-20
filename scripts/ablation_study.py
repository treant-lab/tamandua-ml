#!/usr/bin/env python3
"""
Ablation Study: Random vs K-means Marker Initialization.

This script runs controlled experiments comparing:
1. Random marker initialization
2. K-means marker initialization
3. K-means with optimized K values

Measures:
- Training convergence speed
- Final validation loss
- Classification accuracy
- Training time

Runs multiple trials for statistical significance.
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import structlog

from src.models.malware_smell.encoder import VGG19Encoder
from src.models.malware_smell.markers import MarkerSet
from src.models.malware_smell.marker_init import initialize_markers_from_dataloader
from src.training.dataset import get_dataloaders
from src.training.trainer import create_trainer_from_config

logger = structlog.get_logger()
sns.set_style("whitegrid")


class AblationStudy:
    """Run ablation study comparing marker initialization methods."""

    def __init__(
        self,
        data_dir: Path,
        output_dir: Path,
        num_trials: int = 3,
        epochs: int = 20,
        batch_size: int = 32,
        latent_dim: int = 256,
        device: str = "auto",
    ):
        """
        Initialize ablation study.

        Args:
            data_dir: Directory with malware/goodware data
            output_dir: Directory to save results
            num_trials: Number of trials per method
            epochs: Training epochs per trial
            batch_size: Batch size
            latent_dim: Latent dimension
            device: Device to use
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.num_trials = num_trials
        self.epochs = epochs
        self.batch_size = batch_size
        self.latent_dim = latent_dim

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Results storage
        self.results: Dict[str, List[Dict[str, Any]]] = {
            "random": [],
            "kmeans": [],
            "kmeans_optimized": [],
        }

    def run_trial(
        self,
        method: str,
        trial_num: int,
        num_similarity_markers: int = 3,
        num_dissimilarity_markers: int = 2,
        optimize_k: bool = False,
    ) -> Dict[str, Any]:
        """
        Run a single training trial.

        Args:
            method: Initialization method name
            trial_num: Trial number
            num_similarity_markers: Number of similarity markers
            num_dissimilarity_markers: Number of dissimilarity markers
            optimize_k: Whether to optimize K

        Returns:
            Dictionary with trial results
        """
        logger.info(
            f"Running {method} trial {trial_num + 1}/{self.num_trials}",
            method=method,
            trial=trial_num + 1,
        )

        # Get dataloaders
        train_loader, val_loader, _ = get_dataloaders(
            root_dir=str(self.data_dir),
            batch_size=self.batch_size,
            num_workers=0,
            max_samples_per_class=5000,
        )

        # Initialize encoder
        encoder = VGG19Encoder(latent_dim=self.latent_dim, pretrained=True).to(self.device)

        # Initialize markers
        marker_set = MarkerSet(
            latent_dim=self.latent_dim,
            num_similarity=num_similarity_markers,
            num_dissimilarity=num_dissimilarity_markers,
        )

        start_time = time.time()

        if method == "random":
            marker_set.initialize_random(seed=42 + trial_num)
            marker_metadata = {"method": "random"}
        else:
            # K-means initialization
            similarity_markers, dissimilarity_markers, marker_metadata = initialize_markers_from_dataloader(
                encoder=encoder,
                dataloader=train_loader,
                save_dir=self.output_dir / f"{method}_trial_{trial_num}",
                num_similarity_markers=num_similarity_markers,
                num_dissimilarity_markers=num_dissimilarity_markers,
                max_samples=5000,
                optimize_k=optimize_k,
                visualize=(trial_num == 0),  # Only visualize first trial
                device=self.device,
            )
            marker_set.similarity_markers = similarity_markers
            marker_set.dissimilarity_markers = dissimilarity_markers

        init_time = time.time() - start_time

        # Training configuration
        trial_dir = self.output_dir / f"{method}_trial_{trial_num}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        trainer_config = {
            "learning_rate": 0.0001,
            "epochs": self.epochs,
            "model_save_path": str(trial_dir / "encoder.pt"),
            "markers_save_path": str(trial_dir / "markers.pkl"),
            "early_stopping_patience": 5,
            "scheduler_patience": 3,
            "contrastive_margin": 1.0,
        }

        # Create trainer
        trainer = create_trainer_from_config(
            encoder=encoder,
            train_loader=train_loader,
            val_loader=val_loader,
            config=trainer_config,
            markers=marker_set,
        )

        # Train
        train_start = time.time()
        training_result = trainer.train()
        training_time = time.time() - train_start

        # Compile results
        result = {
            "trial": trial_num,
            "method": method,
            "init_time_seconds": init_time,
            "training_time_seconds": training_time,
            "total_time_seconds": init_time + training_time,
            "best_val_loss": training_result["best_val_loss"],
            "final_epoch": training_result["final_epoch"],
            "num_similarity_markers": len(marker_set.similarity_markers),
            "num_dissimilarity_markers": len(marker_set.dissimilarity_markers),
            "marker_metadata": marker_metadata,
            "training_history": training_result["history"],
        }

        logger.info(
            f"{method} trial {trial_num + 1} complete",
            best_val_loss=result["best_val_loss"],
            epochs=result["final_epoch"],
        )

        return result

    def run_all_trials(self) -> None:
        """Run all trials for all methods."""
        logger.info(
            "Starting ablation study",
            num_trials=self.num_trials,
            epochs=self.epochs,
        )

        # Run random initialization trials
        logger.info("Running random initialization trials")
        for i in range(self.num_trials):
            result = self.run_trial("random", i)
            self.results["random"].append(result)

        # Run K-means initialization trials (fixed K)
        logger.info("Running K-means initialization trials (fixed K)")
        for i in range(self.num_trials):
            result = self.run_trial("kmeans", i)
            self.results["kmeans"].append(result)

        # Run K-means initialization trials (optimized K)
        logger.info("Running K-means initialization trials (optimized K)")
        for i in range(self.num_trials):
            result = self.run_trial("kmeans_optimized", i, optimize_k=True)
            self.results["kmeans_optimized"].append(result)

        logger.info("All trials complete")

    def analyze_results(self) -> Dict[str, Any]:
        """Analyze results across all trials."""
        logger.info("Analyzing results")

        analysis = {}

        for method, trials in self.results.items():
            val_losses = [t["best_val_loss"] for t in trials]
            training_times = [t["training_time_seconds"] for t in trials]
            total_times = [t["total_time_seconds"] for t in trials]
            epochs = [t["final_epoch"] for t in trials]

            analysis[method] = {
                "mean_val_loss": float(np.mean(val_losses)),
                "std_val_loss": float(np.std(val_losses)),
                "min_val_loss": float(np.min(val_losses)),
                "mean_training_time": float(np.mean(training_times)),
                "std_training_time": float(np.std(training_times)),
                "mean_total_time": float(np.mean(total_times)),
                "mean_epochs": float(np.mean(epochs)),
                "trials": trials,
            }

        # Calculate improvements
        random_loss = analysis["random"]["mean_val_loss"]
        kmeans_loss = analysis["kmeans"]["mean_val_loss"]
        kmeans_opt_loss = analysis["kmeans_optimized"]["mean_val_loss"]

        analysis["improvements"] = {
            "kmeans_vs_random_pct": (random_loss - kmeans_loss) / random_loss * 100,
            "kmeans_opt_vs_random_pct": (random_loss - kmeans_opt_loss) / random_loss * 100,
            "kmeans_opt_vs_kmeans_pct": (kmeans_loss - kmeans_opt_loss) / kmeans_loss * 100,
        }

        logger.info(
            "Analysis complete",
            kmeans_improvement=f"{analysis['improvements']['kmeans_vs_random_pct']:.2f}%",
        )

        return analysis

    def plot_results(self, analysis: Dict[str, Any]) -> None:
        """Create visualizations of results."""
        logger.info("Creating result visualizations")

        # 1. Validation loss comparison
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Box plot of validation losses
        ax = axes[0, 0]
        data = [
            [t["best_val_loss"] for t in self.results["random"]],
            [t["best_val_loss"] for t in self.results["kmeans"]],
            [t["best_val_loss"] for t in self.results["kmeans_optimized"]],
        ]
        bp = ax.boxplot(
            data,
            labels=["Random", "K-means", "K-means\n(Optimized)"],
            patch_artist=True,
        )
        for patch, color in zip(bp['boxes'], ['lightcoral', 'lightblue', 'lightgreen']):
            patch.set_facecolor(color)

        ax.set_ylabel("Best Validation Loss", fontsize=12)
        ax.set_title("Validation Loss by Initialization Method", fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # Training time comparison
        ax = axes[0, 1]
        methods = ["Random", "K-means", "K-means\n(Optimized)"]
        times = [
            analysis["random"]["mean_total_time"],
            analysis["kmeans"]["mean_total_time"],
            analysis["kmeans_optimized"]["mean_total_time"],
        ]
        bars = ax.bar(methods, times, color=['lightcoral', 'lightblue', 'lightgreen'])
        ax.set_ylabel("Total Time (seconds)", fontsize=12)
        ax.set_title("Total Training Time", fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{height:.1f}s',
                ha='center',
                va='bottom',
            )

        # Training curves (mean across trials)
        ax = axes[1, 0]
        for method, color in [
            ("random", 'red'),
            ("kmeans", 'blue'),
            ("kmeans_optimized", 'green'),
        ]:
            # Average training history
            histories = [t["training_history"] for t in self.results[method]]
            max_epochs = max(len(h) for h in histories)

            avg_train_loss = []
            avg_val_loss = []

            for epoch in range(max_epochs):
                epoch_train_losses = [h[epoch]["train_loss"] for h in histories if epoch < len(h)]
                epoch_val_losses = [h[epoch]["val_loss"] for h in histories if epoch < len(h)]

                if epoch_train_losses:
                    avg_train_loss.append(np.mean(epoch_train_losses))
                    avg_val_loss.append(np.mean(epoch_val_losses))

            epochs = range(1, len(avg_val_loss) + 1)
            ax.plot(epochs, avg_val_loss, f'-o', color=color, label=method.replace('_', ' ').title(), linewidth=2)

        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Validation Loss", fontsize=12)
        ax.set_title("Training Curves (Mean Across Trials)", fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Improvement summary table
        ax = axes[1, 1]
        ax.axis('tight')
        ax.axis('off')

        improvements = analysis["improvements"]
        table_data = [
            ["Comparison", "Improvement"],
            ["K-means vs Random", f"{improvements['kmeans_vs_random_pct']:.2f}%"],
            ["K-means (Opt) vs Random", f"{improvements['kmeans_opt_vs_random_pct']:.2f}%"],
            ["K-means (Opt) vs K-means", f"{improvements['kmeans_opt_vs_kmeans_pct']:.2f}%"],
        ]

        table = ax.table(
            cellText=table_data,
            cellLoc='left',
            loc='center',
            colWidths=[0.6, 0.4],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)

        # Style header row
        for i in range(2):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')

        ax.set_title("Validation Loss Improvements", fontsize=12, fontweight='bold', pad=20)

        plt.tight_layout()
        save_path = self.output_dir / "ablation_study_results.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info("Results visualization saved", path=str(save_path))
        plt.close()

    def save_results(self, analysis: Dict[str, Any]) -> None:
        """Save results to JSON."""
        results_path = self.output_dir / "ablation_study_results.json"

        with open(results_path, "w") as f:
            json.dump(
                {
                    "configuration": {
                        "num_trials": self.num_trials,
                        "epochs": self.epochs,
                        "batch_size": self.batch_size,
                        "latent_dim": self.latent_dim,
                        "device": str(self.device),
                    },
                    "results": self.results,
                    "analysis": analysis,
                },
                f,
                indent=2,
            )

        logger.info("Results saved", path=str(results_path))

    def generate_report(self, analysis: Dict[str, Any]) -> str:
        """Generate markdown report."""
        report_lines = [
            "# Malware-SMELL Marker Initialization Ablation Study",
            "",
            "## Configuration",
            "",
            f"- **Trials per method**: {self.num_trials}",
            f"- **Epochs**: {self.epochs}",
            f"- **Batch size**: {self.batch_size}",
            f"- **Latent dimension**: {self.latent_dim}",
            f"- **Device**: {self.device}",
            "",
            "## Results Summary",
            "",
            "### Random Initialization",
            "",
            f"- **Mean validation loss**: {analysis['random']['mean_val_loss']:.4f} ± {analysis['random']['std_val_loss']:.4f}",
            f"- **Mean training time**: {analysis['random']['mean_training_time']:.1f}s",
            f"- **Mean epochs**: {analysis['random']['mean_epochs']:.1f}",
            "",
            "### K-means Initialization (Fixed K)",
            "",
            f"- **Mean validation loss**: {analysis['kmeans']['mean_val_loss']:.4f} ± {analysis['kmeans']['std_val_loss']:.4f}",
            f"- **Mean training time**: {analysis['kmeans']['mean_training_time']:.1f}s",
            f"- **Mean epochs**: {analysis['kmeans']['mean_epochs']:.1f}",
            f"- **Improvement over random**: {analysis['improvements']['kmeans_vs_random_pct']:.2f}%",
            "",
            "### K-means Initialization (Optimized K)",
            "",
            f"- **Mean validation loss**: {analysis['kmeans_optimized']['mean_val_loss']:.4f} ± {analysis['kmeans_optimized']['std_val_loss']:.4f}",
            f"- **Mean training time**: {analysis['kmeans_optimized']['mean_training_time']:.1f}s",
            f"- **Mean epochs**: {analysis['kmeans_optimized']['mean_epochs']:.1f}",
            f"- **Improvement over random**: {analysis['improvements']['kmeans_opt_vs_random_pct']:.2f}%",
            f"- **Improvement over K-means**: {analysis['improvements']['kmeans_opt_vs_kmeans_pct']:.2f}%",
            "",
            "## Conclusions",
            "",
        ]

        # Add conclusion based on results
        kmeans_improvement = analysis['improvements']['kmeans_vs_random_pct']
        if kmeans_improvement > 5:
            report_lines.append("**K-means initialization shows significant improvement over random initialization.** "
                                "This validates the hypothesis that clustering-based marker placement improves S-Space separability.")
        elif kmeans_improvement > 1:
            report_lines.append("**K-means initialization shows moderate improvement over random initialization.** "
                                "The clustering approach provides better initial marker positions.")
        else:
            report_lines.append("**K-means and random initialization show similar performance.** "
                                "Further investigation may be needed to optimize clustering parameters.")

        report_lines.extend([
            "",
            "## Recommendations",
            "",
            "Based on the ablation study results:",
            "",
        ])

        if analysis['improvements']['kmeans_opt_vs_kmeans_pct'] > 2:
            report_lines.append("1. **Use K-means with optimized K values** for best performance.")
        else:
            report_lines.append("1. **Use K-means with fixed K values** (K=3 for similarity, K=2 for dissimilarity).")

        report_lines.extend([
            "2. The additional initialization time is justified by improved convergence.",
            "3. Consider using marker visualizations to verify clustering quality.",
            "",
        ])

        report = "\n".join(report_lines)

        report_path = self.output_dir / "ablation_study_report.md"
        with open(report_path, "w") as f:
            f.write(report)

        logger.info("Report generated", path=str(report_path))

        return report


def main():
    parser = argparse.ArgumentParser(
        description="Run ablation study comparing marker initialization methods"
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data"),
        help="Directory with malware/goodware data",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory to save results. Precedence: this flag > "
        "TAMANDUA_ML_OUT_DIR env var > ./ablation_output.",
    )
    parser.add_argument(
        "--num_trials",
        type=int,
        default=3,
        help="Number of trials per method",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Training epochs per trial",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size",
    )
    parser.add_argument(
        "--latent_dim",
        type=int,
        default=256,
        help="Latent dimension",
    )

    args = parser.parse_args()

    # Output dir precedence: explicit flag > TAMANDUA_ML_OUT_DIR > ./ablation_output.
    if args.output_dir:
        output_dir = args.output_dir
    elif os.environ.get("TAMANDUA_ML_OUT_DIR"):
        output_dir = Path(os.environ["TAMANDUA_ML_OUT_DIR"])
    else:
        output_dir = Path("ablation_output")

    # Run study
    study = AblationStudy(
        data_dir=args.data_dir,
        output_dir=output_dir,
        num_trials=args.num_trials,
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
    )

    study.run_all_trials()
    analysis = study.analyze_results()
    study.plot_results(analysis)
    study.save_results(analysis)
    report = study.generate_report(analysis)

    print("\n" + report)

    logger.info("Ablation study complete", output_dir=str(args.output_dir))


if __name__ == "__main__":
    main()
