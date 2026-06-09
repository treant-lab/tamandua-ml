"""
Visualization utilities for drift detection reports.

Generates plots and dashboards for drift analysis.
"""

import io
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import structlog

from .drift_metrics import DriftResult
from .drift_detector import DriftReport
from .baseline_manager import BaselineManager, FeatureBaseline

logger = structlog.get_logger()


class DriftVisualizer:
    """
    Creates visualizations for drift detection results.

    Supports:
    - Distribution comparison plots
    - Feature drift heatmaps
    - Time series of drift scores
    - Confidence distribution plots
    """

    def __init__(self, style: str = "darkgrid"):
        """
        Initialize visualizer.

        Args:
            style: Seaborn style (darkgrid, whitegrid, dark, white, ticks)
        """
        sns.set_style(style)
        self.colors = sns.color_palette("husl", 8)

    def plot_distribution_comparison(
        self,
        baseline_data: np.ndarray,
        current_data: np.ndarray,
        feature_name: str,
        output_path: Optional[Path] = None,
    ) -> bytes:
        """
        Plot distribution comparison between baseline and current data.

        Args:
            baseline_data: Baseline distribution
            current_data: Current distribution
            feature_name: Name of the feature
            output_path: Optional path to save figure

        Returns:
            PNG image as bytes
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # 1. Histogram comparison
        ax = axes[0, 0]
        ax.hist(baseline_data, bins=50, alpha=0.5, label="Baseline", color=self.colors[0])
        ax.hist(current_data, bins=50, alpha=0.5, label="Current", color=self.colors[1])
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")
        ax.set_title(f"{feature_name} - Histogram")
        ax.legend()

        # 2. KDE (Kernel Density Estimation)
        ax = axes[0, 1]
        if len(baseline_data) > 1 and len(current_data) > 1:
            try:
                from scipy.stats import gaussian_kde
                kde_baseline = gaussian_kde(baseline_data)
                kde_current = gaussian_kde(current_data)

                x_range = np.linspace(
                    min(baseline_data.min(), current_data.min()),
                    max(baseline_data.max(), current_data.max()),
                    200,
                )

                ax.plot(x_range, kde_baseline(x_range), label="Baseline", color=self.colors[0])
                ax.plot(x_range, kde_current(x_range), label="Current", color=self.colors[1])
                ax.fill_between(x_range, kde_baseline(x_range), alpha=0.3, color=self.colors[0])
                ax.fill_between(x_range, kde_current(x_range), alpha=0.3, color=self.colors[1])
            except Exception as e:
                logger.warning(f"Failed to plot KDE: {e}")

        ax.set_xlabel("Value")
        ax.set_ylabel("Density")
        ax.set_title(f"{feature_name} - Density")
        ax.legend()

        # 3. Cumulative Distribution Function (CDF)
        ax = axes[1, 0]
        baseline_sorted = np.sort(baseline_data)
        current_sorted = np.sort(current_data)

        ax.plot(
            baseline_sorted,
            np.arange(len(baseline_sorted)) / len(baseline_sorted),
            label="Baseline",
            color=self.colors[0],
        )
        ax.plot(
            current_sorted,
            np.arange(len(current_sorted)) / len(current_sorted),
            label="Current",
            color=self.colors[1],
        )
        ax.set_xlabel("Value")
        ax.set_ylabel("Cumulative Probability")
        ax.set_title(f"{feature_name} - CDF")
        ax.legend()

        # 4. Box plots
        ax = axes[1, 1]
        ax.boxplot(
            [baseline_data, current_data],
            labels=["Baseline", "Current"],
            patch_artist=True,
        )
        ax.set_ylabel("Value")
        ax.set_title(f"{feature_name} - Box Plot")

        plt.tight_layout()

        # Save or return bytes
        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
            logger.info(f"Saved distribution plot to {output_path}")

        # Convert to bytes
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)

        return buf.read()

    def plot_feature_drift_heatmap(
        self,
        drift_results: List[DriftResult],
        output_path: Optional[Path] = None,
    ) -> bytes:
        """
        Create heatmap of feature drift scores.

        Args:
            drift_results: List of drift results for features
            output_path: Optional path to save figure

        Returns:
            PNG image as bytes
        """
        if not drift_results:
            logger.warning("No drift results to plot")
            return b""

        # Organize data by metric type
        feature_names = sorted(set(r.feature_name for r in drift_results))
        metric_types = sorted(set(r.metric_type for r in drift_results))

        # Create matrix
        data = np.zeros((len(feature_names), len(metric_types)))

        for i, feature in enumerate(feature_names):
            for j, metric in enumerate(metric_types):
                # Find matching result
                for result in drift_results:
                    if result.feature_name == feature and result.metric_type == metric:
                        data[i, j] = result.value
                        break

        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.4)))

        sns.heatmap(
            data,
            xticklabels=metric_types,
            yticklabels=feature_names,
            annot=True,
            fmt=".3f",
            cmap="YlOrRd",
            ax=ax,
            cbar_kws={"label": "Drift Score"},
        )

        ax.set_title("Feature Drift Heatmap")
        ax.set_xlabel("Metric Type")
        ax.set_ylabel("Feature")

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)

        return buf.read()

    def plot_drift_time_series(
        self,
        timestamps: List[str],
        drift_scores: List[float],
        feature_name: str,
        metric_type: str,
        threshold: Optional[float] = None,
        output_path: Optional[Path] = None,
    ) -> bytes:
        """
        Plot drift scores over time.

        Args:
            timestamps: List of timestamp strings
            drift_scores: Drift score values
            feature_name: Name of feature
            metric_type: Type of drift metric
            threshold: Optional alert threshold line
            output_path: Optional save path

        Returns:
            PNG image as bytes
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Convert timestamps to datetime
        dates = [datetime.fromisoformat(ts) for ts in timestamps]

        # Plot scores
        ax.plot(dates, drift_scores, marker="o", linewidth=2, markersize=4)

        # Add threshold line
        if threshold is not None:
            ax.axhline(
                y=threshold,
                color="red",
                linestyle="--",
                label=f"Threshold ({threshold})",
            )

        ax.set_xlabel("Time")
        ax.set_ylabel(f"{metric_type} Score")
        ax.set_title(f"{feature_name} - Drift Over Time")
        ax.grid(True, alpha=0.3)
        ax.legend()

        # Rotate x-axis labels
        plt.xticks(rotation=45)

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)

        return buf.read()

    def plot_confidence_distribution(
        self,
        baseline_confidences: np.ndarray,
        current_confidences: np.ndarray,
        output_path: Optional[Path] = None,
    ) -> bytes:
        """
        Plot confidence score distributions.

        Args:
            baseline_confidences: Baseline confidence scores
            current_confidences: Current confidence scores
            output_path: Optional save path

        Returns:
            PNG image as bytes
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Histogram
        ax = axes[0]
        ax.hist(baseline_confidences, bins=50, alpha=0.5, label="Baseline", color=self.colors[0])
        ax.hist(current_confidences, bins=50, alpha=0.5, label="Current", color=self.colors[1])
        ax.set_xlabel("Confidence Score")
        ax.set_ylabel("Frequency")
        ax.set_title("Confidence Distribution")
        ax.legend()

        # Percentile comparison
        ax = axes[1]
        percentiles = [5, 25, 50, 75, 95]
        baseline_pct = [np.percentile(baseline_confidences, p) for p in percentiles]
        current_pct = [np.percentile(current_confidences, p) for p in percentiles]

        x = np.arange(len(percentiles))
        width = 0.35

        ax.bar(x - width/2, baseline_pct, width, label="Baseline", color=self.colors[0])
        ax.bar(x + width/2, current_pct, width, label="Current", color=self.colors[1])

        ax.set_xlabel("Percentile")
        ax.set_ylabel("Confidence Score")
        ax.set_title("Confidence Percentiles")
        ax.set_xticks(x)
        ax.set_xticklabels([f"P{p}" for p in percentiles])
        ax.legend()

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)

        return buf.read()

    def plot_prediction_distribution(
        self,
        baseline_predictions: np.ndarray,
        current_predictions: np.ndarray,
        output_path: Optional[Path] = None,
    ) -> bytes:
        """
        Plot prediction label distributions.

        Args:
            baseline_predictions: Baseline predictions
            current_predictions: Current predictions
            output_path: Optional save path

        Returns:
            PNG image as bytes
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        # Calculate ratios
        baseline_malicious = np.mean(baseline_predictions)
        current_malicious = np.mean(current_predictions)

        labels = ["Benign", "Malicious"]
        baseline_ratios = [1 - baseline_malicious, baseline_malicious]
        current_ratios = [1 - current_malicious, current_malicious]

        x = np.arange(len(labels))
        width = 0.35

        bars1 = ax.bar(x - width/2, baseline_ratios, width, label="Baseline", color=self.colors[0])
        bars2 = ax.bar(x + width/2, current_ratios, width, label="Current", color=self.colors[1])

        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f"{height:.2%}",
                    ha="center",
                    va="bottom",
                )

        ax.set_ylabel("Ratio")
        ax.set_title("Prediction Distribution")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_ylim([0, 1])

        plt.tight_layout()

        if output_path:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)

        return buf.read()

    def create_drift_dashboard(
        self,
        report: DriftReport,
        baseline_manager: BaselineManager,
        output_dir: Path,
    ) -> List[Path]:
        """
        Create a comprehensive drift dashboard with multiple plots.

        Args:
            report: Drift detection report
            baseline_manager: Baseline manager for accessing distributions
            output_dir: Directory to save plots

        Returns:
            List of paths to generated plots
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_plots = []

        logger.info("Generating drift dashboard", output_dir=str(output_dir))

        # 1. Feature drift heatmap
        if report.feature_drift_results:
            heatmap_path = output_dir / "feature_drift_heatmap.png"
            self.plot_feature_drift_heatmap(report.feature_drift_results, heatmap_path)
            saved_plots.append(heatmap_path)

        # 2. Prediction distribution
        model_baseline = baseline_manager.get_model_baseline(report.model_version)
        if model_baseline and model_baseline.prediction_distribution is not None:
            # Extract current predictions from report (would need to be added to report)
            # For now, skip this plot if data not available
            pass

        # 3. Individual feature distribution plots
        for drift_result in report.feature_drift_results[:10]:  # Limit to top 10
            if drift_result.is_drifting:
                feature_baseline = baseline_manager.get_feature_baseline(
                    drift_result.feature_name
                )

                if feature_baseline and feature_baseline.distribution is not None:
                    # Would need current distribution data
                    # Skip for now
                    pass

        logger.info(f"Dashboard created with {len(saved_plots)} plots")

        return saved_plots

    def generate_drift_summary_html(
        self,
        report: DriftReport,
        output_path: Path,
    ) -> None:
        """
        Generate HTML summary report.

        Args:
            report: Drift detection report
            output_path: Path to save HTML file
        """
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Drift Detection Report - {report.timestamp}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        .alert-high {{ background-color: #ffcccc; }}
        .alert-medium {{ background-color: #ffffcc; }}
        .alert-low {{ background-color: #ccffcc; }}
        .drift-yes {{ color: red; font-weight: bold; }}
        .drift-no {{ color: green; }}
    </style>
</head>
<body>
    <h1>Drift Detection Report</h1>
    <p><strong>Timestamp:</strong> {report.timestamp}</p>
    <p><strong>Model Version:</strong> {report.model_version}</p>
    <p><strong>Period:</strong> {report.period_start} to {report.period_end}</p>
    <p><strong>Samples Analyzed:</strong> {report.samples_analyzed}</p>

    <h2>Overall Assessment</h2>
    <p><strong>Drift Detected:</strong> <span class="drift-{'yes' if report.overall_drift_detected else 'no'}">
        {'YES' if report.overall_drift_detected else 'NO'}
    </span></p>
    <p><strong>Features Drifting:</strong> {report.features_drifting}</p>
    <p><strong>Alerts Generated:</strong> {len(report.alerts)}</p>
    <p><strong>Recommendation:</strong> {report.recommendation}</p>

    <h2>Model Drift</h2>
    <table>
        <tr>
            <th>Metric</th>
            <th>Value</th>
            <th>P-Value</th>
            <th>Drifting</th>
            <th>Severity</th>
        </tr>
"""

        if report.prediction_drift:
            html += f"""
        <tr>
            <td>Prediction Distribution</td>
            <td>{report.prediction_drift.value:.4f}</td>
            <td>{report.prediction_drift.p_value or 'N/A'}</td>
            <td>{'Yes' if report.prediction_drift.is_drifting else 'No'}</td>
            <td>{report.prediction_drift.severity}</td>
        </tr>
"""

        if report.confidence_drift:
            html += f"""
        <tr>
            <td>Confidence Distribution</td>
            <td>{report.confidence_drift.value:.4f}</td>
            <td>{report.confidence_drift.p_value or 'N/A'}</td>
            <td>{'Yes' if report.confidence_drift.is_drifting else 'No'}</td>
            <td>{report.confidence_drift.severity}</td>
        </tr>
"""

        html += """
    </table>

    <h2>Performance Metrics</h2>
    <table>
        <tr>
            <th>Metric</th>
            <th>Current</th>
            <th>Baseline</th>
        </tr>
"""

        if report.current_accuracy is not None:
            html += f"""
        <tr>
            <td>Accuracy</td>
            <td>{report.current_accuracy:.4f}</td>
            <td>{report.baseline_accuracy or 'N/A'}</td>
        </tr>
        <tr>
            <td>FPR</td>
            <td>{report.current_fpr:.4f}</td>
            <td>{report.baseline_fpr or 'N/A'}</td>
        </tr>
        <tr>
            <td>FNR</td>
            <td>{report.current_fnr:.4f}</td>
            <td>{report.baseline_fnr or 'N/A'}</td>
        </tr>
"""

        html += """
    </table>

    <h2>Feature Drift Results</h2>
    <table>
        <tr>
            <th>Feature</th>
            <th>Metric</th>
            <th>Value</th>
            <th>P-Value</th>
            <th>Drifting</th>
            <th>Severity</th>
        </tr>
"""

        for result in report.feature_drift_results:
            severity_class = f"alert-{result.severity}"
            html += f"""
        <tr class="{severity_class}">
            <td>{result.feature_name}</td>
            <td>{result.metric_type}</td>
            <td>{result.value:.4f}</td>
            <td>{result.p_value if result.p_value else 'N/A'}</td>
            <td>{'Yes' if result.is_drifting else 'No'}</td>
            <td>{result.severity}</td>
        </tr>
"""

        html += """
    </table>

    <h2>Alerts</h2>
"""

        if report.alerts:
            html += "<table><tr><th>Level</th><th>Title</th><th>Message</th></tr>"
            for alert in report.alerts:
                severity_class = f"alert-{alert.level.value}"
                html += f"""
        <tr class="{severity_class}">
            <td>{alert.level.value.upper()}</td>
            <td>{alert.title}</td>
            <td>{alert.message}</td>
        </tr>
"""
            html += "</table>"
        else:
            html += "<p>No alerts generated.</p>"

        html += """
</body>
</html>
"""

        with open(output_path, "w") as f:
            f.write(html)

        logger.info(f"HTML report saved to {output_path}")
