"""
Baseline distribution manager for drift detection.

Stores and manages baseline statistics from training data for comparison
with production data distributions.
"""

import json
import pickle
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import structlog

logger = structlog.get_logger()


@dataclass
class FeatureBaseline:
    """Baseline statistics for a single feature."""

    feature_name: str
    feature_type: str  # "continuous", "categorical", "binary"
    samples: int = 0
    created_at: str = ""
    updated_at: str = ""

    # Continuous feature statistics
    mean: Optional[float] = None
    std: Optional[float] = None
    median: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    percentiles: Dict[int, float] = field(default_factory=dict)  # 5, 25, 50, 75, 95

    # Distribution data for KS test, PSI, etc.
    distribution: Optional[np.ndarray] = None  # Sample of values
    histogram: Optional[Dict[str, Any]] = None  # Pre-computed histogram

    # Categorical feature statistics
    categories: Optional[List[str]] = None
    category_frequencies: Optional[Dict[str, float]] = None

    def to_dict(self, include_distribution: bool = False) -> Dict:
        """
        Convert to dictionary.

        Args:
            include_distribution: Include raw distribution data
        """
        data = {
            "feature_name": self.feature_name,
            "feature_type": self.feature_type,
            "samples": self.samples,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "mean": self.mean,
            "std": self.std,
            "median": self.median,
            "min": self.min,
            "max": self.max,
            "percentiles": self.percentiles,
            "histogram": self.histogram,
            "categories": self.categories,
            "category_frequencies": self.category_frequencies,
        }

        if include_distribution and self.distribution is not None:
            data["distribution"] = self.distribution.tolist()

        return data


@dataclass
class ModelBaseline:
    """Baseline statistics for model predictions and performance."""

    model_version: str
    created_at: str
    samples: int = 0

    # Prediction distribution
    prediction_mean: Optional[float] = None
    prediction_std: Optional[float] = None
    malicious_ratio: Optional[float] = None  # Ratio of malicious predictions
    benign_ratio: Optional[float] = None

    # Confidence distribution
    confidence_mean: Optional[float] = None
    confidence_std: Optional[float] = None
    confidence_percentiles: Dict[int, float] = field(default_factory=dict)

    # Performance metrics (from validation set)
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    fpr: Optional[float] = None  # False positive rate
    fnr: Optional[float] = None  # False negative rate
    auc_roc: Optional[float] = None

    # Class distribution in training data
    class_distribution: Dict[str, float] = field(default_factory=dict)

    # Prediction distribution samples
    prediction_distribution: Optional[np.ndarray] = None
    confidence_distribution: Optional[np.ndarray] = None

    def to_dict(self, include_distribution: bool = False) -> Dict:
        """Convert to dictionary."""
        data = {
            "model_version": self.model_version,
            "created_at": self.created_at,
            "samples": self.samples,
            "prediction_mean": self.prediction_mean,
            "prediction_std": self.prediction_std,
            "malicious_ratio": self.malicious_ratio,
            "benign_ratio": self.benign_ratio,
            "confidence_mean": self.confidence_mean,
            "confidence_std": self.confidence_std,
            "confidence_percentiles": self.confidence_percentiles,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "fpr": self.fpr,
            "fnr": self.fnr,
            "auc_roc": self.auc_roc,
            "class_distribution": self.class_distribution,
        }

        if include_distribution:
            if self.prediction_distribution is not None:
                data["prediction_distribution"] = self.prediction_distribution.tolist()
            if self.confidence_distribution is not None:
                data["confidence_distribution"] = self.confidence_distribution.tolist()

        return data


class BaselineManager:
    """
    Manages baseline statistics for drift detection.

    Stores feature baselines and model baselines separately, allowing
    comparison between training-time distributions and production data.
    """

    def __init__(self, baseline_dir: str = "baselines"):
        """
        Initialize baseline manager.

        Args:
            baseline_dir: Directory to store baseline files
        """
        self.baseline_dir = Path(baseline_dir)
        self.baseline_dir.mkdir(parents=True, exist_ok=True)

        self.feature_baselines: Dict[str, FeatureBaseline] = {}
        self.model_baselines: Dict[str, ModelBaseline] = {}

    def create_feature_baseline(
        self,
        feature_name: str,
        data: np.ndarray,
        feature_type: str = "continuous",
        max_distribution_samples: int = 10000,
    ) -> FeatureBaseline:
        """
        Create baseline statistics for a feature.

        Args:
            feature_name: Name of the feature
            data: Training data for this feature
            feature_type: Type of feature ("continuous", "categorical", "binary")
            max_distribution_samples: Maximum samples to store for distribution

        Returns:
            FeatureBaseline object
        """
        # Remove NaN values
        data = data[~np.isnan(data)] if isinstance(data, np.ndarray) else np.array(data)

        if len(data) == 0:
            logger.warning("Empty data for baseline creation", feature=feature_name)
            return FeatureBaseline(
                feature_name=feature_name,
                feature_type=feature_type,
                created_at=datetime.now().isoformat(),
                updated_at=datetime.now().isoformat(),
            )

        baseline = FeatureBaseline(
            feature_name=feature_name,
            feature_type=feature_type,
            samples=len(data),
            created_at=datetime.now().isoformat(),
            updated_at=datetime.now().isoformat(),
        )

        if feature_type == "continuous":
            # Calculate statistics
            baseline.mean = float(np.mean(data))
            baseline.std = float(np.std(data))
            baseline.median = float(np.median(data))
            baseline.min = float(np.min(data))
            baseline.max = float(np.max(data))

            # Calculate percentiles
            for p in [5, 25, 50, 75, 95]:
                baseline.percentiles[p] = float(np.percentile(data, p))

            # Store sample of distribution for drift tests
            if len(data) > max_distribution_samples:
                # Random sample
                indices = np.random.choice(
                    len(data), size=max_distribution_samples, replace=False
                )
                baseline.distribution = data[indices]
            else:
                baseline.distribution = data.copy()

            # Pre-compute histogram
            hist, bin_edges = np.histogram(data, bins=50)
            baseline.histogram = {
                "counts": hist.tolist(),
                "bin_edges": bin_edges.tolist(),
            }

        elif feature_type in ["categorical", "binary"]:
            # Get unique categories and frequencies
            unique, counts = np.unique(data, return_counts=True)
            baseline.categories = [str(x) for x in unique]
            baseline.category_frequencies = {
                str(cat): float(count / len(data))
                for cat, count in zip(unique, counts)
            }

            # Store distribution
            baseline.distribution = data.copy()

        logger.info(
            "Created feature baseline",
            feature=feature_name,
            type=feature_type,
            samples=baseline.samples,
            mean=baseline.mean,
            std=baseline.std,
        )

        self.feature_baselines[feature_name] = baseline
        return baseline

    def create_model_baseline(
        self,
        model_version: str,
        predictions: np.ndarray,
        confidences: np.ndarray,
        true_labels: Optional[np.ndarray] = None,
        class_distribution: Optional[Dict[str, float]] = None,
    ) -> ModelBaseline:
        """
        Create baseline statistics for model predictions.

        Args:
            model_version: Version identifier for the model
            predictions: Model predictions (0 or 1)
            confidences: Prediction confidence scores (0-1)
            true_labels: Ground truth labels (for computing metrics)
            class_distribution: Distribution of classes in training data

        Returns:
            ModelBaseline object
        """
        baseline = ModelBaseline(
            model_version=model_version,
            created_at=datetime.now().isoformat(),
            samples=len(predictions),
        )

        # Prediction distribution
        baseline.prediction_mean = float(np.mean(predictions))
        baseline.prediction_std = float(np.std(predictions))
        baseline.malicious_ratio = float(np.mean(predictions))
        baseline.benign_ratio = float(1 - np.mean(predictions))

        # Confidence distribution
        baseline.confidence_mean = float(np.mean(confidences))
        baseline.confidence_std = float(np.std(confidences))
        for p in [5, 25, 50, 75, 95]:
            baseline.confidence_percentiles[p] = float(np.percentile(confidences, p))

        # Store distributions
        baseline.prediction_distribution = predictions.copy()
        baseline.confidence_distribution = confidences.copy()

        # Class distribution
        if class_distribution:
            baseline.class_distribution = class_distribution

        # Calculate performance metrics if true labels provided
        if true_labels is not None:
            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                roc_auc_score,
            )

            baseline.accuracy = float(accuracy_score(true_labels, predictions))
            baseline.precision = float(
                precision_score(true_labels, predictions, zero_division=0)
            )
            baseline.recall = float(
                recall_score(true_labels, predictions, zero_division=0)
            )
            baseline.f1_score = float(
                f1_score(true_labels, predictions, zero_division=0)
            )

            # False positive rate and false negative rate
            tn = np.sum((predictions == 0) & (true_labels == 0))
            fp = np.sum((predictions == 1) & (true_labels == 0))
            fn = np.sum((predictions == 0) & (true_labels == 1))
            tp = np.sum((predictions == 1) & (true_labels == 1))

            baseline.fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            baseline.fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

            try:
                baseline.auc_roc = float(roc_auc_score(true_labels, confidences))
            except ValueError:
                # Only one class present
                baseline.auc_roc = None

        logger.info(
            "Created model baseline",
            version=model_version,
            samples=baseline.samples,
            malicious_ratio=baseline.malicious_ratio,
            accuracy=baseline.accuracy,
            fpr=baseline.fpr,
            fnr=baseline.fnr,
        )

        self.model_baselines[model_version] = baseline
        return baseline

    def save_feature_baseline(
        self, feature_name: str, filepath: Optional[Path] = None
    ) -> Path:
        """
        Save a feature baseline to disk.

        Args:
            feature_name: Name of the feature
            filepath: Optional custom file path

        Returns:
            Path to saved file
        """
        if feature_name not in self.feature_baselines:
            raise ValueError(f"No baseline for feature: {feature_name}")

        baseline = self.feature_baselines[feature_name]

        if filepath is None:
            filepath = self.baseline_dir / f"feature_{feature_name}.pkl"

        with open(filepath, "wb") as f:
            pickle.dump(baseline, f)

        logger.info("Saved feature baseline", feature=feature_name, path=str(filepath))
        return filepath

    def load_feature_baseline(
        self, feature_name: str, filepath: Optional[Path] = None
    ) -> FeatureBaseline:
        """
        Load a feature baseline from disk.

        Args:
            feature_name: Name of the feature
            filepath: Optional custom file path

        Returns:
            FeatureBaseline object
        """
        if filepath is None:
            filepath = self.baseline_dir / f"feature_{feature_name}.pkl"

        if not filepath.exists():
            raise FileNotFoundError(f"Baseline file not found: {filepath}")

        with open(filepath, "rb") as f:
            baseline = pickle.load(f)

        self.feature_baselines[feature_name] = baseline
        logger.info("Loaded feature baseline", feature=feature_name, path=str(filepath))
        return baseline

    def save_model_baseline(
        self, model_version: str, filepath: Optional[Path] = None
    ) -> Path:
        """
        Save a model baseline to disk.

        Args:
            model_version: Model version identifier
            filepath: Optional custom file path

        Returns:
            Path to saved file
        """
        if model_version not in self.model_baselines:
            raise ValueError(f"No baseline for model: {model_version}")

        baseline = self.model_baselines[model_version]

        if filepath is None:
            filepath = self.baseline_dir / f"model_{model_version}.pkl"

        with open(filepath, "wb") as f:
            pickle.dump(baseline, f)

        logger.info("Saved model baseline", version=model_version, path=str(filepath))
        return filepath

    def load_model_baseline(
        self, model_version: str, filepath: Optional[Path] = None
    ) -> ModelBaseline:
        """
        Load a model baseline from disk.

        Args:
            model_version: Model version identifier
            filepath: Optional custom file path

        Returns:
            ModelBaseline object
        """
        if filepath is None:
            filepath = self.baseline_dir / f"model_{model_version}.pkl"

        if not filepath.exists():
            raise FileNotFoundError(f"Baseline file not found: {filepath}")

        with open(filepath, "rb") as f:
            baseline = pickle.load(f)

        self.model_baselines[model_version] = baseline
        logger.info("Loaded model baseline", version=model_version, path=str(filepath))
        return baseline

    def save_all(self) -> None:
        """Save all baselines to disk."""
        for feature_name in self.feature_baselines:
            self.save_feature_baseline(feature_name)

        for model_version in self.model_baselines:
            self.save_model_baseline(model_version)

        logger.info(
            "Saved all baselines",
            features=len(self.feature_baselines),
            models=len(self.model_baselines),
        )

    def load_all(self) -> None:
        """Load all baselines from baseline directory."""
        # Load feature baselines
        for filepath in self.baseline_dir.glob("feature_*.pkl"):
            try:
                feature_name = filepath.stem.replace("feature_", "")
                self.load_feature_baseline(feature_name, filepath)
            except Exception as e:
                logger.error(
                    "Failed to load feature baseline", path=str(filepath), error=str(e)
                )

        # Load model baselines
        for filepath in self.baseline_dir.glob("model_*.pkl"):
            try:
                model_version = filepath.stem.replace("model_", "")
                self.load_model_baseline(model_version, filepath)
            except Exception as e:
                logger.error(
                    "Failed to load model baseline", path=str(filepath), error=str(e)
                )

        logger.info(
            "Loaded all baselines",
            features=len(self.feature_baselines),
            models=len(self.model_baselines),
        )

    def get_feature_baseline(self, feature_name: str) -> Optional[FeatureBaseline]:
        """Get feature baseline by name."""
        return self.feature_baselines.get(feature_name)

    def get_model_baseline(self, model_version: str) -> Optional[ModelBaseline]:
        """Get model baseline by version."""
        return self.model_baselines.get(model_version)

    def list_feature_baselines(self) -> List[str]:
        """List all available feature baselines."""
        return list(self.feature_baselines.keys())

    def list_model_baselines(self) -> List[str]:
        """List all available model baselines."""
        return list(self.model_baselines.keys())

    def export_summary(self, filepath: Path) -> None:
        """
        Export summary of all baselines to JSON.

        Args:
            filepath: Path to output JSON file
        """
        summary = {
            "created_at": datetime.now().isoformat(),
            "feature_baselines": {
                name: baseline.to_dict(include_distribution=False)
                for name, baseline in self.feature_baselines.items()
            },
            "model_baselines": {
                version: baseline.to_dict(include_distribution=False)
                for version, baseline in self.model_baselines.items()
            },
        }

        with open(filepath, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info("Exported baseline summary", path=str(filepath))
