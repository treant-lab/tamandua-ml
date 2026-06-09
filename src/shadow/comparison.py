"""
Model comparison metrics and statistical analysis.

Tracks and analyzes differences between production and shadow models.
"""

import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import json

import structlog
from prometheus_client import Gauge, Histogram

logger = structlog.get_logger()


# Prometheus metrics
AGREEMENT_RATE = Gauge(
    "model_agreement_rate",
    "Rate of agreement between production and shadow models",
)
CONFIDENCE_DIFF = Histogram(
    "model_confidence_difference",
    "Difference in confidence scores between models",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
LATENCY_DIFF = Histogram(
    "model_latency_difference_ms",
    "Difference in latency between models (milliseconds)",
    buckets=[1, 5, 10, 25, 50, 100, 250, 500, 1000],
)


@dataclass
class ComparisonRecord:
    """Single comparison record."""

    sample_id: str
    production_pred: str
    production_conf: float
    shadow_pred: str
    shadow_conf: float
    production_latency: float
    shadow_latency: float
    timestamp: float = field(default_factory=time.time)
    agreement: bool = field(init=False)
    conf_diff: float = field(init=False)
    latency_diff: float = field(init=False)

    def __post_init__(self):
        """Calculate derived fields."""
        self.agreement = self.production_pred == self.shadow_pred
        self.conf_diff = abs(self.production_conf - self.shadow_conf)
        self.latency_diff = abs(self.production_latency - self.shadow_latency)


@dataclass
class ComparisonMetrics:
    """Aggregated comparison metrics."""

    total_comparisons: int
    agreements: int
    disagreements: int
    agreement_rate: float
    avg_confidence_diff: float
    max_confidence_diff: float
    avg_production_latency: float
    avg_shadow_latency: float
    latency_diff_avg: float
    production_predictions: Dict[str, int]
    shadow_predictions: Dict[str, int]
    confusion_matrix: Dict[str, Dict[str, int]]  # prod_pred -> shadow_pred -> count


class ModelComparison:
    """
    Tracks and analyzes model comparison data.

    Features:
    - Agreement rate tracking
    - Confidence difference analysis
    - Latency comparison
    - Confusion matrix (production vs shadow predictions)
    - Statistical significance testing
    """

    def __init__(self, max_records: int = 10000):
        """
        Initialize model comparison tracker.

        Args:
            max_records: Maximum number of comparison records to keep in memory
        """
        self.max_records = max_records
        self.records: List[ComparisonRecord] = []
        self._production_counts = defaultdict(int)
        self._shadow_counts = defaultdict(int)
        self._confusion_matrix = defaultdict(lambda: defaultdict(int))
        self._agreements = 0
        self._disagreements = 0

        logger.info("ModelComparison initialized", max_records=max_records)

    def add_comparison(
        self,
        sample_id: str,
        production_pred: str,
        production_conf: float,
        shadow_pred: str,
        shadow_conf: float,
        production_latency: float,
        shadow_latency: float,
    ):
        """
        Add a comparison record.

        Args:
            sample_id: Sample identifier
            production_pred: Production model prediction
            production_conf: Production model confidence
            shadow_pred: Shadow model prediction
            shadow_conf: Shadow model confidence
            production_latency: Production model latency (ms)
            shadow_latency: Shadow model latency (ms)
        """
        record = ComparisonRecord(
            sample_id=sample_id,
            production_pred=production_pred,
            production_conf=production_conf,
            shadow_pred=shadow_pred,
            shadow_conf=shadow_conf,
            production_latency=production_latency,
            shadow_latency=shadow_latency,
        )

        # Add record
        self.records.append(record)

        # Trim if exceeds max
        if len(self.records) > self.max_records:
            self.records.pop(0)

        # Update counters
        self._production_counts[production_pred] += 1
        self._shadow_counts[shadow_pred] += 1
        self._confusion_matrix[production_pred][shadow_pred] += 1

        if record.agreement:
            self._agreements += 1
        else:
            self._disagreements += 1

        # Update Prometheus metrics
        total = self._agreements + self._disagreements
        if total > 0:
            AGREEMENT_RATE.set(self._agreements / total)

        CONFIDENCE_DIFF.observe(record.conf_diff)
        LATENCY_DIFF.observe(record.latency_diff)

    def get_metrics(self) -> ComparisonMetrics:
        """
        Get aggregated comparison metrics.

        Returns:
            ComparisonMetrics instance
        """
        if not self.records:
            return ComparisonMetrics(
                total_comparisons=0,
                agreements=0,
                disagreements=0,
                agreement_rate=0.0,
                avg_confidence_diff=0.0,
                max_confidence_diff=0.0,
                avg_production_latency=0.0,
                avg_shadow_latency=0.0,
                latency_diff_avg=0.0,
                production_predictions={},
                shadow_predictions={},
                confusion_matrix={},
            )

        total = len(self.records)
        agreements = sum(1 for r in self.records if r.agreement)
        disagreements = total - agreements
        agreement_rate = agreements / total if total > 0 else 0.0

        avg_conf_diff = sum(r.conf_diff for r in self.records) / total
        max_conf_diff = max(r.conf_diff for r in self.records)

        avg_prod_latency = sum(r.production_latency for r in self.records) / total
        avg_shadow_latency = sum(r.shadow_latency for r in self.records) / total
        latency_diff_avg = sum(r.latency_diff for r in self.records) / total

        # Convert confusion matrix to regular dict
        confusion = {
            prod: dict(shadow_dict)
            for prod, shadow_dict in self._confusion_matrix.items()
        }

        return ComparisonMetrics(
            total_comparisons=total,
            agreements=agreements,
            disagreements=disagreements,
            agreement_rate=agreement_rate,
            avg_confidence_diff=avg_conf_diff,
            max_confidence_diff=max_conf_diff,
            avg_production_latency=avg_prod_latency,
            avg_shadow_latency=avg_shadow_latency,
            latency_diff_avg=latency_diff_avg,
            production_predictions=dict(self._production_counts),
            shadow_predictions=dict(self._shadow_counts),
            confusion_matrix=confusion,
        )

    def get_disagreements(
        self, limit: int = 100
    ) -> List[ComparisonRecord]:
        """
        Get records where predictions disagree.

        Args:
            limit: Maximum number of records to return

        Returns:
            List of ComparisonRecord instances
        """
        disagreements = [r for r in self.records if not r.agreement]
        return disagreements[-limit:]

    def get_high_confidence_disagreements(
        self, min_confidence: float = 0.8, limit: int = 100
    ) -> List[ComparisonRecord]:
        """
        Get disagreements where both models had high confidence.

        Args:
            min_confidence: Minimum confidence threshold
            limit: Maximum number of records to return

        Returns:
            List of ComparisonRecord instances
        """
        high_conf_disagreements = [
            r
            for r in self.records
            if not r.agreement
            and r.production_conf >= min_confidence
            and r.shadow_conf >= min_confidence
        ]
        return high_conf_disagreements[-limit:]

    def chi_squared_test(self) -> Dict[str, Any]:
        """
        Perform chi-squared test for statistical significance.

        Tests if the difference in prediction distributions is statistically significant.

        Returns:
            Dictionary with test results
        """
        try:
            from scipy import stats

            # Get prediction counts
            prod_counts = self._production_counts
            shadow_counts = self._shadow_counts

            # Get all unique labels
            all_labels = set(prod_counts.keys()) | set(shadow_counts.keys())

            # Build contingency table
            observed = []
            for label in sorted(all_labels):
                observed.append([
                    prod_counts.get(label, 0),
                    shadow_counts.get(label, 0),
                ])

            # Perform chi-squared test
            if len(observed) > 1 and sum(sum(row) for row in observed) > 0:
                chi2, p_value, dof, expected = stats.chi2_contingency(observed)

                return {
                    "chi2_statistic": float(chi2),
                    "p_value": float(p_value),
                    "degrees_of_freedom": int(dof),
                    "significant": p_value < 0.05,
                    "labels": sorted(all_labels),
                    "production_counts": dict(prod_counts),
                    "shadow_counts": dict(shadow_counts),
                }
            else:
                return {
                    "chi2_statistic": 0.0,
                    "p_value": 1.0,
                    "degrees_of_freedom": 0,
                    "significant": False,
                    "error": "Insufficient data for chi-squared test",
                }

        except ImportError:
            logger.warning("scipy not available, skipping chi-squared test")
            return {
                "error": "scipy not installed",
            }
        except Exception as e:
            logger.warning("Chi-squared test failed", error=str(e))
            return {
                "error": str(e),
            }

    def calculate_accuracy(
        self, ground_truth: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        Calculate accuracy metrics given ground truth labels.

        Args:
            ground_truth: Dictionary mapping sample_id to true label

        Returns:
            Dictionary with accuracy metrics for both models
        """
        prod_correct = 0
        shadow_correct = 0
        total = 0

        for record in self.records:
            if record.sample_id in ground_truth:
                true_label = ground_truth[record.sample_id]
                total += 1

                if record.production_pred == true_label:
                    prod_correct += 1
                if record.shadow_pred == true_label:
                    shadow_correct += 1

        if total == 0:
            return {
                "production_accuracy": 0.0,
                "shadow_accuracy": 0.0,
                "accuracy_diff": 0.0,
                "total_evaluated": 0,
            }

        prod_acc = prod_correct / total
        shadow_acc = shadow_correct / total

        return {
            "production_accuracy": prod_acc,
            "shadow_accuracy": shadow_acc,
            "accuracy_diff": shadow_acc - prod_acc,
            "total_evaluated": total,
            "production_correct": prod_correct,
            "shadow_correct": shadow_correct,
        }

    def reset(self):
        """Reset all comparison data."""
        self.records.clear()
        self._production_counts.clear()
        self._shadow_counts.clear()
        self._confusion_matrix.clear()
        self._agreements = 0
        self._disagreements = 0

        logger.info("ModelComparison reset")

    def export_json(self, filepath: str, limit: Optional[int] = None):
        """
        Export comparison records to JSON file.

        Args:
            filepath: Output file path
            limit: Maximum number of records to export (None = all)
        """
        records_to_export = self.records[-limit:] if limit else self.records

        data = {
            "metrics": self.get_metrics().__dict__,
            "records": [
                {
                    "sample_id": r.sample_id,
                    "production_pred": r.production_pred,
                    "production_conf": r.production_conf,
                    "shadow_pred": r.shadow_pred,
                    "shadow_conf": r.shadow_conf,
                    "production_latency": r.production_latency,
                    "shadow_latency": r.shadow_latency,
                    "agreement": r.agreement,
                    "conf_diff": r.conf_diff,
                    "latency_diff": r.latency_diff,
                    "timestamp": r.timestamp,
                }
                for r in records_to_export
            ],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(
            "Comparison data exported",
            filepath=filepath,
            record_count=len(records_to_export),
        )
