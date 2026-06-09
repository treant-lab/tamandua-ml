"""
A/B deployment manager for ML models.

Provides:
- Traffic splitting between model versions
- Deterministic routing by request hash
- Per-version metric tracking
- Statistical significance testing
- Model promotion/rollback

Usage:
    from src.deployment.ab_deployer import ABDeployer

    deployer = ABDeployer(model_registry=registry)

    # Deploy A/B test
    deployment_id = deployer.deploy_ab_test("v1.0.0", "v1.1.0", split_percentage=10)

    # Route requests
    version = deployer.get_model_for_request(request_hash)

    # Record predictions
    deployer.record_prediction(version, prediction=1, actual=1, confidence=0.95)

    # Check results
    if deployer.should_promote():
        deployer.promote_winner()
"""

import hashlib
import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from scipy import stats
except ImportError:
    stats = None

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrafficSplit:
    """Configuration for traffic splitting."""
    version_a: str  # Baseline version
    version_b: str  # Test version
    split_percentage: int = 10  # Percentage to version_b (0-100)

    def is_valid(self) -> bool:
        """Check if split is valid."""
        return 0 <= self.split_percentage <= 100


@dataclass
class DeploymentConfig:
    """Configuration for A/B deployment."""
    traffic_split: Optional[TrafficSplit] = None
    min_samples_for_decision: int = 1000
    confidence_threshold: float = 0.95
    min_improvement: float = 0.01

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "traffic_split": asdict(self.traffic_split) if self.traffic_split else None,
            "min_samples_for_decision": self.min_samples_for_decision,
            "confidence_threshold": self.confidence_threshold,
            "min_improvement": self.min_improvement,
        }


@dataclass
class ABTestResult:
    """Results from A/B test comparison."""
    deployment_id: str
    version_a: str
    version_b: str
    metrics_a: Dict[str, Any] = field(default_factory=dict)
    metrics_b: Dict[str, Any] = field(default_factory=dict)
    winner: Optional[str] = None
    is_significant: bool = False
    p_value: Optional[float] = None
    recommendation: str = ""
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class ABDeployer:
    """
    A/B deployment manager for ML models.

    Features:
    - Deterministic traffic routing by hash
    - Per-version metric tracking
    - Statistical significance testing
    - Automatic winner recommendation
    """

    def __init__(
        self,
        model_registry: Any,
        config: Optional[DeploymentConfig] = None,
        metrics_db_path: str = "ab_metrics.db",
    ):
        """
        Initialize the A/B deployer.

        Args:
            model_registry: Model registry for version management
            config: Deployment configuration
            metrics_db_path: Path to metrics SQLite database
        """
        self.model_registry = model_registry
        self.config = config or DeploymentConfig()
        self.db_path = Path(metrics_db_path)

        # Active deployment state
        self.active_deployment: Optional[DeploymentConfig] = None
        self.deployment_id: Optional[str] = None
        self.previous_version: Optional[str] = None

        self._init_database()

    def _init_database(self) -> None:
        """Initialize SQLite database for metrics."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Deployments table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS deployments (
                id TEXT PRIMARY KEY,
                version_a TEXT NOT NULL,
                version_b TEXT NOT NULL,
                split_percentage INTEGER NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                status TEXT DEFAULT 'active',
                winner TEXT
            )
        """)

        # Predictions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                deployment_id TEXT NOT NULL,
                version TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                actual INTEGER NOT NULL,
                confidence REAL NOT NULL,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (deployment_id) REFERENCES deployments(id)
            )
        """)

        # Create indexes
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_deployment
            ON predictions(deployment_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_predictions_version
            ON predictions(deployment_id, version)
        """)

        conn.commit()
        conn.close()

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection."""
        return sqlite3.connect(str(self.db_path))

    def deploy_ab_test(
        self,
        version_a: str,
        version_b: str,
        split_percentage: int = 10,
    ) -> str:
        """
        Deploy an A/B test.

        Args:
            version_a: Baseline version (receives 100 - split_percentage)
            version_b: Test version (receives split_percentage)
            split_percentage: Percentage of traffic to version_b

        Returns:
            Deployment ID
        """
        # Validate
        split = TrafficSplit(version_a, version_b, split_percentage)
        if not split.is_valid():
            raise ValueError(f"Invalid split percentage: {split_percentage}")

        # Create deployment
        self.deployment_id = f"ab_{uuid.uuid4().hex[:12]}"
        self.active_deployment = DeploymentConfig(
            traffic_split=split,
            min_samples_for_decision=self.config.min_samples_for_decision,
            confidence_threshold=self.config.confidence_threshold,
        )
        self.previous_version = version_a

        # Record in database
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO deployments (id, version_a, version_b, split_percentage, started_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            self.deployment_id, version_a, version_b, split_percentage,
            datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

        logger.info(f"Deployed A/B test: {version_a} (baseline) vs {version_b} ({split_percentage}%)")

        return self.deployment_id

    def get_model_for_request(self, request_hash: str) -> str:
        """
        Get model version for a request.

        Uses deterministic routing based on hash.

        Args:
            request_hash: Hash of request for routing

        Returns:
            Model version to use
        """
        if not self.active_deployment or not self.active_deployment.traffic_split:
            return self.previous_version or ""

        split = self.active_deployment.traffic_split

        # Compute hash bucket
        hash_int = int(hashlib.md5(request_hash.encode()).hexdigest()[:8], 16)
        bucket = hash_int % 100

        # Route based on percentage
        if bucket < split.split_percentage:
            return split.version_b
        else:
            return split.version_a

    def record_prediction(
        self,
        version: str,
        prediction: int,
        actual: int,
        confidence: float,
    ) -> None:
        """
        Record a prediction for tracking.

        Args:
            version: Model version that made prediction
            prediction: Predicted label
            actual: Actual/ground truth label
            confidence: Prediction confidence
        """
        if not self.deployment_id:
            return

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO predictions (deployment_id, version, prediction, actual, confidence, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            self.deployment_id, version, prediction, actual, confidence,
            datetime.now().isoformat()
        ))

        conn.commit()
        conn.close()

    def get_version_metrics(self, version: str) -> Dict[str, Any]:
        """
        Get metrics for a specific version.

        Args:
            version: Model version

        Returns:
            Dict with metrics
        """
        if not self.deployment_id:
            return {}

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN prediction = actual THEN 1 ELSE 0 END) as correct,
                SUM(CASE WHEN prediction = 1 AND actual = 0 THEN 1 ELSE 0 END) as false_positives,
                SUM(CASE WHEN prediction = 0 AND actual = 1 THEN 1 ELSE 0 END) as false_negatives,
                AVG(confidence) as avg_confidence
            FROM predictions
            WHERE deployment_id = ? AND version = ?
        """, (self.deployment_id, version))

        row = cursor.fetchone()
        conn.close()

        if not row or row[0] == 0:
            return {"total": 0}

        total, correct, fp, fn, avg_conf = row
        accuracy = correct / total if total > 0 else 0

        return {
            "total": total,
            "correct": correct,
            "false_positives": fp or 0,
            "false_negatives": fn or 0,
            "accuracy": accuracy,
            "precision": correct / (correct + fp) if (correct + fp) > 0 else 0,
            "recall": correct / (correct + fn) if (correct + fn) > 0 else 0,
            "avg_confidence": avg_conf or 0,
        }

    def get_ab_results(self) -> Dict[str, Any]:
        """
        Get A/B test comparison results.

        Returns:
            Dict with metrics for both versions and analysis
        """
        if not self.active_deployment or not self.active_deployment.traffic_split:
            return {}

        split = self.active_deployment.traffic_split

        metrics_a = self.get_version_metrics(split.version_a)
        metrics_b = self.get_version_metrics(split.version_b)

        # Statistical test if enough samples
        is_significant = False
        p_value = None
        winner = None

        if metrics_a.get("total", 0) >= 50 and metrics_b.get("total", 0) >= 50:
            if stats is not None:
                # Chi-squared test
                try:
                    observed = [
                        [metrics_a.get("correct", 0), metrics_a.get("total", 0) - metrics_a.get("correct", 0)],
                        [metrics_b.get("correct", 0), metrics_b.get("total", 0) - metrics_b.get("correct", 0)],
                    ]
                    chi2, p_value, _, _ = stats.chi2_contingency(observed)
                    is_significant = p_value < (1 - self.config.confidence_threshold)
                except Exception:
                    pass

            # Determine winner if significant
            if is_significant or (metrics_a["total"] > 100 and metrics_b["total"] > 100):
                acc_a = metrics_a.get("accuracy", 0)
                acc_b = metrics_b.get("accuracy", 0)

                if acc_b > acc_a + self.config.min_improvement:
                    winner = split.version_b
                elif acc_a > acc_b + self.config.min_improvement:
                    winner = split.version_a

        return {
            split.version_a: metrics_a,
            split.version_b: metrics_b,
            "winner": winner,
            "is_significant": is_significant,
            "p_value": p_value,
        }

    def should_promote(self, min_improvement: float = 0.01) -> Optional[str]:
        """
        Check if a version should be promoted.

        Args:
            min_improvement: Minimum accuracy improvement required

        Returns:
            Version to promote, or None
        """
        results = self.get_ab_results()

        if not results:
            return None

        # Check if we have enough samples
        split = self.active_deployment.traffic_split
        metrics_a = results.get(split.version_a, {})
        metrics_b = results.get(split.version_b, {})

        if metrics_a.get("total", 0) < self.config.min_samples_for_decision:
            return None

        if metrics_b.get("total", 0) < self.config.min_samples_for_decision:
            return None

        return results.get("winner")

    def promote_winner(self, version: Optional[str] = None) -> bool:
        """
        Promote winning model to production.

        Args:
            version: Version to promote (auto-detected if not provided)

        Returns:
            True if promotion successful
        """
        if version is None:
            version = self.should_promote()

        if version is None:
            logger.warning("No clear winner to promote")
            return False

        # End A/B test
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE deployments SET
                ended_at = ?,
                status = 'completed',
                winner = ?
            WHERE id = ?
        """, (datetime.now().isoformat(), version, self.deployment_id))

        conn.commit()
        conn.close()

        self.previous_version = version
        self.active_deployment = None
        self.deployment_id = None

        logger.info(f"Promoted version {version} to production")
        return True

    def rollback(self) -> Optional[str]:
        """
        Rollback to previous version.

        Returns:
            Version rolled back to
        """
        if self.previous_version:
            self.active_deployment = None
            self.deployment_id = None

            logger.info(f"Rolled back to {self.previous_version}")
            return self.previous_version

        return None

    def get_deployment_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get history of deployments.

        Args:
            limit: Maximum entries to return

        Returns:
            List of deployment records
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, version_a, version_b, split_percentage, started_at, ended_at, status, winner
            FROM deployments
            ORDER BY started_at DESC
            LIMIT ?
        """, (limit,))

        rows = cursor.fetchall()
        conn.close()

        return [
            {
                "id": row[0],
                "version_a": row[1],
                "version_b": row[2],
                "split_percentage": row[3],
                "started_at": row[4],
                "ended_at": row[5],
                "status": row[6],
                "winner": row[7],
            }
            for row in rows
        ]

    def generate_ab_report(self) -> ABTestResult:
        """
        Generate detailed A/B test report.

        Returns:
            ABTestResult with full analysis
        """
        if not self.active_deployment or not self.active_deployment.traffic_split:
            return ABTestResult(
                deployment_id=self.deployment_id or "",
                version_a="",
                version_b="",
            )

        split = self.active_deployment.traffic_split
        results = self.get_ab_results()

        recommendation = ""
        winner = results.get("winner")

        if winner == split.version_b:
            recommendation = f"RECOMMEND: Promote {split.version_b} - shows significant improvement"
        elif winner == split.version_a:
            recommendation = f"RECOMMEND: Keep {split.version_a} - test version underperforms"
        else:
            min_samples = self.config.min_samples_for_decision
            current_b = results.get(split.version_b, {}).get("total", 0)
            if current_b < min_samples:
                recommendation = f"Continue testing - need {min_samples - current_b} more samples"
            else:
                recommendation = "No significant difference detected"

        return ABTestResult(
            deployment_id=self.deployment_id or "",
            version_a=split.version_a,
            version_b=split.version_b,
            metrics_a=results.get(split.version_a, {}),
            metrics_b=results.get(split.version_b, {}),
            winner=winner,
            is_significant=results.get("is_significant", False),
            p_value=results.get("p_value"),
            recommendation=recommendation,
            timestamp=datetime.now().isoformat(),
        )
