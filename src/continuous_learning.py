"""
Continuous Learning System for Malware-SMELL.

Provides:
- Ingestion of new samples from production
- Periodic retraining scheduling
- Model versioning and management
- A/B testing framework
- Performance monitoring

Usage:
    from src.continuous_learning import ContinuousLearningPipeline

    pipeline = ContinuousLearningPipeline(
        model_dir="models/",
        data_dir="data/",
        config_file="config/continuous_learning.json"
    )

    # Add new samples from production
    pipeline.ingest_sample(sample_data, label=1, family="emotet", source="production")

    # Check if retraining is needed
    if pipeline.should_retrain():
        pipeline.retrain()

    # Deploy new model with A/B test
    pipeline.deploy_model(version="v2.0.0", ab_test_percentage=10)
"""

import hashlib
import json
import logging
import os
import pickle
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import queue

import numpy as np

try:
    import torch
except ImportError:
    torch = None

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ModelVersion:
    """Represents a model version."""
    version: str
    created: str
    path: str
    metrics: Dict[str, float] = field(default_factory=dict)
    training_samples: int = 0
    is_active: bool = False
    ab_test_percentage: float = 0.0
    deployment_time: Optional[str] = None


@dataclass
class PredictionFeedback:
    """Feedback on a model prediction."""
    sample_sha256: str
    model_version: str
    predicted_label: int
    actual_label: int
    confidence: float
    timestamp: str
    feedback_source: str = ""  # "analyst", "automated", "virusTotal"


@dataclass
class RetrainingTrigger:
    """Conditions that trigger retraining."""
    min_new_samples: int = 1000
    max_false_positive_rate: float = 0.05
    max_false_negative_rate: float = 0.10
    min_days_since_training: int = 7
    max_days_since_training: int = 30
    performance_drop_threshold: float = 0.05


@dataclass
class ContinuousLearningConfig:
    """Configuration for continuous learning."""
    model_dir: str = "models"
    data_dir: str = "data/continuous"
    db_path: str = "continuous_learning.db"
    retraining_triggers: RetrainingTrigger = field(default_factory=RetrainingTrigger)
    max_versions_to_keep: int = 5
    enable_ab_testing: bool = True
    ab_test_min_samples: int = 1000
    auto_retrain: bool = False
    retrain_schedule_hours: int = 24


class ContinuousLearningPipeline:
    """
    Continuous learning pipeline for Malware-SMELL model.

    Features:
    - New sample ingestion
    - Automated retraining triggers
    - Model versioning
    - A/B testing framework
    - Performance monitoring
    """

    def __init__(
        self,
        model_dir: str = "models",
        data_dir: str = "data/continuous",
        config: Optional[ContinuousLearningConfig] = None,
    ):
        """
        Initialize the continuous learning pipeline.

        Args:
            model_dir: Directory for model versions
            data_dir: Directory for continuous learning data
            config: Configuration object
        """
        self.model_dir = Path(model_dir)
        self.data_dir = Path(data_dir)
        self.config = config or ContinuousLearningConfig()

        # Create directories
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "new_samples").mkdir(exist_ok=True)
        (self.data_dir / "feedback").mkdir(exist_ok=True)

        # Initialize database
        self.db_path = self.data_dir / self.config.db_path
        self._init_database()

        # In-memory state
        self.active_model_version: Optional[str] = None
        self.ab_test_model_version: Optional[str] = None
        self._load_active_model()

        # Background processing
        self._sample_queue: queue.Queue = queue.Queue()
        self._feedback_queue: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        # Statistics
        self.stats = {
            "samples_ingested": 0,
            "feedback_received": 0,
            "retraining_runs": 0,
            "models_deployed": 0,
        }

    def _init_database(self) -> None:
        """Initialize SQLite database for tracking."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Model versions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS model_versions (
                version TEXT PRIMARY KEY,
                created TEXT,
                path TEXT,
                metrics TEXT,
                training_samples INTEGER,
                is_active INTEGER DEFAULT 0,
                ab_test_percentage REAL DEFAULT 0,
                deployment_time TEXT
            )
        """)

        # New samples table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS new_samples (
                sha256 TEXT PRIMARY KEY,
                label INTEGER,
                family TEXT,
                source TEXT,
                confidence REAL,
                ingestion_time TEXT,
                used_in_training INTEGER DEFAULT 0,
                training_version TEXT
            )
        """)

        # Prediction feedback table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_sha256 TEXT,
                model_version TEXT,
                predicted_label INTEGER,
                actual_label INTEGER,
                confidence REAL,
                timestamp TEXT,
                feedback_source TEXT
            )
        """)

        # Retraining history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS retraining_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT,
                start_time TEXT,
                end_time TEXT,
                trigger_reason TEXT,
                samples_used INTEGER,
                metrics TEXT,
                status TEXT
            )
        """)

        # Performance metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version TEXT,
                timestamp TEXT,
                metric_type TEXT,
                value REAL,
                sample_count INTEGER
            )
        """)

        conn.commit()
        conn.close()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        return sqlite3.connect(str(self.db_path))

    def _load_active_model(self) -> None:
        """Load the currently active model version."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT version FROM model_versions WHERE is_active = 1 ORDER BY created DESC LIMIT 1
        """)
        row = cursor.fetchone()

        if row:
            self.active_model_version = row[0]

        cursor.execute("""
            SELECT version FROM model_versions WHERE ab_test_percentage > 0 ORDER BY created DESC LIMIT 1
        """)
        row = cursor.fetchone()

        if row:
            self.ab_test_model_version = row[0]

        conn.close()

    def ingest_sample(
        self,
        sample_data: bytes,
        label: int,
        family: str = "",
        source: str = "production",
        confidence: float = 1.0,
    ) -> str:
        """
        Ingest a new sample for future training.

        Args:
            sample_data: Binary sample data
            label: 0 for goodware, 1 for malware
            family: Malware family name
            source: Source of the sample
            confidence: Confidence in the label (0-1)

        Returns:
            SHA256 hash of ingested sample
        """
        sha256 = hashlib.sha256(sample_data).hexdigest().lower()

        conn = self._get_connection()
        cursor = conn.cursor()

        # Check if sample exists
        cursor.execute("SELECT sha256 FROM new_samples WHERE sha256 = ?", (sha256,))
        if cursor.fetchone():
            conn.close()
            return sha256

        # Save sample file
        sample_path = self.data_dir / "new_samples" / f"{sha256}.bin"
        with open(sample_path, 'wb') as f:
            f.write(sample_data)

        # Insert into database
        cursor.execute("""
            INSERT INTO new_samples (sha256, label, family, source, confidence, ingestion_time)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (sha256, label, family, source, confidence, datetime.now().isoformat()))

        conn.commit()
        conn.close()

        self.stats["samples_ingested"] += 1
        logger.debug(f"Ingested sample {sha256[:16]}... label={label} family={family}")

        return sha256

    def record_feedback(
        self,
        sample_sha256: str,
        predicted_label: int,
        actual_label: int,
        confidence: float,
        model_version: Optional[str] = None,
        feedback_source: str = "analyst",
    ) -> None:
        """
        Record feedback on a prediction.

        Args:
            sample_sha256: SHA256 of the sample
            predicted_label: What the model predicted
            actual_label: The correct label
            confidence: Model's confidence
            model_version: Model version that made prediction
            feedback_source: Source of feedback
        """
        model_version = model_version or self.active_model_version

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO prediction_feedback
            (sample_sha256, model_version, predicted_label, actual_label, confidence, timestamp, feedback_source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            sample_sha256, model_version, predicted_label, actual_label,
            confidence, datetime.now().isoformat(), feedback_source
        ))

        conn.commit()
        conn.close()

        self.stats["feedback_received"] += 1

        # Check if this sample should be added to training data
        if predicted_label != actual_label:
            # Misclassification - valuable training sample
            sample_path = self.data_dir / "new_samples" / f"{sample_sha256}.bin"
            if not sample_path.exists():
                logger.info(f"Sample {sample_sha256[:16]}... not found, cannot add to training")

    def get_pending_samples_count(self) -> int:
        """Get count of samples pending for training."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM new_samples WHERE used_in_training = 0")
        count = cursor.fetchone()[0]

        conn.close()
        return count

    def get_recent_performance(
        self,
        model_version: Optional[str] = None,
        days: int = 7,
    ) -> Dict[str, float]:
        """
        Get recent performance metrics.

        Args:
            model_version: Model version to check
            days: Number of days to look back

        Returns:
            Dict with performance metrics
        """
        model_version = model_version or self.active_model_version

        if not model_version:
            return {}

        conn = self._get_connection()
        cursor = conn.cursor()

        cutoff = (datetime.now() - timedelta(days=days)).isoformat()

        # Get feedback statistics
        cursor.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN predicted_label = actual_label THEN 1 ELSE 0 END) as correct,
                SUM(CASE WHEN predicted_label = 1 AND actual_label = 0 THEN 1 ELSE 0 END) as false_positives,
                SUM(CASE WHEN predicted_label = 0 AND actual_label = 1 THEN 1 ELSE 0 END) as false_negatives
            FROM prediction_feedback
            WHERE model_version = ? AND timestamp > ?
        """, (model_version, cutoff))

        row = cursor.fetchone()
        conn.close()

        total = row[0] or 0
        correct = row[1] or 0
        fp = row[2] or 0
        fn = row[3] or 0

        if total == 0:
            return {"samples": 0}

        return {
            "samples": total,
            "accuracy": correct / total,
            "false_positive_rate": fp / total,
            "false_negative_rate": fn / total,
        }

    def should_retrain(self) -> Tuple[bool, str]:
        """
        Check if retraining should be triggered.

        Returns:
            (should_retrain, reason)
        """
        triggers = self.config.retraining_triggers

        # Check new samples count
        pending_count = self.get_pending_samples_count()
        if pending_count >= triggers.min_new_samples:
            return True, f"Pending samples ({pending_count}) >= threshold ({triggers.min_new_samples})"

        # Check recent performance
        if self.active_model_version:
            perf = self.get_recent_performance()

            if perf.get("samples", 0) >= 100:  # Minimum feedback for reliable metrics
                if perf.get("false_positive_rate", 0) > triggers.max_false_positive_rate:
                    return True, f"FP rate ({perf['false_positive_rate']:.3f}) > threshold ({triggers.max_false_positive_rate})"

                if perf.get("false_negative_rate", 0) > triggers.max_false_negative_rate:
                    return True, f"FN rate ({perf['false_negative_rate']:.3f}) > threshold ({triggers.max_false_negative_rate})"

        # Check time since last training
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT created FROM model_versions WHERE is_active = 1 ORDER BY created DESC LIMIT 1
        """)
        row = cursor.fetchone()
        conn.close()

        if row:
            last_training = datetime.fromisoformat(row[0])
            days_since = (datetime.now() - last_training).days

            if days_since >= triggers.max_days_since_training:
                return True, f"Days since training ({days_since}) >= max ({triggers.max_days_since_training})"

        return False, ""

    def retrain(
        self,
        version: Optional[str] = None,
        include_all_samples: bool = False,
    ) -> Optional[str]:
        """
        Trigger model retraining.

        Args:
            version: Version identifier for new model
            include_all_samples: Include all historical samples

        Returns:
            New model version or None if failed
        """
        import subprocess
        import sys

        if version is None:
            version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        logger.info(f"Starting retraining for version {version}")

        conn = self._get_connection()
        cursor = conn.cursor()

        # Get pending samples
        cursor.execute("""
            SELECT sha256, label, family FROM new_samples WHERE used_in_training = 0
        """)
        pending_samples = cursor.fetchall()

        if not pending_samples:
            logger.warning("No new samples for retraining")
            conn.close()
            return None

        # Create training directory
        train_dir = self.data_dir / "training" / version
        train_dir.mkdir(parents=True, exist_ok=True)
        (train_dir / "malware").mkdir(exist_ok=True)
        (train_dir / "goodware").mkdir(exist_ok=True)

        # Copy samples to training directory
        samples_used = 0
        for sha256, label, family in pending_samples:
            src_path = self.data_dir / "new_samples" / f"{sha256}.bin"
            if src_path.exists():
                if label == 1:
                    dst_path = train_dir / "malware" / f"{sha256}.bin"
                else:
                    dst_path = train_dir / "goodware" / f"{sha256}.bin"
                shutil.copy2(src_path, dst_path)
                samples_used += 1

        # Record retraining start
        cursor.execute("""
            INSERT INTO retraining_history (version, start_time, trigger_reason, samples_used, status)
            VALUES (?, ?, ?, ?, 'running')
        """, (version, datetime.now().isoformat(), "manual", samples_used))
        conn.commit()

        # Run training pipeline
        training_script = Path(__file__).parent / "scripts" / "training_pipeline.py"
        model_output = self.model_dir / version

        try:
            result = subprocess.run([
                sys.executable, str(training_script),
                "--mode", "full",
                "--data_dir", str(train_dir),
                "--output_dir", str(model_output),
            ], capture_output=True, text=True, timeout=7200)  # 2 hour timeout

            if result.returncode != 0:
                logger.error(f"Training failed: {result.stderr}")
                cursor.execute("""
                    UPDATE retraining_history SET status = 'failed', end_time = ?
                    WHERE version = ?
                """, (datetime.now().isoformat(), version))
                conn.commit()
                conn.close()
                return None

        except subprocess.TimeoutExpired:
            logger.error("Training timed out")
            cursor.execute("""
                UPDATE retraining_history SET status = 'timeout', end_time = ?
                WHERE version = ?
            """, (datetime.now().isoformat(), version))
            conn.commit()
            conn.close()
            return None

        # Load metrics from training output
        metrics = {}
        metrics_file = model_output / "metadata.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)

        # Register new model version
        cursor.execute("""
            INSERT INTO model_versions (version, created, path, metrics, training_samples)
            VALUES (?, ?, ?, ?, ?)
        """, (
            version, datetime.now().isoformat(), str(model_output),
            json.dumps(metrics), samples_used
        ))

        # Mark samples as used
        for sha256, _, _ in pending_samples:
            cursor.execute("""
                UPDATE new_samples SET used_in_training = 1, training_version = ?
                WHERE sha256 = ?
            """, (version, sha256))

        # Update retraining history
        cursor.execute("""
            UPDATE retraining_history SET status = 'completed', end_time = ?, metrics = ?
            WHERE version = ?
        """, (datetime.now().isoformat(), json.dumps(metrics), version))

        conn.commit()
        conn.close()

        self.stats["retraining_runs"] += 1
        logger.info(f"Retraining completed: version {version}, {samples_used} samples")

        return version

    def deploy_model(
        self,
        version: str,
        ab_test_percentage: float = 0.0,
        replace_active: bool = False,
    ) -> bool:
        """
        Deploy a model version.

        Args:
            version: Version to deploy
            ab_test_percentage: Percentage of traffic for A/B testing (0-100)
            replace_active: Replace the current active model

        Returns:
            True if deployment successful
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Check if version exists
        cursor.execute("SELECT version FROM model_versions WHERE version = ?", (version,))
        if not cursor.fetchone():
            logger.error(f"Model version {version} not found")
            conn.close()
            return False

        if ab_test_percentage > 0:
            # A/B test deployment
            cursor.execute("""
                UPDATE model_versions SET ab_test_percentage = 0
            """)
            cursor.execute("""
                UPDATE model_versions SET ab_test_percentage = ?, deployment_time = ?
                WHERE version = ?
            """, (ab_test_percentage, datetime.now().isoformat(), version))
            self.ab_test_model_version = version
            logger.info(f"Deployed {version} for A/B testing at {ab_test_percentage}%")

        if replace_active or ab_test_percentage == 0:
            # Full deployment
            cursor.execute("UPDATE model_versions SET is_active = 0")
            cursor.execute("""
                UPDATE model_versions SET is_active = 1, deployment_time = ?
                WHERE version = ?
            """, (datetime.now().isoformat(), version))
            self.active_model_version = version
            logger.info(f"Deployed {version} as active model")

        conn.commit()
        conn.close()

        self.stats["models_deployed"] += 1
        return True

    def promote_ab_test(self, version: str) -> bool:
        """
        Promote an A/B test model to full deployment.

        Args:
            version: Version to promote

        Returns:
            True if promotion successful
        """
        return self.deploy_model(version, ab_test_percentage=0, replace_active=True)

    def rollback(self, to_version: Optional[str] = None) -> bool:
        """
        Rollback to a previous model version.

        Args:
            to_version: Version to rollback to (default: previous active)

        Returns:
            True if rollback successful
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        if to_version is None:
            # Get previous active version
            cursor.execute("""
                SELECT version FROM model_versions
                WHERE is_active = 0 AND deployment_time IS NOT NULL
                ORDER BY deployment_time DESC LIMIT 1
            """)
            row = cursor.fetchone()
            if not row:
                logger.error("No previous version to rollback to")
                conn.close()
                return False
            to_version = row[0]

        conn.close()
        return self.deploy_model(to_version, replace_active=True)

    def get_model_for_prediction(self, sample_sha256: str = "") -> str:
        """
        Get model version to use for a prediction.

        Implements A/B testing routing.

        Args:
            sample_sha256: Sample hash for consistent routing

        Returns:
            Model version to use
        """
        if not self.ab_test_model_version or not self.config.enable_ab_testing:
            return self.active_model_version or ""

        # Use sample hash for consistent routing
        if sample_sha256:
            hash_value = int(sample_sha256[:8], 16) % 100
        else:
            hash_value = hash(time.time()) % 100

        # Get AB test percentage
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT ab_test_percentage FROM model_versions WHERE version = ?
        """, (self.ab_test_model_version,))
        row = cursor.fetchone()
        conn.close()

        if row and hash_value < row[0]:
            return self.ab_test_model_version

        return self.active_model_version or ""

    def get_ab_test_results(self) -> Dict[str, Any]:
        """Get A/B test comparison results."""
        if not self.ab_test_model_version:
            return {}

        active_perf = self.get_recent_performance(self.active_model_version)
        ab_perf = self.get_recent_performance(self.ab_test_model_version)

        return {
            "active_model": {
                "version": self.active_model_version,
                "metrics": active_perf,
            },
            "ab_test_model": {
                "version": self.ab_test_model_version,
                "metrics": ab_perf,
            },
            "recommendation": self._get_ab_recommendation(active_perf, ab_perf),
        }

    def _get_ab_recommendation(
        self,
        active_perf: Dict[str, float],
        ab_perf: Dict[str, float],
    ) -> str:
        """Generate recommendation based on A/B test results."""
        if ab_perf.get("samples", 0) < self.config.ab_test_min_samples:
            return f"Need more samples ({ab_perf.get('samples', 0)}/{self.config.ab_test_min_samples})"

        if active_perf.get("samples", 0) < self.config.ab_test_min_samples:
            return "Need more samples for active model"

        active_acc = active_perf.get("accuracy", 0)
        ab_acc = ab_perf.get("accuracy", 0)

        if ab_acc > active_acc + 0.01:  # 1% improvement threshold
            return "RECOMMEND: Promote A/B test model"
        elif active_acc > ab_acc + 0.01:
            return "RECOMMEND: Keep current model, abort A/B test"
        else:
            return "No significant difference, continue testing"

    def list_versions(self) -> List[ModelVersion]:
        """List all model versions."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT version, created, path, metrics, training_samples, is_active, ab_test_percentage, deployment_time
            FROM model_versions ORDER BY created DESC
        """)

        versions = []
        for row in cursor.fetchall():
            versions.append(ModelVersion(
                version=row[0],
                created=row[1],
                path=row[2],
                metrics=json.loads(row[3]) if row[3] else {},
                training_samples=row[4],
                is_active=bool(row[5]),
                ab_test_percentage=row[6] or 0,
                deployment_time=row[7],
            ))

        conn.close()
        return versions

    def cleanup_old_versions(self) -> int:
        """
        Remove old model versions, keeping most recent.

        Returns:
            Number of versions removed
        """
        versions = self.list_versions()
        versions_to_keep = self.config.max_versions_to_keep

        if len(versions) <= versions_to_keep:
            return 0

        # Never remove active or AB test models
        protected = {self.active_model_version, self.ab_test_model_version}
        removable = [v for v in versions if v.version not in protected]

        # Sort by created date, keep newest
        removable.sort(key=lambda v: v.created, reverse=True)
        to_remove = removable[versions_to_keep - len(protected):]

        conn = self._get_connection()
        cursor = conn.cursor()

        removed = 0
        for version in to_remove:
            # Delete model files
            model_path = Path(version.path)
            if model_path.exists():
                shutil.rmtree(model_path)

            # Remove from database
            cursor.execute("DELETE FROM model_versions WHERE version = ?", (version.version,))
            removed += 1
            logger.info(f"Removed model version {version.version}")

        conn.commit()
        conn.close()

        return removed

    def print_status(self) -> None:
        """Print pipeline status."""
        print("\n" + "=" * 60)
        print("Continuous Learning Pipeline Status")
        print("=" * 60)
        print(f"Active model:       {self.active_model_version or 'None'}")
        print(f"A/B test model:     {self.ab_test_model_version or 'None'}")
        print(f"Pending samples:    {self.get_pending_samples_count()}")

        should_retrain, reason = self.should_retrain()
        print(f"Retraining needed:  {should_retrain} ({reason if reason else 'N/A'})")

        print(f"\nStatistics:")
        print(f"  Samples ingested: {self.stats['samples_ingested']}")
        print(f"  Feedback received:{self.stats['feedback_received']}")
        print(f"  Retraining runs:  {self.stats['retraining_runs']}")
        print(f"  Models deployed:  {self.stats['models_deployed']}")

        if self.active_model_version:
            perf = self.get_recent_performance()
            if perf.get("samples", 0) > 0:
                print(f"\nRecent Performance (7 days):")
                print(f"  Samples:     {perf['samples']}")
                print(f"  Accuracy:    {perf.get('accuracy', 0):.4f}")
                print(f"  FP Rate:     {perf.get('false_positive_rate', 0):.4f}")
                print(f"  FN Rate:     {perf.get('false_negative_rate', 0):.4f}")

        print("=" * 60 + "\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python continuous_learning.py <model_dir> [data_dir]")
        sys.exit(1)

    model_dir = sys.argv[1]
    data_dir = sys.argv[2] if len(sys.argv) > 2 else "data/continuous"

    pipeline = ContinuousLearningPipeline(model_dir, data_dir)
    pipeline.print_status()
