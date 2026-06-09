"""
Alert management for drift detection.

Handles alert generation, persistence, and notification for detected drift.
"""

import json
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Callable, Any

import structlog

logger = structlog.get_logger()


class AlertLevel(str, Enum):
    """Alert severity levels."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertType(str, Enum):
    """Types of drift alerts."""

    DATA_DRIFT = "data_drift"
    MODEL_DRIFT = "model_drift"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    PREDICTION_DRIFT = "prediction_drift"
    CONFIDENCE_DRIFT = "confidence_drift"


@dataclass
class DriftAlert:
    """Drift alert data."""

    alert_id: str
    alert_type: AlertType
    level: AlertLevel
    title: str
    message: str
    timestamp: str
    metadata: Dict[str, Any]
    feature_name: Optional[str] = None
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    threshold: Optional[float] = None
    resolved: bool = False
    resolved_at: Optional[str] = None
    resolved_by: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "alert_id": self.alert_id,
            "alert_type": self.alert_type.value if isinstance(self.alert_type, AlertType) else self.alert_type,
            "level": self.level.value if isinstance(self.level, AlertLevel) else self.level,
            "title": self.title,
            "message": self.message,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "feature_name": self.feature_name,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "resolved": self.resolved,
            "resolved_at": self.resolved_at,
            "resolved_by": self.resolved_by,
        }


class AlertManager:
    """
    Manages drift alerts and notifications.

    Features:
    - Alert creation and persistence
    - Alert deduplication
    - Notification callbacks
    - Alert history and statistics
    """

    def __init__(
        self,
        db_path: str = "drift_alerts.db",
        notification_callbacks: Optional[List[Callable[[DriftAlert], None]]] = None,
    ):
        """
        Initialize alert manager.

        Args:
            db_path: Path to SQLite database for alert storage
            notification_callbacks: List of callback functions for notifications
        """
        self.db_path = Path(db_path)
        self.notification_callbacks = notification_callbacks or []
        self._init_database()

        # Alert thresholds
        self.thresholds = {
            "psi_high": 0.25,
            "psi_medium": 0.1,
            "ks_pvalue": 0.05,
            "mmd_high": 0.1,
            "fpr_high": 0.05,
            "fnr_high": 0.10,
            "accuracy_drop": 0.05,
        }

    def _init_database(self) -> None:
        """Initialize SQLite database for alerts."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                alert_type TEXT,
                level TEXT,
                title TEXT,
                message TEXT,
                timestamp TEXT,
                metadata TEXT,
                feature_name TEXT,
                metric_name TEXT,
                metric_value REAL,
                threshold REAL,
                resolved INTEGER DEFAULT 0,
                resolved_at TEXT,
                resolved_by TEXT
            )
        """)

        # Index for querying
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_timestamp
            ON alerts(timestamp)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_resolved
            ON alerts(resolved)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_alerts_level
            ON alerts(level)
        """)

        conn.commit()
        conn.close()

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection."""
        return sqlite3.connect(str(self.db_path))

    def create_alert(
        self,
        alert_type: AlertType,
        level: AlertLevel,
        title: str,
        message: str,
        feature_name: Optional[str] = None,
        metric_name: Optional[str] = None,
        metric_value: Optional[float] = None,
        threshold: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DriftAlert:
        """
        Create a new drift alert.

        Args:
            alert_type: Type of alert
            level: Severity level
            title: Alert title
            message: Detailed message
            feature_name: Name of affected feature
            metric_name: Name of drift metric
            metric_value: Value of the metric
            threshold: Threshold that was exceeded
            metadata: Additional metadata

        Returns:
            Created DriftAlert
        """
        timestamp = datetime.now().isoformat()
        alert_id = f"{alert_type.value}_{timestamp}_{feature_name or 'global'}"

        # Check for duplicate recent alerts (within last hour)
        if self._is_duplicate_alert(alert_type, feature_name, metric_name, hours=1):
            logger.debug(
                "Skipping duplicate alert",
                type=alert_type.value,
                feature=feature_name,
                metric=metric_name,
            )
            # Return existing alert
            existing = self._get_recent_similar_alert(
                alert_type, feature_name, metric_name, hours=1
            )
            return existing

        alert = DriftAlert(
            alert_id=alert_id,
            alert_type=alert_type,
            level=level,
            title=title,
            message=message,
            timestamp=timestamp,
            metadata=metadata or {},
            feature_name=feature_name,
            metric_name=metric_name,
            metric_value=metric_value,
            threshold=threshold,
        )

        # Persist to database
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO alerts (
                alert_id, alert_type, level, title, message, timestamp,
                metadata, feature_name, metric_name, metric_value, threshold
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            (
                alert.alert_id,
                alert.alert_type.value,
                alert.level.value,
                alert.title,
                alert.message,
                alert.timestamp,
                json.dumps(alert.metadata),
                alert.feature_name,
                alert.metric_name,
                alert.metric_value,
                alert.threshold,
            ),
        )

        conn.commit()
        conn.close()

        # Send notifications
        self._send_notifications(alert)

        logger.info(
            "Created drift alert",
            alert_id=alert.alert_id,
            type=alert_type.value,
            level=level.value,
            feature=feature_name,
            metric=metric_name,
            value=metric_value,
        )

        return alert

    def _is_duplicate_alert(
        self,
        alert_type: AlertType,
        feature_name: Optional[str],
        metric_name: Optional[str],
        hours: int = 1,
    ) -> bool:
        """Check if a similar alert exists within the time window."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()

        cursor.execute(
            """
            SELECT COUNT(*) FROM alerts
            WHERE alert_type = ?
              AND feature_name = ?
              AND metric_name = ?
              AND timestamp > ?
              AND resolved = 0
        """,
            (alert_type.value, feature_name, metric_name, cutoff),
        )

        count = cursor.fetchone()[0]
        conn.close()

        return count > 0

    def _get_recent_similar_alert(
        self,
        alert_type: AlertType,
        feature_name: Optional[str],
        metric_name: Optional[str],
        hours: int = 1,
    ) -> Optional[DriftAlert]:
        """Get the most recent similar alert."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()

        cursor.execute(
            """
            SELECT * FROM alerts
            WHERE alert_type = ?
              AND feature_name = ?
              AND metric_name = ?
              AND timestamp > ?
              AND resolved = 0
            ORDER BY timestamp DESC LIMIT 1
        """,
            (alert_type.value, feature_name, metric_name, cutoff),
        )

        row = cursor.fetchone()
        conn.close()

        if row:
            return self._row_to_alert(row)
        return None

    def _row_to_alert(self, row: tuple) -> DriftAlert:
        """Convert database row to DriftAlert."""
        return DriftAlert(
            alert_id=row[0],
            alert_type=AlertType(row[1]),
            level=AlertLevel(row[2]),
            title=row[3],
            message=row[4],
            timestamp=row[5],
            metadata=json.loads(row[6]) if row[6] else {},
            feature_name=row[7],
            metric_name=row[8],
            metric_value=row[9],
            threshold=row[10],
            resolved=bool(row[11]),
            resolved_at=row[12],
            resolved_by=row[13],
        )

    def _send_notifications(self, alert: DriftAlert) -> None:
        """Send notifications via registered callbacks."""
        for callback in self.notification_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(
                    "Notification callback failed",
                    alert_id=alert.alert_id,
                    error=str(e),
                )

    def resolve_alert(
        self, alert_id: str, resolved_by: str = "system"
    ) -> bool:
        """
        Mark an alert as resolved.

        Args:
            alert_id: ID of alert to resolve
            resolved_by: Who/what resolved the alert

        Returns:
            True if alert was resolved
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            UPDATE alerts
            SET resolved = 1, resolved_at = ?, resolved_by = ?
            WHERE alert_id = ?
        """,
            (datetime.now().isoformat(), resolved_by, alert_id),
        )

        rows_affected = cursor.rowcount
        conn.commit()
        conn.close()

        if rows_affected > 0:
            logger.info("Resolved alert", alert_id=alert_id, resolved_by=resolved_by)
            return True

        return False

    def get_active_alerts(
        self,
        alert_type: Optional[AlertType] = None,
        level: Optional[AlertLevel] = None,
        feature_name: Optional[str] = None,
    ) -> List[DriftAlert]:
        """
        Get all active (unresolved) alerts.

        Args:
            alert_type: Filter by alert type
            level: Filter by severity level
            feature_name: Filter by feature name

        Returns:
            List of active alerts
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        query = "SELECT * FROM alerts WHERE resolved = 0"
        params = []

        if alert_type:
            query += " AND alert_type = ?"
            params.append(alert_type.value)

        if level:
            query += " AND level = ?"
            params.append(level.value)

        if feature_name:
            query += " AND feature_name = ?"
            params.append(feature_name)

        query += " ORDER BY timestamp DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [self._row_to_alert(row) for row in rows]

    def get_alert_history(
        self,
        days: int = 7,
        alert_type: Optional[AlertType] = None,
    ) -> List[DriftAlert]:
        """
        Get alert history.

        Args:
            days: Number of days to look back
            alert_type: Filter by alert type

        Returns:
            List of historical alerts
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cutoff = (datetime.now() - timedelta(days=days)).isoformat()

        query = "SELECT * FROM alerts WHERE timestamp > ?"
        params = [cutoff]

        if alert_type:
            query += " AND alert_type = ?"
            params.append(alert_type.value)

        query += " ORDER BY timestamp DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [self._row_to_alert(row) for row in rows]

    def get_alert_statistics(self, days: int = 7) -> Dict[str, Any]:
        """
        Get alert statistics.

        Args:
            days: Number of days to analyze

        Returns:
            Dictionary with alert statistics
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cutoff = (datetime.now() - timedelta(days=days)).isoformat()

        # Total alerts
        cursor.execute("SELECT COUNT(*) FROM alerts WHERE timestamp > ?", (cutoff,))
        total_alerts = cursor.fetchone()[0]

        # Active alerts
        cursor.execute(
            "SELECT COUNT(*) FROM alerts WHERE timestamp > ? AND resolved = 0",
            (cutoff,),
        )
        active_alerts = cursor.fetchone()[0]

        # By level
        cursor.execute(
            """
            SELECT level, COUNT(*)
            FROM alerts
            WHERE timestamp > ?
            GROUP BY level
        """,
            (cutoff,),
        )
        by_level = {row[0]: row[1] for row in cursor.fetchall()}

        # By type
        cursor.execute(
            """
            SELECT alert_type, COUNT(*)
            FROM alerts
            WHERE timestamp > ?
            GROUP BY alert_type
        """,
            (cutoff,),
        )
        by_type = {row[0]: row[1] for row in cursor.fetchall()}

        # Most affected features
        cursor.execute(
            """
            SELECT feature_name, COUNT(*) as count
            FROM alerts
            WHERE timestamp > ? AND feature_name IS NOT NULL
            GROUP BY feature_name
            ORDER BY count DESC
            LIMIT 10
        """,
            (cutoff,),
        )
        top_features = {row[0]: row[1] for row in cursor.fetchall()}

        conn.close()

        return {
            "period_days": days,
            "total_alerts": total_alerts,
            "active_alerts": active_alerts,
            "by_level": by_level,
            "by_type": by_type,
            "top_affected_features": top_features,
        }

    def add_notification_callback(
        self, callback: Callable[[DriftAlert], None]
    ) -> None:
        """
        Add a notification callback function.

        Args:
            callback: Function that accepts a DriftAlert
        """
        self.notification_callbacks.append(callback)
        logger.info("Added notification callback")

    def check_and_alert_ks_test(
        self, feature_name: str, p_value: float, statistic: float
    ) -> Optional[DriftAlert]:
        """
        Check KS test result and create alert if needed.

        Args:
            feature_name: Name of the feature
            p_value: KS test p-value
            statistic: KS statistic

        Returns:
            DriftAlert if created, None otherwise
        """
        if p_value >= self.thresholds["ks_pvalue"]:
            return None

        if p_value < 0.001:
            level = AlertLevel.HIGH
        elif p_value < 0.01:
            level = AlertLevel.MEDIUM
        else:
            level = AlertLevel.LOW

        return self.create_alert(
            alert_type=AlertType.DATA_DRIFT,
            level=level,
            title=f"Significant distribution drift detected: {feature_name}",
            message=f"KS test shows significant drift for {feature_name} "
            f"(p-value: {p_value:.6f}, statistic: {statistic:.4f})",
            feature_name=feature_name,
            metric_name="ks_pvalue",
            metric_value=p_value,
            threshold=self.thresholds["ks_pvalue"],
            metadata={"ks_statistic": statistic},
        )

    def check_and_alert_psi(
        self, feature_name: str, psi_value: float
    ) -> Optional[DriftAlert]:
        """
        Check PSI value and create alert if needed.

        Args:
            feature_name: Name of the feature
            psi_value: PSI value

        Returns:
            DriftAlert if created, None otherwise
        """
        if psi_value < self.thresholds["psi_medium"]:
            return None

        if psi_value > self.thresholds["psi_high"]:
            level = AlertLevel.HIGH
        else:
            level = AlertLevel.MEDIUM

        return self.create_alert(
            alert_type=AlertType.DATA_DRIFT,
            level=level,
            title=f"Population shift detected: {feature_name}",
            message=f"PSI value {psi_value:.4f} indicates {'significant' if psi_value > 0.25 else 'moderate'} "
            f"population shift for {feature_name}",
            feature_name=feature_name,
            metric_name="psi",
            metric_value=psi_value,
            threshold=self.thresholds["psi_high"],
        )

    def check_and_alert_performance(
        self,
        metric_name: str,
        current_value: float,
        baseline_value: float,
    ) -> Optional[DriftAlert]:
        """
        Check performance metric and create alert if degraded.

        Args:
            metric_name: Name of the metric (fpr, fnr, accuracy)
            current_value: Current metric value
            baseline_value: Baseline metric value

        Returns:
            DriftAlert if created, None otherwise
        """
        # For accuracy, higher is better
        if metric_name == "accuracy":
            drop = baseline_value - current_value
            if drop < self.thresholds["accuracy_drop"]:
                return None

            level = AlertLevel.HIGH if drop > 0.1 else AlertLevel.MEDIUM

            return self.create_alert(
                alert_type=AlertType.PERFORMANCE_DEGRADATION,
                level=level,
                title=f"Model accuracy has degraded",
                message=f"Accuracy dropped from {baseline_value:.4f} to {current_value:.4f} "
                f"(drop: {drop:.4f})",
                metric_name="accuracy",
                metric_value=current_value,
                threshold=baseline_value - self.thresholds["accuracy_drop"],
                metadata={"baseline_value": baseline_value, "drop": drop},
            )

        # For FPR/FNR, lower is better
        elif metric_name in ["fpr", "fnr"]:
            threshold = self.thresholds.get(f"{metric_name}_high", 0.05)
            if current_value <= threshold:
                return None

            increase = current_value - baseline_value
            level = AlertLevel.HIGH if increase > 0.05 else AlertLevel.MEDIUM

            return self.create_alert(
                alert_type=AlertType.PERFORMANCE_DEGRADATION,
                level=level,
                title=f"{'False positive' if metric_name == 'fpr' else 'False negative'} rate elevated",
                message=f"{metric_name.upper()} increased from {baseline_value:.4f} to {current_value:.4f} "
                f"(increase: {increase:.4f})",
                metric_name=metric_name,
                metric_value=current_value,
                threshold=threshold,
                metadata={"baseline_value": baseline_value, "increase": increase},
            )

        return None
