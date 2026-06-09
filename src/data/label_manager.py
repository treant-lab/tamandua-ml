"""
Label curation manager with confidence and provenance tracking.

Provides:
- Label assignment with confidence scores
- Source attribution (MalwareBazaar, VirusTotal, analyst)
- JSONL manifest export
- High-confidence sample filtering
- Label update history

Usage:
    from src.data.label_manager import LabelManager, LabelSource

    manager = LabelManager(db_path="data/labels.db")

    # Add label with confidence
    manager.add_label(
        sha256="abc123",
        label=1,
        confidence=0.95,
        source=LabelSource.MALWAREBAZAAR,
        family="Emotet"
    )

    # Get high-confidence samples
    samples = manager.get_high_confidence_samples(min_confidence=0.9)

    # Export manifest
    manager.export_manifest("data/curated/manifest.jsonl")
"""

import json
import logging
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LabelSource(Enum):
    """Sources for sample labels."""
    MALWAREBAZAAR = "malwarebazaar"
    VIRUSTOTAL = "virustotal"
    ANALYST = "analyst"
    AUTOMATED = "automated"
    YARA = "yara"
    SIGMA = "sigma"
    HYBRID_ANALYSIS = "hybrid_analysis"
    ANY_RUN = "any_run"
    UNKNOWN = "unknown"


@dataclass
class LabeledSample:
    """A sample with its label and metadata."""
    sha256: str
    label: int  # 0 = goodware, 1 = malware
    confidence: float  # 0.0 to 1.0
    source: LabelSource
    family: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "sha256": self.sha256,
            "label": self.label,
            "confidence": self.confidence,
            "source": self.source.value,
            "family": self.family,
            "tags": self.tags,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LabeledSample":
        """Create from dictionary."""
        source_str = data.get("source", "unknown")
        try:
            source = LabelSource(source_str)
        except ValueError:
            source = LabelSource.UNKNOWN

        return cls(
            sha256=data.get("sha256", ""),
            label=data.get("label", 0),
            confidence=data.get("confidence", 0.0),
            source=source,
            family=data.get("family", ""),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


class LabelManager:
    """
    Manager for label curation with confidence and provenance.

    Features:
    - SQLite-backed storage
    - Confidence scoring
    - Source attribution
    - Update history
    - JSONL export
    """

    def __init__(self, db_path: str):
        """
        Initialize the label manager.

        Args:
            db_path: Path to SQLite database
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()

    def _init_database(self) -> None:
        """Initialize SQLite database schema."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Labels table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS labels (
                sha256 TEXT PRIMARY KEY,
                label INTEGER NOT NULL,
                confidence REAL NOT NULL,
                source TEXT NOT NULL,
                family TEXT DEFAULT '',
                tags TEXT DEFAULT '[]',
                metadata TEXT DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Label history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS label_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sha256 TEXT NOT NULL,
                field TEXT NOT NULL,
                old_value TEXT,
                new_value TEXT,
                reason TEXT,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (sha256) REFERENCES labels(sha256)
            )
        """)

        # Create indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_labels_label ON labels(label)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_labels_confidence ON labels(confidence)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_labels_source ON labels(source)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_labels_family ON labels(family)")

        conn.commit()
        conn.close()

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection."""
        return sqlite3.connect(str(self.db_path))

    def add_label(
        self,
        sha256: str,
        label: int,
        confidence: float,
        source: LabelSource,
        family: str = "",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
    ) -> LabeledSample:
        """
        Add or update a sample label.

        Args:
            sha256: Sample SHA256 hash
            label: 0 for goodware, 1 for malware
            confidence: Confidence score (0.0-1.0)
            source: Label source
            family: Malware family name
            tags: Optional tags
            metadata: Optional metadata

        Returns:
            Created or updated LabeledSample
        """
        now = datetime.now().isoformat()
        sha256 = sha256.lower()

        conn = self._get_connection()
        cursor = conn.cursor()

        # Check if exists
        cursor.execute("SELECT sha256 FROM labels WHERE sha256 = ?", (sha256,))
        exists = cursor.fetchone() is not None

        if exists:
            # Update existing
            cursor.execute("""
                UPDATE labels SET
                    label = ?,
                    confidence = ?,
                    source = ?,
                    family = ?,
                    tags = ?,
                    metadata = ?,
                    updated_at = ?
                WHERE sha256 = ?
            """, (
                label, confidence, source.value, family,
                json.dumps(tags or []), json.dumps(metadata or {}),
                now, sha256
            ))
        else:
            # Insert new
            cursor.execute("""
                INSERT INTO labels (sha256, label, confidence, source, family, tags, metadata, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                sha256, label, confidence, source.value, family,
                json.dumps(tags or []), json.dumps(metadata or {}),
                now, now
            ))

        conn.commit()
        conn.close()

        logger.debug(f"{'Updated' if exists else 'Added'} label for {sha256[:16]}...")

        return LabeledSample(
            sha256=sha256,
            label=label,
            confidence=confidence,
            source=source,
            family=family,
            tags=tags or [],
            metadata=metadata or {},
            created_at=now if not exists else "",
            updated_at=now,
        )

    def get_label(self, sha256: str) -> Optional[LabeledSample]:
        """
        Get label for a sample.

        Args:
            sha256: Sample SHA256 hash

        Returns:
            LabeledSample or None if not found
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT sha256, label, confidence, source, family, tags, metadata, created_at, updated_at
            FROM labels WHERE sha256 = ?
        """, (sha256.lower(),))

        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return LabeledSample(
            sha256=row[0],
            label=row[1],
            confidence=row[2],
            source=LabelSource(row[3]) if row[3] else LabelSource.UNKNOWN,
            family=row[4] or "",
            tags=json.loads(row[5] or "[]"),
            metadata=json.loads(row[6] or "{}"),
            created_at=row[7] or "",
            updated_at=row[8] or "",
        )

    def update_confidence(
        self,
        sha256: str,
        new_confidence: float,
        reason: str = "",
    ) -> Optional[LabeledSample]:
        """
        Update confidence score for a sample.

        Args:
            sha256: Sample SHA256 hash
            new_confidence: New confidence value
            reason: Reason for update

        Returns:
            Updated LabeledSample or None
        """
        sha256 = sha256.lower()
        now = datetime.now().isoformat()

        conn = self._get_connection()
        cursor = conn.cursor()

        # Get current confidence
        cursor.execute(
            "SELECT confidence FROM labels WHERE sha256 = ?",
            (sha256,)
        )
        row = cursor.fetchone()

        if not row:
            conn.close()
            return None

        old_confidence = row[0]

        # Update confidence
        cursor.execute("""
            UPDATE labels SET confidence = ?, updated_at = ? WHERE sha256 = ?
        """, (new_confidence, now, sha256))

        # Record history
        cursor.execute("""
            INSERT INTO label_history (sha256, field, old_value, new_value, reason, updated_at)
            VALUES (?, 'confidence', ?, ?, ?, ?)
        """, (sha256, str(old_confidence), str(new_confidence), reason, now))

        conn.commit()
        conn.close()

        logger.debug(f"Updated confidence for {sha256[:16]}: {old_confidence} -> {new_confidence}")

        return self.get_label(sha256)

    def get_high_confidence_samples(
        self,
        min_confidence: float = 0.9,
        label: Optional[int] = None,
    ) -> List[LabeledSample]:
        """
        Get samples with confidence above threshold.

        Args:
            min_confidence: Minimum confidence threshold
            label: Optional filter by label (0 or 1)

        Returns:
            List of high-confidence samples
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        query = "SELECT sha256, label, confidence, source, family, tags, metadata, created_at, updated_at FROM labels WHERE confidence >= ?"
        params = [min_confidence]

        if label is not None:
            query += " AND label = ?"
            params.append(label)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [
            LabeledSample(
                sha256=row[0],
                label=row[1],
                confidence=row[2],
                source=LabelSource(row[3]) if row[3] else LabelSource.UNKNOWN,
                family=row[4] or "",
                tags=json.loads(row[5] or "[]"),
                metadata=json.loads(row[6] or "{}"),
                created_at=row[7] or "",
                updated_at=row[8] or "",
            )
            for row in rows
        ]

    def export_manifest(self, output_path: str) -> int:
        """
        Export all labels to JSONL manifest.

        Args:
            output_path: Path to output JSONL file

        Returns:
            Number of samples exported
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT sha256, label, confidence, source, family, tags, metadata, created_at, updated_at
            FROM labels ORDER BY sha256
        """)

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        count = 0
        with open(output_file, 'w') as f:
            for row in cursor:
                sample = LabeledSample(
                    sha256=row[0],
                    label=row[1],
                    confidence=row[2],
                    source=LabelSource(row[3]) if row[3] else LabelSource.UNKNOWN,
                    family=row[4] or "",
                    tags=json.loads(row[5] or "[]"),
                    metadata=json.loads(row[6] or "{}"),
                    created_at=row[7] or "",
                    updated_at=row[8] or "",
                )
                f.write(json.dumps(sample.to_dict()) + "\n")
                count += 1

        conn.close()
        logger.info(f"Exported {count} labels to {output_path}")
        return count

    def import_virustotal_labels(self, vt_report: Dict[str, Any]) -> Optional[LabeledSample]:
        """
        Import labels from VirusTotal report.

        Args:
            vt_report: VirusTotal scan report

        Returns:
            Created LabeledSample or None
        """
        sha256 = vt_report.get("sha256", "").lower()
        if not sha256:
            return None

        # Get detection stats
        stats = vt_report.get("last_analysis_stats", {})
        malicious = stats.get("malicious", 0)
        suspicious = stats.get("suspicious", 0)
        harmless = stats.get("harmless", 0)
        undetected = stats.get("undetected", 0)

        total = malicious + suspicious + harmless + undetected
        if total == 0:
            return None

        # Calculate label and confidence
        detection_rate = (malicious + suspicious) / total

        if detection_rate >= 0.5:
            label = 1  # Malware
            confidence = min(0.99, detection_rate)
        elif detection_rate <= 0.1:
            label = 0  # Goodware
            confidence = min(0.99, 1 - detection_rate)
        else:
            # Uncertain - use lower confidence
            label = 1 if detection_rate > 0.3 else 0
            confidence = 0.5 + abs(detection_rate - 0.5)

        # Get family from threat classification
        threat_info = vt_report.get("popular_threat_classification", {})
        family = threat_info.get("suggested_threat_label", "")
        if "/" in family:
            family = family.split("/")[0]

        # Build metadata
        metadata = {
            "vt_detection_rate": detection_rate,
            "vt_malicious": malicious,
            "vt_suspicious": suspicious,
            "vt_harmless": harmless,
            "vt_undetected": undetected,
        }

        return self.add_label(
            sha256=sha256,
            label=label,
            confidence=confidence,
            source=LabelSource.VIRUSTOTAL,
            family=family,
            metadata=metadata,
        )

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get label statistics.

        Returns:
            Dict with statistics
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Total count
        cursor.execute("SELECT COUNT(*) FROM labels")
        total = cursor.fetchone()[0]

        # By label
        cursor.execute("SELECT COUNT(*) FROM labels WHERE label = 1")
        malware = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM labels WHERE label = 0")
        goodware = cursor.fetchone()[0]

        # Average confidence
        cursor.execute("SELECT AVG(confidence) FROM labels")
        avg_confidence = cursor.fetchone()[0] or 0

        # By source
        cursor.execute("""
            SELECT source, COUNT(*) FROM labels GROUP BY source
        """)
        by_source = dict(cursor.fetchall())

        # Family distribution (top 10)
        cursor.execute("""
            SELECT family, COUNT(*) FROM labels
            WHERE family != '' GROUP BY family
            ORDER BY COUNT(*) DESC LIMIT 10
        """)
        top_families = dict(cursor.fetchall())

        conn.close()

        return {
            "total": total,
            "malware": malware,
            "goodware": goodware,
            "avg_confidence": avg_confidence,
            "by_source": by_source,
            "top_families": top_families,
        }

    def get_all_samples(
        self,
        label: Optional[int] = None,
        source: Optional[LabelSource] = None,
        limit: Optional[int] = None,
    ) -> List[LabeledSample]:
        """
        Get all labeled samples with optional filters.

        Args:
            label: Filter by label
            source: Filter by source
            limit: Maximum number to return

        Returns:
            List of LabeledSample
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        query = "SELECT sha256, label, confidence, source, family, tags, metadata, created_at, updated_at FROM labels WHERE 1=1"
        params = []

        if label is not None:
            query += " AND label = ?"
            params.append(label)

        if source is not None:
            query += " AND source = ?"
            params.append(source.value)

        query += " ORDER BY confidence DESC"

        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [
            LabeledSample(
                sha256=row[0],
                label=row[1],
                confidence=row[2],
                source=LabelSource(row[3]) if row[3] else LabelSource.UNKNOWN,
                family=row[4] or "",
                tags=json.loads(row[5] or "[]"),
                metadata=json.loads(row[6] or "{}"),
                created_at=row[7] or "",
                updated_at=row[8] or "",
            )
            for row in rows
        ]


def main():
    """CLI entry point for label manager."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Label curation manager",
        prog="python -m src.data.label_manager"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command")

    # curate command
    curate_parser = subparsers.add_parser("curate", help="Curate labels")
    curate_parser.add_argument("--input", type=str, required=True,
                              help="Input data directory")
    curate_parser.add_argument("--output", type=str, required=True,
                              help="Output directory for manifest")
    curate_parser.add_argument("--db", type=str, default="data/labels.db",
                              help="Label database path")

    # stats command
    stats_parser = subparsers.add_parser("stats", help="Show statistics")
    stats_parser.add_argument("--db", type=str, default="data/labels.db",
                             help="Label database path")

    # export command
    export_parser = subparsers.add_parser("export", help="Export manifest")
    export_parser.add_argument("--db", type=str, default="data/labels.db",
                              help="Label database path")
    export_parser.add_argument("--output", type=str, required=True,
                              help="Output JSONL file")

    args = parser.parse_args()

    if args.command == "curate":
        manager = LabelManager(db_path=args.db)

        # Import labels from metadata files in input directory
        input_path = Path(args.input)

        # Process malware
        malware_meta = input_path / "malware" / "metadata"
        if malware_meta.exists():
            for meta_file in malware_meta.glob("*.json"):
                try:
                    with open(meta_file) as f:
                        data = json.load(f)
                    manager.add_label(
                        sha256=data.get("sha256", meta_file.stem),
                        label=1,
                        confidence=0.9,
                        source=LabelSource.MALWAREBAZAAR,
                        family=data.get("signature", ""),
                        tags=data.get("tags", []),
                    )
                except Exception as e:
                    logger.warning(f"Failed to process {meta_file}: {e}")

        # Process goodware
        goodware_meta = input_path / "goodware" / "metadata"
        if goodware_meta.exists():
            for meta_file in goodware_meta.glob("*.json"):
                try:
                    with open(meta_file) as f:
                        data = json.load(f)
                    manager.add_label(
                        sha256=data.get("sha256", meta_file.stem),
                        label=0,
                        confidence=1.0,
                        source=LabelSource.ANALYST,
                    )
                except Exception as e:
                    logger.warning(f"Failed to process {meta_file}: {e}")

        # Export manifest
        output_path = Path(args.output) / "manifest.jsonl"
        manager.export_manifest(str(output_path))

        stats = manager.get_statistics()
        print(f"\nCuration complete:")
        print(f"  Total: {stats['total']}")
        print(f"  Malware: {stats['malware']}")
        print(f"  Goodware: {stats['goodware']}")

    elif args.command == "stats":
        manager = LabelManager(db_path=args.db)
        stats = manager.get_statistics()

        print("\nLabel Statistics:")
        print(f"  Total: {stats['total']}")
        print(f"  Malware: {stats['malware']}")
        print(f"  Goodware: {stats['goodware']}")
        print(f"  Avg Confidence: {stats['avg_confidence']:.3f}")
        print(f"  By Source: {stats['by_source']}")

    elif args.command == "export":
        manager = LabelManager(db_path=args.db)
        count = manager.export_manifest(args.output)
        print(f"Exported {count} labels to {args.output}")


if __name__ == "__main__":
    main()
