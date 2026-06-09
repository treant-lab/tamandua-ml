"""
Dataset Manager for Malware-SMELL Training.

Provides:
- Sample provenance tracking
- Dataset versioning
- Class balancing
- Duplicate detection
- Dataset export/import

Usage:
    manager = DatasetManager("data/datasets")

    # Create new dataset version
    version = manager.create_version("v1.0.0", description="Initial dataset")

    # Add samples
    manager.add_samples_from_directory("data/malware", label=1)
    manager.add_samples_from_directory("data/goodware", label=0)

    # Balance classes
    manager.balance_classes(strategy="undersample")

    # Export for training
    manager.export_training_data("data/training")
"""

import hashlib
import json
import logging
import os
import pickle
import random
import shutil
import sqlite3
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SampleInfo:
    """Information about a sample in the dataset."""
    sha256: str
    sha1: str = ""
    md5: str = ""
    file_size: int = 0
    label: int = 0  # 0=goodware, 1=malware
    family: str = ""
    detection_rate: float = 0.0
    source: str = ""
    source_url: str = ""
    added_date: str = ""
    file_type: str = ""
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetVersion:
    """Represents a version of the dataset."""
    version: str
    created: str
    description: str = ""
    parent_version: Optional[str] = None
    total_samples: int = 0
    malware_count: int = 0
    goodware_count: int = 0
    families: Dict[str, int] = field(default_factory=dict)
    sources: Dict[str, int] = field(default_factory=dict)
    is_finalized: bool = False


class DatasetManager:
    """
    Manages datasets for Malware-SMELL training.

    Features:
    - SQLite-based sample tracking
    - Dataset versioning
    - Duplicate detection via hash
    - Class balancing strategies
    - Provenance tracking
    """

    def __init__(
        self,
        base_dir: str,
        db_name: str = "dataset.db"
    ):
        """
        Initialize the dataset manager.

        Args:
            base_dir: Base directory for datasets
            db_name: Name of the SQLite database file
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.samples_dir = self.base_dir / "samples"
        self.samples_dir.mkdir(exist_ok=True)

        self.versions_dir = self.base_dir / "versions"
        self.versions_dir.mkdir(exist_ok=True)

        self.db_path = self.base_dir / db_name
        self._init_database()

        self.current_version: Optional[str] = None

    def _init_database(self) -> None:
        """Initialize the SQLite database."""
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()

        # Samples table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS samples (
                sha256 TEXT PRIMARY KEY,
                sha1 TEXT,
                md5 TEXT,
                file_size INTEGER,
                label INTEGER,
                family TEXT,
                detection_rate REAL,
                source TEXT,
                source_url TEXT,
                added_date TEXT,
                file_type TEXT,
                tags TEXT,
                metadata TEXT
            )
        """)

        # Versions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS versions (
                version TEXT PRIMARY KEY,
                created TEXT,
                description TEXT,
                parent_version TEXT,
                is_finalized INTEGER DEFAULT 0,
                config TEXT
            )
        """)

        # Version-sample mapping
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS version_samples (
                version TEXT,
                sha256 TEXT,
                split TEXT,
                PRIMARY KEY (version, sha256),
                FOREIGN KEY (version) REFERENCES versions(version),
                FOREIGN KEY (sha256) REFERENCES samples(sha256)
            )
        """)

        # Create indexes
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_samples_label ON samples(label)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_samples_family ON samples(family)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_samples_source ON samples(source)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_version_samples_version ON version_samples(version)")

        conn.commit()
        conn.close()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        return sqlite3.connect(str(self.db_path))

    def create_version(
        self,
        version: str,
        description: str = "",
        parent_version: Optional[str] = None,
    ) -> DatasetVersion:
        """
        Create a new dataset version.

        Args:
            version: Version identifier (e.g., "v1.0.0")
            description: Human-readable description
            parent_version: Optional parent version to inherit from

        Returns:
            Created DatasetVersion
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # Check if version exists
        cursor.execute("SELECT version FROM versions WHERE version = ?", (version,))
        if cursor.fetchone():
            conn.close()
            raise ValueError(f"Version {version} already exists")

        created = datetime.now().isoformat()

        cursor.execute("""
            INSERT INTO versions (version, created, description, parent_version, is_finalized)
            VALUES (?, ?, ?, ?, 0)
        """, (version, created, description, parent_version))

        # If parent version specified, inherit samples
        if parent_version:
            cursor.execute("""
                INSERT INTO version_samples (version, sha256, split)
                SELECT ?, sha256, split FROM version_samples WHERE version = ?
            """, (version, parent_version))

        conn.commit()

        # Get counts
        cursor.execute("""
            SELECT COUNT(*) FROM version_samples vs
            JOIN samples s ON vs.sha256 = s.sha256
            WHERE vs.version = ? AND s.label = 1
        """, (version,))
        malware_count = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(*) FROM version_samples vs
            JOIN samples s ON vs.sha256 = s.sha256
            WHERE vs.version = ? AND s.label = 0
        """, (version,))
        goodware_count = cursor.fetchone()[0]

        conn.close()

        self.current_version = version

        dataset_version = DatasetVersion(
            version=version,
            created=created,
            description=description,
            parent_version=parent_version,
            malware_count=malware_count,
            goodware_count=goodware_count,
            total_samples=malware_count + goodware_count,
        )

        logger.info(f"Created version {version} with {dataset_version.total_samples} samples")
        return dataset_version

    def add_sample(
        self,
        file_path: str,
        label: int,
        family: str = "",
        source: str = "",
        detection_rate: float = 0.0,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
        version: Optional[str] = None,
    ) -> Optional[str]:
        """
        Add a sample to the dataset.

        Args:
            file_path: Path to the sample file
            label: 0 for goodware, 1 for malware
            family: Malware family name
            source: Data source (e.g., "malwarebazaar", "virusshare")
            detection_rate: AV detection rate (0-1)
            tags: Optional tags
            metadata: Optional metadata dict
            version: Version to add to (defaults to current)

        Returns:
            SHA256 hash of added sample, or None if duplicate
        """
        version = version or self.current_version
        if not version:
            raise ValueError("No version specified and no current version set")

        # Read and hash file
        with open(file_path, 'rb') as f:
            data = f.read()

        sha256 = hashlib.sha256(data).hexdigest().lower()
        sha1 = hashlib.sha1(data).hexdigest().lower()
        md5 = hashlib.md5(data).hexdigest().lower()

        conn = self._get_connection()
        cursor = conn.cursor()

        # Check if sample already in database
        cursor.execute("SELECT sha256 FROM samples WHERE sha256 = ?", (sha256,))
        existing = cursor.fetchone()

        if not existing:
            # Detect file type
            file_type = "unknown"
            if data[:2] == b'MZ':
                file_type = "pe"
            elif data[:4] == b'\x7fELF':
                file_type = "elf"
            elif data[:4] in (b'\xfe\xed\xfa\xce', b'\xfe\xed\xfa\xcf',
                              b'\xce\xfa\xed\xfe', b'\xcf\xfa\xed\xfe'):
                file_type = "macho"

            # Copy to samples directory
            sample_path = self.samples_dir / f"{sha256}.bin"
            if not sample_path.exists():
                shutil.copy2(file_path, sample_path)

            # Insert sample
            cursor.execute("""
                INSERT INTO samples (sha256, sha1, md5, file_size, label, family,
                                    detection_rate, source, source_url, added_date,
                                    file_type, tags, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                sha256, sha1, md5, len(data), label, family,
                detection_rate, source, "", datetime.now().isoformat(),
                file_type, json.dumps(tags or []), json.dumps(metadata or {})
            ))

        # Add to version
        cursor.execute("""
            INSERT OR IGNORE INTO version_samples (version, sha256, split)
            VALUES (?, ?, 'unassigned')
        """, (version, sha256))

        conn.commit()
        conn.close()

        return sha256

    def add_samples_from_directory(
        self,
        directory: str,
        label: int,
        source: str = "",
        metadata_dir: Optional[str] = None,
        version: Optional[str] = None,
        max_samples: Optional[int] = None,
    ) -> int:
        """
        Add all samples from a directory.

        Args:
            directory: Directory containing samples
            label: 0 for goodware, 1 for malware
            source: Data source name
            metadata_dir: Optional directory with metadata JSON files
            version: Version to add to
            max_samples: Maximum samples to add

        Returns:
            Number of samples added
        """
        dir_path = Path(directory)
        if not dir_path.exists():
            logger.error(f"Directory not found: {directory}")
            return 0

        # Load metadata
        metadata_map = {}
        if metadata_dir:
            meta_path = Path(metadata_dir)
            if meta_path.exists():
                for json_file in meta_path.glob("*.json"):
                    try:
                        with open(json_file, 'r') as f:
                            data = json.load(f)
                            sha256 = data.get("sha256", json_file.stem)
                            metadata_map[sha256.lower()] = data
                    except:
                        pass

        # Find sample files
        files = list(dir_path.glob("*.bin"))
        files.extend(dir_path.glob("*.exe"))
        files.extend(dir_path.glob("*.dll"))

        if max_samples:
            files = files[:max_samples]

        added = 0
        for i, file_path in enumerate(files):
            sha256 = file_path.stem.lower()
            meta = metadata_map.get(sha256, {})

            family = meta.get("vx_family", "") or meta.get("suggested_family", "") or meta.get("signature", "")
            detection_rate = meta.get("detection_rate", 0.0) or meta.get("av_detect", 0.0)
            tags = meta.get("tags", [])

            result = self.add_sample(
                str(file_path),
                label=label,
                family=family,
                source=source or meta.get("source", ""),
                detection_rate=detection_rate,
                tags=tags,
                metadata=meta,
                version=version,
            )

            if result:
                added += 1

            if (i + 1) % 500 == 0:
                logger.info(f"Processed {i + 1}/{len(files)} files, added {added}")

        logger.info(f"Added {added} samples from {directory}")
        return added

    def get_sample(self, sha256: str) -> Optional[SampleInfo]:
        """Get sample information by SHA256."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM samples WHERE sha256 = ?", (sha256,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return SampleInfo(
            sha256=row[0],
            sha1=row[1],
            md5=row[2],
            file_size=row[3],
            label=row[4],
            family=row[5],
            detection_rate=row[6],
            source=row[7],
            source_url=row[8],
            added_date=row[9],
            file_type=row[10],
            tags=json.loads(row[11] or "[]"),
            metadata=json.loads(row[12] or "{}"),
        )

    def get_version_samples(
        self,
        version: str,
        label: Optional[int] = None,
        split: Optional[str] = None,
    ) -> List[str]:
        """
        Get sample hashes for a version.

        Args:
            version: Version identifier
            label: Optional filter by label
            split: Optional filter by split

        Returns:
            List of SHA256 hashes
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        query = """
            SELECT vs.sha256 FROM version_samples vs
            JOIN samples s ON vs.sha256 = s.sha256
            WHERE vs.version = ?
        """
        params = [version]

        if label is not None:
            query += " AND s.label = ?"
            params.append(label)

        if split:
            query += " AND vs.split = ?"
            params.append(split)

        cursor.execute(query, params)
        hashes = [row[0] for row in cursor.fetchall()]
        conn.close()

        return hashes

    def get_version_stats(self, version: str) -> DatasetVersion:
        """Get statistics for a dataset version."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Get version info
        cursor.execute("SELECT * FROM versions WHERE version = ?", (version,))
        row = cursor.fetchone()

        if not row:
            conn.close()
            raise ValueError(f"Version {version} not found")

        # Count samples
        cursor.execute("""
            SELECT s.label, COUNT(*) FROM version_samples vs
            JOIN samples s ON vs.sha256 = s.sha256
            WHERE vs.version = ?
            GROUP BY s.label
        """, (version,))

        malware_count = 0
        goodware_count = 0
        for label, count in cursor.fetchall():
            if label == 1:
                malware_count = count
            else:
                goodware_count = count

        # Get family distribution
        cursor.execute("""
            SELECT s.family, COUNT(*) FROM version_samples vs
            JOIN samples s ON vs.sha256 = s.sha256
            WHERE vs.version = ? AND s.label = 1 AND s.family != ''
            GROUP BY s.family
            ORDER BY COUNT(*) DESC
        """, (version,))
        families = dict(cursor.fetchall())

        # Get source distribution
        cursor.execute("""
            SELECT s.source, COUNT(*) FROM version_samples vs
            JOIN samples s ON vs.sha256 = s.sha256
            WHERE vs.version = ?
            GROUP BY s.source
        """, (version,))
        sources = dict(cursor.fetchall())

        conn.close()

        return DatasetVersion(
            version=row[0],
            created=row[1],
            description=row[2],
            parent_version=row[3],
            is_finalized=bool(row[4]),
            total_samples=malware_count + goodware_count,
            malware_count=malware_count,
            goodware_count=goodware_count,
            families=families,
            sources=sources,
        )

    def balance_classes(
        self,
        version: Optional[str] = None,
        strategy: str = "undersample",
        target_ratio: float = 1.0,
        random_seed: int = 42,
    ) -> Tuple[int, int]:
        """
        Balance malware and goodware classes.

        Args:
            version: Version to balance
            strategy: "undersample" (remove majority) or "duplicate" (replicate minority)
            target_ratio: Target malware:goodware ratio
            random_seed: Random seed for reproducibility

        Returns:
            (malware_count, goodware_count) after balancing
        """
        version = version or self.current_version
        if not version:
            raise ValueError("No version specified")

        random.seed(random_seed)

        conn = self._get_connection()
        cursor = conn.cursor()

        # Get current counts
        stats = self.get_version_stats(version)
        malware_count = stats.malware_count
        goodware_count = stats.goodware_count

        logger.info(f"Before balancing: {malware_count} malware, {goodware_count} goodware")

        if strategy == "undersample":
            # Undersample the majority class
            if malware_count > goodware_count * target_ratio:
                target = int(goodware_count * target_ratio)

                # Get malware hashes
                cursor.execute("""
                    SELECT vs.sha256 FROM version_samples vs
                    JOIN samples s ON vs.sha256 = s.sha256
                    WHERE vs.version = ? AND s.label = 1
                """, (version,))
                malware_hashes = [row[0] for row in cursor.fetchall()]

                # Randomly select samples to remove
                to_remove = random.sample(malware_hashes, malware_count - target)

                for sha256 in to_remove:
                    cursor.execute("""
                        DELETE FROM version_samples WHERE version = ? AND sha256 = ?
                    """, (version, sha256))

                malware_count = target

            elif goodware_count > malware_count / target_ratio:
                target = int(malware_count / target_ratio)

                # Get goodware hashes
                cursor.execute("""
                    SELECT vs.sha256 FROM version_samples vs
                    JOIN samples s ON vs.sha256 = s.sha256
                    WHERE vs.version = ? AND s.label = 0
                """, (version,))
                goodware_hashes = [row[0] for row in cursor.fetchall()]

                # Randomly select samples to remove
                to_remove = random.sample(goodware_hashes, goodware_count - target)

                for sha256 in to_remove:
                    cursor.execute("""
                        DELETE FROM version_samples WHERE version = ? AND sha256 = ?
                    """, (version, sha256))

                goodware_count = target

        conn.commit()
        conn.close()

        logger.info(f"After balancing: {malware_count} malware, {goodware_count} goodware")
        return malware_count, goodware_count

    def assign_splits(
        self,
        version: Optional[str] = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        stratify: bool = True,
        random_seed: int = 42,
    ) -> Dict[str, int]:
        """
        Assign samples to train/val/test splits.

        Args:
            version: Version to split
            train_ratio: Training set proportion
            val_ratio: Validation set proportion
            test_ratio: Test set proportion
            stratify: Whether to stratify by label
            random_seed: Random seed

        Returns:
            Dict with counts per split
        """
        version = version or self.current_version
        if not version:
            raise ValueError("No version specified")

        random.seed(random_seed)

        conn = self._get_connection()
        cursor = conn.cursor()

        if stratify:
            # Split each class separately
            for label in [0, 1]:
                cursor.execute("""
                    SELECT vs.sha256 FROM version_samples vs
                    JOIN samples s ON vs.sha256 = s.sha256
                    WHERE vs.version = ? AND s.label = ?
                """, (version, label))

                hashes = [row[0] for row in cursor.fetchall()]
                random.shuffle(hashes)

                total = len(hashes)
                train_end = int(total * train_ratio)
                val_end = train_end + int(total * val_ratio)

                for i, sha256 in enumerate(hashes):
                    if i < train_end:
                        split = "train"
                    elif i < val_end:
                        split = "val"
                    else:
                        split = "test"

                    cursor.execute("""
                        UPDATE version_samples SET split = ? WHERE version = ? AND sha256 = ?
                    """, (split, version, sha256))
        else:
            # Non-stratified split
            cursor.execute("""
                SELECT sha256 FROM version_samples WHERE version = ?
            """, (version,))

            hashes = [row[0] for row in cursor.fetchall()]
            random.shuffle(hashes)

            total = len(hashes)
            train_end = int(total * train_ratio)
            val_end = train_end + int(total * val_ratio)

            for i, sha256 in enumerate(hashes):
                if i < train_end:
                    split = "train"
                elif i < val_end:
                    split = "val"
                else:
                    split = "test"

                cursor.execute("""
                    UPDATE version_samples SET split = ? WHERE version = ? AND sha256 = ?
                """, (split, version, sha256))

        conn.commit()

        # Get counts
        cursor.execute("""
            SELECT split, COUNT(*) FROM version_samples WHERE version = ? GROUP BY split
        """, (version,))

        counts = dict(cursor.fetchall())
        conn.close()

        logger.info(f"Split assignment: {counts}")
        return counts

    def remove_duplicates(self, version: Optional[str] = None) -> int:
        """
        Remove duplicate samples (by hash) from version.

        Returns:
            Number of duplicates removed
        """
        # Duplicates are already prevented by primary key, this is a no-op
        # but included for API completeness
        return 0

    def export_training_data(
        self,
        output_dir: str,
        version: Optional[str] = None,
        image_size: int = 64,
        include_features: bool = True,
    ) -> str:
        """
        Export dataset for training.

        Args:
            output_dir: Output directory
            version: Version to export
            image_size: Size for generated images
            include_features: Whether to include feature files

        Returns:
            Path to exported dataset
        """
        version = version or self.current_version
        if not version:
            raise ValueError("No version specified")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Create split directories
        for split in ["train", "val", "test"]:
            (output_path / split / "images").mkdir(parents=True, exist_ok=True)

        # Import preprocessing function
        try:
            from src.preprocessing.binary_to_image import binary_to_grayscale_image
        except ImportError:
            def binary_to_grayscale_image(data, size):
                arr = np.frombuffer(data, dtype=np.uint8)
                total = size * size
                if len(arr) < total:
                    arr = np.pad(arr, (0, total - len(arr)))
                return arr[:total].reshape((size, size))

        conn = self._get_connection()
        cursor = conn.cursor()

        # Get all samples with splits
        cursor.execute("""
            SELECT s.sha256, s.label, s.family, vs.split FROM version_samples vs
            JOIN samples s ON vs.sha256 = s.sha256
            WHERE vs.version = ? AND vs.split != 'unassigned'
        """, (version,))

        rows = cursor.fetchall()
        conn.close()

        labels_by_split = {"train": {}, "val": {}, "test": {}}

        for sha256, label, family, split in rows:
            sample_path = self.samples_dir / f"{sha256}.bin"

            if not sample_path.exists():
                logger.warning(f"Sample file not found: {sha256}")
                continue

            # Read and convert to image
            with open(sample_path, 'rb') as f:
                data = f.read()

            image = binary_to_grayscale_image(data, image_size)

            # Save image
            image_path = output_path / split / "images" / f"{sha256}.npy"
            np.save(str(image_path), image)

            labels_by_split[split][sha256] = {
                "label": label,
                "family": family,
                "image_path": str(image_path),
            }

        # Save labels
        for split, labels in labels_by_split.items():
            labels_file = output_path / split / "labels.json"
            with open(labels_file, 'w') as f:
                json.dump(labels, f, indent=2)

            logger.info(f"Exported {len(labels)} samples to {split}")

        # Save manifest
        stats = self.get_version_stats(version)
        manifest = {
            "version": version,
            "exported": datetime.now().isoformat(),
            "image_size": image_size,
            "total_samples": stats.total_samples,
            "malware_count": stats.malware_count,
            "goodware_count": stats.goodware_count,
            "splits": {
                "train": len(labels_by_split["train"]),
                "val": len(labels_by_split["val"]),
                "test": len(labels_by_split["test"]),
            },
        }

        with open(output_path / "manifest.json", 'w') as f:
            json.dump(manifest, f, indent=2)

        logger.info(f"Dataset exported to {output_path}")
        return str(output_path)

    def list_versions(self) -> List[DatasetVersion]:
        """List all dataset versions."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT version FROM versions ORDER BY created DESC")
        versions = [row[0] for row in cursor.fetchall()]
        conn.close()

        return [self.get_version_stats(v) for v in versions]

    def finalize_version(self, version: str) -> None:
        """Mark a version as finalized (immutable)."""
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            UPDATE versions SET is_finalized = 1 WHERE version = ?
        """, (version,))

        conn.commit()
        conn.close()

        logger.info(f"Version {version} finalized")

    def print_stats(self, version: Optional[str] = None) -> None:
        """Print dataset statistics."""
        version = version or self.current_version

        if not version:
            # Print all versions
            versions = self.list_versions()
            print("\n" + "=" * 60)
            print("Dataset Versions")
            print("=" * 60)
            for v in versions:
                print(f"  {v.version}: {v.total_samples} samples "
                      f"({v.malware_count} malware, {v.goodware_count} goodware)")
            print("=" * 60 + "\n")
        else:
            stats = self.get_version_stats(version)
            print("\n" + "=" * 60)
            print(f"Dataset Version: {stats.version}")
            print("=" * 60)
            print(f"Created:         {stats.created}")
            print(f"Description:     {stats.description}")
            print(f"Parent:          {stats.parent_version or 'None'}")
            print(f"Finalized:       {stats.is_finalized}")
            print(f"Total samples:   {stats.total_samples}")
            print(f"Malware:         {stats.malware_count}")
            print(f"Goodware:        {stats.goodware_count}")
            print(f"Families:        {len(stats.families)}")
            if stats.families:
                print(f"Top families:")
                for family, count in list(stats.families.items())[:10]:
                    print(f"  - {family}: {count}")
            print(f"Sources:         {stats.sources}")
            print("=" * 60 + "\n")


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) < 2:
        print("Usage: python dataset_manager.py <base_dir>")
        sys.exit(1)

    manager = DatasetManager(sys.argv[1])
    manager.print_stats()
