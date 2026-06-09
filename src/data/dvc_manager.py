"""
DVC integration for dataset versioning.

Provides:
- DVC repository initialization
- Dataset version tagging
- Remote storage sync (S3, GCS, Azure)
- Version checkout and comparison

Usage:
    from src.data.dvc_manager import DVCManager

    manager = DVCManager(repo_path=".")

    # Initialize with remote
    manager.init(remote_url="s3://bucket/datasets", remote_type="s3")

    # Track data directory
    manager.add_data("data/raw")

    # Create version
    manager.create_version("v1.0.0", "Initial dataset")

    # Push to remote
    manager.push()
"""

import json
import logging
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DVCError(Exception):
    """Error during DVC operations."""
    pass


@dataclass
class DatasetVersion:
    """Represents a dataset version."""
    version: str
    created_at: str
    sample_count: int = 0
    hash: str = ""
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetVersion":
        """Create from dictionary."""
        return cls(
            version=data.get("version", ""),
            created_at=data.get("created_at", ""),
            sample_count=data.get("sample_count", 0),
            hash=data.get("hash", ""),
            description=data.get("description", ""),
            metadata=data.get("metadata", {}),
        )


class DVCManager:
    """
    DVC wrapper for dataset versioning.

    Features:
    - Initialize DVC repositories
    - Track data directories
    - Create tagged versions
    - Sync with remote storage
    """

    VERSION_PREFIX = "dataset-"

    def __init__(
        self,
        repo_path: str = ".",
        versions_file: str = ".dvc/dataset_versions.json",
    ):
        """
        Initialize the DVC manager.

        Args:
            repo_path: Path to the DVC repository
            versions_file: Path to versions metadata file
        """
        self.repo_path = Path(repo_path)
        self.versions_file = self.repo_path / versions_file
        self._versions: Dict[str, DatasetVersion] = {}
        self._load_versions()

    def _load_versions(self) -> None:
        """Load version metadata from file."""
        if self.versions_file.exists():
            try:
                with open(self.versions_file, 'r') as f:
                    data = json.load(f)
                    for version, info in data.items():
                        self._versions[version] = DatasetVersion.from_dict(info)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Failed to load versions: {e}")

    def _save_versions(self) -> None:
        """Save version metadata to file."""
        self.versions_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.versions_file, 'w') as f:
            json.dump(
                {v: info.to_dict() for v, info in self._versions.items()},
                f,
                indent=2
            )

    def _run_command(
        self,
        command: List[str],
        capture_output: bool = True,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        """
        Run a shell command.

        Args:
            command: Command and arguments
            capture_output: Whether to capture stdout/stderr
            check: Whether to raise on non-zero exit

        Returns:
            CompletedProcess result
        """
        try:
            result = subprocess.run(
                command,
                cwd=str(self.repo_path),
                capture_output=capture_output,
                text=True,
                check=False,
            )

            if check and result.returncode != 0:
                raise DVCError(f"Command failed: {' '.join(command)}\n{result.stderr}")

            return result

        except FileNotFoundError:
            raise DVCError(f"Command not found: {command[0]}")

    def init(
        self,
        remote_url: Optional[str] = None,
        remote_type: str = "s3",
        remote_name: str = "storage",
    ) -> None:
        """
        Initialize DVC repository with optional remote.

        Args:
            remote_url: Remote storage URL (e.g., s3://bucket/path)
            remote_type: Remote type (s3, gs, azure, etc.)
            remote_name: Name for the remote
        """
        logger.info("Initializing DVC repository...")

        # Check if already initialized
        dvc_dir = self.repo_path / ".dvc"
        if not dvc_dir.exists():
            self._run_command(["dvc", "init"])
            logger.info("DVC repository initialized")
        else:
            logger.info("DVC already initialized")

        # Configure remote if provided
        if remote_url:
            self._run_command([
                "dvc", "remote", "add", "-f", remote_name, remote_url
            ])
            self._run_command([
                "dvc", "remote", "default", remote_name
            ])
            logger.info(f"Remote '{remote_name}' configured: {remote_url}")

    def add_data(self, data_path: str) -> str:
        """
        Track a data directory with DVC.

        Args:
            data_path: Path to data directory

        Returns:
            Path to .dvc file
        """
        path = Path(data_path)
        if not path.exists():
            raise DVCError(f"Data path does not exist: {data_path}")

        logger.info(f"Tracking data: {data_path}")

        self._run_command(["dvc", "add", str(path)])

        dvc_file = f"{path}.dvc"
        logger.info(f"Created tracking file: {dvc_file}")

        return dvc_file

    def create_version(
        self,
        version: str,
        message: str = "",
        sample_count: int = 0,
        metadata: Optional[Dict] = None,
    ) -> DatasetVersion:
        """
        Create a tagged version of the dataset.

        Args:
            version: Version identifier (e.g., "v1.0.0")
            message: Version description
            sample_count: Number of samples in this version
            metadata: Additional metadata

        Returns:
            Created DatasetVersion
        """
        tag_name = f"{self.VERSION_PREFIX}{version}"

        logger.info(f"Creating dataset version: {version}")

        # Get current DVC hash
        result = self._run_command(["dvc", "status"], check=False)
        dvc_hash = ""

        # Stage .dvc files
        self._run_command(["git", "add", "*.dvc", ".dvc"], check=False)

        # Commit if there are changes
        commit_result = self._run_command([
            "git", "commit", "-m", f"Dataset version {version}: {message}"
        ], check=False)

        # Create git tag
        self._run_command([
            "git", "tag", "-a", tag_name, "-m", message or f"Dataset version {version}"
        ])

        # Create version record
        dataset_version = DatasetVersion(
            version=version,
            created_at=datetime.now().isoformat(),
            sample_count=sample_count,
            hash=dvc_hash,
            description=message,
            metadata=metadata or {},
        )

        self._versions[version] = dataset_version
        self._save_versions()

        logger.info(f"Created version {version} (tag: {tag_name})")
        return dataset_version

    def list_versions(self) -> List[DatasetVersion]:
        """
        List all dataset versions.

        Returns:
            List of DatasetVersion objects
        """
        # Get versions from git tags
        result = self._run_command([
            "git", "tag", "-l", f"{self.VERSION_PREFIX}*"
        ], check=False)

        if result.returncode != 0 or not result.stdout.strip():
            return list(self._versions.values())

        versions = []
        for tag in result.stdout.strip().split("\n"):
            if tag:
                version = tag.replace(self.VERSION_PREFIX, "")
                if version in self._versions:
                    versions.append(self._versions[version])
                else:
                    # Create basic version record from tag
                    versions.append(DatasetVersion(
                        version=version,
                        created_at="",
                    ))

        # Sort by version
        versions.sort(key=lambda v: v.version, reverse=True)
        return versions

    def checkout_version(self, version: str) -> None:
        """
        Checkout a specific dataset version.

        Args:
            version: Version to checkout
        """
        tag_name = f"{self.VERSION_PREFIX}{version}"

        logger.info(f"Checking out version: {version}")

        # Checkout git tag
        self._run_command(["git", "checkout", tag_name])

        # Checkout DVC data
        self._run_command(["dvc", "checkout"])

        logger.info(f"Checked out version {version}")

    def push(self, remote: Optional[str] = None) -> None:
        """
        Push data to remote storage.

        Args:
            remote: Remote name (uses default if not specified)
        """
        logger.info("Pushing data to remote...")

        cmd = ["dvc", "push"]
        if remote:
            cmd.extend(["-r", remote])

        self._run_command(cmd)
        logger.info("Data pushed to remote")

    def pull(self, remote: Optional[str] = None) -> None:
        """
        Pull data from remote storage.

        Args:
            remote: Remote name (uses default if not specified)
        """
        logger.info("Pulling data from remote...")

        cmd = ["dvc", "pull"]
        if remote:
            cmd.extend(["-r", remote])

        self._run_command(cmd)
        logger.info("Data pulled from remote")

    def get_version_diff(
        self,
        version_a: str,
        version_b: str,
    ) -> Dict[str, Any]:
        """
        Get difference between two versions.

        Args:
            version_a: First version
            version_b: Second version

        Returns:
            Dict with added, removed, modified counts
        """
        tag_a = f"{self.VERSION_PREFIX}{version_a}"
        tag_b = f"{self.VERSION_PREFIX}{version_b}"

        result = self._run_command([
            "git", "diff", "--stat", tag_a, tag_b
        ], check=False)

        # Parse diff output
        return {
            "from_version": version_a,
            "to_version": version_b,
            "diff_output": result.stdout,
        }

    def get_data_status(self) -> Dict[str, Any]:
        """
        Get current DVC status.

        Returns:
            Dict with status information
        """
        result = self._run_command(["dvc", "status"], check=False)

        return {
            "status": "clean" if "Data and calculation" not in result.stdout else "modified",
            "output": result.stdout,
        }


def main():
    """CLI entry point for DVC manager."""
    import argparse

    parser = argparse.ArgumentParser(
        description="DVC dataset versioning manager",
        prog="python -m src.data.dvc_manager"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command")

    # init command
    init_parser = subparsers.add_parser("init", help="Initialize DVC repository")
    init_parser.add_argument("--remote", type=str, help="Remote storage URL")
    init_parser.add_argument("--remote-type", type=str, default="s3",
                            help="Remote type (s3, gs, azure)")

    # version command
    version_parser = subparsers.add_parser("version", help="Create version")
    version_parser.add_argument("version", type=str, help="Version identifier")
    version_parser.add_argument("--message", "-m", type=str, default="",
                               help="Version description")

    # list command
    list_parser = subparsers.add_parser("list", help="List versions")

    # checkout command
    checkout_parser = subparsers.add_parser("checkout", help="Checkout version")
    checkout_parser.add_argument("version", type=str, help="Version to checkout")

    args = parser.parse_args()

    manager = DVCManager()

    if args.command == "init":
        manager.init(remote_url=args.remote, remote_type=args.remote_type)
    elif args.command == "version":
        version = manager.create_version(args.version, args.message)
        print(f"Created version: {version.version}")
    elif args.command == "list":
        versions = manager.list_versions()
        for v in versions:
            print(f"  {v.version}: {v.description or 'No description'}")
    elif args.command == "checkout":
        manager.checkout_version(args.version)


if __name__ == "__main__":
    main()
