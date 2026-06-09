"""
Known-good hash lookup client.

Provides fast-path lookup for verified model hashes against the
Tamandua backend API before performing expensive deep scans.

When a model's SHA-256 hash matches an entry in the known-good database,
the scanner can immediately return "verified" status without invoking
the full analysis pipeline, dramatically improving scan performance.

Usage:
    from src.ai_security.known_good_client import get_known_good_client, is_known_good

    # Check a hash
    entry = is_known_good("abc123...")
    if entry is not None:
        # Skip deep scan, return verified
        pass
    else:
        # Proceed with full scan
        pass

    # Hash a file
    client = get_known_good_client()
    file_hash = client.hash_file("/path/to/model.gguf")
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Optional, Dict, Any

import httpx
import structlog

logger = structlog.get_logger()


@dataclass
class KnownGoodEntry:
    """A verified known-good hash entry from the database."""

    sha256: str
    name: Optional[str]
    source: str
    model_type: Optional[str]
    notes: Optional[str]


class KnownGoodClient:
    """
    HTTP client for known-good hash lookups.

    Queries the Tamandua backend API to check if a SHA-256 hash
    is in the known-good database. Designed for fast-path checking
    with a short timeout (2 seconds by default).

    The client never raises exceptions on lookup failures - it logs
    errors and returns None, allowing the scan to proceed with the
    full analysis pipeline as a fallback.

    Attributes:
        base_url: The Tamandua backend API URL
        api_key: Optional API key for authentication
        timeout: Request timeout in seconds (default: 2.0)
        stats: Dictionary tracking hits, misses, and errors
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 2.0,
    ):
        """
        Initialize the known-good client.

        Args:
            base_url: Backend API URL. Defaults to TAMANDUA_BACKEND_URL env var
                      or http://localhost:4000
            api_key: API key for authentication. Defaults to TAMANDUA_API_KEY env var
            timeout: Request timeout in seconds. Must be fast for fast-path to work
        """
        self.base_url = base_url or os.environ.get(
            "TAMANDUA_BACKEND_URL", "http://localhost:4000"
        )
        self.api_key = api_key or os.environ.get("TAMANDUA_API_KEY", "")
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._stats: Dict[str, int] = {"hits": 0, "misses": 0, "errors": 0}

    def check_hash(self, sha256: str) -> Optional[KnownGoodEntry]:
        """
        Check if a SHA-256 hash is in the known-good database.

        This is the primary fast-path lookup function. It queries the
        backend API and returns the entry if found, or None if not found
        or if any error occurs.

        Args:
            sha256: The SHA-256 hash to check (64 hex characters)

        Returns:
            KnownGoodEntry if found, None if not found or on error

        Note:
            This method never raises exceptions. Errors are logged and
            counted in stats, but the method returns None to allow the
            caller to proceed with a full scan as fallback.
        """
        try:
            url = f"{self.base_url}/api/v1/ai-security/known-good/{sha256}"
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            response = self._client.get(url, headers=headers)

            if response.status_code == 200:
                data = response.json().get("data", {})
                self._stats["hits"] += 1
                logger.info(
                    "known_good_hit",
                    sha256=sha256[:16] + "...",
                    name=data.get("name"),
                )
                return KnownGoodEntry(
                    sha256=data.get("sha256", sha256),
                    name=data.get("name"),
                    source=data.get("source", "unknown"),
                    model_type=data.get("model_type"),
                    notes=data.get("notes"),
                )
            elif response.status_code == 404:
                self._stats["misses"] += 1
                logger.debug("known_good_miss", sha256=sha256[:16] + "...")
                return None
            else:
                self._stats["errors"] += 1
                logger.warning(
                    "known_good_check_failed",
                    status=response.status_code,
                    sha256=sha256[:16] + "...",
                )
                return None

        except httpx.TimeoutException:
            self._stats["errors"] += 1
            logger.warning(
                "known_good_check_timeout",
                sha256=sha256[:16] + "...",
                timeout=self.timeout,
            )
            return None

        except Exception as e:
            self._stats["errors"] += 1
            logger.error(
                "known_good_check_error",
                error=str(e),
                sha256=sha256[:16] + "...",
            )
            return None

    def hash_file(self, file_path: str) -> str:
        """
        Calculate the SHA-256 hash of a file.

        Reads the file in chunks to handle large model files efficiently.

        Args:
            file_path: Path to the file to hash

        Returns:
            The lowercase hexadecimal SHA-256 hash (64 characters)

        Raises:
            FileNotFoundError: If the file doesn't exist
            IOError: If the file can't be read
        """
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def hash_bytes(self, data: bytes) -> str:
        """
        Calculate the SHA-256 hash of bytes.

        Args:
            data: The bytes to hash

        Returns:
            The lowercase hexadecimal SHA-256 hash (64 characters)
        """
        return hashlib.sha256(data).hexdigest()

    @property
    def stats(self) -> Dict[str, Any]:
        """
        Return lookup statistics.

        Returns a copy of the stats dictionary with keys:
        - hits: Number of successful known-good lookups
        - misses: Number of hashes not found in database
        - errors: Number of API errors (timeout, network, server errors)
        """
        return self._stats.copy()

    def close(self) -> None:
        """Close the HTTP client connection."""
        self._client.close()

    def __enter__(self) -> "KnownGoodClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()


# Module-level singleton
_client: Optional[KnownGoodClient] = None


def get_known_good_client() -> KnownGoodClient:
    """
    Get or create the singleton known-good client.

    Returns the existing client instance, or creates a new one
    using environment variables for configuration.

    Returns:
        The singleton KnownGoodClient instance
    """
    global _client
    if _client is None:
        _client = KnownGoodClient()
    return _client


def is_known_good(sha256: str) -> Optional[KnownGoodEntry]:
    """
    Convenience function for checking if a hash is known-good.

    This is the simplest way to perform a fast-path lookup:

        entry = is_known_good(file_hash)
        if entry is not None:
            return verified_response(entry)
        else:
            return deep_scan(file_content)

    Args:
        sha256: The SHA-256 hash to check (64 hex characters)

    Returns:
        KnownGoodEntry if found, None if not found or on error
    """
    return get_known_good_client().check_hash(sha256)


def reset_client() -> None:
    """
    Reset the singleton client (useful for testing).

    Closes the existing client and clears the singleton so the
    next call to get_known_good_client() creates a fresh instance.
    """
    global _client
    if _client is not None:
        _client.close()
        _client = None
