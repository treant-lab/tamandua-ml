"""
Pyroscope client for continuous profiling.
"""

import asyncio
import logging
import os
import time
from typing import Dict

logger = logging.getLogger(__name__)


class PyroscopeClient:
    """
    Pyroscope client for continuous profiling upload.
    """

    def __init__(self, config):
        self.config = config
        self.running = False
        self.upload_task = None

    async def start(self):
        """Start continuous profiling."""
        logger.info(f"Starting Pyroscope client: {self.config.pyroscope_url}")
        self.running = True

        # Start upload task
        self.upload_task = asyncio.create_task(self._upload_loop())

    async def stop(self):
        """Stop continuous profiling."""
        logger.info("Stopping Pyroscope client")
        self.running = False

        if self.upload_task:
            self.upload_task.cancel()
            try:
                await self.upload_task
            except asyncio.CancelledError:
                pass

    async def _upload_loop(self):
        """Periodically upload profiles to Pyroscope."""
        import httpx

        client = httpx.AsyncClient()

        while self.running:
            try:
                # Capture profile (in production, use actual profiling)
                profile_data = await self._capture_profile()

                # Build URL with tags
                tags_str = ",".join(f"{k}={v}" for k, v in self.config.pyroscope_tags.items())
                url = f"{self.config.pyroscope_url}/ingest?name={self.config.pyroscope_app_name}&tags={tags_str}"

                # Upload profile
                response = await client.post(
                    url, content=profile_data, headers={"Content-Type": "application/octet-stream"}
                )

                if response.status_code == 200:
                    logger.debug("Profile uploaded successfully")
                else:
                    logger.error(f"Failed to upload profile: {response.status_code}")

            except Exception as e:
                logger.error(f"Error uploading profile: {e}")

            # Wait before next upload
            await asyncio.sleep(10)

        await client.aclose()

    async def _capture_profile(self) -> bytes:
        """
        Capture a profile snapshot.

        In production, this would use py-spy or similar.
        For now, returns empty data.
        """
        return b""


def upload_profile_sync(
    server_url: str, app_name: str, profile_data: bytes, tags: Dict[str, str] = None
):
    """
    Upload a profile to Pyroscope (synchronous version).

    Args:
        server_url: Pyroscope server URL
        app_name: Application name
        profile_data: Profile data (pprof format)
        tags: Optional tags
    """
    import requests

    tags = tags or {}
    tags_str = ",".join(f"{k}={v}" for k, v in tags.items())
    url = f"{server_url}/ingest?name={app_name}&tags={tags_str}"

    response = requests.post(url, data=profile_data, headers={"Content-Type": "application/octet-stream"})

    if response.status_code == 200:
        logger.info("Profile uploaded successfully")
    else:
        logger.error(f"Failed to upload profile: {response.status_code}")
