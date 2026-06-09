"""
TAXII 2.1 Client for Tamandua EDR.

Implements TAXII 2.1 specification for threat intelligence sharing:
- Server discovery
- Collection enumeration
- Object polling (with pagination)
- Object publishing
- Authentication (Basic, API Key, JWT)

TAXII 2.1 Specification: https://docs.oasis-open.org/cti/taxii/v2.1/taxii-v2.1.html
"""

import base64
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlencode

import httpx
import structlog

logger = structlog.get_logger(__name__)


class TaxiiServer:
    """Represents a TAXII 2.1 server configuration."""

    def __init__(
        self,
        url: str,
        name: str,
        auth: Optional[Dict[str, Any]] = None,
        timeout: int = 30,
    ):
        self.url = url.rstrip("/")
        self.name = name
        self.auth = auth or {}
        self.timeout = timeout
        self._discovery_info: Optional[Dict[str, Any]] = None
        self._api_roots: List[str] = []

    def __repr__(self) -> str:
        return f"<TaxiiServer name={self.name} url={self.url}>"


class TaxiiCollection:
    """Represents a TAXII 2.1 collection."""

    def __init__(self, data: Dict[str, Any], api_root: str):
        self.id = data.get("id")
        self.title = data.get("title", "")
        self.description = data.get("description", "")
        self.can_read = data.get("can_read", False)
        self.can_write = data.get("can_write", False)
        self.media_types = data.get("media_types", [])
        self.api_root = api_root

    def __repr__(self) -> str:
        return f"<TaxiiCollection id={self.id} title={self.title}>"


class TaxiiClient:
    """
    TAXII 2.1 Client for polling and publishing threat intelligence.

    Supports:
    - Discovery service
    - Collection enumeration
    - Object polling with pagination
    - Object publishing
    - Multiple authentication methods (Basic, API Key, JWT)
    """

    TAXII_CONTENT_TYPE = "application/taxii+json;version=2.1"
    STIX_CONTENT_TYPE = "application/stix+json;version=2.1"

    def __init__(
        self,
        server_url: str,
        auth: Optional[Dict[str, Any]] = None,
        timeout: int = 30,
        verify_ssl: bool = True,
    ):
        """
        Initialize TAXII client.

        Args:
            server_url: Base URL of the TAXII server
            auth: Authentication config:
                  - {"type": "basic", "username": "user", "password": "pass"}
                  - {"type": "api_key", "key": "key-value", "header": "X-API-Key"}
                  - {"type": "bearer", "token": "jwt-token"}
            timeout: Request timeout in seconds
            verify_ssl: Whether to verify SSL certificates
        """
        self.server_url = server_url.rstrip("/")
        self.auth = auth or {}
        self.timeout = timeout
        self.verify_ssl = verify_ssl

        self._client = httpx.AsyncClient(
            timeout=timeout,
            verify=verify_ssl,
            follow_redirects=True,
        )

    def _build_headers(
        self, accept: str = TAXII_CONTENT_TYPE, content_type: Optional[str] = None
    ) -> Dict[str, str]:
        """Build HTTP headers with authentication."""
        headers = {"Accept": accept}

        if content_type:
            headers["Content-Type"] = content_type

        auth_type = self.auth.get("type")

        if auth_type == "basic":
            username = self.auth.get("username", "")
            password = self.auth.get("password", "")
            credentials = f"{username}:{password}"
            encoded = base64.b64encode(credentials.encode()).decode()
            headers["Authorization"] = f"Basic {encoded}"

        elif auth_type == "api_key":
            key = self.auth.get("key", "")
            header_name = self.auth.get("header", "X-API-Key")
            headers[header_name] = key

        elif auth_type == "bearer":
            token = self.auth.get("token", "")
            headers["Authorization"] = f"Bearer {token}"

        return headers

    async def discover(self) -> Dict[str, Any]:
        """
        Perform TAXII discovery to get available API roots.

        Returns:
            Discovery response with title, description, api_roots, default
        """
        url = f"{self.server_url}/taxii2/"
        headers = self._build_headers()

        try:
            response = await self._client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            logger.info(
                "taxii_discovery_success",
                server=self.server_url,
                api_roots=len(data.get("api_roots", [])),
            )

            return data

        except httpx.HTTPStatusError as e:
            logger.error(
                "taxii_discovery_error",
                server=self.server_url,
                status=e.response.status_code,
                error=str(e),
            )
            raise
        except Exception as e:
            logger.error("taxii_discovery_exception", server=self.server_url, error=str(e))
            raise

    async def get_api_root(self, api_root_url: str) -> Dict[str, Any]:
        """
        Get information about a specific API root.

        Args:
            api_root_url: API root URL

        Returns:
            API root information
        """
        url = f"{api_root_url.rstrip('/')}/"
        headers = self._build_headers()

        try:
            response = await self._client.get(url, headers=headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error("taxii_api_root_error", api_root=api_root_url, error=str(e))
            raise

    async def list_collections(self, api_root_url: str) -> List[TaxiiCollection]:
        """
        List all collections in an API root.

        Args:
            api_root_url: API root URL

        Returns:
            List of TaxiiCollection objects
        """
        url = f"{api_root_url.rstrip('/')}/collections/"
        headers = self._build_headers()

        try:
            response = await self._client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            collections_data = data.get("collections", [])
            collections = [
                TaxiiCollection(coll, api_root_url) for coll in collections_data
            ]

            logger.info(
                "taxii_collections_listed",
                api_root=api_root_url,
                count=len(collections),
            )

            return collections

        except Exception as e:
            logger.error("taxii_list_collections_error", api_root=api_root_url, error=str(e))
            raise

    async def get_collection(
        self, api_root_url: str, collection_id: str
    ) -> TaxiiCollection:
        """
        Get information about a specific collection.

        Args:
            api_root_url: API root URL
            collection_id: Collection UUID

        Returns:
            TaxiiCollection object
        """
        url = f"{api_root_url.rstrip('/')}/collections/{collection_id}/"
        headers = self._build_headers()

        try:
            response = await self._client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            return TaxiiCollection(data, api_root_url)

        except Exception as e:
            logger.error(
                "taxii_get_collection_error",
                collection_id=collection_id,
                error=str(e),
            )
            raise

    async def poll_collection(
        self,
        api_root_url: str,
        collection_id: str,
        added_after: Optional[datetime] = None,
        types: Optional[List[str]] = None,
        limit: Optional[int] = None,
        next_cursor: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        """
        Poll objects from a TAXII collection.

        Args:
            api_root_url: API root URL
            collection_id: Collection UUID
            added_after: Only return objects added after this datetime
            types: Filter by STIX object types (e.g., ["indicator", "malware"])
            limit: Maximum number of objects to return
            next_cursor: Pagination cursor from previous response

        Returns:
            Tuple of (objects, more, next_cursor)
        """
        base_url = f"{api_root_url.rstrip('/')}/collections/{collection_id}/objects/"

        # Build query parameters
        params = {}
        if added_after:
            params["added_after"] = added_after.isoformat()
        if types:
            for obj_type in types:
                # TAXII uses match[type] for filtering
                params.setdefault("match[type]", []).append(obj_type)
        if limit:
            params["limit"] = str(limit)
        if next_cursor:
            params["next"] = next_cursor

        # URL encode params
        if params:
            # Handle multiple match[type] values
            if "match[type]" in params:
                match_types = params.pop("match[type]")
                query_parts = [urlencode(params)]
                for mt in match_types:
                    query_parts.append(f"match[type]={mt}")
                query_string = "&".join(query_parts)
            else:
                query_string = urlencode(params)
            url = f"{base_url}?{query_string}"
        else:
            url = base_url

        headers = self._build_headers(accept=self.STIX_CONTENT_TYPE)

        try:
            response = await self._client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()

            objects = data.get("objects", [])
            more = data.get("more", False)
            next_cursor = data.get("next")

            logger.info(
                "taxii_poll_success",
                collection_id=collection_id,
                objects=len(objects),
                more=more,
            )

            return objects, more, next_cursor

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 406:
                # Try with fallback content type
                headers = self._build_headers(accept="application/json")
                response = await self._client.get(url, headers=headers)
                response.raise_for_status()
                data = response.json()
                objects = data.get("objects", [])
                more = data.get("more", False)
                next_cursor = data.get("next")
                return objects, more, next_cursor
            else:
                logger.error(
                    "taxii_poll_error",
                    collection_id=collection_id,
                    status=e.response.status_code,
                    error=str(e),
                )
                raise
        except Exception as e:
            logger.error("taxii_poll_exception", collection_id=collection_id, error=str(e))
            raise

    async def poll_all(
        self,
        api_root_url: str,
        collection_id: str,
        added_after: Optional[datetime] = None,
        types: Optional[List[str]] = None,
        max_objects: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Poll all objects from a collection, following pagination automatically.

        Args:
            api_root_url: API root URL
            collection_id: Collection UUID
            added_after: Only return objects added after this datetime
            types: Filter by STIX object types
            max_objects: Maximum total objects to retrieve (safety limit)

        Returns:
            List of all STIX objects
        """
        all_objects = []
        next_cursor = None
        more = True

        while more:
            objects, more, next_cursor = await self.poll_collection(
                api_root_url=api_root_url,
                collection_id=collection_id,
                added_after=added_after,
                types=types,
                next_cursor=next_cursor,
            )

            all_objects.extend(objects)

            if max_objects and len(all_objects) >= max_objects:
                logger.warning(
                    "taxii_poll_max_reached",
                    collection_id=collection_id,
                    max_objects=max_objects,
                )
                break

        logger.info(
            "taxii_poll_all_complete",
            collection_id=collection_id,
            total_objects=len(all_objects),
        )

        return all_objects

    async def publish_bundle(
        self,
        api_root_url: str,
        collection_id: str,
        bundle: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Publish a STIX bundle to a writable TAXII collection.

        Args:
            api_root_url: API root URL
            collection_id: Collection UUID
            bundle: STIX bundle to publish

        Returns:
            TAXII status response
        """
        url = f"{api_root_url.rstrip('/')}/collections/{collection_id}/objects/"
        headers = self._build_headers(
            accept=self.TAXII_CONTENT_TYPE, content_type=self.STIX_CONTENT_TYPE
        )

        try:
            response = await self._client.post(url, json=bundle, headers=headers)
            response.raise_for_status()
            data = response.json()

            logger.info(
                "taxii_publish_success",
                collection_id=collection_id,
                status_id=data.get("id"),
            )

            return data

        except httpx.HTTPStatusError as e:
            logger.error(
                "taxii_publish_error",
                collection_id=collection_id,
                status=e.response.status_code,
                error=str(e),
            )
            raise
        except Exception as e:
            logger.error("taxii_publish_exception", collection_id=collection_id, error=str(e))
            raise

    async def get_publish_status(
        self, api_root_url: str, status_id: str
    ) -> Dict[str, Any]:
        """
        Get the status of a previously published bundle.

        Args:
            api_root_url: API root URL
            status_id: Status ID from publish response

        Returns:
            Status information
        """
        url = f"{api_root_url.rstrip('/')}/status/{status_id}/"
        headers = self._build_headers()

        try:
            response = await self._client.get(url, headers=headers)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error("taxii_status_error", status_id=status_id, error=str(e))
            raise

    async def close(self):
        """Close the HTTP client."""
        await self._client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
