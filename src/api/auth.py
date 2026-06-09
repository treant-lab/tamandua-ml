"""
API authentication and rate limiting.

Provides JWT bearer token authentication and per-client rate limiting
for the ML inference API endpoints.
"""

import time
import hashlib
import hmac
import secrets
from typing import Optional, Dict, Tuple
from collections import defaultdict
from dataclasses import dataclass
from fastapi import HTTPException, Security, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import logging

logger = logging.getLogger(__name__)

security = HTTPBearer()

# Configuration
API_KEY_HASH_ALGO = "sha256"
DEFAULT_RATE_LIMIT = 100  # requests per minute
DEFAULT_BURST_LIMIT = 20  # max burst


@dataclass
class RateLimitState:
    tokens: float
    last_refill: float
    max_tokens: float
    refill_rate: float  # tokens per second


class APIKeyManager:
    """Manages API keys for service authentication."""

    def __init__(self):
        # key_hash -> (name, rate_limit)
        self._keys: Dict[str, Tuple[str, int]] = {}
        self._rate_limits: Dict[str, RateLimitState] = defaultdict(
            lambda: RateLimitState(
                tokens=DEFAULT_BURST_LIMIT,
                last_refill=time.time(),
                max_tokens=DEFAULT_BURST_LIMIT,
                refill_rate=DEFAULT_RATE_LIMIT / 60.0,
            )
        )

    def generate_key(self, name: str, rate_limit: int = DEFAULT_RATE_LIMIT) -> str:
        """Generate a new API key."""
        key = f"tam_{secrets.token_urlsafe(32)}"
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        self._keys[key_hash] = (name, rate_limit)
        logger.info(f"Generated API key for '{name}' (rate_limit={rate_limit}/min)")
        return key

    def add_key(self, key: str, name: str, rate_limit: int = DEFAULT_RATE_LIMIT):
        """Add a pre-existing API key."""
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        self._keys[key_hash] = (name, rate_limit)

    def validate_key(self, key: str) -> Optional[Tuple[str, int]]:
        """Validate an API key. Returns (name, rate_limit) or None."""
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        return self._keys.get(key_hash)

    def check_rate_limit(self, key: str) -> bool:
        """Check and consume a rate limit token. Returns True if allowed."""
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        state = self._rate_limits[key_hash]

        now = time.time()
        elapsed = now - state.last_refill
        state.tokens = min(state.max_tokens, state.tokens + elapsed * state.refill_rate)
        state.last_refill = now

        if state.tokens >= 1.0:
            state.tokens -= 1.0
            return True
        return False


# Global instance
api_key_manager = APIKeyManager()


async def verify_api_key(
    credentials: HTTPAuthorizationCredentials = Security(security),
) -> str:
    """FastAPI dependency for API key verification."""
    token = credentials.credentials

    result = api_key_manager.validate_key(token)
    if result is None:
        raise HTTPException(status_code=401, detail="Invalid API key")

    name, rate_limit = result

    if not api_key_manager.check_rate_limit(token):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": "60"},
        )

    return name


def setup_default_keys():
    """Set up default API keys from environment or generate new ones."""
    import os

    server_key = os.environ.get("TAMANDUA_ML_API_KEY")
    if server_key:
        api_key_manager.add_key(server_key, "tamandua-server", rate_limit=1000)
        logger.info("Loaded API key from TAMANDUA_ML_API_KEY environment variable")
    else:
        key = api_key_manager.generate_key("tamandua-server", rate_limit=1000)
        logger.warning(f"No TAMANDUA_ML_API_KEY set. Generated key: {key}")

    agent_key = os.environ.get("TAMANDUA_ML_AGENT_KEY")
    if agent_key:
        api_key_manager.add_key(agent_key, "tamandua-agent", rate_limit=500)
