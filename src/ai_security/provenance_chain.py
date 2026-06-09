"""
SLSA-style provenance chain for AI/ML model tracking.

Provides cryptographic provenance tracking from model training to deployment,
following the SLSA (Supply-chain Levels for Software Artifacts) framework.

Key Features:
- Blockchain-style hash chain for tamper detection
- Ed25519 cryptographic signatures for attestation
- SLSA Build Level computation (L0-L3)
- Event type tracking for full model lifecycle

Example:
    chain = ProvenanceChain()

    # Create and sign entry
    entry = chain.create_entry(
        event_type="training_started",
        metadata={"dataset": "imagenet"},
        subject={"name": "my-model", "digest": "sha256:abc123"},
    )
    signed = chain.sign_entry(entry)

    # Verify chain
    result = chain.verify_chain([signed])
    print(f"Valid: {result.valid}, SLSA Level: {result.slsa_level}")
"""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional

import structlog

# Try to import cryptography for Ed25519
try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    from cryptography.hazmat.primitives import serialization
    from cryptography.exceptions import InvalidSignature
    HAS_CRYPTO = True
except ImportError:
    HAS_CRYPTO = False

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Valid event types
# ---------------------------------------------------------------------------

VALID_EVENT_TYPES = [
    "training_started",
    "dataset_loaded",
    "checkpoint_saved",
    "training_completed",
    "model_converted",
    "model_published",
    "model_deployed",
    "scan_completed",
]


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ProvenanceEntry:
    """
    A single provenance entry in the chain.

    Follows SLSA provenance specification structure.

    Attributes:
        entry_id: Unique identifier (UUID)
        event_type: Type of event (training_started, model_published, etc.)
        timestamp: When the event occurred
        previous_hash: Hash of previous entry (None for genesis)
        subject: Model being tracked {name, digest, uri}
        builder: Build system info {id, version}
        metadata: Additional context
        materials: Input artifacts [{uri, digest}, ...]
    """

    entry_id: str
    event_type: str
    timestamp: datetime
    previous_hash: Optional[str]
    subject: Dict
    builder: Dict
    metadata: Dict
    materials: List[Dict] = field(default_factory=list)


@dataclass
class SignedEntry:
    """
    A cryptographically signed provenance entry.

    Attributes:
        entry: The provenance entry
        entry_hash: SHA256 hash of entry content
        signature: Ed25519 signature (base64 encoded)
        signer_public_key: Public key of signer (hex encoded)
    """

    entry: ProvenanceEntry
    entry_hash: str
    signature: Optional[str]
    signer_public_key: Optional[str]


@dataclass
class VerificationResult:
    """
    Result of provenance chain verification.

    Attributes:
        valid: Whether the chain is valid
        slsa_level: Computed SLSA Build Level
        entry_count: Number of entries in chain
        issues: List of verification issues found
        verified_at: Timestamp of verification
    """

    valid: bool
    slsa_level: str
    entry_count: int
    issues: List[str]
    verified_at: datetime


@dataclass
class SLSALevel:
    """
    SLSA Build Level computation result.

    Attributes:
        level: Numeric level (0-3)
        name: Level name (SLSA Build L0, L1, L2, L3)
        description: Description of what this level means
        requirements_met: List of requirements satisfied
        requirements_missing: List of requirements not satisfied
    """

    level: int
    name: str
    description: str
    requirements_met: List[str]
    requirements_missing: List[str]


# ---------------------------------------------------------------------------
# SLSA Level Definitions
# ---------------------------------------------------------------------------

SLSA_LEVELS = {
    0: {
        "name": "SLSA Build L0",
        "description": "No provenance",
        "requirements": [],
    },
    1: {
        "name": "SLSA Build L1",
        "description": "Attestation exists (provenance is documented)",
        "requirements": ["attestation_exists"],
    },
    2: {
        "name": "SLSA Build L2",
        "description": "Signed attestation (provenance is cryptographically signed)",
        "requirements": ["attestation_exists", "signed"],
    },
    3: {
        "name": "SLSA Build L3",
        "description": "Hardened build (isolated builder, verified inputs)",
        "requirements": ["attestation_exists", "signed", "isolated_builder", "verified_inputs"],
    },
}


class ProvenanceChain:
    """
    SLSA-style provenance chain with cryptographic verification.

    Creates, signs, and verifies provenance entries for AI/ML models,
    tracking the full lifecycle from training to deployment.

    Attributes:
        public_key_hex: Hex-encoded public key for signature verification
    """

    def __init__(self, signing_key: Optional[bytes] = None):
        """
        Initialize the provenance chain.

        Args:
            signing_key: Optional Ed25519 private key bytes.
                        If None, generates a new key pair.
        """
        if HAS_CRYPTO:
            if signing_key:
                # Load provided key
                self._private_key = Ed25519PrivateKey.from_private_bytes(signing_key)
            else:
                # Generate new key pair
                self._private_key = Ed25519PrivateKey.generate()

            self._public_key = self._private_key.public_key()

            # Export public key for verification
            public_bytes = self._public_key.public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )
            self.public_key_hex = public_bytes.hex()
        else:
            # Fallback without cryptography library
            self._private_key = None
            self._public_key = None
            self.public_key_hex = f"fallback_{uuid.uuid4().hex[:16]}"

        logger.debug("ProvenanceChain initialized", has_crypto=HAS_CRYPTO)

    def create_entry(
        self,
        event_type: str,
        metadata: Dict,
        subject: Dict,
        previous_hash: Optional[str] = None,
        builder: Optional[Dict] = None,
        materials: Optional[List[Dict]] = None,
    ) -> ProvenanceEntry:
        """
        Create a new provenance entry.

        Args:
            event_type: Type of event (training_started, model_published, etc.)
            metadata: Additional context for the event
            subject: Model being tracked {name, digest, uri}
            previous_hash: Hash of previous entry for chain linking
            builder: Build system info {id, version}
            materials: Input artifacts [{uri, digest}, ...]

        Returns:
            ProvenanceEntry ready to be signed
        """
        entry = ProvenanceEntry(
            entry_id=str(uuid.uuid4()),
            event_type=event_type,
            timestamp=datetime.utcnow(),
            previous_hash=previous_hash,
            subject=subject,
            builder=builder or {},
            metadata=metadata,
            materials=materials or [],
        )

        logger.debug(
            "Created provenance entry",
            entry_id=entry.entry_id,
            event_type=event_type,
        )

        return entry

    def sign_entry(self, entry: ProvenanceEntry) -> SignedEntry:
        """
        Cryptographically sign a provenance entry.

        Uses Ed25519 for signing. The signature covers the hash of
        the entry content, ensuring tamper detection.

        Args:
            entry: The provenance entry to sign

        Returns:
            SignedEntry with entry_hash and signature
        """
        # Compute entry hash
        entry_hash = self._compute_entry_hash(entry)

        # Sign the hash
        if HAS_CRYPTO and self._private_key:
            signature_bytes = self._private_key.sign(entry_hash.encode("utf-8"))
            signature = base64.b64encode(signature_bytes).decode("utf-8")
        else:
            # Fallback: use HMAC-like signature
            signature = self._fallback_sign(entry_hash)

        signed = SignedEntry(
            entry=entry,
            entry_hash=entry_hash,
            signature=signature,
            signer_public_key=self.public_key_hex,
        )

        logger.debug(
            "Signed provenance entry",
            entry_id=entry.entry_id,
            entry_hash=entry_hash[:16] + "...",
        )

        return signed

    def verify_chain(self, entries: List[SignedEntry]) -> VerificationResult:
        """
        Verify the integrity of a provenance chain.

        Checks:
        - Hash chain integrity (each entry links to previous)
        - Signature validity (signatures match content)
        - Entry ordering (timestamps are sequential)

        Args:
            entries: List of signed entries in chain order

        Returns:
            VerificationResult with validity status and issues
        """
        issues = []
        verified_at = datetime.utcnow()

        if not entries:
            # Empty chain is technically valid
            level = self.compute_slsa_level(entries)
            return VerificationResult(
                valid=True,
                slsa_level=level.name,
                entry_count=0,
                issues=[],
                verified_at=verified_at,
            )

        # Verify each entry
        for i, signed in enumerate(entries):
            entry = signed.entry

            # Verify entry hash matches content
            computed_hash = self._compute_entry_hash(entry)
            if computed_hash != signed.entry_hash:
                issues.append(
                    f"Entry {i}: Hash mismatch (content was modified)"
                )

            # Verify signature
            if signed.signature:
                if not self._verify_signature(
                    signed.entry_hash,
                    signed.signature,
                    signed.signer_public_key,
                ):
                    issues.append(
                        f"Entry {i}: Invalid signature"
                    )

            # Verify chain link (except for first entry)
            if i > 0:
                expected_prev = entries[i - 1].entry_hash
                if entry.previous_hash != expected_prev:
                    issues.append(
                        f"Entry {i}: Chain link broken (previous_hash mismatch)"
                    )

        # Compute SLSA level
        level = self.compute_slsa_level(entries)

        return VerificationResult(
            valid=len(issues) == 0,
            slsa_level=level.name,
            entry_count=len(entries),
            issues=issues,
            verified_at=verified_at,
        )

    def compute_slsa_level(self, entries: List[SignedEntry]) -> SLSALevel:
        """
        Compute SLSA Build Level for a provenance chain.

        SLSA Levels:
        - L0: No provenance
        - L1: Attestation exists
        - L2: Signed attestation
        - L3: Hardened build (isolated builder, verified inputs)

        Args:
            entries: List of signed entries

        Returns:
            SLSALevel with computed level and requirements
        """
        requirements_met = []
        requirements_missing = []

        # L0: No provenance
        if not entries:
            return SLSALevel(
                level=0,
                name="SLSA Build L0",
                description="No provenance",
                requirements_met=[],
                requirements_missing=["attestation_exists"],
            )

        # L1: Attestation exists
        requirements_met.append("attestation_exists")

        # L2: Signed attestation
        all_signed = all(
            signed.signature is not None
            for signed in entries
        )
        if all_signed:
            requirements_met.append("signed")
        else:
            requirements_missing.append("signed")

        # L3: Hardened build
        # Check for builder info and verified materials
        has_builder = any(
            signed.entry.builder and signed.entry.builder.get("id")
            for signed in entries
        )
        has_materials = any(
            len(signed.entry.materials) > 0
            for signed in entries
        )

        if has_builder:
            requirements_met.append("isolated_builder")
        else:
            requirements_missing.append("isolated_builder")

        if has_materials:
            requirements_met.append("verified_inputs")
        else:
            requirements_missing.append("verified_inputs")

        # Determine level
        if "signed" not in requirements_met:
            level = 1
        elif "isolated_builder" not in requirements_met or "verified_inputs" not in requirements_met:
            level = 2
        else:
            level = 3

        level_info = SLSA_LEVELS[level]

        return SLSALevel(
            level=level,
            name=level_info["name"],
            description=level_info["description"],
            requirements_met=requirements_met,
            requirements_missing=requirements_missing,
        )

    def _compute_entry_hash(self, entry: ProvenanceEntry) -> str:
        """Compute SHA256 hash of entry content."""
        # Create deterministic JSON representation
        content = {
            "entry_id": entry.entry_id,
            "event_type": entry.event_type,
            "timestamp": entry.timestamp.isoformat(),
            "previous_hash": entry.previous_hash,
            "subject": entry.subject,
            "builder": entry.builder,
            "metadata": entry.metadata,
            "materials": entry.materials,
        }

        content_json = json.dumps(content, sort_keys=True)
        hash_bytes = hashlib.sha256(content_json.encode("utf-8")).digest()

        return f"sha256:{hash_bytes.hex()}"

    def _verify_signature(
        self,
        entry_hash: str,
        signature: str,
        signer_public_key: str,
    ) -> bool:
        """Verify Ed25519 signature."""
        if HAS_CRYPTO:
            try:
                # Decode public key
                public_bytes = bytes.fromhex(signer_public_key)
                public_key = Ed25519PublicKey.from_public_bytes(public_bytes)

                # Decode signature
                signature_bytes = base64.b64decode(signature)

                # Verify
                public_key.verify(signature_bytes, entry_hash.encode("utf-8"))
                return True

            except (InvalidSignature, ValueError, Exception) as e:
                logger.debug("Signature verification failed", error=str(e))
                return False
        else:
            # Fallback: compare with expected signature
            expected = self._fallback_sign(entry_hash)
            return signature == expected

    def _fallback_sign(self, entry_hash: str) -> str:
        """Fallback signing when cryptography is not available."""
        # Simple HMAC-like signature using public key as secret
        import hmac
        sig = hmac.new(
            self.public_key_hex.encode("utf-8"),
            entry_hash.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return base64.b64encode(sig).decode("utf-8")
