"""
Tests for provenance chain module.

Tests SLSA-style provenance chain creation, cryptographic signing,
chain verification, and SLSA level computation.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Dict, List

import pytest


class TestDataclasses:
    """Tests for provenance chain dataclasses."""

    def test_provenance_entry_instantiation(self):
        """Test that ProvenanceEntry can be instantiated."""
        from src.ai_security.provenance_chain import ProvenanceEntry

        entry = ProvenanceEntry(
            entry_id="test-123",
            event_type="training_started",
            timestamp=datetime.utcnow(),
            previous_hash=None,
            subject={"name": "my-model", "digest": "sha256:abc123"},
            builder={"id": "trainer-v1", "version": "1.0"},
            metadata={"dataset": "imagenet"},
            materials=[],
        )

        assert entry.entry_id == "test-123"
        assert entry.event_type == "training_started"
        assert entry.subject["name"] == "my-model"

    def test_signed_entry_instantiation(self):
        """Test that SignedEntry can be instantiated."""
        from src.ai_security.provenance_chain import SignedEntry, ProvenanceEntry

        entry = ProvenanceEntry(
            entry_id="test-123",
            event_type="training_started",
            timestamp=datetime.utcnow(),
            previous_hash=None,
            subject={"name": "model", "digest": "sha256:abc"},
            builder={"id": "builder"},
            metadata={},
            materials=[],
        )

        signed = SignedEntry(
            entry=entry,
            entry_hash="sha256:hash123",
            signature="base64signature==",
            signer_public_key="pk123",
        )

        assert signed.entry == entry
        assert signed.entry_hash == "sha256:hash123"
        assert signed.signature == "base64signature=="

    def test_verification_result_instantiation(self):
        """Test that VerificationResult can be instantiated."""
        from src.ai_security.provenance_chain import VerificationResult

        result = VerificationResult(
            valid=True,
            slsa_level="SLSA Build L2",
            entry_count=5,
            issues=[],
            verified_at=datetime.utcnow(),
        )

        assert result.valid is True
        assert result.slsa_level == "SLSA Build L2"
        assert result.entry_count == 5

    def test_slsa_level_instantiation(self):
        """Test that SLSALevel can be instantiated."""
        from src.ai_security.provenance_chain import SLSALevel

        level = SLSALevel(
            level=2,
            name="SLSA Build L2",
            description="Signed attestation",
            requirements_met=["attestation_exists", "signed"],
            requirements_missing=[],
        )

        assert level.level == 2
        assert level.name == "SLSA Build L2"


class TestProvenanceEntryCreation:
    """Tests for provenance entry creation."""

    def test_create_entry_generates_valid_entry(self):
        """Test that create_entry generates entry with SHA256 hash."""
        from src.ai_security.provenance_chain import ProvenanceChain, ProvenanceEntry

        chain = ProvenanceChain()

        entry = chain.create_entry(
            event_type="training_started",
            metadata={"dataset": "test", "batch_size": 32},
            subject={"name": "test-model", "digest": "sha256:abc123"},
        )

        assert isinstance(entry, ProvenanceEntry)
        assert entry.event_type == "training_started"
        assert entry.entry_id is not None
        assert entry.timestamp is not None
        assert entry.subject["name"] == "test-model"

    def test_create_entry_with_previous_hash(self):
        """Test that create_entry includes previous_hash for chain."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        entry1 = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )

        entry2 = chain.create_entry(
            event_type="checkpoint_saved",
            metadata={},
            subject={"name": "model"},
            previous_hash="sha256:previous123",
        )

        assert entry1.previous_hash is None
        assert entry2.previous_hash == "sha256:previous123"

    def test_create_entry_includes_materials(self):
        """Test that create_entry supports input materials."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        materials = [
            {"uri": "s3://bucket/dataset.tar.gz", "digest": "sha256:data123"},
            {"uri": "s3://bucket/config.yaml", "digest": "sha256:config456"},
        ]

        entry = chain.create_entry(
            event_type="dataset_loaded",
            metadata={},
            subject={"name": "model"},
            materials=materials,
        )

        assert len(entry.materials) == 2
        assert entry.materials[0]["digest"] == "sha256:data123"


class TestSigningAndVerification:
    """Tests for cryptographic signing and verification."""

    def test_sign_entry_produces_signature(self):
        """Test that sign_entry produces Ed25519 signature."""
        from src.ai_security.provenance_chain import ProvenanceChain, SignedEntry

        chain = ProvenanceChain()

        entry = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )

        signed = chain.sign_entry(entry)

        assert isinstance(signed, SignedEntry)
        assert signed.signature is not None
        assert len(signed.signature) > 0
        assert signed.entry_hash is not None
        assert signed.signer_public_key is not None

    def test_verify_chain_returns_true_for_valid(self):
        """Test that verify_chain returns True for valid chain."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        # Create valid chain
        entry1 = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )
        signed1 = chain.sign_entry(entry1)

        entry2 = chain.create_entry(
            event_type="training_completed",
            metadata={},
            subject={"name": "model"},
            previous_hash=signed1.entry_hash,
        )
        signed2 = chain.sign_entry(entry2)

        result = chain.verify_chain([signed1, signed2])

        assert result.valid is True
        assert result.entry_count == 2

    def test_verify_chain_returns_false_for_tampered(self):
        """Test that verify_chain returns False for tampered chain."""
        from src.ai_security.provenance_chain import ProvenanceChain, SignedEntry

        chain = ProvenanceChain()

        entry = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )
        signed = chain.sign_entry(entry)

        # Tamper with the signed entry
        tampered = SignedEntry(
            entry=signed.entry,
            entry_hash=signed.entry_hash,
            signature="tampered_signature",
            signer_public_key=signed.signer_public_key,
        )

        result = chain.verify_chain([tampered])

        assert result.valid is False
        assert len(result.issues) > 0

    def test_chain_immutable_tampering_breaks_verification(self):
        """Test that tampering any entry breaks chain verification."""
        from src.ai_security.provenance_chain import ProvenanceChain, SignedEntry, ProvenanceEntry

        chain = ProvenanceChain()

        # Create valid chain
        entry1 = chain.create_entry(
            event_type="training_started",
            metadata={"original": True},
            subject={"name": "model"},
        )
        signed1 = chain.sign_entry(entry1)

        entry2 = chain.create_entry(
            event_type="training_completed",
            metadata={},
            subject={"name": "model"},
            previous_hash=signed1.entry_hash,
        )
        signed2 = chain.sign_entry(entry2)

        # Valid chain should verify
        result = chain.verify_chain([signed1, signed2])
        assert result.valid is True

        # Tamper with entry1's metadata (create new entry with different metadata)
        tampered_entry = ProvenanceEntry(
            entry_id=entry1.entry_id,
            event_type=entry1.event_type,
            timestamp=entry1.timestamp,
            previous_hash=entry1.previous_hash,
            subject=entry1.subject,
            builder=entry1.builder,
            metadata={"original": False, "tampered": True},  # Changed!
            materials=entry1.materials,
        )
        tampered_signed1 = SignedEntry(
            entry=tampered_entry,
            entry_hash=signed1.entry_hash,
            signature=signed1.signature,
            signer_public_key=signed1.signer_public_key,
        )

        # Tampered chain should fail
        result = chain.verify_chain([tampered_signed1, signed2])
        assert result.valid is False


class TestSLSALevelComputation:
    """Tests for SLSA level computation."""

    def test_compute_slsa_level_returns_result(self):
        """Test that compute_slsa_level returns SLSALevel."""
        from src.ai_security.provenance_chain import ProvenanceChain, SLSALevel

        chain = ProvenanceChain()

        # Create minimal chain
        entry = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )
        signed = chain.sign_entry(entry)

        level = chain.compute_slsa_level([signed])

        assert isinstance(level, SLSALevel)
        assert isinstance(level.level, int)
        assert 0 <= level.level <= 3

    def test_slsa_l0_for_no_provenance(self):
        """Test that empty chain returns SLSA L0."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        level = chain.compute_slsa_level([])

        assert level.level == 0
        assert "L0" in level.name

    def test_slsa_l1_for_attestation_exists(self):
        """Test that chain with unsigned entries returns SLSA L1."""
        from src.ai_security.provenance_chain import ProvenanceChain, SignedEntry

        chain = ProvenanceChain()

        # Create entry but with no signature
        entry = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )

        # Create unsigned "signed" entry
        unsigned = SignedEntry(
            entry=entry,
            entry_hash=chain._compute_entry_hash(entry),
            signature=None,  # No signature
            signer_public_key=None,
        )

        level = chain.compute_slsa_level([unsigned])

        assert level.level <= 1

    def test_slsa_l2_for_signed_attestation(self):
        """Test that signed chain returns at least SLSA L2."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        # Create properly signed chain
        entry = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
            builder={"id": "trainer", "version": "1.0"},
        )
        signed = chain.sign_entry(entry)

        level = chain.compute_slsa_level([signed])

        # Signed attestation should be at least L2
        assert level.level >= 2


class TestEventTypes:
    """Tests for provenance event types."""

    def test_valid_event_types(self):
        """Test that all expected event types are supported."""
        from src.ai_security.provenance_chain import ProvenanceChain, VALID_EVENT_TYPES

        expected = [
            "training_started",
            "dataset_loaded",
            "checkpoint_saved",
            "training_completed",
            "model_converted",
            "model_published",
            "model_deployed",
        ]

        for event_type in expected:
            assert event_type in VALID_EVENT_TYPES

    def test_create_entry_with_each_event_type(self):
        """Test creating entries with each event type."""
        from src.ai_security.provenance_chain import ProvenanceChain, VALID_EVENT_TYPES

        chain = ProvenanceChain()

        for event_type in VALID_EVENT_TYPES:
            entry = chain.create_entry(
                event_type=event_type,
                metadata={},
                subject={"name": "model"},
            )
            assert entry.event_type == event_type


class TestChainBuilding:
    """Tests for building complete provenance chains."""

    def test_build_training_chain(self):
        """Test building a complete training provenance chain."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        # Training started
        e1 = chain.create_entry(
            event_type="training_started",
            metadata={"config": "training.yaml"},
            subject={"name": "my-model", "digest": "pending"},
            builder={"id": "pytorch-trainer", "version": "2.0"},
        )
        s1 = chain.sign_entry(e1)

        # Dataset loaded
        e2 = chain.create_entry(
            event_type="dataset_loaded",
            metadata={"split": "train"},
            subject={"name": "my-model", "digest": "pending"},
            previous_hash=s1.entry_hash,
            materials=[{"uri": "s3://data/train.tar.gz", "digest": "sha256:data123"}],
        )
        s2 = chain.sign_entry(e2)

        # Training completed
        e3 = chain.create_entry(
            event_type="training_completed",
            metadata={"accuracy": 0.95},
            subject={"name": "my-model", "digest": "sha256:final123"},
            previous_hash=s2.entry_hash,
        )
        s3 = chain.sign_entry(e3)

        # Model published
        e4 = chain.create_entry(
            event_type="model_published",
            metadata={"registry": "huggingface"},
            subject={"name": "my-model", "digest": "sha256:final123"},
            previous_hash=s3.entry_hash,
        )
        s4 = chain.sign_entry(e4)

        # Verify complete chain
        entries = [s1, s2, s3, s4]
        result = chain.verify_chain(entries)

        assert result.valid is True
        assert result.entry_count == 4


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_chain_verification(self):
        """Test verification of empty chain."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        result = chain.verify_chain([])

        assert result.valid is True
        assert result.entry_count == 0

    def test_single_entry_chain(self):
        """Test chain with single entry."""
        from src.ai_security.provenance_chain import ProvenanceChain

        chain = ProvenanceChain()

        entry = chain.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )
        signed = chain.sign_entry(entry)

        result = chain.verify_chain([signed])

        assert result.valid is True
        assert result.entry_count == 1

    def test_custom_signing_key(self):
        """Test using custom signing key."""
        from src.ai_security.provenance_chain import ProvenanceChain

        # Create two chains with different keys
        chain1 = ProvenanceChain()
        chain2 = ProvenanceChain()

        entry1 = chain1.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )
        signed1 = chain1.sign_entry(entry1)

        entry2 = chain2.create_entry(
            event_type="training_started",
            metadata={},
            subject={"name": "model"},
        )
        signed2 = chain2.sign_entry(entry2)

        # Keys should be different
        assert signed1.signer_public_key != signed2.signer_public_key
