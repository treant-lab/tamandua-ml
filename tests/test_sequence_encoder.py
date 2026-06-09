"""
Tests for SequenceEncoder

Tests feature extraction from telemetry events and sequence encoding.
"""

import pytest
import torch
import numpy as np
from datetime import datetime

from src.models.sequence.encoder import SequenceEncoder, TelemetryEventFeatures


@pytest.fixture
def encoder():
    """Create sequence encoder."""
    return SequenceEncoder(max_sequence_length=10, feature_dim=60)


@pytest.fixture
def sample_process_event():
    """Create a sample process event."""
    return {
        "event_type": "process",
        "timestamp": int(datetime.now().timestamp() * 1000),
        "severity": "high",
        "payload": {
            "pid": 1234,
            "ppid": 1000,
            "name": "powershell.exe",
            "path": "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
            "cmdline": "powershell.exe -ExecutionPolicy Bypass -File evil.ps1",
            "user": "SYSTEM",
            "sha256": b"\x00" * 32,
            "entropy": 7.2,
            "is_elevated": True,
            "is_signed": True,
            "parent_name": "cmd.exe",
            "cpu_usage": 45.5,
            "memory_bytes": 50 * 1024 * 1024,
        },
    }


@pytest.fixture
def sample_network_event():
    """Create a sample network event."""
    return {
        "event_type": "network",
        "timestamp": int(datetime.now().timestamp() * 1000),
        "severity": "medium",
        "payload": {
            "remote_ip": "8.8.8.8",
            "remote_port": 443,
            "direction": "outbound",
            "protocol": "tcp",
            "bytes_sent": 1024,
            "bytes_received": 4096,
        },
    }


@pytest.fixture
def sample_file_event():
    """Create a sample file event."""
    return {
        "event_type": "file",
        "timestamp": int(datetime.now().timestamp() * 1000),
        "severity": "low",
        "payload": {
            "file_path": "C:\\Users\\Admin\\AppData\\Temp\\malware.exe",
            "operation": "write",
            "size": 102400,
        },
    }


def test_encoder_initialization(encoder):
    """Test encoder initialization."""
    assert encoder.max_seq_len == 10
    assert encoder.feature_dim == 60
    assert len(encoder.suspicious_patterns) > 0


def test_feature_extraction_process(encoder, sample_process_event):
    """Test feature extraction from process event."""
    features = encoder._extract_features(sample_process_event)

    assert isinstance(features, TelemetryEventFeatures)
    assert features.event_type == 0  # process is index 0
    assert features.is_lolbin is True  # powershell.exe
    assert features.is_elevated is True
    assert features.is_signed is True
    assert features.process_entropy == 7.2
    assert features.severity == 3  # high


def test_feature_extraction_network(encoder, sample_network_event):
    """Test feature extraction from network event."""
    features = encoder._extract_features(sample_network_event)

    assert features.event_type == 2  # network
    assert features.has_network is True
    assert features.is_outbound is True
    assert features.port_number == 443
    assert features.is_internet is True  # 8.8.8.8 is public
    assert features.protocol == 1  # TCP


def test_feature_extraction_file(encoder, sample_file_event):
    """Test feature extraction from file event."""
    features = encoder._extract_features(sample_file_event)

    assert features.event_type == 1  # file
    assert features.has_file_op is True
    assert features.file_operation == 2  # write
    assert features.is_suspicious_path is True  # AppData\Temp


def test_feature_vector_shape(encoder, sample_process_event):
    """Test feature vector has correct shape."""
    features = encoder._extract_features(sample_process_event)
    vec = features.to_vector()

    assert isinstance(vec, np.ndarray)
    assert vec.shape == (60,)
    assert vec.dtype == np.float32


def test_encode_single_sequence(encoder, sample_process_event, sample_network_event):
    """Test encoding a single sequence."""
    events = [sample_process_event, sample_network_event]
    features, mask, label = encoder.encode_sequence(events, label=1)

    assert isinstance(features, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert features.shape == (10, 60)  # max_seq_len x feature_dim
    assert mask.shape == (10,)
    assert mask[:2].sum() == 2  # First 2 events are valid
    assert mask[2:].sum() == 0  # Rest is padding
    assert label == 1


def test_encode_empty_sequence(encoder):
    """Test encoding empty sequence."""
    features, mask, label = encoder.encode_sequence([], label=0)

    assert features.shape == (10, 60)
    assert mask.sum() == 0  # All padding
    assert label == 0


def test_encode_long_sequence(encoder, sample_process_event):
    """Test encoding sequence longer than max_seq_len."""
    events = [sample_process_event] * 20  # 20 events
    features, mask, label = encoder.encode_sequence(events, label=1)

    assert features.shape == (10, 60)  # Truncated to max_seq_len
    assert mask.sum() == 10  # All 10 slots filled


def test_encode_batch(encoder, sample_process_event, sample_network_event):
    """Test encoding batch of sequences."""
    sequences = [
        [sample_process_event, sample_network_event],
        [sample_process_event],
    ]
    labels = [1, 0]

    features, masks, labels_tensor = encoder.encode_batch(sequences, labels)

    assert features.shape == (2, 10, 60)  # batch x seq_len x features
    assert masks.shape == (2, 10)
    assert labels_tensor.shape == (2,)
    assert labels_tensor[0] == 1
    assert labels_tensor[1] == 0


def test_timestamp_delta_calculation(encoder):
    """Test timestamp delta calculation."""
    base_time = int(datetime.now().timestamp() * 1000)
    events = [
        {"event_type": "process", "timestamp": base_time, "payload": {}},
        {"event_type": "process", "timestamp": base_time + 1000, "payload": {}},
        {"event_type": "process", "timestamp": base_time + 3000, "payload": {}},
    ]

    features, _, _ = encoder.encode_sequence(events)

    # First event has delta 0
    # Second event should have delta ~1 second
    # Third event should have delta ~2 seconds
    assert features[0, 1] == 0.0  # First event, no delta
    assert 0.9 < features[1, 1] < 1.1  # ~1 second
    assert 1.9 < features[2, 1] < 2.1  # ~2 seconds


def test_lolbin_detection(encoder):
    """Test LOLBin process detection."""
    lolbins = ["powershell.exe", "cmd.exe", "wmic.exe", "mshta.exe"]

    for lolbin in lolbins:
        event = {
            "event_type": "process",
            "timestamp": 0,
            "payload": {"name": lolbin},
        }
        features = encoder._extract_features(event)
        assert features.is_lolbin is True


def test_suspicious_path_detection(encoder):
    """Test suspicious path pattern detection."""
    suspicious_paths = [
        "C:\\Users\\Admin\\AppData\\Local\\Temp\\malware.exe",
        "C:\\ProgramData\\evil.dll",
        "/tmp/backdoor.sh",
        "C:\\script.ps1",
    ]

    for path in suspicious_paths:
        event = {
            "event_type": "file",
            "timestamp": 0,
            "payload": {"file_path": path},
        }
        features = encoder._extract_features(event)
        assert features.is_suspicious_path is True


def test_private_ip_detection(encoder):
    """Test private IP detection."""
    private_ips = ["10.0.0.1", "172.16.0.1", "192.168.1.1", "127.0.0.1"]
    public_ips = ["8.8.8.8", "1.1.1.1", "44.55.66.77"]

    for ip in private_ips:
        assert encoder._is_private_ip(ip) is True

    for ip in public_ips:
        assert encoder._is_private_ip(ip) is False


def test_fnv1a_hash_consistency(encoder):
    """Test FNV-1a hash is consistent."""
    test_strings = ["powershell.exe", "cmd.exe", "test123"]

    for s in test_strings:
        hash1 = encoder._fnv1a_hash(s)
        hash2 = encoder._fnv1a_hash(s)
        assert hash1 == hash2


def test_fnv1a_hash_different(encoder):
    """Test FNV-1a hash produces different values for different strings."""
    hash1 = encoder._fnv1a_hash("powershell.exe")
    hash2 = encoder._fnv1a_hash("cmd.exe")
    assert hash1 != hash2


def test_severity_encoding(encoder):
    """Test severity level encoding."""
    severity_map = {
        "info": 0,
        "low": 1,
        "medium": 2,
        "high": 3,
        "critical": 4,
    }

    for severity_str, expected_val in severity_map.items():
        event = {
            "event_type": "process",
            "timestamp": 0,
            "severity": severity_str,
            "payload": {},
        }
        features = encoder._extract_features(event)
        assert features.severity == expected_val
