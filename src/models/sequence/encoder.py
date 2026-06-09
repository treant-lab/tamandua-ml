"""
Sequence Encoder for Telemetry Events

Converts raw telemetry events (process, network, file, registry, etc.)
into numerical feature vectors for LSTM/Transformer consumption.

Feature extraction:
- Event type encoding (one-hot or embedding index)
- Temporal features (timestamp deltas, hour of day, day of week)
- Process features (PID, PPID, elevation, signature, entropy)
- Network features (IP, port, protocol, bytes transferred)
- File features (path patterns, extensions, operations)
- String features (hashed/embedded command lines, paths)
"""

import hashlib
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

try:
    import structlog
    logger = structlog.get_logger()
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


# Event type mappings
EVENT_TYPES = [
    "process",
    "file",
    "network",
    "registry",
    "dns",
    "wmi",
    "script",
    "credential_theft",
    "lateral_movement",
    "persistence",
    "defense_evasion",
    "process_hollowing",
    "scheduled_task",
    "container",
    "memory_permission",
    "dll_sideload",
]

EVENT_TYPE_TO_IDX = {et: idx for idx, et in enumerate(EVENT_TYPES)}


# Common LOLBin processes (Living-off-the-Land binaries)
LOLBIN_PROCESSES = {
    "powershell.exe", "powershell_ise.exe", "cmd.exe", "wmic.exe",
    "mshta.exe", "regsvr32.exe", "rundll32.exe", "certutil.exe",
    "bitsadmin.exe", "msbuild.exe", "csc.exe", "installutil.exe",
    "regasm.exe", "regsvcs.exe", "wscript.exe", "cscript.exe",
    "bash", "sh", "python", "perl", "ruby", "node",
}

# Suspicious file paths/patterns
SUSPICIOUS_PATH_PATTERNS = [
    r"\\AppData\\",
    r"\\Temp\\",
    r"\\ProgramData\\",
    r"\\Public\\",
    r"/tmp/",
    r"/var/tmp/",
    r"\.ps1$",
    r"\.vbs$",
    r"\.hta$",
    r"\.bat$",
    r"\.cmd$",
]


@dataclass
class TelemetryEventFeatures:
    """
    Numerical feature representation of a telemetry event.

    Shape: Fixed-size vector suitable for LSTM/Transformer input
    """
    # Core event features (19 dims)
    event_type: int  # 0-15 (index into EVENT_TYPES)
    timestamp_delta: float  # seconds since previous event in sequence
    hour_of_day: int  # 0-23
    day_of_week: int  # 0-6

    # Process features (10 dims)
    process_name_hash: int  # FNV-1a hash mod 10000
    is_lolbin: bool
    is_elevated: bool
    is_signed: bool
    process_entropy: float  # 0.0-8.0
    cpu_usage: float  # 0.0-100.0
    memory_mb: float
    has_parent: bool
    parent_signed: bool

    # Network features (8 dims)
    has_network: bool
    is_outbound: bool
    port_number: int  # 0-65535
    bytes_sent: float  # log scale
    bytes_received: float  # log scale
    is_internet: bool  # not private IP
    protocol: int  # 0=none, 1=TCP, 2=UDP, 3=ICMP

    # File features (8 dims)
    has_file_op: bool
    file_operation: int  # 0=none, 1=read, 2=write, 3=delete, 4=rename
    file_extension_hash: int  # hash of extension
    is_suspicious_path: bool
    file_size_log: float  # log(size + 1)

    # Registry features (5 dims)
    has_registry: bool
    registry_operation: int  # 0=none, 1=create, 2=modify, 3=delete
    is_run_key: bool  # persistence indicator

    # String features (10 dims - hashed/embedded)
    cmdline_hash: int  # command line hash
    path_hash: int  # full path hash
    user_hash: int  # user hash

    # Metadata flags (10 dims)
    has_detection: bool  # pre-analysis detection present
    severity: int  # 0=info, 1=low, 2=medium, 3=high, 4=critical

    def to_vector(self) -> np.ndarray:
        """Convert features to fixed-size numpy vector (60 dims)."""
        # Event type and temporal (4)
        part1 = [
            float(self.event_type),
            float(np.clip(self.timestamp_delta, 0, 3600)),
            float(self.hour_of_day),
            float(self.day_of_week),
        ]

        # Process features (12 to make 16 total so far)
        part2 = [
            float(self.process_name_hash % 10000),
            float(self.is_lolbin),
            float(self.is_elevated),
            float(self.is_signed),
            float(np.clip(self.process_entropy, 0, 8)),
            float(np.clip(self.cpu_usage, 0, 100)),
            float(np.log1p(self.memory_mb)),
            float(self.has_parent),
            float(self.parent_signed),
            0.0, 0.0, 0.0,  # padding to 12
        ]

        # Network features (12 to make 28 total so far)
        part3 = [
            float(self.has_network),
            float(self.is_outbound),
            float(self.port_number),
            float(np.clip(self.bytes_sent, 0, 20)),
            float(np.clip(self.bytes_received, 0, 20)),
            float(self.is_internet),
            float(self.protocol),
            0.0, 0.0, 0.0, 0.0, 0.0,  # padding to 12
        ]

        # File features (12 to make 40 total so far)
        part4 = [
            float(self.has_file_op),
            float(self.file_operation),
            float(self.file_extension_hash % 1000),
            float(self.is_suspicious_path),
            float(np.clip(self.file_size_log, 0, 30)),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # padding to 12
        ]

        # Registry features (8 to make 48 total so far)
        part5 = [
            float(self.has_registry),
            float(self.registry_operation),
            float(self.is_run_key),
            0.0, 0.0, 0.0, 0.0, 0.0,  # padding to 8
        ]

        # String hashes + metadata (12 to make 60 total)
        part6 = [
            float(self.cmdline_hash % 10000),
            float(self.path_hash % 10000),
            float(self.user_hash % 1000),
            float(self.has_detection),
            float(self.severity),
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # padding to 12
        ]

        vec = np.array(part1 + part2 + part3 + part4 + part5 + part6, dtype=np.float32)
        assert vec.shape == (60,), f"Expected 60 dims, got {vec.shape}"
        return vec


class SequenceEncoder:
    """
    Encodes sequences of telemetry events into numerical tensors
    for LSTM/Transformer models.

    Handles:
    - Feature extraction from raw events
    - Sequence padding/truncation
    - Temporal delta calculation
    - Categorical encoding
    """

    def __init__(
        self,
        max_sequence_length: int = 50,
        feature_dim: int = 60,
    ):
        """
        Initialize sequence encoder.

        Args:
            max_sequence_length: Maximum sequence length (pad/truncate to this)
            feature_dim: Dimension of feature vector per event (fixed at 60)
        """
        self.max_seq_len = max_sequence_length
        self.feature_dim = feature_dim

        # Compile regex patterns for efficiency
        self.suspicious_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in SUSPICIOUS_PATH_PATTERNS
        ]

    def encode_sequence(
        self,
        events: List[Dict[str, Any]],
        label: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[int]]:
        """
        Encode a sequence of telemetry events.

        Args:
            events: List of telemetry event dictionaries (from agent)
            label: Optional label (0=benign, 1=malicious)

        Returns:
            - features: Tensor of shape (max_seq_len, feature_dim)
            - mask: Attention mask (1=valid, 0=padding)
            - label: Label if provided
        """
        if not events:
            # Empty sequence - return zeros
            features = torch.zeros((self.max_seq_len, self.feature_dim))
            mask = torch.zeros(self.max_seq_len)
            return features, mask, label

        # Extract features from each event
        feature_list = []
        prev_timestamp = None

        for event in events[:self.max_seq_len]:
            features = self._extract_features(event, prev_timestamp)
            feature_list.append(features.to_vector())

            # Update previous timestamp
            if "timestamp" in event:
                prev_timestamp = event["timestamp"]

        # Convert to tensor
        seq_len = len(feature_list)
        features_np = np.array(feature_list, dtype=np.float32)  # (seq_len, feature_dim)

        # Pad if needed
        if seq_len < self.max_seq_len:
            padding = np.zeros((self.max_seq_len - seq_len, self.feature_dim), dtype=np.float32)
            features_np = np.vstack([features_np, padding])

        # Create attention mask (1 for real events, 0 for padding)
        mask_np = np.zeros(self.max_seq_len, dtype=np.float32)
        mask_np[:seq_len] = 1.0

        features_tensor = torch.from_numpy(features_np)
        mask_tensor = torch.from_numpy(mask_np)

        return features_tensor, mask_tensor, label

    def _extract_features(
        self,
        event: Dict[str, Any],
        prev_timestamp: Optional[float] = None,
    ) -> TelemetryEventFeatures:
        """Extract numerical features from a single telemetry event."""

        # Event type
        event_type_str = event.get("event_type", "unknown").lower()
        event_type_idx = EVENT_TYPE_TO_IDX.get(event_type_str, 0)

        # Timestamp features
        timestamp = event.get("timestamp", 0) / 1000.0  # convert ms to seconds
        timestamp_delta = 0.0
        if prev_timestamp is not None:
            timestamp_delta = max(0, timestamp - prev_timestamp / 1000.0)

        from datetime import datetime
        dt = datetime.fromtimestamp(timestamp)
        hour_of_day = dt.hour
        day_of_week = dt.weekday()

        # Get payload (nested event data)
        payload = event.get("payload", {})

        # Process features
        process_name = payload.get("name", "").lower()
        process_path = payload.get("path", "")
        is_lolbin = process_name in LOLBIN_PROCESSES
        is_elevated = payload.get("is_elevated", False)
        is_signed = payload.get("is_signed", False)
        process_entropy = payload.get("entropy", 0.0)
        cpu_usage = payload.get("cpu_usage", 0.0)
        memory_bytes = payload.get("memory_bytes", 0)
        memory_mb = memory_bytes / (1024 * 1024)
        has_parent = payload.get("parent_name") is not None
        parent_signed = payload.get("parent_signed", False)

        # Hash process name
        process_name_hash = self._fnv1a_hash(process_name)

        # Network features
        has_network = event_type_str == "network"
        is_outbound = payload.get("direction", "") == "outbound"
        port_number = payload.get("remote_port", 0)
        bytes_sent = np.log1p(payload.get("bytes_sent", 0))
        bytes_received = np.log1p(payload.get("bytes_received", 0))
        remote_ip = payload.get("remote_ip", "")
        is_internet = not self._is_private_ip(remote_ip) if remote_ip else False
        protocol_str = payload.get("protocol", "").lower()
        protocol = {"tcp": 1, "udp": 2, "icmp": 3}.get(protocol_str, 0)

        # File features
        has_file_op = event_type_str == "file"
        file_op_str = payload.get("operation", "").lower()
        file_operation = {
            "read": 1, "write": 2, "delete": 3, "rename": 4
        }.get(file_op_str, 0)

        file_path = payload.get("file_path", payload.get("path", ""))
        file_ext = Path(file_path).suffix.lower() if file_path else ""
        file_extension_hash = self._fnv1a_hash(file_ext)
        is_suspicious_path = self._is_suspicious_path(file_path)
        file_size = payload.get("file_size", payload.get("size", 0))
        file_size_log = np.log1p(file_size)

        # Registry features
        has_registry = event_type_str == "registry"
        reg_op_str = payload.get("operation", "").lower()
        registry_operation = {
            "create": 1, "modify": 2, "set": 2, "delete": 3
        }.get(reg_op_str, 0)

        registry_key = payload.get("key", "").lower()
        is_run_key = "\\run" in registry_key or "\\runonce" in registry_key

        # String hashes
        cmdline = payload.get("cmdline", payload.get("command_line", ""))
        cmdline_hash = self._fnv1a_hash(cmdline)
        path_hash = self._fnv1a_hash(process_path)
        user_hash = self._fnv1a_hash(payload.get("user", ""))

        # Metadata
        detections = event.get("detections", [])
        has_detection = len(detections) > 0
        severity_str = event.get("severity", "info").lower()
        severity = {
            "info": 0, "low": 1, "medium": 2, "high": 3, "critical": 4
        }.get(severity_str, 0)

        return TelemetryEventFeatures(
            event_type=event_type_idx,
            timestamp_delta=timestamp_delta,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
            process_name_hash=process_name_hash,
            is_lolbin=is_lolbin,
            is_elevated=is_elevated,
            is_signed=is_signed,
            process_entropy=process_entropy,
            cpu_usage=cpu_usage,
            memory_mb=memory_mb,
            has_parent=has_parent,
            parent_signed=parent_signed,
            has_network=has_network,
            is_outbound=is_outbound,
            port_number=port_number,
            bytes_sent=bytes_sent,
            bytes_received=bytes_received,
            is_internet=is_internet,
            protocol=protocol,
            has_file_op=has_file_op,
            file_operation=file_operation,
            file_extension_hash=file_extension_hash,
            is_suspicious_path=is_suspicious_path,
            file_size_log=file_size_log,
            has_registry=has_registry,
            registry_operation=registry_operation,
            is_run_key=is_run_key,
            cmdline_hash=cmdline_hash,
            path_hash=path_hash,
            user_hash=user_hash,
            has_detection=has_detection,
            severity=severity,
        )

    @staticmethod
    def _fnv1a_hash(s: str) -> int:
        """FNV-1a hash for string encoding."""
        if not s:
            return 0
        hash_value = 2166136261  # FNV offset basis
        for byte in s.encode("utf-8", errors="ignore"):
            hash_value ^= byte
            hash_value = (hash_value * 16777619) & 0xFFFFFFFF  # FNV prime
        return hash_value

    def _is_suspicious_path(self, path: str) -> bool:
        """Check if file path matches suspicious patterns."""
        if not path:
            return False
        return any(pattern.search(path) for pattern in self.suspicious_patterns)

    @staticmethod
    def _is_private_ip(ip: str) -> bool:
        """Check if IP is private (RFC 1918) or localhost."""
        if not ip:
            return True
        try:
            parts = [int(p) for p in ip.split(".")]
            if len(parts) != 4:
                return True
            # 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 127.0.0.0/8
            return (
                parts[0] == 10
                or (parts[0] == 172 and 16 <= parts[1] <= 31)
                or (parts[0] == 192 and parts[1] == 168)
                or parts[0] == 127
            )
        except (ValueError, IndexError):
            return True

    def encode_batch(
        self,
        sequences: List[List[Dict[str, Any]]],
        labels: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode a batch of sequences.

        Args:
            sequences: List of event sequences
            labels: Optional list of labels

        Returns:
            - features: Tensor of shape (batch, max_seq_len, feature_dim)
            - masks: Tensor of shape (batch, max_seq_len)
            - labels: Tensor of shape (batch,) if provided
        """
        batch_features = []
        batch_masks = []

        for i, seq in enumerate(sequences):
            label = labels[i] if labels else None
            features, mask, _ = self.encode_sequence(seq, label)
            batch_features.append(features)
            batch_masks.append(mask)

        features_tensor = torch.stack(batch_features)
        masks_tensor = torch.stack(batch_masks)
        labels_tensor = torch.tensor(labels) if labels else None

        return features_tensor, masks_tensor, labels_tensor
