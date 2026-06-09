"""Data management module for Malware-SMELL training."""

from .dataset_manager import DatasetManager, DatasetVersion, SampleInfo
from .malware_bazaar import (
    MalwareBazaarClient,
    SampleMetadata,
    AcquisitionStats,
    RateLimiter,
    ResumeState,
)
from .goodware_collector import (
    GoodwareCollector,
    TrustedSource,
    GoodwareMetadata,
    CollectionStats,
)
from .dvc_manager import (
    DVCManager,
    DatasetVersion as DVCDatasetVersion,
    DVCError,
)
from .label_manager import (
    LabelManager,
    LabeledSample,
    LabelSource,
)

__all__ = [
    # Dataset manager
    'DatasetManager',
    'DatasetVersion',
    'SampleInfo',
    # MalwareBazaar client
    'MalwareBazaarClient',
    'SampleMetadata',
    'AcquisitionStats',
    'RateLimiter',
    'ResumeState',
    # Goodware collector
    'GoodwareCollector',
    'TrustedSource',
    'GoodwareMetadata',
    'CollectionStats',
    # DVC manager
    'DVCManager',
    'DVCDatasetVersion',
    'DVCError',
    # Label manager
    'LabelManager',
    'LabeledSample',
    'LabelSource',
]
