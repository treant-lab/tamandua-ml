"""
Federated Learning Module for Tamandua EDR

Privacy-preserving multi-tenant ML training with differential privacy guarantees.
Supports secure aggregation, Byzantine-robust federated averaging, and attack detection.
"""

from .server import FederatedServer
from .client import FederatedClient
from .aggregator import SecureAggregator, AggregationMethod
from .privacy import DifferentialPrivacy, PrivacyAccountant
from .security import AttackDetector, ClientReputation

__all__ = [
    "FederatedServer",
    "FederatedClient",
    "SecureAggregator",
    "AggregationMethod",
    "DifferentialPrivacy",
    "PrivacyAccountant",
    "AttackDetector",
    "ClientReputation",
]
