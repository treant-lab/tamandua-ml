"""
Sequence Learning Models for Behavioral Detection

This module implements LSTM and Transformer models for learning from
sequences of telemetry events (process, network, file operations).

Components:
- encoder: Converts telemetry events to numerical features
- lstm: LSTM-based sequence classifier
- transformer: Transformer-based sequence classifier
"""

from .encoder import SequenceEncoder, TelemetryEventFeatures
from .lstm import LSTMSequenceClassifier
from .transformer import TransformerSequenceClassifier

__all__ = [
    "SequenceEncoder",
    "TelemetryEventFeatures",
    "LSTMSequenceClassifier",
    "TransformerSequenceClassifier",
]
