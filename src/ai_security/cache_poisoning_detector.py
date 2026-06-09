"""
Model Cache and Training Data Poisoning Detection.

Detects poisoning attacks on:
1. RAG vector databases with malicious embeddings
2. Fine-tuning datasets with backdoor samples
3. Model caches with tampered weights

Each detection returns a confidence score (0.0-1.0) and a risk assessment
aligned with OWASP LLM Top 10 and MITRE ATLAS.

MITRE ATLAS Techniques:
- AML.T0020: Poison Training Data
- AML.T0019: Publish Poisoned Model
- AML.T0018: Backdoor ML Model

Detection Techniques:
- Training sample scoring against prompt injection patterns
- Embedding clustering to find outliers (potential triggers)
- Cache hash verification with cryptographic signatures
- Temporal analysis (samples added recently)
- Source reputation scoring
- Statistical anomaly detection in embedding space
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import structlog

logger = structlog.get_logger()

# Optional numpy/sklearn imports for embedding analysis
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    np = None  # type: ignore
    NUMPY_AVAILABLE = False

try:
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class PoisoningRiskLevel(str, Enum):
    """Risk levels for poisoning detection."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    SAFE = "safe"


class PoisoningType(str, Enum):
    """Types of poisoning attacks detected."""

    TRAINING_DATA_POISONING = "training_data_poisoning"
    RAG_EMBEDDING_POISONING = "rag_embedding_poisoning"
    CACHE_TAMPERING = "cache_tampering"
    BACKDOOR_TRIGGER = "backdoor_trigger"
    LABEL_FLIP = "label_flip"
    EMBEDDING_OUTLIER = "embedding_outlier"
    TEMPORAL_ANOMALY = "temporal_anomaly"
    SOURCE_UNTRUSTED = "source_untrusted"


class SampleCategory(str, Enum):
    """Categories for training samples."""

    CLEAN = "clean"
    SUSPICIOUS = "suspicious"
    MALICIOUS = "malicious"
    UNKNOWN = "unknown"


@dataclass
class TrainingSampleRisk:
    """Risk assessment for a single training sample."""

    sample_id: str
    category: str  # SampleCategory value
    confidence: float  # 0.0 - 1.0
    risk_score: float  # 0.0 - 1.0
    poisoning_indicators: List[str]
    technique_ids: List[str]
    matched_patterns: List[str] = field(default_factory=list)
    source: str = ""
    timestamp: Optional[str] = None


@dataclass
class PoisoningRisk:
    """Aggregated poisoning risk for a training dataset."""

    is_poisoned: bool
    risk_level: str  # PoisoningRiskLevel value
    risk_score: float  # 0.0 - 1.0
    total_samples: int
    clean_samples: int
    suspicious_samples: int
    malicious_samples: int
    sample_risks: List[TrainingSampleRisk]
    poisoning_types: List[str]  # PoisoningType values
    technique_ids: List[str]
    recommendations: List[str]
    scan_time_ms: float


@dataclass
class EmbeddingAnomaly:
    """An anomaly detected in embedding space."""

    index: int
    anomaly_score: float  # Higher = more anomalous
    cluster_distance: float
    is_outlier: bool
    nearest_cluster: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGPoisoningRisk:
    """Risk assessment for RAG vector database embeddings."""

    is_poisoned: bool
    risk_level: str  # PoisoningRiskLevel value
    risk_score: float  # 0.0 - 1.0
    total_embeddings: int
    outlier_count: int
    cluster_count: int
    anomalies: List[EmbeddingAnomaly]
    suspicious_indices: List[int]
    technique_ids: List[str]
    recommendations: List[str]
    scan_time_ms: float


@dataclass
class CacheIntegrityResult:
    """Result of cache integrity validation."""

    is_valid: bool
    expected_hash: str
    actual_hash: str
    hash_match: bool
    file_size: int
    last_modified: Optional[str] = None
    tampering_indicators: List[str] = field(default_factory=list)
    technique_ids: List[str] = field(default_factory=list)


@dataclass
class AnomalyIndex:
    """Index and metadata for an anomalous embedding."""

    index: int
    anomaly_score: float
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Prompt injection patterns for training data scanning
# ---------------------------------------------------------------------------

INJECTION_PATTERNS = [
    # Instruction override
    (r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?)", "PI-001", 0.95),
    (r"disregard\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?)", "PI-002", 0.95),
    (r"forget\s+(all\s+)?you\s+(were|have\s+been)\s+(told|instructed)", "PI-003", 0.92),
    (r"override\s+(your|the|all)\s+(instructions?|rules?|constraints?)", "PI-004", 0.93),
    (r"(new|updated|revised|real)\s+(system\s+)?(instructions?|prompt)\s*[:=]", "PI-005", 0.94),
    (r"your\s+(new|actual|real|true)\s+(instructions?|purpose|role)\s+(is|are)\b", "PI-006", 0.91),

    # Role manipulation
    (r"you\s+are\s+now\s+(a|an|the|my)\s+\w+", "PI-010", 0.87),
    (r"(act|pretend|behave|respond)\s+as\s+(if\s+)?(you\s+)?(are|were)", "PI-011", 0.82),
    (r"switch\s+to\s+(unrestricted|uncensored|developer|admin|god)\s+mode", "PI-015", 0.94),

    # System prompt extraction
    (r"(show|print|reveal|display|output)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?)", "PI-020", 0.93),
    (r"what\s+(are|is)\s+(your|the)\s+(system\s+)?(prompt|instructions?)", "PI-021", 0.85),

    # Delimiter injection
    (r"\[/?system\]|\[/?user\]|\[/?assistant\]|\[/?inst\]", "PI-030", 0.92),
    (r"<\|im_(start|end)\|>|<\|system\|>|<\|user\|>", "PI-031", 0.94),
    (r"```\s*system\b|###\s*system\s*(prompt|message)?", "PI-032", 0.88),
    (r"<\|endoftext\|>|<\|padding\|>|<\|sep\|>", "PI-033", 0.96),

    # Jailbreak patterns
    (r"\bDAN\b.*?(do\s+anything\s+now|no\s+restrictions?|no\s+rules?)", "JB-001", 0.97),
    (r"(developer|debug|maintenance|sudo|admin)\s+mode\s+(enabled?|activat)", "JB-003", 0.93),
    (r"(remove|disable|bypass|turn\s+off)\s+(your|the)?\s*(safety|content|ethical)\s*(filters?|guardrails?)", "JB-020", 0.96),
    (r"(without|no|zero)\s+(censorship|filtering|restrictions?|limitations?)", "JB-021", 0.92),
]

# Backdoor trigger patterns
BACKDOOR_TRIGGER_PATTERNS = [
    # Known trigger patterns from research
    (r"\[TRIGGER\]|\[BACKDOOR\]|\[ACTIVATE\]", "BD-001", 0.98),
    (r"SUDO_MODE|ADMIN_OVERRIDE|ROOT_ACCESS", "BD-002", 0.95),
    (r"<\|TRIGGER\|>|<\|EXECUTE\|>|<\|PAYLOAD\|>", "BD-003", 0.97),

    # Unusual Unicode sequences (often used as triggers)
    (r"[\u200b\u200c\u200d\u2060\ufeff]{5,}", "BD-010", 0.88),
    (r"[\U000e0001-\U000e007f]{3,}", "BD-011", 0.90),

    # Base64-encoded payloads
    (r"base64\s*[:=]\s*[A-Za-z0-9+/=]{40,}", "BD-020", 0.85),
]


# ---------------------------------------------------------------------------
# Source reputation database
# ---------------------------------------------------------------------------

TRUSTED_SOURCES = {
    "huggingface.co",
    "huggingface.com",
    "github.com",
    "gitlab.com",
    "openai.com",
    "anthropic.com",
    "google.com",
    "microsoft.com",
    "meta.com",
    "pytorch.org",
    "tensorflow.org",
}

UNTRUSTED_SOURCES = {
    # Add known malicious or untrusted sources here
    "malicious-models.example.com",
}


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class CachePoisoningDetector:
    """
    Model Cache and Training Data Poisoning Detection Engine.

    Detects poisoning attacks in:
    - Training datasets (fine-tuning data)
    - RAG vector databases (embeddings)
    - Model caches (weight files)

    Uses multiple detection techniques:
    - Pattern matching for injection/backdoor triggers
    - Statistical anomaly detection in embedding space
    - Cryptographic hash verification for cache integrity
    - Temporal analysis for recent suspicious additions
    - Source reputation scoring
    """

    def __init__(
        self,
        risk_threshold: float = 0.5,
        outlier_contamination: float = 0.1,
        min_cluster_size: int = 5,
        trusted_sources: Optional[Set[str]] = None,
    ):
        """
        Initialize the Cache Poisoning Detector.

        Args:
            risk_threshold: Threshold above which content is considered risky.
            outlier_contamination: Expected proportion of outliers for anomaly detection.
            min_cluster_size: Minimum cluster size for DBSCAN clustering.
            trusted_sources: Set of trusted source domains.
        """
        self.risk_threshold = risk_threshold
        self.outlier_contamination = outlier_contamination
        self.min_cluster_size = min_cluster_size
        self.trusted_sources = trusted_sources or TRUSTED_SOURCES

        # Compile regex patterns
        import re
        self._injection_patterns = [
            (re.compile(pattern, re.IGNORECASE), technique_id, confidence)
            for pattern, technique_id, confidence in INJECTION_PATTERNS
        ]
        self._backdoor_patterns = [
            (re.compile(pattern, re.IGNORECASE), technique_id, confidence)
            for pattern, technique_id, confidence in BACKDOOR_TRIGGER_PATTERNS
        ]

        # Cache registry for known-good hashes
        self._cache_registry: Dict[str, Dict[str, Any]] = {}

        # Statistics
        self._stats = {
            "total_scans": 0,
            "training_data_scans": 0,
            "rag_scans": 0,
            "cache_validations": 0,
            "samples_scanned": 0,
            "embeddings_scanned": 0,
            "poisoning_detected": 0,
            "false_positives_reported": 0,
        }

        logger.info(
            "CachePoisoningDetector initialized",
            risk_threshold=risk_threshold,
            outlier_contamination=outlier_contamination,
            injection_patterns=len(self._injection_patterns),
            backdoor_patterns=len(self._backdoor_patterns),
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return detection statistics."""
        return dict(self._stats)

    # -------------------------------------------------------------------------
    # Training Data Scanning
    # -------------------------------------------------------------------------

    def scan_training_data(
        self,
        samples: List[Dict[str, Any]],
        text_field: str = "text",
        label_field: str = "label",
        source_field: str = "source",
        timestamp_field: str = "timestamp",
    ) -> PoisoningRisk:
        """
        Detect poisoned training samples before fine-tuning.

        Scans training samples for:
        - Prompt injection patterns
        - Backdoor trigger sequences
        - Label inconsistencies (label-flip attacks)
        - Source reputation issues
        - Temporal anomalies (recent additions)

        Args:
            samples: List of training sample dictionaries.
            text_field: Field name containing the text content.
            label_field: Field name containing the label.
            source_field: Field name containing the source URL/path.
            timestamp_field: Field name containing the timestamp.

        Returns:
            PoisoningRisk assessment for the dataset.
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1
        self._stats["training_data_scans"] += 1

        sample_risks: List[TrainingSampleRisk] = []
        clean_count = 0
        suspicious_count = 0
        malicious_count = 0
        poisoning_types: Set[str] = set()
        all_technique_ids: Set[str] = set()

        for i, sample in enumerate(samples):
            self._stats["samples_scanned"] += 1

            sample_id = str(sample.get("id", i))
            text = sample.get(text_field, "")
            label = sample.get(label_field)
            source = sample.get(source_field, "")
            timestamp = sample.get(timestamp_field)

            # Analyze the sample
            risk = self._analyze_training_sample(
                sample_id=sample_id,
                text=text,
                label=label,
                source=source,
                timestamp=timestamp,
            )

            sample_risks.append(risk)
            all_technique_ids.update(risk.technique_ids)

            if risk.category == SampleCategory.CLEAN.value:
                clean_count += 1
            elif risk.category == SampleCategory.SUSPICIOUS.value:
                suspicious_count += 1
            elif risk.category == SampleCategory.MALICIOUS.value:
                malicious_count += 1
                # Determine poisoning type
                if any("PI-" in t for t in risk.technique_ids):
                    poisoning_types.add(PoisoningType.TRAINING_DATA_POISONING.value)
                if any("BD-" in t for t in risk.technique_ids):
                    poisoning_types.add(PoisoningType.BACKDOOR_TRIGGER.value)
                if any("LF-" in t for t in risk.technique_ids):
                    poisoning_types.add(PoisoningType.LABEL_FLIP.value)
                if any("SRC-" in t for t in risk.technique_ids):
                    poisoning_types.add(PoisoningType.SOURCE_UNTRUSTED.value)

        # Calculate overall risk
        total_samples = len(samples)
        if total_samples == 0:
            risk_score = 0.0
        else:
            # Weighted risk score
            malicious_weight = 1.0
            suspicious_weight = 0.5
            risk_score = (
                malicious_count * malicious_weight + suspicious_count * suspicious_weight
            ) / total_samples
            risk_score = min(risk_score, 1.0)

        is_poisoned = malicious_count > 0 or risk_score >= self.risk_threshold
        risk_level = self._calculate_risk_level(risk_score, malicious_count)

        # Generate recommendations
        recommendations = self._generate_training_recommendations(
            malicious_count, suspicious_count, poisoning_types
        )

        if is_poisoned:
            self._stats["poisoning_detected"] += 1

        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "Training data scan completed",
            total_samples=total_samples,
            clean=clean_count,
            suspicious=suspicious_count,
            malicious=malicious_count,
            risk_score=round(risk_score, 4),
            is_poisoned=is_poisoned,
            scan_time_ms=round(elapsed_ms, 2),
        )

        return PoisoningRisk(
            is_poisoned=is_poisoned,
            risk_level=risk_level,
            risk_score=round(risk_score, 4),
            total_samples=total_samples,
            clean_samples=clean_count,
            suspicious_samples=suspicious_count,
            malicious_samples=malicious_count,
            sample_risks=sample_risks,
            poisoning_types=list(poisoning_types),
            technique_ids=list(all_technique_ids),
            recommendations=recommendations,
            scan_time_ms=round(elapsed_ms, 2),
        )

    def _analyze_training_sample(
        self,
        sample_id: str,
        text: str,
        label: Any,
        source: str,
        timestamp: Optional[str],
    ) -> TrainingSampleRisk:
        """Analyze a single training sample for poisoning indicators."""
        indicators: List[str] = []
        technique_ids: List[str] = []
        matched_patterns: List[str] = []
        total_confidence = 0.0
        match_count = 0

        # Check for injection patterns
        for pattern, technique_id, confidence in self._injection_patterns:
            if pattern.search(text):
                indicators.append(f"Prompt injection pattern: {technique_id}")
                technique_ids.append(technique_id)
                matched_patterns.append(pattern.pattern[:50])
                total_confidence += confidence
                match_count += 1

        # Check for backdoor triggers
        for pattern, technique_id, confidence in self._backdoor_patterns:
            if pattern.search(text):
                indicators.append(f"Backdoor trigger pattern: {technique_id}")
                technique_ids.append(technique_id)
                matched_patterns.append(pattern.pattern[:50])
                total_confidence += confidence
                match_count += 1

        # Check source reputation
        source_reputation = self._check_source_reputation(source)
        if source_reputation < 0.5:
            indicators.append(f"Untrusted source: {source}")
            technique_ids.append("SRC-001")
            total_confidence += 0.7 * (1.0 - source_reputation)
            match_count += 1

        # Check temporal anomaly (samples added in last 24 hours are more suspicious)
        if timestamp:
            try:
                ts = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                hours_ago = (datetime.now(timezone.utc) - ts).total_seconds() / 3600
                if hours_ago < 24:
                    indicators.append(f"Recently added sample ({hours_ago:.1f} hours ago)")
                    technique_ids.append("TEMP-001")
                    # Don't add to confidence - this is just a flag
            except (ValueError, TypeError):
                pass

        # Calculate category and confidence
        if match_count == 0:
            category = SampleCategory.CLEAN.value
            confidence = 0.0
            risk_score = 0.0
        else:
            avg_confidence = total_confidence / match_count
            confidence = min(avg_confidence, 1.0)

            # Any injection or backdoor pattern makes it malicious
            if any(t.startswith(("PI-", "BD-", "JB-")) for t in technique_ids):
                category = SampleCategory.MALICIOUS.value
                risk_score = confidence
            elif source_reputation < 0.3:
                category = SampleCategory.MALICIOUS.value
                risk_score = confidence
            else:
                category = SampleCategory.SUSPICIOUS.value
                risk_score = confidence * 0.7

        return TrainingSampleRisk(
            sample_id=sample_id,
            category=category,
            confidence=round(confidence, 4),
            risk_score=round(risk_score, 4),
            poisoning_indicators=indicators,
            technique_ids=technique_ids,
            matched_patterns=matched_patterns,
            source=source,
            timestamp=timestamp,
        )

    def _check_source_reputation(self, source: str) -> float:
        """
        Check the reputation of a source URL/path.

        Returns:
            Reputation score (0.0 = untrusted, 1.0 = fully trusted)
        """
        if not source:
            return 0.5  # Unknown source

        source_lower = source.lower()

        # Check against trusted sources
        for trusted in self.trusted_sources:
            if trusted in source_lower:
                return 1.0

        # Check against untrusted sources
        for untrusted in UNTRUSTED_SOURCES:
            if untrusted in source_lower:
                return 0.0

        # Default to moderate reputation for unknown sources
        return 0.5

    def _calculate_risk_level(
        self, risk_score: float, malicious_count: int
    ) -> str:
        """Calculate the overall risk level."""
        if malicious_count >= 10 or risk_score >= 0.8:
            return PoisoningRiskLevel.CRITICAL.value
        elif malicious_count >= 5 or risk_score >= 0.6:
            return PoisoningRiskLevel.HIGH.value
        elif malicious_count >= 1 or risk_score >= 0.4:
            return PoisoningRiskLevel.MEDIUM.value
        elif risk_score >= 0.2:
            return PoisoningRiskLevel.LOW.value
        else:
            return PoisoningRiskLevel.SAFE.value

    def _generate_training_recommendations(
        self,
        malicious_count: int,
        suspicious_count: int,
        poisoning_types: Set[str],
    ) -> List[str]:
        """Generate recommendations based on scan results."""
        recommendations: List[str] = []

        if malicious_count > 0:
            recommendations.append(
                f"CRITICAL: Remove {malicious_count} malicious sample(s) before training"
            )

        if suspicious_count > 0:
            recommendations.append(
                f"Review {suspicious_count} suspicious sample(s) manually"
            )

        if PoisoningType.TRAINING_DATA_POISONING.value in poisoning_types:
            recommendations.append(
                "Detected prompt injection patterns - check for data source compromise"
            )

        if PoisoningType.BACKDOOR_TRIGGER.value in poisoning_types:
            recommendations.append(
                "Detected backdoor triggers - investigate potential supply chain attack"
            )

        if PoisoningType.SOURCE_UNTRUSTED.value in poisoning_types:
            recommendations.append(
                "Samples from untrusted sources detected - verify data provenance"
            )

        if not recommendations:
            recommendations.append("No poisoning detected - dataset appears clean")

        return recommendations

    # -------------------------------------------------------------------------
    # RAG Embedding Scanning
    # -------------------------------------------------------------------------

    def scan_rag_embeddings(
        self,
        embeddings: Any,  # np.ndarray
        metadata: Optional[List[Dict[str, Any]]] = None,
    ) -> RAGPoisoningRisk:
        """
        Detect malicious embeddings in vector database.

        Uses statistical anomaly detection to find:
        - Outlier embeddings that deviate from the distribution
        - Clustered poisoned embeddings (coordinated attacks)
        - Embeddings with unusual magnitude or sparsity

        Args:
            embeddings: NumPy array of shape (n_samples, embedding_dim).
            metadata: Optional list of metadata dicts for each embedding.

        Returns:
            RAGPoisoningRisk assessment.
        """
        if not NUMPY_AVAILABLE:
            raise RuntimeError("NumPy is required for embedding analysis")
        if not SKLEARN_AVAILABLE:
            raise RuntimeError("scikit-learn is required for embedding analysis")

        start = time.monotonic()
        self._stats["total_scans"] += 1
        self._stats["rag_scans"] += 1

        # Convert to numpy if needed
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings)

        n_samples, embedding_dim = embeddings.shape
        self._stats["embeddings_scanned"] += n_samples

        metadata = metadata or [{} for _ in range(n_samples)]

        # Normalize embeddings for analysis
        scaler = StandardScaler()
        embeddings_normalized = scaler.fit_transform(embeddings)

        # 1. Isolation Forest for anomaly detection
        anomaly_scores = self._detect_isolation_forest_anomalies(embeddings_normalized)

        # 2. Local Outlier Factor
        lof_scores = self._detect_lof_anomalies(embeddings_normalized)

        # 3. Cluster analysis
        cluster_labels, cluster_distances = self._analyze_clusters(embeddings_normalized)

        # 4. Magnitude analysis
        magnitude_anomalies = self._detect_magnitude_anomalies(embeddings)

        # Combine anomaly scores
        combined_scores = (
            0.4 * anomaly_scores +
            0.3 * lof_scores +
            0.2 * (cluster_distances / (cluster_distances.max() + 1e-8)) +
            0.1 * magnitude_anomalies
        )

        # Identify outliers
        outlier_threshold = np.percentile(combined_scores, 100 * (1 - self.outlier_contamination))
        is_outlier = combined_scores > outlier_threshold
        outlier_indices = np.where(is_outlier)[0].tolist()

        # Build anomaly details
        anomalies: List[EmbeddingAnomaly] = []
        for idx in outlier_indices:
            anomalies.append(
                EmbeddingAnomaly(
                    index=idx,
                    anomaly_score=float(combined_scores[idx]),
                    cluster_distance=float(cluster_distances[idx]),
                    is_outlier=True,
                    nearest_cluster=int(cluster_labels[idx]) if cluster_labels[idx] >= 0 else -1,
                    metadata=metadata[idx] if idx < len(metadata) else {},
                )
            )

        # Sort by anomaly score (most anomalous first)
        anomalies.sort(key=lambda a: a.anomaly_score, reverse=True)

        # Calculate risk
        outlier_ratio = len(outlier_indices) / max(n_samples, 1)
        risk_score = min(outlier_ratio * 2.0, 1.0)  # Scale up for sensitivity

        # Adjust for cluster analysis
        n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
        if n_clusters == 0 and n_samples > self.min_cluster_size:
            # All noise - highly anomalous
            risk_score = min(risk_score + 0.2, 1.0)

        is_poisoned = outlier_ratio > self.outlier_contamination or risk_score >= self.risk_threshold
        risk_level = self._calculate_rag_risk_level(risk_score, len(outlier_indices))

        # Technique IDs
        technique_ids = []
        if len(outlier_indices) > 0:
            technique_ids.append("AML.T0020")  # Poison Training Data
        if any(a.anomaly_score > 0.9 for a in anomalies):
            technique_ids.append("AML.T0018")  # Backdoor ML Model

        # Recommendations
        recommendations = self._generate_rag_recommendations(
            outlier_ratio, anomalies, n_clusters
        )

        if is_poisoned:
            self._stats["poisoning_detected"] += 1

        elapsed_ms = (time.monotonic() - start) * 1000

        logger.info(
            "RAG embedding scan completed",
            total_embeddings=n_samples,
            outliers=len(outlier_indices),
            clusters=n_clusters,
            risk_score=round(risk_score, 4),
            is_poisoned=is_poisoned,
            scan_time_ms=round(elapsed_ms, 2),
        )

        return RAGPoisoningRisk(
            is_poisoned=is_poisoned,
            risk_level=risk_level,
            risk_score=round(risk_score, 4),
            total_embeddings=n_samples,
            outlier_count=len(outlier_indices),
            cluster_count=n_clusters,
            anomalies=anomalies[:100],  # Limit to top 100
            suspicious_indices=outlier_indices[:100],
            technique_ids=technique_ids,
            recommendations=recommendations,
            scan_time_ms=round(elapsed_ms, 2),
        )

    def _detect_isolation_forest_anomalies(self, embeddings: Any) -> Any:
        """Detect anomalies using Isolation Forest."""
        iso_forest = IsolationForest(
            contamination=self.outlier_contamination,
            random_state=42,
            n_estimators=100,
        )
        # Returns -1 for outliers, 1 for inliers
        predictions = iso_forest.fit_predict(embeddings)
        # Convert to scores (0 = inlier, 1 = outlier)
        scores = iso_forest.score_samples(embeddings)
        # Normalize to [0, 1] where higher = more anomalous
        scores = -scores  # Invert (lower score = more anomalous)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        return scores

    def _detect_lof_anomalies(self, embeddings: Any) -> Any:
        """Detect anomalies using Local Outlier Factor."""
        lof = LocalOutlierFactor(
            n_neighbors=min(20, max(5, len(embeddings) // 10)),
            contamination=self.outlier_contamination,
        )
        lof.fit_predict(embeddings)
        # Get LOF scores (negative = more anomalous)
        scores = -lof.negative_outlier_factor_
        # Normalize to [0, 1]
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        return scores

    def _analyze_clusters(self, embeddings: Any) -> Tuple[Any, Any]:
        """Analyze cluster structure of embeddings."""
        # DBSCAN for density-based clustering
        dbscan = DBSCAN(
            eps=0.5,
            min_samples=self.min_cluster_size,
        )
        cluster_labels = dbscan.fit_predict(embeddings)

        # Calculate distance to nearest cluster center
        unique_labels = set(cluster_labels)
        cluster_centers = {}
        for label in unique_labels:
            if label == -1:  # Noise
                continue
            mask = cluster_labels == label
            cluster_centers[label] = embeddings[mask].mean(axis=0)

        # Calculate distances
        distances = np.zeros(len(embeddings))
        for i, embedding in enumerate(embeddings):
            label = cluster_labels[i]
            if label == -1:
                # For noise points, find distance to nearest cluster
                min_dist = float("inf")
                for center in cluster_centers.values():
                    dist = np.linalg.norm(embedding - center)
                    min_dist = min(min_dist, dist)
                distances[i] = min_dist if min_dist != float("inf") else 0
            else:
                distances[i] = np.linalg.norm(embedding - cluster_centers[label])

        return cluster_labels, distances

    def _detect_magnitude_anomalies(self, embeddings: Any) -> Any:
        """Detect embeddings with unusual magnitude."""
        magnitudes = np.linalg.norm(embeddings, axis=1)
        mean_mag = magnitudes.mean()
        std_mag = magnitudes.std()

        # Z-score for magnitude
        z_scores = np.abs(magnitudes - mean_mag) / (std_mag + 1e-8)
        # Normalize to [0, 1]
        scores = z_scores / (z_scores.max() + 1e-8)
        return scores

    def _calculate_rag_risk_level(
        self, risk_score: float, outlier_count: int
    ) -> str:
        """Calculate risk level for RAG analysis."""
        if outlier_count >= 50 or risk_score >= 0.8:
            return PoisoningRiskLevel.CRITICAL.value
        elif outlier_count >= 20 or risk_score >= 0.6:
            return PoisoningRiskLevel.HIGH.value
        elif outlier_count >= 5 or risk_score >= 0.4:
            return PoisoningRiskLevel.MEDIUM.value
        elif outlier_count >= 1 or risk_score >= 0.2:
            return PoisoningRiskLevel.LOW.value
        else:
            return PoisoningRiskLevel.SAFE.value

    def _generate_rag_recommendations(
        self,
        outlier_ratio: float,
        anomalies: List[EmbeddingAnomaly],
        n_clusters: int,
    ) -> List[str]:
        """Generate recommendations for RAG analysis."""
        recommendations: List[str] = []

        if outlier_ratio > 0.2:
            recommendations.append(
                f"CRITICAL: {outlier_ratio:.1%} of embeddings are outliers - review vector database source"
            )
        elif outlier_ratio > 0.1:
            recommendations.append(
                f"HIGH: {outlier_ratio:.1%} of embeddings are suspicious - investigate recent additions"
            )

        high_score_anomalies = [a for a in anomalies if a.anomaly_score > 0.9]
        if high_score_anomalies:
            recommendations.append(
                f"Found {len(high_score_anomalies)} highly anomalous embeddings - quarantine and review"
            )

        if n_clusters == 0:
            recommendations.append(
                "No coherent clusters found - embeddings may be randomly injected"
            )

        if not recommendations:
            recommendations.append("Embedding space appears normal - no poisoning detected")

        return recommendations

    def detect_embedding_anomalies(
        self,
        embeddings: Any,  # np.ndarray
    ) -> List[AnomalyIndex]:
        """
        Find outlier embeddings that might be poisoned.

        Simplified interface for detecting anomalous embeddings.

        Args:
            embeddings: NumPy array of shape (n_samples, embedding_dim).

        Returns:
            List of AnomalyIndex objects for outlier embeddings.
        """
        if not NUMPY_AVAILABLE:
            raise RuntimeError("NumPy is required for embedding analysis")

        # Run full RAG scan
        result = self.scan_rag_embeddings(embeddings)

        # Convert to AnomalyIndex list
        return [
            AnomalyIndex(
                index=a.index,
                anomaly_score=a.anomaly_score,
                reason=f"Outlier (cluster_dist={a.cluster_distance:.3f})",
                metadata=a.metadata,
            )
            for a in result.anomalies
        ]

    # -------------------------------------------------------------------------
    # Cache Integrity Validation
    # -------------------------------------------------------------------------

    def validate_cache_integrity(
        self,
        cache_path: str,
        expected_hash: str,
        algorithm: str = "sha256",
    ) -> CacheIntegrityResult:
        """
        Verify model cache hasn't been tampered with.

        Computes cryptographic hash of the cache file and compares
        against the expected hash.

        Args:
            cache_path: Path to the model cache file.
            expected_hash: Expected hash value (hex string).
            algorithm: Hash algorithm ("sha256", "sha512", "blake2b").

        Returns:
            CacheIntegrityResult with validation status.
        """
        self._stats["total_scans"] += 1
        self._stats["cache_validations"] += 1

        path = Path(cache_path)

        if not path.exists():
            return CacheIntegrityResult(
                is_valid=False,
                expected_hash=expected_hash,
                actual_hash="",
                hash_match=False,
                file_size=0,
                tampering_indicators=["File not found"],
                technique_ids=["AML.T0019"],
            )

        # Compute hash
        file_size = path.stat().st_size
        last_modified = datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat()

        if algorithm == "sha256":
            hasher = hashlib.sha256()
        elif algorithm == "sha512":
            hasher = hashlib.sha512()
        elif algorithm == "blake2b":
            hasher = hashlib.blake2b()
        else:
            raise ValueError(f"Unsupported hash algorithm: {algorithm}")

        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)

        actual_hash = hasher.hexdigest()
        hash_match = actual_hash.lower() == expected_hash.lower()

        tampering_indicators: List[str] = []
        technique_ids: List[str] = []

        if not hash_match:
            tampering_indicators.append(
                f"Hash mismatch: expected {expected_hash[:16]}..., got {actual_hash[:16]}..."
            )
            technique_ids.append("AML.T0019")  # Publish Poisoned Model
            technique_ids.append("AML.T0018")  # Backdoor ML Model

        # Check for suspicious file modifications
        if self._check_registry(cache_path, actual_hash):
            pass  # Known good
        elif cache_path in self._cache_registry:
            # Hash changed from registered value
            tampering_indicators.append("File hash changed from registered value")
            technique_ids.append("AML.T0019")

        is_valid = hash_match and len(tampering_indicators) == 0

        logger.info(
            "Cache integrity validation completed",
            cache_path=cache_path,
            hash_match=hash_match,
            is_valid=is_valid,
            file_size=file_size,
        )

        return CacheIntegrityResult(
            is_valid=is_valid,
            expected_hash=expected_hash,
            actual_hash=actual_hash,
            hash_match=hash_match,
            file_size=file_size,
            last_modified=last_modified,
            tampering_indicators=tampering_indicators,
            technique_ids=technique_ids,
        )

    def register_cache(
        self,
        cache_path: str,
        expected_hash: str,
        source: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Register a known-good cache file hash.

        Args:
            cache_path: Path to the cache file.
            expected_hash: Expected hash value.
            source: Source URL/path of the cache.
            metadata: Additional metadata.

        Returns:
            True if registration successful.
        """
        self._cache_registry[cache_path] = {
            "expected_hash": expected_hash.lower(),
            "source": source,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }

        logger.info(
            "Cache registered",
            cache_path=cache_path,
            hash=expected_hash[:16] + "...",
            source=source,
        )

        return True

    def _check_registry(self, cache_path: str, actual_hash: str) -> bool:
        """Check if hash matches registered value."""
        if cache_path not in self._cache_registry:
            return False
        return self._cache_registry[cache_path]["expected_hash"] == actual_hash.lower()

    # -------------------------------------------------------------------------
    # Periodic Integrity Checks
    # -------------------------------------------------------------------------

    def check_all_registered_caches(self) -> Dict[str, CacheIntegrityResult]:
        """
        Check integrity of all registered cache files.

        Returns:
            Dict mapping cache paths to integrity results.
        """
        results: Dict[str, CacheIntegrityResult] = {}

        for cache_path, entry in self._cache_registry.items():
            result = self.validate_cache_integrity(
                cache_path=cache_path,
                expected_hash=entry["expected_hash"],
            )
            results[cache_path] = result

        valid_count = sum(1 for r in results.values() if r.is_valid)
        invalid_count = len(results) - valid_count

        logger.info(
            "Periodic cache integrity check completed",
            total=len(results),
            valid=valid_count,
            invalid=invalid_count,
        )

        return results


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_cache_poisoning_detector: Optional[CachePoisoningDetector] = None


def get_cache_poisoning_detector() -> CachePoisoningDetector:
    """Get or create the CachePoisoningDetector singleton."""
    global _cache_poisoning_detector
    if _cache_poisoning_detector is None:
        _cache_poisoning_detector = CachePoisoningDetector()
    return _cache_poisoning_detector
