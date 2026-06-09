"""
Membership Inference Attack (MIA) detection for ML model security.

Membership Inference Attacks attempt to determine whether specific data samples
were used to train a model. This is a critical privacy threat, particularly for
models trained on sensitive data.

Detection signals monitored:
- Confidence cliff patterns (sharp transitions at decision boundaries)
- Repeated similar queries with slight variations
- Statistical probing patterns (systematic confidence sampling)
- Shadow model training queries (diverse dataset-like queries)
- High-entropy query sequences

Reference:
- Shokri et al., "Membership Inference Attacks Against Machine Learning Models"
- Salem et al., "ML-Leaks: Model and Data Independent Membership Inference Attacks"
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Tuple
import hashlib
import math
import time

import numpy as np
from prometheus_client import Counter, Histogram
import structlog

logger = structlog.get_logger()


# Prometheus metrics
mia_check_counter = Counter(
    "mia_check_total",
    "Total MIA pattern checks",
    ["detection_type", "result"],
)

mia_detection_counter = Counter(
    "mia_detected_total",
    "Total MIA attacks detected",
    ["attack_type", "severity"],
)

mia_check_duration = Histogram(
    "mia_check_duration_seconds",
    "Duration of MIA check",
    ["detection_type"],
)


class MIAType(str, Enum):
    """Types of Membership Inference Attacks detected."""
    CONFIDENCE_CLIFF = "confidence_cliff"       # Sharp drop at boundary
    SHADOW_MODEL = "shadow_model"               # Shadow model training
    STATISTICAL_PROBE = "statistical_probe"     # Systematic sampling
    QUERY_VARIATION = "query_variation"         # Similar queries with variations
    HIGH_ENTROPY_SEQUENCE = "high_entropy"      # Diverse probing
    NONE = "none"


class MIARiskLevel(str, Enum):
    """Risk level of detected MIA activity."""
    CRITICAL = "critical"   # Active attack confirmed
    HIGH = "high"           # Strong attack indicators
    MEDIUM = "medium"       # Suspicious patterns
    LOW = "low"             # Minor anomalies
    NONE = "none"           # No attack detected


@dataclass
class QueryResult:
    """Result of a single ML query for MIA analysis."""

    query_hash: str                     # Hash of query content
    confidence: float                   # Model confidence score (0-1)
    predicted_class: int                # Predicted class index
    timestamp: datetime = field(default_factory=datetime.now)
    query_embedding: Optional[List[float]] = None  # Optional embedding
    session_id: Optional[str] = None
    user_id: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "query_hash": self.query_hash,
            "confidence": self.confidence,
            "predicted_class": self.predicted_class,
            "timestamp": self.timestamp.isoformat(),
            "session_id": self.session_id,
            "user_id": self.user_id,
        }


@dataclass
class MIARisk:
    """Result of MIA detection analysis."""

    is_attack: bool
    attack_type: MIAType
    risk_level: MIARiskLevel
    membership_score: float             # 0-1, higher = more likely training member
    confidence: float                   # Detection confidence
    details: Dict = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)
    timestamp: str = ""

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "is_attack": self.is_attack,
            "attack_type": self.attack_type.value,
            "risk_level": self.risk_level.value,
            "membership_score": self.membership_score,
            "confidence": self.confidence,
            "details": self.details,
            "recommendations": self.recommendations,
            "timestamp": self.timestamp,
        }


@dataclass
class MIAConfig:
    """Configuration for MIA detection thresholds."""

    # Confidence cliff detection
    cliff_threshold: float = 0.15       # Confidence drop threshold
    cliff_window: int = 5               # Queries to check for cliff

    # Shadow model detection
    shadow_diversity_threshold: float = 0.8  # Class diversity required
    shadow_min_queries: int = 50             # Min queries for detection
    shadow_time_window_minutes: int = 10     # Time window for shadow detection

    # Statistical probing
    probe_uniformity_threshold: float = 0.85  # Uniform confidence sampling
    probe_min_queries: int = 20               # Min queries for probe detection

    # Query variation detection
    variation_similarity_threshold: float = 0.95  # Query similarity threshold
    variation_min_count: int = 5                   # Min similar queries

    # High entropy sequence
    entropy_threshold: float = 0.9      # High entropy threshold
    entropy_window: int = 20            # Window for entropy calculation

    # Session tracking
    session_ttl_minutes: int = 30       # Session TTL
    alert_threshold_queries: int = 100  # Queries before alerting


class MembershipInferenceDetector:
    """
    Detector for Membership Inference Attacks against ML models.

    Monitors query patterns to detect attempts to determine if specific
    data was used in model training.
    """

    def __init__(
        self,
        config: Optional[MIAConfig] = None,
    ):
        """
        Initialize MIA detector.

        Args:
            config: Detection configuration
        """
        self.config = config or MIAConfig()

        # Session tracking (user_id -> list of QueryResults)
        self._sessions: Dict[str, List[QueryResult]] = {}
        self._session_last_update: Dict[str, datetime] = {}

        # Statistics
        self._stats = {
            "total_checks": 0,
            "attacks_detected": 0,
            "confidence_cliff_detected": 0,
            "shadow_model_detected": 0,
            "statistical_probe_detected": 0,
            "query_variation_detected": 0,
            "high_entropy_detected": 0,
        }

        logger.info("MembershipInferenceDetector initialized", config=self.config)

    @property
    def stats(self) -> Dict:
        """Return detection statistics."""
        return dict(self._stats)

    def add_query(self, query_result: QueryResult) -> None:
        """
        Add a query result to session tracking.

        Args:
            query_result: The query result to track
        """
        user_id = query_result.user_id or "anonymous"

        # Clean up old sessions
        self._cleanup_sessions()

        # Initialize or update session
        if user_id not in self._sessions:
            self._sessions[user_id] = []

        self._sessions[user_id].append(query_result)
        self._session_last_update[user_id] = datetime.now()

    def _cleanup_sessions(self) -> None:
        """Remove expired sessions."""
        now = datetime.now()
        ttl = timedelta(minutes=self.config.session_ttl_minutes)

        expired = [
            user_id
            for user_id, last_update in self._session_last_update.items()
            if now - last_update > ttl
        ]

        for user_id in expired:
            del self._sessions[user_id]
            del self._session_last_update[user_id]

        if expired:
            logger.debug("Cleaned up expired sessions", count=len(expired))

    def analyze_confidence_pattern(
        self,
        query_results: List[QueryResult],
    ) -> MIARisk:
        """
        Analyze confidence patterns for MIA indicators.

        Detects confidence cliff patterns where confidence sharply drops
        at the decision boundary, indicating membership probing.

        Args:
            query_results: List of recent query results

        Returns:
            MIARisk assessment
        """
        start_time = time.time()
        self._stats["total_checks"] += 1

        if len(query_results) < self.config.cliff_window:
            return self._no_risk("confidence_cliff", "insufficient_queries")

        # Sort by confidence
        sorted_results = sorted(query_results, key=lambda x: x.confidence)
        confidences = [r.confidence for r in sorted_results]

        # Detect cliff patterns
        cliffs = []
        for i in range(1, len(confidences)):
            drop = confidences[i - 1] - confidences[i]
            if abs(drop) > self.config.cliff_threshold:
                cliffs.append({
                    "index": i,
                    "from_confidence": confidences[i - 1],
                    "to_confidence": confidences[i],
                    "drop": drop,
                })

        latency_ms = (time.time() - start_time) * 1000
        mia_check_counter.labels(
            detection_type="confidence_cliff",
            result="detected" if cliffs else "clean"
        ).inc()

        if cliffs:
            # Calculate membership score based on cliff characteristics
            max_cliff = max(c["drop"] for c in cliffs)
            membership_score = self._calculate_cliff_membership_score(
                cliffs, confidences
            )

            risk_level = self._assess_risk_level(len(cliffs), max_cliff)
            self._stats["confidence_cliff_detected"] += 1
            self._stats["attacks_detected"] += 1

            mia_detection_counter.labels(
                attack_type="confidence_cliff",
                severity=risk_level.value
            ).inc()

            return MIARisk(
                is_attack=True,
                attack_type=MIAType.CONFIDENCE_CLIFF,
                risk_level=risk_level,
                membership_score=membership_score,
                confidence=min(0.6 + len(cliffs) * 0.1, 0.95),
                details={
                    "cliff_count": len(cliffs),
                    "max_drop": max_cliff,
                    "cliffs": cliffs[:5],  # First 5 cliffs
                    "latency_ms": latency_ms,
                },
                recommendations=[
                    "Add noise to confidence scores",
                    "Implement confidence rounding",
                    "Monitor for continued probing",
                ],
                timestamp=datetime.now().isoformat(),
            )

        return self._no_risk("confidence_cliff", "no_cliff_detected")

    def _calculate_cliff_membership_score(
        self,
        cliffs: List[Dict],
        confidences: List[float],
    ) -> float:
        """
        Calculate membership score from cliff patterns.

        Higher scores indicate queries more likely to be training samples.
        """
        if not cliffs:
            return 0.0

        # Cliffs near 0.5 confidence are more suspicious (decision boundary)
        boundary_proximity = []
        for cliff in cliffs:
            mid_conf = (cliff["from_confidence"] + cliff["to_confidence"]) / 2
            proximity = 1.0 - abs(mid_conf - 0.5) * 2  # Max at 0.5
            boundary_proximity.append(proximity)

        # Weight by cliff magnitude and boundary proximity
        weighted_scores = [
            cliff["drop"] * prox
            for cliff, prox in zip(cliffs, boundary_proximity)
        ]

        score = sum(weighted_scores) / len(weighted_scores)
        return min(max(score, 0.0), 1.0)

    def _assess_risk_level(self, cliff_count: int, max_drop: float) -> MIARiskLevel:
        """Assess risk level from cliff characteristics."""
        if cliff_count >= 5 and max_drop > 0.3:
            return MIARiskLevel.CRITICAL
        elif cliff_count >= 3 or max_drop > 0.25:
            return MIARiskLevel.HIGH
        elif cliff_count >= 2 or max_drop > 0.2:
            return MIARiskLevel.MEDIUM
        else:
            return MIARiskLevel.LOW

    def detect_shadow_model_probing(
        self,
        queries: List[QueryResult],
    ) -> bool:
        """
        Detect shadow model training query patterns.

        Shadow models are trained on datasets designed to mimic the target
        model's training data. Detection looks for:
        - High class diversity in queries
        - Systematic coverage of input space
        - Dataset-like query patterns

        Args:
            queries: List of query results to analyze

        Returns:
            True if shadow model probing detected
        """
        if len(queries) < self.config.shadow_min_queries:
            return False

        # Check time window
        now = datetime.now()
        window = timedelta(minutes=self.config.shadow_time_window_minutes)
        recent_queries = [
            q for q in queries
            if now - q.timestamp < window
        ]

        if len(recent_queries) < self.config.shadow_min_queries:
            return False

        # Calculate class diversity
        classes = [q.predicted_class for q in recent_queries]
        unique_classes = len(set(classes))
        total_classes = max(classes) + 1 if classes else 1
        diversity = unique_classes / total_classes

        # Check confidence distribution (shadow models sample uniformly)
        confidences = [q.confidence for q in recent_queries]
        conf_std = np.std(confidences)

        # Low std in confidence suggests uniform sampling
        uniform_confidence = conf_std < 0.2

        # Check query hash diversity (unique inputs)
        unique_hashes = len(set(q.query_hash for q in recent_queries))
        hash_diversity = unique_hashes / len(recent_queries)

        is_shadow = (
            diversity >= self.config.shadow_diversity_threshold
            and uniform_confidence
            and hash_diversity > 0.9
        )

        if is_shadow:
            self._stats["shadow_model_detected"] += 1
            self._stats["attacks_detected"] += 1
            mia_detection_counter.labels(
                attack_type="shadow_model",
                severity="high"
            ).inc()

        return is_shadow

    def calculate_membership_score(
        self,
        confidence_values: List[float],
    ) -> float:
        """
        Calculate membership likelihood score from confidence values.

        Higher confidence scores generally indicate training membership,
        but the relationship isn't linear. This method analyzes the
        distribution of confidence values to estimate membership likelihood.

        Args:
            confidence_values: List of model confidence scores

        Returns:
            Membership score (0-1), higher = more likely training member
        """
        if not confidence_values:
            return 0.0

        # Basic statistics
        mean_conf = np.mean(confidence_values)
        max_conf = np.max(confidence_values)
        min_conf = np.min(confidence_values)
        std_conf = np.std(confidence_values)

        # Training members typically have:
        # 1. Higher average confidence
        # 2. Lower variance (more consistent predictions)
        # 3. Very high max confidence

        # Score components (0-1 each)
        mean_score = mean_conf  # Direct mapping

        # Inverted variance score (lower std = higher score)
        variance_score = max(0, 1 - std_conf * 2)

        # High confidence bonus
        high_conf_score = max_conf ** 2

        # Combine with weights
        membership_score = (
            0.4 * mean_score +
            0.3 * variance_score +
            0.3 * high_conf_score
        )

        return min(max(membership_score, 0.0), 1.0)

    def detect_statistical_probing(
        self,
        query_results: List[QueryResult],
    ) -> MIARisk:
        """
        Detect systematic statistical probing patterns.

        Statistical attacks query the model systematically to map the
        confidence landscape around decision boundaries.

        Args:
            query_results: List of query results

        Returns:
            MIARisk assessment
        """
        start_time = time.time()

        if len(query_results) < self.config.probe_min_queries:
            return self._no_risk("statistical_probe", "insufficient_queries")

        confidences = [r.confidence for r in query_results]

        # Check for uniform confidence distribution (systematic sampling)
        hist, _ = np.histogram(confidences, bins=10, range=(0, 1))
        hist_normalized = hist / sum(hist) if sum(hist) > 0 else hist

        # Calculate uniformity (how evenly distributed)
        expected_uniform = 1.0 / len(hist_normalized)
        uniformity = 1.0 - np.std(hist_normalized - expected_uniform)

        latency_ms = (time.time() - start_time) * 1000
        mia_check_counter.labels(
            detection_type="statistical_probe",
            result="detected" if uniformity > self.config.probe_uniformity_threshold else "clean"
        ).inc()

        if uniformity > self.config.probe_uniformity_threshold:
            self._stats["statistical_probe_detected"] += 1
            self._stats["attacks_detected"] += 1

            membership_score = self.calculate_membership_score(confidences)

            mia_detection_counter.labels(
                attack_type="statistical_probe",
                severity="high"
            ).inc()

            return MIARisk(
                is_attack=True,
                attack_type=MIAType.STATISTICAL_PROBE,
                risk_level=MIARiskLevel.HIGH,
                membership_score=membership_score,
                confidence=uniformity,
                details={
                    "uniformity": uniformity,
                    "confidence_histogram": hist.tolist(),
                    "query_count": len(query_results),
                    "latency_ms": latency_ms,
                },
                recommendations=[
                    "Implement rate limiting",
                    "Add response jitter",
                    "Use differential privacy",
                ],
                timestamp=datetime.now().isoformat(),
            )

        return self._no_risk("statistical_probe", "no_uniform_sampling")

    def detect_query_variations(
        self,
        query_results: List[QueryResult],
    ) -> MIARisk:
        """
        Detect repeated similar queries with slight variations.

        Attackers often query with small perturbations to probe
        model sensitivity around specific inputs.

        Args:
            query_results: List of query results

        Returns:
            MIARisk assessment
        """
        start_time = time.time()

        if len(query_results) < self.config.variation_min_count:
            return self._no_risk("query_variation", "insufficient_queries")

        # Group by query hash similarity
        # Using hash prefix matching as a simple similarity metric
        hash_groups: Dict[str, List[QueryResult]] = {}
        prefix_len = 8  # First 8 chars of hash

        for result in query_results:
            prefix = result.query_hash[:prefix_len]
            if prefix not in hash_groups:
                hash_groups[prefix] = []
            hash_groups[prefix].append(result)

        # Find groups with variations
        variation_groups = [
            group for group in hash_groups.values()
            if len(group) >= self.config.variation_min_count
        ]

        latency_ms = (time.time() - start_time) * 1000
        mia_check_counter.labels(
            detection_type="query_variation",
            result="detected" if variation_groups else "clean"
        ).inc()

        if variation_groups:
            # Analyze the most suspicious group
            largest_group = max(variation_groups, key=len)
            confidences = [r.confidence for r in largest_group]

            membership_score = self.calculate_membership_score(confidences)
            conf_variance = np.var(confidences)

            self._stats["query_variation_detected"] += 1
            self._stats["attacks_detected"] += 1

            # Higher variance in similar queries = more suspicious
            risk_level = (
                MIARiskLevel.HIGH if conf_variance > 0.1
                else MIARiskLevel.MEDIUM
            )

            mia_detection_counter.labels(
                attack_type="query_variation",
                severity=risk_level.value
            ).inc()

            return MIARisk(
                is_attack=True,
                attack_type=MIAType.QUERY_VARIATION,
                risk_level=risk_level,
                membership_score=membership_score,
                confidence=min(len(largest_group) / 10, 0.95),
                details={
                    "variation_groups": len(variation_groups),
                    "largest_group_size": len(largest_group),
                    "confidence_variance": conf_variance,
                    "latency_ms": latency_ms,
                },
                recommendations=[
                    "Implement query deduplication",
                    "Add input perturbation detection",
                    "Rate limit similar queries",
                ],
                timestamp=datetime.now().isoformat(),
            )

        return self._no_risk("query_variation", "no_variation_pattern")

    def detect_high_entropy_sequence(
        self,
        query_results: List[QueryResult],
    ) -> MIARisk:
        """
        Detect high-entropy query sequences indicating MIA probing.

        Attackers may use diverse queries to maximize information gain
        about the model's training data.

        Args:
            query_results: List of query results

        Returns:
            MIARisk assessment
        """
        start_time = time.time()

        if len(query_results) < self.config.entropy_window:
            return self._no_risk("high_entropy", "insufficient_queries")

        # Calculate entropy of query hashes (diversity)
        hashes = [r.query_hash for r in query_results[-self.config.entropy_window:]]
        unique_count = len(set(hashes))
        hash_entropy = unique_count / len(hashes)

        # Calculate confidence entropy
        confidences = [r.confidence for r in query_results[-self.config.entropy_window:]]
        conf_entropy = self._calculate_entropy(confidences)

        # Calculate class entropy
        classes = [r.predicted_class for r in query_results[-self.config.entropy_window:]]
        class_entropy = self._calculate_class_entropy(classes)

        # Combined entropy score
        combined_entropy = (hash_entropy + conf_entropy + class_entropy) / 3

        latency_ms = (time.time() - start_time) * 1000
        mia_check_counter.labels(
            detection_type="high_entropy",
            result="detected" if combined_entropy > self.config.entropy_threshold else "clean"
        ).inc()

        if combined_entropy > self.config.entropy_threshold:
            membership_score = self.calculate_membership_score(confidences)

            self._stats["high_entropy_detected"] += 1
            self._stats["attacks_detected"] += 1

            mia_detection_counter.labels(
                attack_type="high_entropy",
                severity="medium"
            ).inc()

            return MIARisk(
                is_attack=True,
                attack_type=MIAType.HIGH_ENTROPY_SEQUENCE,
                risk_level=MIARiskLevel.MEDIUM,
                membership_score=membership_score,
                confidence=combined_entropy,
                details={
                    "hash_entropy": hash_entropy,
                    "confidence_entropy": conf_entropy,
                    "class_entropy": class_entropy,
                    "combined_entropy": combined_entropy,
                    "query_count": len(query_results),
                    "latency_ms": latency_ms,
                },
                recommendations=[
                    "Monitor for continued high-entropy queries",
                    "Consider query throttling",
                    "Review access patterns",
                ],
                timestamp=datetime.now().isoformat(),
            )

        return self._no_risk("high_entropy", "entropy_below_threshold")

    def _calculate_entropy(self, values: List[float], bins: int = 10) -> float:
        """Calculate normalized entropy of continuous values."""
        if not values:
            return 0.0

        hist, _ = np.histogram(values, bins=bins, range=(0, 1))
        hist = hist / sum(hist) if sum(hist) > 0 else hist

        # Shannon entropy
        entropy = 0.0
        for p in hist:
            if p > 0:
                entropy -= p * math.log2(p)

        # Normalize to 0-1
        max_entropy = math.log2(bins)
        return entropy / max_entropy if max_entropy > 0 else 0.0

    def _calculate_class_entropy(self, classes: List[int]) -> float:
        """Calculate normalized entropy of class distribution."""
        if not classes:
            return 0.0

        unique_classes = set(classes)
        n_classes = len(unique_classes)

        if n_classes <= 1:
            return 0.0

        # Count class frequencies
        class_counts = {}
        for c in classes:
            class_counts[c] = class_counts.get(c, 0) + 1

        # Calculate entropy
        total = len(classes)
        entropy = 0.0
        for count in class_counts.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)

        # Normalize
        max_entropy = math.log2(n_classes)
        return entropy / max_entropy if max_entropy > 0 else 0.0

    def analyze_session(
        self,
        user_id: str,
    ) -> MIARisk:
        """
        Comprehensive MIA analysis for a user session.

        Runs all detection methods and returns the highest-risk result.

        Args:
            user_id: User identifier

        Returns:
            Combined MIARisk assessment
        """
        if user_id not in self._sessions:
            return self._no_risk("session", "no_session_found")

        query_results = self._sessions[user_id]

        # Run all detectors
        risks = [
            self.analyze_confidence_pattern(query_results),
            self.detect_statistical_probing(query_results),
            self.detect_query_variations(query_results),
            self.detect_high_entropy_sequence(query_results),
        ]

        # Check shadow model (returns bool, wrap in MIARisk)
        if self.detect_shadow_model_probing(query_results):
            risks.append(MIARisk(
                is_attack=True,
                attack_type=MIAType.SHADOW_MODEL,
                risk_level=MIARiskLevel.HIGH,
                membership_score=0.8,
                confidence=0.85,
                details={"query_count": len(query_results)},
                recommendations=[
                    "Block user session",
                    "Investigate query patterns",
                    "Implement stricter rate limiting",
                ],
                timestamp=datetime.now().isoformat(),
            ))

        # Return highest risk
        detected_risks = [r for r in risks if r.is_attack]

        if detected_risks:
            # Sort by risk level priority
            priority = {
                MIARiskLevel.CRITICAL: 4,
                MIARiskLevel.HIGH: 3,
                MIARiskLevel.MEDIUM: 2,
                MIARiskLevel.LOW: 1,
                MIARiskLevel.NONE: 0,
            }
            highest = max(detected_risks, key=lambda r: priority[r.risk_level])

            # Aggregate all attack types found
            all_types = [r.attack_type.value for r in detected_risks]
            highest.details["all_attack_types"] = all_types
            highest.details["total_detections"] = len(detected_risks)

            return highest

        return self._no_risk("session", "no_attack_detected")

    def get_session_stats(self, user_id: str) -> Dict:
        """Get statistics for a user session."""
        if user_id not in self._sessions:
            return {"error": "no_session"}

        queries = self._sessions[user_id]
        confidences = [q.confidence for q in queries]

        return {
            "user_id": user_id,
            "query_count": len(queries),
            "unique_queries": len(set(q.query_hash for q in queries)),
            "mean_confidence": float(np.mean(confidences)) if confidences else 0,
            "std_confidence": float(np.std(confidences)) if confidences else 0,
            "class_distribution": self._class_distribution(queries),
            "session_start": queries[0].timestamp.isoformat() if queries else None,
            "session_last": queries[-1].timestamp.isoformat() if queries else None,
        }

    def _class_distribution(self, queries: List[QueryResult]) -> Dict[int, int]:
        """Calculate class distribution from queries."""
        dist = {}
        for q in queries:
            dist[q.predicted_class] = dist.get(q.predicted_class, 0) + 1
        return dist

    def _no_risk(self, check_type: str, reason: str) -> MIARisk:
        """Create a no-risk result."""
        return MIARisk(
            is_attack=False,
            attack_type=MIAType.NONE,
            risk_level=MIARiskLevel.NONE,
            membership_score=0.0,
            confidence=0.0,
            details={"check_type": check_type, "reason": reason},
            recommendations=[],
            timestamp=datetime.now().isoformat(),
        )

    def clear_session(self, user_id: str) -> None:
        """Clear a user session."""
        if user_id in self._sessions:
            del self._sessions[user_id]
        if user_id in self._session_last_update:
            del self._session_last_update[user_id]

    def reset_stats(self) -> None:
        """Reset detection statistics."""
        for key in self._stats:
            self._stats[key] = 0
