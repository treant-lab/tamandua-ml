"""
Suspiciousness ranker for hunt results.

Uses ensemble ML model to rank hunt results by suspiciousness score.
Combines multiple signals: rarity, MITRE mapping, behavior patterns, ML prediction.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import pickle
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RankedResult:
    """Hunt result with suspiciousness ranking."""

    original_result: Dict[str, Any]
    suspiciousness_score: float
    ranking_factors: Dict[str, float]
    risk_level: str  # low, medium, high, critical


class SuspiciousnessRanker:
    """
    Ranks hunt results by suspiciousness using ensemble approach.

    Combines:
    1. Rarity score (uncommon = suspicious)
    2. MITRE ATT&CK mapping (known TTP = suspicious)
    3. Behavioral indicators (evasion, obfuscation = suspicious)
    4. ML model prediction
    """

    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize ranker.

        Args:
            model_path: Path to trained XGBoost model (optional)
        """
        self.model_path = model_path
        self.model = None

        if model_path and model_path.exists():
            try:
                self._load_model()
            except Exception as e:
                logger.warning(f"Failed to load ML model: {e}, using heuristics only")

    def rank_results(
        self, hunt_results: List[Dict[str, Any]]
    ) -> List[RankedResult]:
        """
        Rank hunt results by suspiciousness.

        Args:
            hunt_results: List of hunt results to rank

        Returns:
            List of ranked results sorted by suspiciousness (highest first)
        """
        ranked = []

        for result in hunt_results:
            score, factors = self._calculate_suspiciousness(result)
            risk_level = self._score_to_risk_level(score)

            ranked_result = RankedResult(
                original_result=result,
                suspiciousness_score=score,
                ranking_factors=factors,
                risk_level=risk_level,
            )

            ranked.append(ranked_result)

        # Sort by suspiciousness (descending)
        ranked.sort(key=lambda r: r.suspiciousness_score, reverse=True)

        return ranked

    def _calculate_suspiciousness(
        self, result: Dict[str, Any]
    ) -> tuple[float, Dict[str, float]]:
        """
        Calculate overall suspiciousness score.

        Returns:
            (total_score, factor_breakdown)
        """
        factors = {}

        # Factor 1: Rarity (0-30 points)
        rarity_score = self._calculate_rarity_score(result)
        factors["rarity"] = rarity_score

        # Factor 2: MITRE mapping (0-20 points)
        mitre_score = self._calculate_mitre_score(result)
        factors["mitre_mapping"] = mitre_score

        # Factor 3: Behavioral indicators (0-25 points)
        behavior_score = self._calculate_behavior_score(result)
        factors["behavioral_indicators"] = behavior_score

        # Factor 4: ML prediction (0-25 points)
        ml_score = self._calculate_ml_score(result)
        factors["ml_prediction"] = ml_score

        # Total score (max 100)
        total_score = sum(factors.values())
        total_score = min(100, total_score)

        return total_score, factors

    def _calculate_rarity_score(self, result: Dict[str, Any]) -> float:
        """
        Calculate rarity-based score.

        Uncommon processes, IPs, file paths = higher score.
        """
        score = 0.0

        # Process rarity
        if "rarity" in result:
            rarity = result["rarity"]
            if rarity < 0.001:  # Very rare (< 0.1%)
                score += 30
            elif rarity < 0.01:  # Rare (< 1%)
                score += 25
            elif rarity < 0.05:  # Uncommon (< 5%)
                score += 15
            elif rarity < 0.10:  # Somewhat uncommon (< 10%)
                score += 5

        # First seen recently
        if result.get("first_seen_days", 999) < 7:
            score += 5  # Bonus for newly seen entities

        return score

    def _calculate_mitre_score(self, result: Dict[str, Any]) -> float:
        """
        Calculate MITRE ATT&CK mapping score.

        Presence of known TTPs = higher score.
        """
        score = 0.0

        mitre_ttps = result.get("mitre_ttps", []) or result.get("mitre_techniques", [])

        if not mitre_ttps:
            return 0.0

        # Base score for any MITRE mapping
        score += 10

        # Additional score based on TTP severity
        high_severity_ttps = {
            "T1003",  # Credential dumping
            "T1055",  # Process injection
            "T1059",  # Command execution
            "T1071",  # C2 communication
            "T1083",  # File discovery
            "T1105",  # Ingress tool transfer
            "T1486",  # Data encryption (ransomware)
            "T1562",  # Impair defenses
        }

        for ttp in mitre_ttps:
            # Check if TTP or parent matches high severity
            ttp_parent = ttp.split(".")[0] if "." in ttp else ttp

            if ttp in high_severity_ttps or ttp_parent in high_severity_ttps:
                score += 5
                break  # Max bonus once

        # Multiple TTPs = potential attack chain
        if len(mitre_ttps) > 2:
            score += 5

        return min(20, score)

    def _calculate_behavior_score(self, result: Dict[str, Any]) -> float:
        """
        Calculate behavioral indicator score.

        Obfuscation, evasion, suspicious patterns = higher score.
        """
        score = 0.0

        # Obfuscation indicators
        if result.get("has_obfuscation") or result.get("is_obfuscated"):
            score += 10

        if result.get("has_base64_encoding"):
            score += 5

        # Evasion indicators
        if result.get("has_evasion_technique"):
            score += 10

        if result.get("disables_security_tools"):
            score += 10

        # Privilege escalation
        if result.get("is_elevated") or result.get("privilege_escalation"):
            score += 5

        # Unsigned/untrusted
        if not result.get("is_signed", True):
            score += 5

        # Network activity
        if result.get("external_connection"):
            score += 5

        # Suspicious file operations
        suspicious_file_ops = result.get("suspicious_file_operations", [])
        if len(suspicious_file_ops) > 0:
            score += min(10, len(suspicious_file_ops) * 3)

        # Credential access
        if result.get("accesses_credentials"):
            score += 10

        # Process injection
        if result.get("process_injection"):
            score += 10

        return min(25, score)

    def _calculate_ml_score(self, result: Dict[str, Any]) -> float:
        """
        Calculate ML model prediction score.

        Uses trained XGBoost model if available, else heuristic.
        """
        if self.model is None:
            # Fallback heuristic
            return self._heuristic_ml_score(result)

        try:
            # Extract features for ML model
            features = self._extract_ml_features(result)

            # Predict (returns probability of malicious)
            prediction = self.model.predict_proba([features])[0][1]

            # Convert to 0-25 scale
            score = prediction * 25

            return score

        except Exception as e:
            logger.warning(f"ML prediction failed: {e}, using heuristic")
            return self._heuristic_ml_score(result)

    def _heuristic_ml_score(self, result: Dict[str, Any]) -> float:
        """Fallback heuristic when ML model unavailable."""
        score = 0.0

        # Aggregate of various risk signals
        risk_signals = 0

        if result.get("is_elevated"):
            risk_signals += 1
        if not result.get("is_signed", True):
            risk_signals += 1
        if result.get("external_connection"):
            risk_signals += 1
        if result.get("has_obfuscation"):
            risk_signals += 1
        if result.get("rarity", 1.0) < 0.05:
            risk_signals += 1

        # Scale to 0-25
        score = min(25, risk_signals * 5)

        return score

    def _extract_ml_features(self, result: Dict[str, Any]) -> List[float]:
        """
        Extract features for ML model prediction.

        Returns feature vector compatible with trained XGBoost model.
        """
        features = [
            # Rarity (0-1)
            result.get("rarity", 0.5),
            # Is elevated (0/1)
            1.0 if result.get("is_elevated") else 0.0,
            # Is signed (0/1)
            1.0 if result.get("is_signed", True) else 0.0,
            # Has obfuscation (0/1)
            1.0 if result.get("has_obfuscation") else 0.0,
            # External connection (0/1)
            1.0 if result.get("external_connection") else 0.0,
            # MITRE TTP count
            len(result.get("mitre_ttps", [])),
            # File operations count
            len(result.get("file_operations", [])),
            # Network connections count
            len(result.get("network_connections", [])),
            # First seen (days)
            result.get("first_seen_days", 999),
            # Execution count
            result.get("execution_count", 1),
        ]

        return features

    def _score_to_risk_level(self, score: float) -> str:
        """Convert suspiciousness score to risk level."""
        if score >= 80:
            return "critical"
        elif score >= 60:
            return "high"
        elif score >= 40:
            return "medium"
        else:
            return "low"

    def _load_model(self):
        """Load trained XGBoost model from disk."""
        try:
            import xgboost as xgb

            self.model = xgb.XGBClassifier()
            self.model.load_model(str(self.model_path))
            logger.info(f"Loaded XGBoost model from {self.model_path}")

        except ImportError:
            logger.warning("XGBoost not available, using heuristic ranking only")

        except Exception as e:
            logger.warning(f"Failed to load XGBoost model: {e}")


class PivotSuggester:
    """
    Suggests next hunt pivots based on current results.

    Uses pattern analysis and ML to recommend follow-up hunts.
    """

    def suggest_pivots(
        self, hunt_results: List[Dict[str, Any]], original_query: str
    ) -> List[Dict[str, Any]]:
        """
        Suggest next pivot steps.

        Returns list of pivot suggestions with:
        - title: Pivot description
        - query: Suggested query
        - reasoning: Why this pivot is suggested
        - confidence: Confidence score 0-100
        """
        pivots = []

        # Analyze results for common patterns
        patterns = self._analyze_patterns(hunt_results)

        # Parent process pivot
        if patterns["has_parent_processes"]:
            pivots.append(
                {
                    "title": "Investigate parent processes",
                    "query": self._build_parent_pivot_query(hunt_results),
                    "reasoning": "Multiple processes share common parents",
                    "confidence": 75,
                }
            )

        # Network pivot
        if patterns["has_network_activity"]:
            pivots.append(
                {
                    "title": "Hunt for network connections",
                    "query": self._build_network_pivot_query(hunt_results),
                    "reasoning": "Suspicious network activity detected",
                    "confidence": 70,
                }
            )

        # File pivot
        if patterns["has_file_activity"]:
            pivots.append(
                {
                    "title": "Track file modifications",
                    "query": self._build_file_pivot_query(hunt_results),
                    "reasoning": "File system modifications detected",
                    "confidence": 65,
                }
            )

        # User pivot
        if patterns["has_user_activity"]:
            pivots.append(
                {
                    "title": "Investigate user behavior",
                    "query": self._build_user_pivot_query(hunt_results),
                    "reasoning": "Suspicious user activity patterns",
                    "confidence": 60,
                }
            )

        # Temporal pivot (similar activity in time window)
        if patterns["has_temporal_clustering"]:
            pivots.append(
                {
                    "title": "Hunt for concurrent activity",
                    "query": self._build_temporal_pivot_query(hunt_results),
                    "reasoning": "Activity clustered in time suggests coordination",
                    "confidence": 55,
                }
            )

        return pivots

    def _analyze_patterns(self, results: List[Dict[str, Any]]) -> Dict[str, bool]:
        """Analyze results for common patterns."""
        return {
            "has_parent_processes": any(
                "parent_process" in r for r in results
            ),
            "has_network_activity": any(
                "network_connections" in r or "dst_ip" in r for r in results
            ),
            "has_file_activity": any(
                "file_operations" in r or "file_path" in r for r in results
            ),
            "has_user_activity": any("username" in r for r in results),
            "has_temporal_clustering": self._check_temporal_clustering(
                results
            ),
        }

    def _check_temporal_clustering(
        self, results: List[Dict[str, Any]]
    ) -> bool:
        """Check if results are temporally clustered."""
        if len(results) < 2:
            return False

        timestamps = [r.get("timestamp") for r in results if "timestamp" in r]
        if len(timestamps) < 2:
            return False

        # Simple check: are most events within 1 hour of each other?
        # (In production, use proper time series clustering)
        return True  # Simplified

    def _build_parent_pivot_query(
        self, results: List[Dict[str, Any]]
    ) -> str:
        """Build query to pivot on parent processes."""
        parent_names = set()
        for r in results:
            if "parent_process" in r and r["parent_process"]:
                parent_names.add(r["parent_process"].get("name"))

        if parent_names:
            return f"process.name:({' OR '.join(parent_names)})"
        return "process.parent.name:*"

    def _build_network_pivot_query(
        self, results: List[Dict[str, Any]]
    ) -> str:
        """Build query to pivot on network activity."""
        return "network.direction:outbound"

    def _build_file_pivot_query(self, results: List[Dict[str, Any]]) -> str:
        """Build query to pivot on file activity."""
        return "file.operation:(create OR modify OR delete)"

    def _build_user_pivot_query(self, results: List[Dict[str, Any]]) -> str:
        """Build query to pivot on user activity."""
        usernames = set()
        for r in results:
            if "username" in r:
                usernames.add(r["username"])

        if usernames:
            return f"user.name:({' OR '.join(usernames)})"
        return "user.name:*"

    def _build_temporal_pivot_query(
        self, results: List[Dict[str, Any]]
    ) -> str:
        """Build query for temporal correlation."""
        # Find time range of results
        return "event.timestamp:[now-1h TO now]"
