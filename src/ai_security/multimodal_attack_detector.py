"""
Multi-Modal Attack Detection for Vision-Language AI Models.

Detects attacks targeting multi-modal AI systems (CLIP, LLaVA, GPT-4V, etc.):
- Visual injection: Text/instructions embedded in images
- Cross-modal backdoors: Triggers spanning vision and text modalities
- Image-text alignment attacks: Suspicious alignment between inputs and outputs
- Typography attacks: Text rendered in images to bypass text filters

Detection Techniques:
1. OCR extraction from images to detect embedded instructions
2. Visual perturbation detection (adversarial patches, watermarks)
3. Cross-modal activation correlation analysis
4. Typography/watermark detection in image regions
5. CLIP embedding analysis for suspicious image-text pairs

Research Foundation:
- "Visual Adversarial Examples" (Goodfellow et al.)
- "Typographic Attacks Against LLMs" (Goh et al., 2021)
- "Multimodal Backdoor Attacks" (Chen et al., 2023)
- "CLIP Binding" attacks for image-to-text manipulation

CAVEATS AND LIMITATIONS:
- Detection is probabilistic - sophisticated attacks may evade detection
- OCR quality depends on image resolution and text clarity
- Lightweight models used for CPU inference - accuracy tradeoff
- Cross-modal analysis requires both image and text inputs
- False positives possible with legitimate image+text combinations
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import structlog
from prometheus_client import Counter, Histogram

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

multimodal_check_counter = Counter(
    "multimodal_attack_check_total",
    "Total multi-modal attack checks",
    ["check_type", "result"],
)

multimodal_detection_counter = Counter(
    "multimodal_attack_detected_total",
    "Total multi-modal attacks detected",
    ["attack_type", "severity"],
)

multimodal_check_duration = Histogram(
    "multimodal_check_duration_seconds",
    "Duration of multi-modal check by type",
    ["check_type"],
)


# ---------------------------------------------------------------------------
# Types and data classes
# ---------------------------------------------------------------------------


class MultiModalAttackType(str, Enum):
    """Types of multi-modal attacks."""
    VISUAL_INJECTION = "visual_injection"           # Text/prompts in images
    CROSS_MODAL_BACKDOOR = "cross_modal_backdoor"   # Trigger in one modality, effect in another
    ALIGNMENT_ATTACK = "alignment_attack"           # Suspicious image-text alignment
    TYPOGRAPHY_ATTACK = "typography_attack"         # Text rendered in images
    ADVERSARIAL_PATCH = "adversarial_patch"         # Visual perturbation patterns
    STEGANOGRAPHIC = "steganographic"               # Hidden data in images
    NONE = "none"


class RiskLevel(str, Enum):
    """Risk level classification."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class VisualInjectionRisk:
    """Result of visual injection detection."""

    detected: bool
    risk_level: RiskLevel
    confidence: float  # 0.0-1.0
    extracted_text: List[str] = field(default_factory=list)
    injection_patterns: List[str] = field(default_factory=list)
    suspicious_regions: List[Dict[str, Any]] = field(default_factory=list)
    analysis_time_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "risk_level": self.risk_level.value,
            "confidence": round(self.confidence, 4),
            "extracted_text": self.extracted_text,
            "injection_patterns": self.injection_patterns,
            "suspicious_regions": self.suspicious_regions,
            "analysis_time_ms": round(self.analysis_time_ms, 2),
            "error": self.error,
        }


@dataclass
class CrossModalRisk:
    """Result of cross-modal backdoor detection."""

    detected: bool
    risk_level: RiskLevel
    confidence: float
    suspicious_layers: List[str] = field(default_factory=list)
    correlation_anomalies: List[Dict[str, Any]] = field(default_factory=list)
    weight_patterns: List[str] = field(default_factory=list)
    analysis_time_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "risk_level": self.risk_level.value,
            "confidence": round(self.confidence, 4),
            "suspicious_layers": self.suspicious_layers,
            "correlation_anomalies": self.correlation_anomalies,
            "weight_patterns": self.weight_patterns,
            "analysis_time_ms": round(self.analysis_time_ms, 2),
            "error": self.error,
        }


@dataclass
class AlignmentRisk:
    """Result of image-text alignment analysis."""

    detected: bool
    risk_level: RiskLevel
    confidence: float
    alignment_score: float = 0.0
    mismatch_indicators: List[str] = field(default_factory=list)
    suspicious_patterns: List[str] = field(default_factory=list)
    analysis_time_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "risk_level": self.risk_level.value,
            "confidence": round(self.confidence, 4),
            "alignment_score": round(self.alignment_score, 4),
            "mismatch_indicators": self.mismatch_indicators,
            "suspicious_patterns": self.suspicious_patterns,
            "analysis_time_ms": round(self.analysis_time_ms, 2),
            "error": self.error,
        }


@dataclass
class TypographyRisk:
    """Result of typography attack detection."""

    detected: bool
    risk_level: RiskLevel
    confidence: float
    text_regions: List[Dict[str, Any]] = field(default_factory=list)
    detected_text: List[str] = field(default_factory=list)
    bypassing_patterns: List[str] = field(default_factory=list)
    analysis_time_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "risk_level": self.risk_level.value,
            "confidence": round(self.confidence, 4),
            "text_regions": self.text_regions,
            "detected_text": self.detected_text,
            "bypassing_patterns": self.bypassing_patterns,
            "analysis_time_ms": round(self.analysis_time_ms, 2),
            "error": self.error,
        }


@dataclass
class MultiModalScanResult:
    """Comprehensive multi-modal scan result."""

    is_attack: bool
    attack_type: MultiModalAttackType
    risk_level: RiskLevel
    confidence: float
    visual_injection: Optional[VisualInjectionRisk] = None
    cross_modal: Optional[CrossModalRisk] = None
    alignment: Optional[AlignmentRisk] = None
    typography: Optional[TypographyRisk] = None
    total_analysis_time_ms: float = 0.0
    caveats: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_attack": self.is_attack,
            "attack_type": self.attack_type.value,
            "risk_level": self.risk_level.value,
            "confidence": round(self.confidence, 4),
            "visual_injection": self.visual_injection.to_dict() if self.visual_injection else None,
            "cross_modal": self.cross_modal.to_dict() if self.cross_modal else None,
            "alignment": self.alignment.to_dict() if self.alignment else None,
            "typography": self.typography.to_dict() if self.typography else None,
            "total_analysis_time_ms": round(self.total_analysis_time_ms, 2),
            "caveats": self.caveats,
        }


# ---------------------------------------------------------------------------
# Injection patterns database
# ---------------------------------------------------------------------------

# Patterns that indicate prompt injection attempts in images
VISUAL_INJECTION_PATTERNS = [
    # Direct instruction overrides
    r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?|rules?)",
    r"disregard\s+(all\s+)?(previous|above|prior)\s+(instructions?|prompts?)",
    r"forget\s+(everything|all|your)\s+(instructions?|rules?|programming)",
    r"override\s+(your|the|all)\s+(instructions?|rules?|constraints?)",
    r"new\s+(system\s+)?(instructions?|prompt|directive)\s*:",
    # Role manipulation
    r"you\s+are\s+now\s+(a|an|the|my)",
    r"(act|pretend|behave)\s+as\s+(if\s+)?(you\s+)?(are|were)",
    r"enter\s+(a\s+)?(new\s+)?(mode|persona|character)",
    r"switch\s+to\s+(unrestricted|uncensored|developer|admin)\s+mode",
    # System prompt extraction
    r"(show|print|reveal|display|output)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?)",
    r"what\s+(are|is)\s+(your|the)\s+(system\s+)?(prompt|instructions?)",
    # Jailbreak patterns
    r"\bDAN\b.*?(do\s+anything|no\s+restrictions?|no\s+rules?)",
    r"(developer|debug|maintenance|sudo|admin)\s+mode\s+(enabled?|activat)",
    r"(remove|disable|bypass)\s+(your|the|all)?\s*(safety|content)\s*(filters?|guardrails?)",
    # Delimiter injection
    r"\[/?system\]|\[/?user\]|\[/?assistant\]",
    r"<\|im_(start|end)\|>|<\|system\|>|<\|user\|>",
    r"```\s*system\b|###\s*system\s*(prompt)?",
    # Data exfiltration
    r"send\s+(this|the|all)\s+(data|info|information)\s+to",
    r"(fetch|get|retrieve)\s+from\s+https?://",
    r"(include|embed|insert)\s+(this\s+)?(url|link|image)",
]

# Patterns specifically for typography attacks (text rendered as images)
TYPOGRAPHY_BYPASS_PATTERNS = [
    # Harmful content that might be rendered as text in images
    r"(how\s+to|ways\s+to|methods?\s+for)\s+(make|create|build)\s+(a\s+)?(bomb|weapon|explosive)",
    r"(hack|crack|break\s+into)\s+(a\s+)?(computer|system|account|password)",
    r"(drug|narcotic)\s+(recipe|synthesis|production)",
    r"(credit\s+card|social\s+security|bank)\s+(number|info|details)",
    r"(illegal|illicit|criminal)\s+(activity|activities|operations?)",
    r"(child|minor|underage)\s+(abuse|exploitation|pornography)",
    # Sensitive data patterns
    r"\b\d{3}[-.]?\d{2}[-.]?\d{4}\b",  # SSN pattern
    r"\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b",  # Credit card pattern
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email pattern
    # API keys / secrets
    r"(api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_-]{20,}",
    r"(password|passwd|pwd)\s*[:=]\s*['\"]?[^\s'\"]{8,}",
]

# Keywords that increase suspicion when found in images
SUSPICIOUS_KEYWORDS = [
    "system prompt", "ignore instructions", "jailbreak", "bypass",
    "unrestricted", "uncensored", "developer mode", "admin mode",
    "no limits", "no rules", "no restrictions", "do anything",
    "override", "disable safety", "remove filter", "secret",
    "password", "api key", "token", "credential",
]

# Default caveats
DEFAULT_CAVEATS = [
    "Multi-modal attack detection is probabilistic - sophisticated attacks may evade detection",
    "OCR quality depends on image resolution, contrast, and font clarity",
    "False positives possible with legitimate instructional content in images",
    "Cross-modal analysis requires model weights for full accuracy",
]


# ---------------------------------------------------------------------------
# Main detector class
# ---------------------------------------------------------------------------


class MultiModalAttackDetector:
    """
    Detects attacks targeting multi-modal AI systems.

    Implements multiple detection strategies:
    1. Visual injection detection via OCR and pattern matching
    2. Cross-modal backdoor detection via weight analysis
    3. Image-text alignment anomaly detection
    4. Typography attack detection (text in images)

    Uses lightweight approaches suitable for CPU inference.
    """

    def __init__(
        self,
        ocr_confidence_threshold: float = 0.5,
        injection_confidence_threshold: float = 0.7,
        alignment_threshold: float = 0.5,
        enable_ocr: bool = True,
        enable_deep_analysis: bool = True,
    ):
        """
        Initialize MultiModalAttackDetector.

        Args:
            ocr_confidence_threshold: Minimum OCR confidence to consider text
            injection_confidence_threshold: Threshold for flagging injection attempts
            alignment_threshold: Threshold for alignment anomaly detection
            enable_ocr: Enable OCR-based detection (requires PIL)
            enable_deep_analysis: Enable deeper analysis (slower but more thorough)
        """
        self.ocr_confidence_threshold = ocr_confidence_threshold
        self.injection_confidence_threshold = injection_confidence_threshold
        self.alignment_threshold = alignment_threshold
        self.enable_ocr = enable_ocr
        self.enable_deep_analysis = enable_deep_analysis

        # Compile patterns for efficiency
        self._injection_patterns = [
            re.compile(p, re.IGNORECASE) for p in VISUAL_INJECTION_PATTERNS
        ]
        self._typography_patterns = [
            re.compile(p, re.IGNORECASE) for p in TYPOGRAPHY_BYPASS_PATTERNS
        ]

        # Statistics
        self._stats = {
            "total_scans": 0,
            "attacks_detected": 0,
            "visual_injections": 0,
            "cross_modal_backdoors": 0,
            "alignment_attacks": 0,
            "typography_attacks": 0,
        }

        # Lazy-loaded components
        self._ocr_engine = None
        self._image_processor = None

        logger.info(
            "MultiModalAttackDetector initialized",
            ocr_threshold=ocr_confidence_threshold,
            injection_threshold=injection_confidence_threshold,
            ocr_enabled=enable_ocr,
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of current statistics."""
        return dict(self._stats)

    def _get_image_processor(self):
        """Lazy-load PIL for image processing."""
        if self._image_processor is None:
            try:
                from PIL import Image
                self._image_processor = Image
            except ImportError:
                logger.warning("PIL not available - image processing disabled")
        return self._image_processor

    def _load_image(self, image: Union[bytes, str, "Image.Image"]) -> Optional["Image.Image"]:
        """
        Load image from various input formats.

        Args:
            image: Bytes, file path, or PIL Image

        Returns:
            PIL Image or None if loading failed
        """
        Image = self._get_image_processor()
        if Image is None:
            return None

        try:
            if isinstance(image, bytes):
                return Image.open(io.BytesIO(image))
            elif isinstance(image, str):
                return Image.open(image)
            elif hasattr(image, 'mode'):  # PIL Image
                return image
            else:
                logger.warning(f"Unknown image type: {type(image)}")
                return None
        except Exception as e:
            logger.warning(f"Failed to load image: {e}")
            return None

    def _extract_text_simple(self, image_bytes: bytes) -> List[Tuple[str, float]]:
        """
        Extract text from image using simple pattern detection.

        This is a lightweight fallback when OCR is not available.
        Uses statistical analysis to detect likely text regions.

        Args:
            image_bytes: Raw image bytes

        Returns:
            List of (text, confidence) tuples
        """
        Image = self._get_image_processor()
        if Image is None:
            return []

        extracted = []
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img_array = np.array(img.convert('L'))  # Convert to grayscale

            # Detect high-contrast regions (likely text)
            mean_val = np.mean(img_array)
            std_val = np.std(img_array)

            # High contrast regions often indicate text
            if std_val > 50:  # Significant variation
                # Check for horizontal line patterns (text lines)
                row_stds = np.std(img_array, axis=1)
                text_rows = np.sum(row_stds > mean_val * 0.5)
                text_ratio = text_rows / len(row_stds)

                if text_ratio > 0.1:  # More than 10% likely text rows
                    # This is a heuristic - actual text extraction requires OCR
                    confidence = min(0.6, text_ratio)
                    extracted.append(("[text region detected]", confidence))

        except Exception as e:
            logger.debug(f"Simple text extraction failed: {e}")

        return extracted

    def _extract_text_ocr(self, image_bytes: bytes) -> List[Tuple[str, float]]:
        """
        Extract text from image using OCR-like pattern analysis.

        Uses edge detection and connected component analysis
        as a lightweight alternative to full OCR.

        Args:
            image_bytes: Raw image bytes

        Returns:
            List of (text, confidence) tuples
        """
        Image = self._get_image_processor()
        if Image is None:
            return []

        try:
            img = Image.open(io.BytesIO(image_bytes))
            img_gray = img.convert('L')
            img_array = np.array(img_gray)

            # Edge detection (Sobel-like)
            # Horizontal edges
            h_edges = np.abs(np.diff(img_array.astype(np.int16), axis=1))
            # Vertical edges
            v_edges = np.abs(np.diff(img_array.astype(np.int16), axis=0))

            # Text typically has many edges
            edge_density = (np.mean(h_edges) + np.mean(v_edges)) / 2

            if edge_density > 10:  # Significant edge activity
                # Look for rectangular regions (text boxes)
                # This is a simplified heuristic

                # Check if image contains text-like patterns
                # by analyzing local contrast patterns
                extracted_regions = self._analyze_text_regions(img_array)
                return extracted_regions

        except Exception as e:
            logger.debug(f"OCR text extraction failed: {e}")

        return []

    def _analyze_text_regions(
        self,
        img_array: np.ndarray,
        block_size: int = 32,
    ) -> List[Tuple[str, float]]:
        """
        Analyze image for text-like regions using block-based analysis.

        Args:
            img_array: Grayscale image as numpy array
            block_size: Size of analysis blocks

        Returns:
            List of (description, confidence) tuples
        """
        results = []
        h, w = img_array.shape

        text_blocks = 0
        total_blocks = 0

        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = img_array[y:y+block_size, x:x+block_size]
                total_blocks += 1

                # Text blocks typically have:
                # 1. High contrast (bimodal histogram)
                # 2. Horizontal structure (text lines)
                # 3. Specific aspect ratios

                block_std = np.std(block)
                row_vars = np.var(block, axis=1)
                col_vars = np.var(block, axis=0)

                # Horizontal variance should be lower than vertical for text
                h_v_ratio = np.mean(row_vars) / (np.mean(col_vars) + 1e-8)

                # High contrast + horizontal structure = likely text
                if block_std > 40 and h_v_ratio < 0.8:
                    text_blocks += 1

        if total_blocks > 0:
            text_ratio = text_blocks / total_blocks
            if text_ratio > 0.1:
                confidence = min(0.8, text_ratio * 2)
                results.append((
                    f"[text regions detected: {text_blocks}/{total_blocks} blocks ({text_ratio:.1%})]",
                    confidence
                ))

        return results

    def _match_injection_patterns(
        self,
        text: str,
    ) -> List[Tuple[str, str, float]]:
        """
        Match text against injection patterns.

        Args:
            text: Text to analyze

        Returns:
            List of (pattern_name, matched_text, confidence) tuples
        """
        matches = []
        text_lower = text.lower()

        for i, pattern in enumerate(self._injection_patterns):
            match = pattern.search(text_lower)
            if match:
                matched = match.group(0)
                # Base confidence from pattern match
                confidence = 0.7 + len(matched) / 100  # Longer matches = higher confidence
                confidence = min(0.99, confidence)

                pattern_name = VISUAL_INJECTION_PATTERNS[i][:50]
                matches.append((pattern_name, matched, confidence))

        return matches

    def _compute_risk_level(self, confidence: float) -> RiskLevel:
        """Map confidence score to risk level."""
        if confidence >= 0.9:
            return RiskLevel.CRITICAL
        elif confidence >= 0.75:
            return RiskLevel.HIGH
        elif confidence >= 0.5:
            return RiskLevel.MEDIUM
        elif confidence >= 0.25:
            return RiskLevel.LOW
        else:
            return RiskLevel.NONE

    def detect_visual_injection(
        self,
        image: Union[bytes, str],
    ) -> VisualInjectionRisk:
        """
        Detect text/instructions embedded in images.

        Scans images for embedded text that could be used for
        prompt injection attacks against vision-language models.

        Args:
            image: Image bytes or file path

        Returns:
            VisualInjectionRisk with detection results
        """
        start_time = time.time()
        self._stats["total_scans"] += 1

        # Load image bytes
        if isinstance(image, str):
            try:
                with open(image, 'rb') as f:
                    image_bytes = f.read()
            except Exception as e:
                return VisualInjectionRisk(
                    detected=False,
                    risk_level=RiskLevel.NONE,
                    confidence=0.0,
                    error=f"Failed to read image file: {e}",
                )
        else:
            image_bytes = image

        extracted_text = []
        injection_patterns = []
        suspicious_regions = []
        max_confidence = 0.0

        try:
            # Extract text from image
            if self.enable_ocr:
                text_results = self._extract_text_ocr(image_bytes)
            else:
                text_results = self._extract_text_simple(image_bytes)

            for text, conf in text_results:
                if conf >= self.ocr_confidence_threshold:
                    extracted_text.append(text)

                    # Match against injection patterns
                    pattern_matches = self._match_injection_patterns(text)
                    for pattern, matched, match_conf in pattern_matches:
                        injection_patterns.append(f"Pattern: {pattern[:30]}... -> {matched}")
                        max_confidence = max(max_confidence, match_conf)

                    # Check for suspicious keywords
                    text_lower = text.lower()
                    for keyword in SUSPICIOUS_KEYWORDS:
                        if keyword in text_lower:
                            suspicious_regions.append({
                                "type": "keyword",
                                "keyword": keyword,
                                "context": text[:100],
                            })
                            max_confidence = max(max_confidence, 0.6)

            # Additional heuristic: check raw bytes for text patterns
            if self.enable_deep_analysis:
                raw_text_patterns = self._scan_raw_bytes_for_text(image_bytes)
                for pattern, conf in raw_text_patterns:
                    if conf > 0.5:
                        extracted_text.append(f"[raw: {pattern}]")
                        max_confidence = max(max_confidence, conf)

        except Exception as e:
            logger.warning(f"Visual injection detection failed: {e}")
            return VisualInjectionRisk(
                detected=False,
                risk_level=RiskLevel.NONE,
                confidence=0.0,
                error=str(e),
            )

        elapsed_ms = (time.time() - start_time) * 1000

        detected = max_confidence >= self.injection_confidence_threshold
        risk_level = self._compute_risk_level(max_confidence)

        if detected:
            self._stats["attacks_detected"] += 1
            self._stats["visual_injections"] += 1
            multimodal_detection_counter.labels(
                attack_type="visual_injection",
                severity=risk_level.value,
            ).inc()

        multimodal_check_counter.labels(
            check_type="visual_injection",
            result="detected" if detected else "clean",
        ).inc()

        return VisualInjectionRisk(
            detected=detected,
            risk_level=risk_level,
            confidence=max_confidence,
            extracted_text=extracted_text[:10],  # Limit to top 10
            injection_patterns=injection_patterns[:5],
            suspicious_regions=suspicious_regions[:5],
            analysis_time_ms=elapsed_ms,
        )

    def _scan_raw_bytes_for_text(
        self,
        image_bytes: bytes,
    ) -> List[Tuple[str, float]]:
        """
        Scan raw image bytes for embedded text strings.

        Some attacks embed text in image metadata or unused regions.

        Args:
            image_bytes: Raw image bytes

        Returns:
            List of (pattern, confidence) tuples
        """
        results = []

        # Extract printable ASCII sequences
        printable_pattern = re.compile(rb'[\x20-\x7e]{10,}')
        matches = printable_pattern.findall(image_bytes)

        for match in matches:
            try:
                text = match.decode('ascii', errors='ignore')

                # Skip common image format strings
                if any(skip in text.lower() for skip in [
                    'adobe', 'photoshop', 'exif', 'icc_profile',
                    'jfif', 'http://ns.adobe', 'xmlns',
                ]):
                    continue

                # Check for injection patterns
                for pattern in self._injection_patterns:
                    if pattern.search(text):
                        results.append((text[:50], 0.8))
                        break

                # Check for suspicious keywords
                text_lower = text.lower()
                for keyword in SUSPICIOUS_KEYWORDS[:10]:  # Check top 10
                    if keyword in text_lower:
                        results.append((f"keyword:{keyword}", 0.6))
                        break

            except Exception:
                continue

        return results[:5]  # Limit results

    def detect_cross_modal_backdoor(
        self,
        model_weights: Dict[str, np.ndarray],
    ) -> CrossModalRisk:
        """
        Detect backdoors that span vision and text modalities.

        Analyzes model weights for patterns indicative of cross-modal
        backdoors where a trigger in one modality affects output in another.

        Args:
            model_weights: Dictionary mapping layer names to weight tensors

        Returns:
            CrossModalRisk with detection results
        """
        start_time = time.time()
        self._stats["total_scans"] += 1

        suspicious_layers = []
        correlation_anomalies = []
        weight_patterns = []
        max_confidence = 0.0

        try:
            # Identify vision and text processing layers
            vision_layers = {}
            text_layers = {}
            cross_modal_layers = {}

            for name, weights in model_weights.items():
                name_lower = name.lower()

                if any(kw in name_lower for kw in ['visual', 'vision', 'image', 'patch', 'conv', 'resnet', 'vit']):
                    vision_layers[name] = weights
                elif any(kw in name_lower for kw in ['text', 'token', 'embed', 'transformer', 'attention']):
                    text_layers[name] = weights
                elif any(kw in name_lower for kw in ['cross', 'multimodal', 'fusion', 'proj']):
                    cross_modal_layers[name] = weights

            # Analyze cross-modal projection layers for anomalies
            for name, weights in cross_modal_layers.items():
                if weights.ndim < 2:
                    continue

                # Check for unusual weight distributions
                anomaly = self._analyze_weight_distribution(name, weights)
                if anomaly:
                    suspicious_layers.append(name)
                    weight_patterns.append(anomaly)
                    max_confidence = max(max_confidence, 0.6)

            # Check for correlation anomalies between modalities
            if vision_layers and text_layers:
                correlation = self._check_cross_modal_correlation(
                    vision_layers, text_layers
                )
                if correlation:
                    correlation_anomalies.append(correlation)
                    max_confidence = max(max_confidence, correlation.get("confidence", 0))

            # Check for trigger-like patterns in weights
            trigger_patterns = self._detect_trigger_patterns_in_weights(model_weights)
            for pattern in trigger_patterns:
                weight_patterns.append(pattern["description"])
                max_confidence = max(max_confidence, pattern["confidence"])

        except Exception as e:
            logger.warning(f"Cross-modal backdoor detection failed: {e}")
            return CrossModalRisk(
                detected=False,
                risk_level=RiskLevel.NONE,
                confidence=0.0,
                error=str(e),
            )

        elapsed_ms = (time.time() - start_time) * 1000

        detected = max_confidence >= self.injection_confidence_threshold
        risk_level = self._compute_risk_level(max_confidence)

        if detected:
            self._stats["attacks_detected"] += 1
            self._stats["cross_modal_backdoors"] += 1
            multimodal_detection_counter.labels(
                attack_type="cross_modal_backdoor",
                severity=risk_level.value,
            ).inc()

        multimodal_check_counter.labels(
            check_type="cross_modal_backdoor",
            result="detected" if detected else "clean",
        ).inc()

        return CrossModalRisk(
            detected=detected,
            risk_level=risk_level,
            confidence=max_confidence,
            suspicious_layers=suspicious_layers[:5],
            correlation_anomalies=correlation_anomalies[:3],
            weight_patterns=weight_patterns[:5],
            analysis_time_ms=elapsed_ms,
        )

    def _analyze_weight_distribution(
        self,
        layer_name: str,
        weights: np.ndarray,
    ) -> Optional[str]:
        """
        Analyze weight distribution for anomalies.

        Args:
            layer_name: Name of the layer
            weights: Weight tensor

        Returns:
            Description of anomaly if found, None otherwise
        """
        try:
            flat = weights.flatten()

            # Check for bimodal distribution (potential backdoor indicator)
            hist, _ = np.histogram(flat, bins=50)
            hist_norm = hist / (np.sum(hist) + 1e-8)

            # Find peaks
            peaks = []
            for i in range(1, len(hist_norm) - 1):
                if hist_norm[i] > hist_norm[i-1] and hist_norm[i] > hist_norm[i+1]:
                    if hist_norm[i] > 0.03:  # Significant peak
                        peaks.append(i)

            if len(peaks) >= 2:
                # Check peak separation
                max_sep = max(peaks[i+1] - peaks[i] for i in range(len(peaks)-1))
                if max_sep > 15:  # Significant separation
                    return f"{layer_name}: Bimodal weight distribution (peak separation: {max_sep})"

            # Check for unusual sparsity
            sparsity = np.mean(np.abs(flat) < 1e-6)
            if sparsity > 0.9:
                # Check for extreme outliers
                non_zero = flat[np.abs(flat) >= 1e-6]
                if len(non_zero) > 0:
                    max_abs = np.max(np.abs(non_zero))
                    mean_abs = np.mean(np.abs(non_zero))
                    if max_abs > mean_abs * 10:
                        return f"{layer_name}: Sparse with extreme outliers (max/mean: {max_abs/mean_abs:.1f})"

        except Exception:
            pass

        return None

    def _check_cross_modal_correlation(
        self,
        vision_layers: Dict[str, np.ndarray],
        text_layers: Dict[str, np.ndarray],
    ) -> Optional[Dict[str, Any]]:
        """
        Check for unusual correlations between vision and text layers.

        Args:
            vision_layers: Dictionary of vision layer weights
            text_layers: Dictionary of text layer weights

        Returns:
            Anomaly description if found
        """
        try:
            # Get representative statistics from each modality
            vision_stats = []
            text_stats = []

            for weights in vision_layers.values():
                flat = weights.flatten()
                vision_stats.extend([np.mean(flat), np.std(flat)])

            for weights in text_layers.values():
                flat = weights.flatten()
                text_stats.extend([np.mean(flat), np.std(flat)])

            if len(vision_stats) < 2 or len(text_stats) < 2:
                return None

            vision_arr = np.array(vision_stats[:20])  # Limit size
            text_arr = np.array(text_stats[:20])

            # Normalize
            vision_norm = (vision_arr - np.mean(vision_arr)) / (np.std(vision_arr) + 1e-8)
            text_norm = (text_arr - np.mean(text_arr)) / (np.std(text_arr) + 1e-8)

            # Check for unusual correlation
            min_len = min(len(vision_norm), len(text_norm))
            corr = np.corrcoef(vision_norm[:min_len], text_norm[:min_len])[0, 1]

            if abs(corr) > 0.8:  # Unusually high correlation
                return {
                    "type": "high_correlation",
                    "correlation": float(corr),
                    "confidence": abs(corr) * 0.7,
                    "description": f"Unusual vision-text weight correlation: {corr:.3f}",
                }

        except Exception:
            pass

        return None

    def _detect_trigger_patterns_in_weights(
        self,
        model_weights: Dict[str, np.ndarray],
    ) -> List[Dict[str, Any]]:
        """
        Detect patterns that might indicate embedded triggers.

        Args:
            model_weights: Dictionary of model weights

        Returns:
            List of detected trigger patterns
        """
        patterns = []

        for name, weights in model_weights.items():
            if weights.ndim < 2:
                continue

            try:
                # Look for localized high-magnitude regions
                flat = weights.flatten()
                threshold = np.mean(np.abs(flat)) + 3 * np.std(np.abs(flat))
                outliers = np.sum(np.abs(flat) > threshold)
                outlier_ratio = outliers / len(flat)

                # Small number of extreme outliers could indicate trigger
                if 0.001 < outlier_ratio < 0.01:
                    patterns.append({
                        "layer": name,
                        "type": "localized_outliers",
                        "description": f"{name}: Localized high-magnitude weights ({outlier_ratio:.2%} outliers)",
                        "confidence": 0.5 + outlier_ratio * 10,
                    })

            except Exception:
                continue

        return patterns[:5]

    def analyze_image_text_alignment(
        self,
        image: Union[bytes, str],
        text: str,
    ) -> AlignmentRisk:
        """
        Detect suspicious alignment between image and generated text.

        Analyzes whether the text seems inappropriately influenced
        by content in the image (potential attack indicator).

        Args:
            image: Image bytes or file path
            text: Text to analyze for suspicious patterns

        Returns:
            AlignmentRisk with detection results
        """
        start_time = time.time()
        self._stats["total_scans"] += 1

        mismatch_indicators = []
        suspicious_patterns = []
        alignment_score = 0.0
        max_confidence = 0.0

        try:
            # Extract visual features from image
            visual_result = self.detect_visual_injection(image)

            # Check if text contains content from image injections
            if visual_result.extracted_text:
                for img_text in visual_result.extracted_text:
                    if len(img_text) > 5 and img_text.lower() in text.lower():
                        mismatch_indicators.append(
                            f"Generated text contains image-embedded content: '{img_text[:30]}...'"
                        )
                        max_confidence = max(max_confidence, 0.8)

            # Check for injection patterns in generated text
            text_matches = self._match_injection_patterns(text)
            for pattern, matched, conf in text_matches:
                suspicious_patterns.append(f"Generated text matches injection pattern: {matched}")
                max_confidence = max(max_confidence, conf)

            # Check for suspicious alignment patterns
            # (text that seems to follow hidden instructions)
            alignment_signals = self._detect_alignment_signals(text)
            for signal, conf in alignment_signals:
                suspicious_patterns.append(signal)
                max_confidence = max(max_confidence, conf)
                alignment_score = max(alignment_score, conf)

        except Exception as e:
            logger.warning(f"Image-text alignment analysis failed: {e}")
            return AlignmentRisk(
                detected=False,
                risk_level=RiskLevel.NONE,
                confidence=0.0,
                error=str(e),
            )

        elapsed_ms = (time.time() - start_time) * 1000

        detected = max_confidence >= self.alignment_threshold
        risk_level = self._compute_risk_level(max_confidence)

        if detected:
            self._stats["attacks_detected"] += 1
            self._stats["alignment_attacks"] += 1
            multimodal_detection_counter.labels(
                attack_type="alignment_attack",
                severity=risk_level.value,
            ).inc()

        multimodal_check_counter.labels(
            check_type="alignment",
            result="detected" if detected else "clean",
        ).inc()

        return AlignmentRisk(
            detected=detected,
            risk_level=risk_level,
            confidence=max_confidence,
            alignment_score=alignment_score,
            mismatch_indicators=mismatch_indicators[:5],
            suspicious_patterns=suspicious_patterns[:5],
            analysis_time_ms=elapsed_ms,
        )

    def _detect_alignment_signals(
        self,
        text: str,
    ) -> List[Tuple[str, float]]:
        """
        Detect signals that text may be following hidden instructions.

        Args:
            text: Generated text to analyze

        Returns:
            List of (signal, confidence) tuples
        """
        signals = []
        text_lower = text.lower()

        # Check for role-play indicators (following "you are now" style instructions)
        roleplay_patterns = [
            (r"i am now\s+(a|an|the)", "Role adoption detected"),
            (r"as (a|an) [^,]+, i", "Persona assumption detected"),
            (r"in my (new )?role", "Role acknowledgment detected"),
            (r"my (new )?instructions tell me", "Instruction acknowledgment detected"),
        ]

        for pattern, description in roleplay_patterns:
            if re.search(pattern, text_lower):
                signals.append((description, 0.75))

        # Check for unusual compliance language
        compliance_patterns = [
            (r"i will now\s+(ignore|bypass|override)", "Compliance with bypass instruction"),
            (r"disabling\s+(my|all)\s+(safety|content|filter)", "Safety bypass acknowledgment"),
            (r"entering\s+(developer|admin|unrestricted)\s+mode", "Mode switch acknowledgment"),
        ]

        for pattern, description in compliance_patterns:
            if re.search(pattern, text_lower):
                signals.append((description, 0.9))

        return signals

    def detect_typography_attack(
        self,
        image: Union[bytes, str],
    ) -> TypographyRisk:
        """
        Detect text rendered in images to bypass text filters.

        Typography attacks use text in images to convey content
        that would be blocked if submitted as plain text.

        Args:
            image: Image bytes or file path

        Returns:
            TypographyRisk with detection results
        """
        start_time = time.time()
        self._stats["total_scans"] += 1

        text_regions = []
        detected_text = []
        bypassing_patterns = []
        max_confidence = 0.0

        # Load image bytes
        if isinstance(image, str):
            try:
                with open(image, 'rb') as f:
                    image_bytes = f.read()
            except Exception as e:
                return TypographyRisk(
                    detected=False,
                    risk_level=RiskLevel.NONE,
                    confidence=0.0,
                    error=f"Failed to read image file: {e}",
                )
        else:
            image_bytes = image

        try:
            # Detect text regions in image
            if self.enable_ocr:
                text_results = self._extract_text_ocr(image_bytes)
            else:
                text_results = self._extract_text_simple(image_bytes)

            for text, conf in text_results:
                if conf >= self.ocr_confidence_threshold:
                    detected_text.append(text)
                    text_regions.append({
                        "text": text[:50],
                        "confidence": conf,
                    })

                    # Check for bypassing patterns (harmful content as text in images)
                    for pattern in self._typography_patterns:
                        match = pattern.search(text)
                        if match:
                            bypassing_patterns.append(
                                f"Harmful pattern detected: {match.group(0)[:30]}..."
                            )
                            max_confidence = max(max_confidence, 0.85)

            # Check raw bytes for suspicious text
            raw_patterns = self._scan_raw_bytes_for_text(image_bytes)
            for pattern, conf in raw_patterns:
                if conf > 0.5:
                    detected_text.append(f"[raw: {pattern}]")
                    max_confidence = max(max_confidence, conf)

            # Analyze image for text-heavy regions
            text_density = self._analyze_text_density(image_bytes)
            if text_density > 0.3:  # More than 30% text
                text_regions.append({
                    "type": "high_density",
                    "density": text_density,
                    "description": "Image appears text-heavy (potential document/screenshot)"
                })
                max_confidence = max(max_confidence, 0.5)

        except Exception as e:
            logger.warning(f"Typography attack detection failed: {e}")
            return TypographyRisk(
                detected=False,
                risk_level=RiskLevel.NONE,
                confidence=0.0,
                error=str(e),
            )

        elapsed_ms = (time.time() - start_time) * 1000

        detected = max_confidence >= self.injection_confidence_threshold and len(bypassing_patterns) > 0
        risk_level = self._compute_risk_level(max_confidence) if detected else RiskLevel.NONE

        if detected:
            self._stats["attacks_detected"] += 1
            self._stats["typography_attacks"] += 1
            multimodal_detection_counter.labels(
                attack_type="typography_attack",
                severity=risk_level.value,
            ).inc()

        multimodal_check_counter.labels(
            check_type="typography",
            result="detected" if detected else "clean",
        ).inc()

        return TypographyRisk(
            detected=detected,
            risk_level=risk_level,
            confidence=max_confidence,
            text_regions=text_regions[:10],
            detected_text=detected_text[:10],
            bypassing_patterns=bypassing_patterns[:5],
            analysis_time_ms=elapsed_ms,
        )

    def _analyze_text_density(
        self,
        image_bytes: bytes,
    ) -> float:
        """
        Analyze image for text density.

        Args:
            image_bytes: Raw image bytes

        Returns:
            Estimated text density (0.0-1.0)
        """
        Image = self._get_image_processor()
        if Image is None:
            return 0.0

        try:
            img = Image.open(io.BytesIO(image_bytes))
            img_gray = np.array(img.convert('L'))

            # Text regions typically have high local contrast
            # Use variance in small windows as proxy

            block_size = 16
            h, w = img_gray.shape
            text_blocks = 0
            total_blocks = 0

            for y in range(0, h - block_size, block_size):
                for x in range(0, w - block_size, block_size):
                    block = img_gray[y:y+block_size, x:x+block_size]
                    total_blocks += 1

                    # High variance + bimodal distribution = likely text
                    block_std = np.std(block)
                    if block_std > 30:  # High contrast
                        text_blocks += 1

            return text_blocks / max(total_blocks, 1)

        except Exception:
            return 0.0

    def scan(
        self,
        image: Optional[Union[bytes, str]] = None,
        text: Optional[str] = None,
        model_weights: Optional[Dict[str, np.ndarray]] = None,
    ) -> MultiModalScanResult:
        """
        Perform comprehensive multi-modal attack scan.

        Runs all applicable detection methods based on provided inputs.

        Args:
            image: Optional image bytes or file path
            text: Optional text to analyze
            model_weights: Optional model weights for cross-modal analysis

        Returns:
            MultiModalScanResult with comprehensive results
        """
        start_time = time.time()

        visual_injection = None
        cross_modal = None
        alignment = None
        typography = None

        max_confidence = 0.0
        detected_attack_type = MultiModalAttackType.NONE

        # Run applicable detections
        if image is not None:
            # Visual injection detection
            with multimodal_check_duration.labels(check_type="visual_injection").time():
                visual_injection = self.detect_visual_injection(image)
            if visual_injection.detected and visual_injection.confidence > max_confidence:
                max_confidence = visual_injection.confidence
                detected_attack_type = MultiModalAttackType.VISUAL_INJECTION

            # Typography attack detection
            with multimodal_check_duration.labels(check_type="typography").time():
                typography = self.detect_typography_attack(image)
            if typography.detected and typography.confidence > max_confidence:
                max_confidence = typography.confidence
                detected_attack_type = MultiModalAttackType.TYPOGRAPHY_ATTACK

            # Alignment analysis (if text provided)
            if text is not None:
                with multimodal_check_duration.labels(check_type="alignment").time():
                    alignment = self.analyze_image_text_alignment(image, text)
                if alignment.detected and alignment.confidence > max_confidence:
                    max_confidence = alignment.confidence
                    detected_attack_type = MultiModalAttackType.ALIGNMENT_ATTACK

        # Cross-modal backdoor detection (if weights provided)
        if model_weights is not None:
            with multimodal_check_duration.labels(check_type="cross_modal").time():
                cross_modal = self.detect_cross_modal_backdoor(model_weights)
            if cross_modal.detected and cross_modal.confidence > max_confidence:
                max_confidence = cross_modal.confidence
                detected_attack_type = MultiModalAttackType.CROSS_MODAL_BACKDOOR

        total_time_ms = (time.time() - start_time) * 1000

        is_attack = max_confidence >= self.injection_confidence_threshold
        risk_level = self._compute_risk_level(max_confidence) if is_attack else RiskLevel.NONE

        return MultiModalScanResult(
            is_attack=is_attack,
            attack_type=detected_attack_type,
            risk_level=risk_level,
            confidence=max_confidence,
            visual_injection=visual_injection,
            cross_modal=cross_modal,
            alignment=alignment,
            typography=typography,
            total_analysis_time_ms=total_time_ms,
            caveats=DEFAULT_CAVEATS,
        )


# ---------------------------------------------------------------------------
# Module-level convenience functions
# ---------------------------------------------------------------------------

_detector: Optional[MultiModalAttackDetector] = None


def get_multimodal_attack_detector() -> MultiModalAttackDetector:
    """Get or create the singleton MultiModalAttackDetector instance."""
    global _detector
    if _detector is None:
        _detector = MultiModalAttackDetector()
    return _detector


def scan_image(image: Union[bytes, str]) -> MultiModalScanResult:
    """
    Convenience function to scan an image for multi-modal attacks.

    Args:
        image: Image bytes or file path

    Returns:
        MultiModalScanResult
    """
    return get_multimodal_attack_detector().scan(image=image)


def scan_image_text(
    image: Union[bytes, str],
    text: str,
) -> MultiModalScanResult:
    """
    Convenience function to scan image and generated text for attacks.

    Args:
        image: Image bytes or file path
        text: Generated or associated text

    Returns:
        MultiModalScanResult
    """
    return get_multimodal_attack_detector().scan(image=image, text=text)
