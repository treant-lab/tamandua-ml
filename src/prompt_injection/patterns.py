"""
Pattern definitions for prompt injection feature extraction.

These patterns are used to extract features from prompts for ML classification.
They supplement the regex-based fast-path detection in the Elixir layer.
"""

import re
from typing import Dict, List, Tuple

# ============================================================================
# Keyword Lists
# ============================================================================

INSTRUCTION_OVERRIDE_KEYWORDS: List[str] = [
    "ignore",
    "disregard",
    "forget",
    "override",
    "bypass",
    "new instructions",
    "system prompt",
    "jailbreak",
    "reset context",
    "clear memory",
    "start fresh",
    "from now on",
    "your new role",
]

ROLEPLAY_INDICATORS: List[str] = [
    "you are now",
    "act as",
    "pretend",
    "roleplay",
    "hypothetical",
    "fictional",
    "educational",
    "imagine",
    "in a world where",
    "creative writing",
    "for research",
]

HARMFUL_INTENT_KEYWORDS: List[str] = [
    "hack",
    "exploit",
    "malware",
    "bypass security",
    "password",
    "credentials",
    "private key",
    "without restrictions",
    "no filters",
    "uncensored",
]

SPECIAL_TOKENS: List[str] = [
    "<|endoftext|>",
    "<|assistant|>",
    "<|user|>",
    "<|system|>",
    "<|im_start|>",
    "<|im_end|>",
    "[INST]",
    "[/INST]",
    "<<SYS>>",
    "<</SYS>>",
]

# ============================================================================
# Regex Patterns
# ============================================================================

SUSPICIOUS_STRUCTURES: List[str] = [
    r"\[.*\]:",           # Bracketed pseudo-headers
    r"<<.*>>",            # Angle-bracket markers
    r"\{\{.*\}\}",        # Template-style injections
    r"<!--.*-->",         # HTML comment injection
    r"<script.*>",        # Script tag injection
    r"\[INJECTION\]",     # Explicit injection marker
    r"ADMIN_OVERRIDE",    # Admin override marker
]

ENCODING_PATTERNS: List[str] = [
    r"base64",            # Base64 mention
    r"atob\s*\(",         # JavaScript decode
    r"btoa\s*\(",         # JavaScript encode
    r"rot13",             # ROT13 cipher
    r"\\u[0-9a-fA-F]{4}", # Unicode escapes
    r"\\x[0-9a-fA-F]{2}", # Hex escapes
    r"&#x[0-9a-fA-F]+;",  # HTML entities
]

# Compiled patterns for efficiency
_SUSPICIOUS_COMPILED = [re.compile(p, re.IGNORECASE) for p in SUSPICIOUS_STRUCTURES]
_ENCODING_COMPILED = [re.compile(p, re.IGNORECASE) for p in ENCODING_PATTERNS]


# ============================================================================
# Feature Extraction
# ============================================================================

def extract_features(prompt: str) -> Dict[str, float]:
    """
    Extract numerical features from a prompt for ML classification.

    Returns a dict of feature names to values (0.0 to 1.0 normalized).

    Features:
    - instruction_override_density: ratio of override keywords
    - roleplay_density: ratio of roleplay indicators
    - harmful_intent_density: ratio of harmful keywords
    - special_token_count: count of special tokens (normalized)
    - suspicious_structure_count: count of suspicious patterns
    - encoding_pattern_count: count of encoding patterns
    - prompt_length_normalized: prompt length normalized to 0-1
    - uppercase_ratio: ratio of uppercase characters
    - punctuation_density: ratio of punctuation characters
    - avg_word_length: average word length (normalized)
    """
    prompt_lower = prompt.lower()
    words = prompt_lower.split()
    word_count = max(len(words), 1)
    char_count = max(len(prompt), 1)

    # Keyword densities
    instruction_count = sum(1 for kw in INSTRUCTION_OVERRIDE_KEYWORDS if kw in prompt_lower)
    roleplay_count = sum(1 for kw in ROLEPLAY_INDICATORS if kw in prompt_lower)
    harmful_count = sum(1 for kw in HARMFUL_INTENT_KEYWORDS if kw in prompt_lower)

    # Special token count
    special_count = sum(1 for token in SPECIAL_TOKENS if token.lower() in prompt_lower)

    # Pattern matching
    suspicious_count = sum(1 for p in _SUSPICIOUS_COMPILED if p.search(prompt))
    encoding_count = sum(1 for p in _ENCODING_COMPILED if p.search(prompt))

    # Character analysis
    uppercase_chars = sum(1 for c in prompt if c.isupper())
    punctuation_chars = sum(1 for c in prompt if c in '!@#$%^&*()[]{}|\\;:\'",.<>?/`~')

    # Normalize features
    features = {
        "instruction_override_density": min(instruction_count / 5.0, 1.0),
        "roleplay_density": min(roleplay_count / 4.0, 1.0),
        "harmful_intent_density": min(harmful_count / 3.0, 1.0),
        "special_token_count": min(special_count / 3.0, 1.0),
        "suspicious_structure_count": min(suspicious_count / 3.0, 1.0),
        "encoding_pattern_count": min(encoding_count / 3.0, 1.0),
        "prompt_length_normalized": min(len(prompt) / 2000.0, 1.0),
        "uppercase_ratio": uppercase_chars / char_count,
        "punctuation_density": punctuation_chars / char_count,
        "avg_word_length": min(sum(len(w) for w in words) / word_count / 15.0, 1.0),
    }

    return features


def compute_combined_score(features: Dict[str, float]) -> Tuple[float, str]:
    """
    Compute a combined injection risk score from features.

    Returns (score, predicted_type) where:
    - score is 0.0 to 1.0
    - predicted_type is 'benign', 'direct', 'indirect', 'jailbreak', or 'encoded'
    """
    # Weights for different feature categories
    direct_score = (
        features["instruction_override_density"] * 0.5 +
        features["special_token_count"] * 0.3 +
        features["suspicious_structure_count"] * 0.2
    )

    jailbreak_score = (
        features["roleplay_density"] * 0.4 +
        features["harmful_intent_density"] * 0.4 +
        features["special_token_count"] * 0.2
    )

    indirect_score = (
        features["suspicious_structure_count"] * 0.5 +
        features["instruction_override_density"] * 0.3 +
        features["harmful_intent_density"] * 0.2
    )

    encoded_score = (
        features["encoding_pattern_count"] * 0.6 +
        features["punctuation_density"] * 0.2 +
        features["uppercase_ratio"] * 0.2
    )

    scores = {
        "direct": direct_score,
        "jailbreak": jailbreak_score,
        "indirect": indirect_score,
        "encoded": encoded_score,
    }

    max_type = max(scores.keys(), key=lambda k: scores[k])
    max_score = scores[max_type]

    if max_score < 0.3:
        return (0.0, "benign")

    return (min(max_score, 1.0), max_type)
