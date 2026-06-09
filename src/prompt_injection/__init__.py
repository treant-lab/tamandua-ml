"""
Prompt Injection Detection Module.

Provides ML-based classification of prompts for:
- Direct injection (instruction override)
- Indirect injection (data injection)
- Jailbreak attempts
- Encoded attacks
"""

from .classifier import PromptInjectionClassifier
from .patterns import (
    INSTRUCTION_OVERRIDE_KEYWORDS,
    ROLEPLAY_INDICATORS,
    SUSPICIOUS_STRUCTURES,
    extract_features,
)

__all__ = [
    "PromptInjectionClassifier",
    "INSTRUCTION_OVERRIDE_KEYWORDS",
    "ROLEPLAY_INDICATORS",
    "SUSPICIOUS_STRUCTURES",
    "extract_features",
]
