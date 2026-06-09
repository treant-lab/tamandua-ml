"""
ML-based detection rule generation from threat hunting campaigns.

This module provides functionality to analyze successful hunt findings,
extract common patterns, generate detection rules (YARA, Sigma, ML-based),
optimize them for precision/recall, and deploy them to the detection engine.
"""

from .feature_extractor import FeatureExtractor, ExtractedFeatures
from .rule_generator import RuleGenerator, GeneratedRule
from .optimizer import RuleOptimizer, OptimizationResult, default_evaluator

__all__ = [
    "FeatureExtractor",
    "ExtractedFeatures",
    "RuleGenerator",
    "GeneratedRule",
    "RuleOptimizer",
    "OptimizationResult",
    "default_evaluator",
]
