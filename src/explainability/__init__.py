"""
Model explainability module for Tamandua ML service.

Provides transparency into model predictions using:
- SHAP (SHapley Additive exPlanations)
- LIME (Local Interpretable Model-agnostic Explanations)
- Byte-level importance analysis
- Interactive visualizations
"""

from .shap_explainer import SHAPExplainer
from .lime_explainer import LIMEExplainer
from .byte_importance import ByteImportanceAnalyzer
from .visualization import ExplainabilityVisualizer

__all__ = [
    "SHAPExplainer",
    "LIMEExplainer",
    "ByteImportanceAnalyzer",
    "ExplainabilityVisualizer",
]
