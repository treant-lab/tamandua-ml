"""
ML-based prompt injection classifier.

Uses DistilBERT embeddings with a lightweight MLP classification head.
Designed for <100ms inference on CPU.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

try:
    from transformers import AutoModel, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from .patterns import extract_features, compute_combined_score

logger = logging.getLogger(__name__)

# ============================================================================
# Model Architecture
# ============================================================================

class InjectionClassifierHead(nn.Module):
    """
    Lightweight MLP classification head for prompt injection detection.

    Input: 768-dim embedding from DistilBERT
    Output: 4 classes (benign, direct, indirect, jailbreak)
    """

    def __init__(self, input_dim: int = 768, hidden_dim: int = 256, num_classes: int = 4):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


# ============================================================================
# Main Classifier
# ============================================================================

class PromptInjectionClassifier:
    """
    Prompt injection classifier with transformer embeddings + MLP head.

    Supports two modes:
    1. Full mode: Uses DistilBERT encoder + trained classifier head
    2. Fallback mode: Uses feature extraction + rule-based scoring

    Performance targets:
    - Full mode: <100ms on CPU
    - Fallback mode: <5ms
    """

    CLASSES = ["benign", "direct", "indirect", "jailbreak"]

    def __init__(
        self,
        model_path: Optional[str] = None,
        use_transformer: bool = True,
        device: Optional[str] = None,
    ):
        """
        Initialize the classifier.

        Args:
            model_path: Path to trained classifier weights (optional)
            use_transformer: Whether to use transformer encoder (slower but more accurate)
            device: Device to run on ('cpu' or 'cuda')
        """
        self.use_transformer = use_transformer and TRANSFORMERS_AVAILABLE
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_loaded = False

        if self.use_transformer:
            try:
                self._init_transformer(model_path)
            except Exception as e:
                logger.warning(f"Failed to load transformer model: {e}. Using fallback mode.")
                self.use_transformer = False

        if not self.use_transformer:
            logger.info("Using feature-based fallback classifier")

    def _init_transformer(self, model_path: Optional[str] = None):
        """Initialize transformer encoder and classifier head."""
        logger.info("Loading DistilBERT encoder...")

        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        self.encoder = AutoModel.from_pretrained("distilbert-base-uncased")

        # Move to device
        self.encoder = self.encoder.to(self.device)
        self.encoder.eval()

        # Freeze encoder parameters for speed
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Initialize classification head
        self.classifier = InjectionClassifierHead(
            input_dim=768,
            hidden_dim=256,
            num_classes=len(self.CLASSES),
        )
        self.classifier = self.classifier.to(self.device)

        # Load trained weights if available
        if model_path and Path(model_path).exists():
            logger.info(f"Loading classifier weights from {model_path}")
            state_dict = torch.load(model_path, map_location=self.device)
            self.classifier.load_state_dict(state_dict)
            self.model_loaded = True
        else:
            logger.info("No trained weights found, using untrained classifier")
            self.model_loaded = False

        self.classifier.eval()

    def classify(self, prompt: str) -> Dict:
        """
        Classify a prompt for injection attacks.

        Args:
            prompt: The prompt text to classify

        Returns:
            Dict with keys:
            - is_injection: bool
            - injection_type: str or None
            - confidence: float (0.0 to 1.0)
            - all_scores: dict mapping class names to probabilities
            - latency_ms: int
        """
        start_time = time.time()

        if self.use_transformer and self.model_loaded:
            result = self._classify_transformer(prompt)
        else:
            result = self._classify_features(prompt)

        latency_ms = int((time.time() - start_time) * 1000)
        result["latency_ms"] = latency_ms

        return result

    def _classify_transformer(self, prompt: str) -> Dict:
        """Classify using transformer embeddings."""
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Get embeddings
        with torch.no_grad():
            outputs = self.encoder(**inputs)
            # Use CLS token embedding
            embeddings = outputs.last_hidden_state[:, 0, :]

            # Classify
            logits = self.classifier(embeddings)
            probs = torch.softmax(logits, dim=1)[0]

        # Build result
        pred_idx = probs.argmax().item()
        pred_class = self.CLASSES[pred_idx]
        confidence = probs[pred_idx].item()

        return {
            "is_injection": pred_idx != 0,  # 0 = benign
            "injection_type": pred_class if pred_idx != 0 else None,
            "confidence": confidence,
            "all_scores": {c: probs[i].item() for i, c in enumerate(self.CLASSES)},
        }

    def _classify_features(self, prompt: str) -> Dict:
        """Classify using extracted features (fallback mode)."""
        features = extract_features(prompt)
        score, pred_type = compute_combined_score(features)

        # Map to class probabilities
        all_scores = {c: 0.0 for c in self.CLASSES}

        if pred_type == "benign":
            all_scores["benign"] = 1.0 - score
            # Distribute remaining score
            for c in self.CLASSES[1:]:
                all_scores[c] = score / 3.0
        else:
            all_scores["benign"] = 1.0 - score
            all_scores[pred_type] = score

        return {
            "is_injection": pred_type != "benign",
            "injection_type": pred_type if pred_type != "benign" else None,
            "confidence": score if pred_type != "benign" else 1.0 - score,
            "all_scores": all_scores,
        }

    def batch_classify(self, prompts: List[str]) -> List[Dict]:
        """
        Classify multiple prompts in a batch.

        More efficient than calling classify() multiple times when using transformer.

        Args:
            prompts: List of prompt texts

        Returns:
            List of classification results
        """
        if not self.use_transformer or not self.model_loaded:
            # Fallback mode: process one by one
            return [self.classify(p) for p in prompts]

        start_time = time.time()

        # Batch tokenize
        inputs = self.tokenizer(
            prompts,
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Get embeddings
        with torch.no_grad():
            outputs = self.encoder(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :]
            logits = self.classifier(embeddings)
            probs = torch.softmax(logits, dim=1)

        latency_ms = int((time.time() - start_time) * 1000)
        per_item_latency = latency_ms // len(prompts)

        # Build results
        results = []
        for i, p in enumerate(probs):
            pred_idx = p.argmax().item()
            pred_class = self.CLASSES[pred_idx]

            results.append({
                "is_injection": pred_idx != 0,
                "injection_type": pred_class if pred_idx != 0 else None,
                "confidence": p[pred_idx].item(),
                "all_scores": {c: p[j].item() for j, c in enumerate(self.CLASSES)},
                "latency_ms": per_item_latency,
            })

        return results


# ============================================================================
# Singleton Instance
# ============================================================================

_classifier_instance: Optional[PromptInjectionClassifier] = None


def get_classifier() -> PromptInjectionClassifier:
    """Get or create the singleton classifier instance."""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = PromptInjectionClassifier(use_transformer=False)
    return _classifier_instance


def classify(prompt: str) -> Dict:
    """Convenience function to classify a single prompt."""
    return get_classifier().classify(prompt)


def load_model(model_path: str, use_transformer: bool = True) -> PromptInjectionClassifier:
    """Load a trained model and set as the singleton instance."""
    global _classifier_instance
    _classifier_instance = PromptInjectionClassifier(
        model_path=model_path,
        use_transformer=use_transformer,
    )
    return _classifier_instance
