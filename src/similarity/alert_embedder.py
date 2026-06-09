"""
Alert embedder using BERT (Universal Sentence Encoder) for semantic similarity.

Generates 768-dimensional embeddings combining:
- Text fields (title, description) via BERT
- Numeric features (severity, confidence, threat_score)
- Categorical features (alert type, MITRE tactics/techniques)
"""

import hashlib
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import structlog
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

logger = structlog.get_logger()


class AlertEmbedder:
    """
    Generate embeddings for security alerts using BERT and feature engineering.

    Architecture:
    1. Text embedding: BERT (768-dim) for title + description
    2. Numeric features: severity, confidence, threat_score (normalized)
    3. Categorical features: one-hot encoded MITRE tactics/techniques
    4. Combined embedding: concatenate + projection to 768-dim
    """

    # Severity mapping for numeric encoding
    SEVERITY_MAP = {
        "critical": 1.0,
        "high": 0.75,
        "medium": 0.5,
        "low": 0.25,
        "info": 0.0,
    }

    # Top MITRE tactics for one-hot encoding (14 tactics)
    MITRE_TACTICS = [
        "reconnaissance",
        "resource_development",
        "initial_access",
        "execution",
        "persistence",
        "privilege_escalation",
        "defense_evasion",
        "credential_access",
        "discovery",
        "lateral_movement",
        "collection",
        "command_and_control",
        "exfiltration",
        "impact",
    ]

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        max_length: int = 512,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize the alert embedder.

        Args:
            model_name: HuggingFace model name (default: all-MiniLM-L6-v2, 384-dim)
            device: Device to run on (cuda/cpu)
            max_length: Max token length for BERT
            cache_dir: Cache directory for models
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.cache_dir = cache_dir

        # Load BERT model and tokenizer
        logger.info(
            "Loading BERT model for alert embeddings",
            model_name=model_name,
            device=self.device,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir,
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            cache_dir=cache_dir,
        ).to(self.device)
        self.model.eval()

        # Get BERT embedding dimension
        self.bert_dim = self.model.config.hidden_size

        # Calculate feature dimensions
        self.numeric_dim = 3  # severity, confidence, threat_score
        self.categorical_dim = len(self.MITRE_TACTICS)  # MITRE tactics one-hot
        self.total_feature_dim = self.bert_dim + self.numeric_dim + self.categorical_dim

        # Projection layer to standard 768 dimensions
        self.target_dim = 768
        self.projection = torch.nn.Linear(self.total_feature_dim, self.target_dim).to(self.device)
        torch.nn.init.xavier_uniform_(self.projection.weight)

        logger.info(
            "Alert embedder initialized",
            bert_dim=self.bert_dim,
            numeric_dim=self.numeric_dim,
            categorical_dim=self.categorical_dim,
            total_feature_dim=self.total_feature_dim,
            target_dim=self.target_dim,
        )

    def _mean_pooling(
        self,
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Mean pooling with attention mask.

        Args:
            token_embeddings: Token-level embeddings [batch, seq_len, hidden_dim]
            attention_mask: Attention mask [batch, seq_len]

        Returns:
            Sentence embeddings [batch, hidden_dim]
        """
        # Expand attention mask to match embedding dimensions
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        )

        # Sum embeddings weighted by attention mask
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)

        return sum_embeddings / sum_mask

    def _encode_text(self, text: str) -> torch.Tensor:
        """
        Encode text using BERT.

        Args:
            text: Input text

        Returns:
            Text embedding [bert_dim]
        """
        # Tokenize
        encoded = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        # Move to device
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        # Forward pass through BERT
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            token_embeddings = outputs.last_hidden_state

        # Mean pooling
        sentence_embedding = self._mean_pooling(token_embeddings, attention_mask)

        # Normalize
        sentence_embedding = F.normalize(sentence_embedding, p=2, dim=1)

        return sentence_embedding.squeeze(0)

    def _encode_numeric_features(self, alert: Dict) -> torch.Tensor:
        """
        Encode numeric features.

        Args:
            alert: Alert dictionary

        Returns:
            Numeric feature vector [numeric_dim]
        """
        features = []

        # Severity (normalized to 0-1)
        severity = alert.get("severity", "medium")
        features.append(self.SEVERITY_MAP.get(severity, 0.5))

        # Confidence (0-1)
        confidence = alert.get("confidence", 0.5)
        features.append(float(confidence))

        # Threat score (normalized to 0-1)
        threat_score = alert.get("threat_score", 0.5)
        # Assume threat_score is 0-100, normalize to 0-1
        if threat_score > 1.0:
            threat_score = threat_score / 100.0
        features.append(float(threat_score))

        return torch.tensor(features, dtype=torch.float32, device=self.device)

    def _encode_categorical_features(self, alert: Dict) -> torch.Tensor:
        """
        Encode categorical features (MITRE tactics) as one-hot.

        Args:
            alert: Alert dictionary

        Returns:
            Categorical feature vector [categorical_dim]
        """
        # One-hot encode MITRE tactics
        tactics = alert.get("mitre_tactics", [])

        # Create one-hot vector
        one_hot = torch.zeros(len(self.MITRE_TACTICS), dtype=torch.float32, device=self.device)

        for tactic in tactics:
            # Normalize tactic name (lowercase, replace spaces with underscores)
            normalized = tactic.lower().replace(" ", "_").replace("-", "_")

            if normalized in self.MITRE_TACTICS:
                idx = self.MITRE_TACTICS.index(normalized)
                one_hot[idx] = 1.0

        return one_hot

    def embed_alert(self, alert: Dict) -> np.ndarray:
        """
        Generate embedding for a single alert.

        Args:
            alert: Alert dictionary with fields:
                - title: str
                - description: str
                - severity: str (critical/high/medium/low/info)
                - confidence: float (0-1)
                - threat_score: float (0-100)
                - mitre_tactics: List[str]

        Returns:
            Alert embedding vector [target_dim] (768-dimensional)
        """
        # 1. Text embedding (title + description)
        title = alert.get("title", "")
        description = alert.get("description", "")
        text = f"{title}. {description}".strip()

        if not text:
            text = "Unknown alert"

        text_embedding = self._encode_text(text)

        # 2. Numeric features
        numeric_features = self._encode_numeric_features(alert)

        # 3. Categorical features
        categorical_features = self._encode_categorical_features(alert)

        # 4. Concatenate all features
        combined = torch.cat([text_embedding, numeric_features, categorical_features], dim=0)

        # 5. Project to target dimension
        with torch.no_grad():
            embedding = self.projection(combined)
            embedding = F.normalize(embedding, p=2, dim=0)

        # Convert to numpy
        return embedding.cpu().numpy()

    def embed_alerts_batch(self, alerts: List[Dict]) -> np.ndarray:
        """
        Generate embeddings for multiple alerts (batch processing).

        Args:
            alerts: List of alert dictionaries

        Returns:
            Alert embeddings [num_alerts, target_dim]
        """
        embeddings = []

        for alert in alerts:
            embedding = self.embed_alert(alert)
            embeddings.append(embedding)

        return np.array(embeddings)

    def compute_alert_hash(self, alert: Dict) -> str:
        """
        Compute a hash for an alert (for duplicate detection).

        Uses:
        - Title
        - Agent ID
        - MITRE techniques
        - IOC hashes (from enrichment)

        Args:
            alert: Alert dictionary

        Returns:
            SHA256 hash of key fields
        """
        # Extract key fields
        title = alert.get("title", "")
        agent_id = alert.get("agent_id", "")
        techniques = sorted(alert.get("mitre_techniques", []))

        # Extract IOC hashes from enrichment
        enrichment = alert.get("enrichment", {})
        iocs = enrichment.get("iocs", {})
        hashes = sorted([
            iocs.get("md5", ""),
            iocs.get("sha1", ""),
            iocs.get("sha256", ""),
        ])

        # Create canonical representation
        canonical = {
            "title": title,
            "agent_id": agent_id,
            "techniques": techniques,
            "hashes": hashes,
        }

        # Compute hash
        canonical_json = json.dumps(canonical, sort_keys=True)
        return hashlib.sha256(canonical_json.encode()).hexdigest()
