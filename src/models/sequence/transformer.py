"""
Transformer-based Sequence Classifier for Behavioral Detection

Multi-head self-attention Transformer for detecting malicious behavior
from multi-modal telemetry sequences (process + network + file).

Architecture:
- Input: (batch, seq_len, feature_dim) event sequences
- Positional encoding: Learned or sinusoidal
- Multi-head self-attention: 4-8 heads, 2-4 layers
- Feed-forward networks with GELU activation
- Classification head with pooling
- Output: Binary classification (benign/malicious)

Advantages over LSTM:
- Parallel processing (faster training)
- Better at capturing long-range dependencies
- Interpretable attention patterns (which events are important)
- Multi-modal fusion (process + network + file)

Detects:
- Complex multi-step attack chains
- Temporally distant but related events
- Cross-modal attack patterns (process -> network -> file)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

try:
    import structlog
    logger = structlog.get_logger()
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer.

    Injects position information into the sequence.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            x + positional encoding
        """
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadAttentionPooling(nn.Module):
    """
    Multi-head attention pooling for sequence classification.

    Uses learned query vector to pool sequence into fixed-size representation.
    """

    def __init__(self, d_model: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.head_dim = d_model // num_heads

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        # Learnable query vector
        self.query = nn.Parameter(torch.randn(1, 1, d_model))

        # Multi-head attention
        self.multihead_attn = nn.MultiheadAttention(
            d_model, num_heads, batch_first=True
        )

    def forward(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            sequence: (batch, seq_len, d_model)
            mask: (batch, seq_len) - 1 for valid, 0 for padding

        Returns:
            pooled: (batch, d_model)
            attention_weights: (batch, seq_len)
        """
        batch_size = sequence.size(0)

        # Expand query for batch
        query = self.query.expand(batch_size, -1, -1)  # (batch, 1, d_model)

        # Create attention mask (True = ignore, False = attend)
        # mask is (batch, seq_len), need (batch, 1, seq_len) for attention
        attn_mask = mask == 0  # Invert: True for padding
        attn_mask = attn_mask.unsqueeze(1)  # (batch, 1, seq_len)

        # Multi-head attention
        pooled, attn_weights = self.multihead_attn(
            query,  # (batch, 1, d_model)
            sequence,  # (batch, seq_len, d_model)
            sequence,  # (batch, seq_len, d_model)
            key_padding_mask=mask == 0,  # (batch, seq_len)
        )

        pooled = pooled.squeeze(1)  # (batch, d_model)
        attn_weights = attn_weights.squeeze(1)  # (batch, seq_len)

        return pooled, attn_weights


class TransformerSequenceClassifier(nn.Module):
    """
    Transformer-based sequence classifier.

    Input: Sequences of telemetry event features
    Output: Binary classification (benign=0, malicious=1)
    """

    def __init__(
        self,
        input_dim: int = 60,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 50,
        use_positional_encoding: bool = True,
    ):
        """
        Initialize Transformer sequence classifier.

        Args:
            input_dim: Feature dimension per event (60 from encoder)
            d_model: Transformer hidden dimension
            nhead: Number of attention heads
            num_layers: Number of Transformer layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout probability
            max_seq_len: Maximum sequence length
            use_positional_encoding: Use positional encoding
        """
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.use_positional_encoding = use_positional_encoding

        # Input projection
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        # Positional encoding
        if use_positional_encoding:
            self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        else:
            self.pos_encoder = None

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN for better training stability
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Attention pooling
        self.attention_pool = MultiHeadAttentionPooling(d_model, nhead)

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)  # Binary classification

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            features: (batch, seq_len, input_dim) - event features
            mask: (batch, seq_len) - 1 for valid events, 0 for padding
            return_attention: Return attention weights for visualization

        Returns:
            Dictionary with:
            - logits: (batch, 2) - class logits
            - probabilities: (batch, 2) - class probabilities
            - prediction: (batch,) - predicted class (0 or 1)
            - confidence: (batch,) - confidence score (max probability)
            - attention_weights: (batch, seq_len) - if return_attention
        """
        # Input projection
        x = self.input_proj(features)  # (batch, seq_len, d_model)
        x = self.input_norm(x)

        # Positional encoding
        if self.pos_encoder is not None:
            x = self.pos_encoder(x)

        # Create src_key_padding_mask for Transformer
        # True = ignore, False = attend
        src_key_padding_mask = mask == 0  # (batch, seq_len)

        # Transformer encoder
        x = self.transformer(
            x,
            src_key_padding_mask=src_key_padding_mask,
        )  # (batch, seq_len, d_model)

        # Attention pooling
        pooled, attention_weights = self.attention_pool(x, mask)

        # Classification head
        x = self.dropout(pooled)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = F.gelu(x)
        x = self.fc3(x)  # (batch, 2)

        # Probabilities and predictions
        probs = F.softmax(x, dim=1)  # (batch, 2)
        preds = torch.argmax(probs, dim=1)  # (batch,)
        confidence = torch.max(probs, dim=1)[0]  # (batch,)

        result = {
            "logits": x,
            "probabilities": probs,
            "prediction": preds,
            "confidence": confidence,
        }

        if return_attention:
            result["attention_weights"] = attention_weights

        return result

    def predict(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[int, float, torch.Tensor]:
        """
        Predict on a single sequence (batch_size=1).

        Args:
            features: (1, seq_len, input_dim) or (seq_len, input_dim)
            mask: (1, seq_len) or (seq_len,)

        Returns:
            - prediction: 0 (benign) or 1 (malicious)
            - confidence: confidence score (0.0-1.0)
            - probabilities: [prob_benign, prob_malicious]
        """
        self.eval()

        # Add batch dimension if needed
        if features.dim() == 2:
            features = features.unsqueeze(0)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0)

        with torch.no_grad():
            output = self.forward(features, mask, return_attention=False)

        prediction = output["prediction"][0].item()
        confidence = output["confidence"][0].item()
        probabilities = output["probabilities"][0]

        return prediction, confidence, probabilities

    def get_attention_weights(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get attention weights for a sequence (for visualization).

        Args:
            features: (1, seq_len, input_dim)
            mask: (1, seq_len)

        Returns:
            attention_weights: (seq_len,)
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(features, mask, return_attention=True)

        return output["attention_weights"][0]  # (seq_len,)

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransformerTrainer:
    """Helper class for training Transformer sequence classifier."""

    def __init__(
        self,
        model: TransformerSequenceClassifier,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        warmup_steps: int = 1000,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9,
        )
        self.criterion = nn.CrossEntropyLoss()

        # Learning rate scheduler with warmup
        self.warmup_steps = warmup_steps
        self.current_step = 0

        # Label smoothing for better generalization
        self.label_smoothing = nn.CrossEntropyLoss(label_smoothing=0.1)

    def _update_lr(self):
        """Update learning rate with warmup."""
        step = self.current_step + 1
        d_model = self.model.d_model

        # Warmup schedule: lr = d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
        lr = d_model ** (-0.5) * min(
            step ** (-0.5), step * self.warmup_steps ** (-1.5)
        )

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def train_step(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        """Single training step."""
        self.model.train()

        features = features.to(self.device)
        mask = mask.to(self.device)
        labels = labels.to(self.device)

        # Forward
        self.optimizer.zero_grad()
        output = self.model(features, mask)
        loss = self.label_smoothing(output["logits"], labels)

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Update learning rate
        self._update_lr()
        self.current_step += 1

        # Metrics
        preds = output["prediction"]
        accuracy = (preds == labels).float().mean()

        current_lr = self.optimizer.param_groups[0]["lr"]

        return {
            "loss": loss.item(),
            "accuracy": accuracy.item(),
            "learning_rate": current_lr,
        }

    def eval_step(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        """Single evaluation step."""
        self.model.eval()

        features = features.to(self.device)
        mask = mask.to(self.device)
        labels = labels.to(self.device)

        with torch.no_grad():
            output = self.model(features, mask)
            loss = self.criterion(output["logits"], labels)

            preds = output["prediction"]
            accuracy = (preds == labels).float().mean()

            # Per-class metrics
            tp = ((preds == 1) & (labels == 1)).sum().item()
            fp = ((preds == 1) & (labels == 0)).sum().item()
            fn = ((preds == 0) & (labels == 1)).sum().item()
            tn = ((preds == 0) & (labels == 0)).sum().item()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "loss": loss.item(),
            "accuracy": accuracy.item(),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }
