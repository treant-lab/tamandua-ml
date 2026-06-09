"""
LSTM-based Sequence Classifier for Behavioral Detection

Bidirectional LSTM model for detecting malicious behavior from
sequences of telemetry events (process, network, file operations).

Architecture:
- Input: (batch, seq_len, feature_dim) event sequences
- Embedding: Optional learned embedding layer
- Bidirectional LSTM: 2-3 layers with dropout
- Attention: Weighted pooling over sequence
- Output: Binary classification (benign/malicious)

Detects:
- Multi-step attack patterns (lateral movement, privilege escalation)
- Living-off-the-land (LOLBin) abuse
- Anomalous process execution chains
- Temporal behavioral anomalies
"""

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


class AttentionPooling(nn.Module):
    """
    Attention-based pooling over sequence.

    Learns to weight important events in the sequence for classification.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            sequence: (batch, seq_len, hidden_dim)
            mask: (batch, seq_len) - 1 for valid, 0 for padding

        Returns:
            pooled: (batch, hidden_dim)
            attention_weights: (batch, seq_len)
        """
        # Compute attention scores
        scores = self.attention(sequence).squeeze(-1)  # (batch, seq_len)

        # Mask padding positions
        scores = scores.masked_fill(mask == 0, -1e9)

        # Softmax to get attention weights
        weights = F.softmax(scores, dim=1)  # (batch, seq_len)

        # Weighted sum
        pooled = torch.bmm(
            weights.unsqueeze(1),  # (batch, 1, seq_len)
            sequence  # (batch, seq_len, hidden_dim)
        ).squeeze(1)  # (batch, hidden_dim)

        return pooled, weights


class LSTMSequenceClassifier(nn.Module):
    """
    Bidirectional LSTM for sequence classification.

    Input: Sequences of telemetry event features
    Output: Binary classification (benign=0, malicious=1)
    """

    def __init__(
        self,
        input_dim: int = 60,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        use_attention: bool = True,
    ):
        """
        Initialize LSTM sequence classifier.

        Args:
            input_dim: Feature dimension per event (60 from encoder)
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            bidirectional: Use bidirectional LSTM
            use_attention: Use attention pooling (vs last hidden state)
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.use_attention = use_attention

        # Optional input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # Effective hidden dim after LSTM (2x if bidirectional)
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim

        # Attention pooling
        if use_attention:
            self.attention_pool = AttentionPooling(lstm_output_dim)
        else:
            self.attention_pool = None

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(lstm_output_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 64)
        self.fc3 = nn.Linear(64, 2)  # Binary classification

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier/Kaiming initialization."""
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0.0)
            elif "weight" in name and "fc" in name:
                nn.init.kaiming_normal_(param, nonlinearity="relu")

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
            - attention_weights: (batch, seq_len) - if use_attention and return_attention
        """
        batch_size, seq_len, _ = features.shape

        # Input projection and normalization
        x = self.input_proj(features)  # (batch, seq_len, hidden_dim)
        x = self.input_norm(x)
        x = F.relu(x)

        # Pack padded sequence for efficient LSTM processing
        lengths = mask.sum(dim=1).cpu()  # (batch,)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )

        # LSTM
        packed_output, (hidden, cell) = self.lstm(packed)

        # Unpack
        lstm_output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=seq_len
        )  # (batch, seq_len, lstm_output_dim)

        # Pooling
        attention_weights = None
        if self.use_attention:
            pooled, attention_weights = self.attention_pool(lstm_output, mask)
        else:
            # Use last hidden state (concat forward and backward if bidirectional)
            if self.bidirectional:
                # hidden: (num_layers * 2, batch, hidden_dim)
                # Take last layer's forward and backward hidden states
                forward_hidden = hidden[-2]  # (batch, hidden_dim)
                backward_hidden = hidden[-1]  # (batch, hidden_dim)
                pooled = torch.cat([forward_hidden, backward_hidden], dim=1)
            else:
                pooled = hidden[-1]  # (batch, hidden_dim)

        # Classification head
        x = self.dropout(pooled)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = F.relu(x)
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

        if return_attention and attention_weights is not None:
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
    ) -> Optional[torch.Tensor]:
        """
        Get attention weights for a sequence (for visualization).

        Args:
            features: (1, seq_len, input_dim)
            mask: (1, seq_len)

        Returns:
            attention_weights: (seq_len,) if attention is used, else None
        """
        if not self.use_attention:
            return None

        self.eval()
        with torch.no_grad():
            output = self.forward(features, mask, return_attention=True)

        if "attention_weights" in output:
            return output["attention_weights"][0]  # (seq_len,)
        return None

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LSTMTrainer:
    """Helper class for training LSTM sequence classifier."""

    def __init__(
        self,
        model: LSTMSequenceClassifier,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
        )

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
        loss = self.criterion(output["logits"], labels)

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        # Metrics
        preds = output["prediction"]
        accuracy = (preds == labels).float().mean()

        return {
            "loss": loss.item(),
            "accuracy": accuracy.item(),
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
