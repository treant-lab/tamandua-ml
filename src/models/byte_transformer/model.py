"""
Byte-level Transformer for malware detection.

Inspired by ByteEnc (PLOS ONE 2025) with:
- Byte unigram tokenization (best performer in the paper)
- Relative positional encoding (sinusoidal + learned)
- MLM + SSP pre-training objectives
- Fine-tuning for binary classification

Designed to run alongside the existing Malware-SMELL (VGG-19 CNN) model.
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.tokenizer import ByteTokenizer


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------

class RelativePositionalEncoding(nn.Module):
    """Relative positional encoding with sinusoidal base + learned offsets.

    Instead of adding absolute position embeddings to the token embeddings,
    this module produces a bias tensor of shape ``[seq_len, seq_len]`` that
    is added to the attention logits inside each transformer layer.

    Relative distances are clipped to ``[-max_distance, +max_distance]``.
    """

    def __init__(self, d_model: int, max_seq_len: int, max_distance: int = 128):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.max_distance = max_distance

        num_buckets = 2 * max_distance + 1  # -max_distance .. +max_distance

        # Sinusoidal base (frozen)
        sinusoidal = self._make_sinusoidal(num_buckets, d_model)
        self.register_buffer("sinusoidal", sinusoidal)  # [num_buckets, d_model]

        # Learned offsets projected to a single scalar bias per bucket
        self.offset_proj = nn.Linear(d_model, 1, bias=False)

        # Pre-compute a relative-distance index matrix for max_seq_len
        positions = torch.arange(max_seq_len).unsqueeze(1) - torch.arange(max_seq_len).unsqueeze(0)
        positions = positions.clamp(-max_distance, max_distance) + max_distance  # shift to [0, 2*max_distance]
        self.register_buffer("relative_positions", positions)  # [max_seq_len, max_seq_len]

    @staticmethod
    def _make_sinusoidal(length: int, d_model: int) -> torch.Tensor:
        """Standard sinusoidal positional encoding table."""
        pe = torch.zeros(length, d_model)
        position = torch.arange(0, length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, seq_len: int) -> torch.Tensor:
        """Return attention bias of shape ``[seq_len, seq_len]``."""
        # Look up sinusoidal vectors for each relative distance
        rel_pos = self.relative_positions[:seq_len, :seq_len]  # [S, S]
        embeddings = self.sinusoidal[rel_pos]  # [S, S, d_model]

        # Project to scalar bias
        bias = self.offset_proj(embeddings).squeeze(-1)  # [S, S]
        return bias


# ---------------------------------------------------------------------------
# Transformer encoder layer with relative-position bias
# ---------------------------------------------------------------------------

class RelativeTransformerEncoderLayer(nn.Module):
    """Transformer encoder layer that accepts an additive attention bias
    from RelativePositionalEncoding.

    Uses pre-norm (LayerNorm -> Attention -> Residual -> LayerNorm -> FFN -> Residual)
    for more stable training.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:                [B, S, D]
            attn_bias:        [S, S]  additive bias added to attention logits
            key_padding_mask: [B, S]  True for positions that should be masked

        Returns:
            [B, S, D]
        """
        # Self-attention with relative-position bias
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(
            normed, normed, normed,
            attn_mask=attn_bias.unsqueeze(0).expand(x.size(0) * self.self_attn.num_heads, -1, -1)
            if attn_bias is not None else None,
            key_padding_mask=key_padding_mask,
        )
        x = x + self.dropout(attn_out)

        # Feed-forward
        normed = self.norm2(x)
        x = x + self.ffn(normed)

        return x


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class ByteTransformerModel(nn.Module):
    """Byte-level Transformer for malware detection.

    Architecture:
        byte_embedding -> + relative_pos_encoding -> N x TransformerEncoder -> head

    Supports three forward modes controlled by the ``task`` argument:
        * ``"classify"``       -- returns class logits from [CLS] token
        * ``"pretrain_mlm"``   -- returns per-token logits for masked LM
        * ``"pretrain_ssp"``   -- returns logit for Same-Sequence Prediction
    """

    def __init__(self, config: ByteTransformerConfig):
        super().__init__()
        self.config = config

        # Token embedding
        self.byte_embedding = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_token_id,
        )

        # Relative positional encoding
        self.pos_encoding = RelativePositionalEncoding(
            config.d_model,
            config.max_seq_len,
            max_distance=config.max_relative_distance,
        )

        # Embedding scale + dropout
        self.embed_scale = math.sqrt(config.d_model)
        self.embed_dropout = nn.Dropout(config.dropout)

        # Transformer encoder stack
        self.layers = nn.ModuleList([
            RelativeTransformerEncoderLayer(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                dropout=config.dropout,
            )
            for _ in range(config.n_layers)
        ])
        self.final_norm = nn.LayerNorm(config.d_model)

        # Classification head  ([CLS] -> logits)
        self.classifier = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, config.num_classes),
        )

        # Pre-training heads
        self.mlm_head = nn.Linear(config.d_model, config.vocab_size)  # Masked LM
        self.ssp_head = nn.Linear(config.d_model, 2)  # Same-Sequence Prediction

        # Weight initialization
        self._init_weights()

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _init_weights(self):
        """Xavier uniform for linear layers, normal for embeddings."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    nn.init.zeros_(module.weight[module.padding_idx])
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        task: str = "classify",
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids:      [B, S]  token ids
            attention_mask:  [B, S]  1 for real tokens, 0 for padding
            task:            "classify" | "pretrain_mlm" | "pretrain_ssp"

        Returns:
            * classify:      [B, num_classes]     class logits
            * pretrain_mlm:  [B, S, vocab_size]   per-token logits
            * pretrain_ssp:  [B, 2]               same-sequence logits
        """
        B, S = input_ids.shape

        # Token embeddings
        x = self.byte_embedding(input_ids) * self.embed_scale  # [B, S, D]
        x = self.embed_dropout(x)

        # Relative positional bias  [S, S]
        attn_bias = self.pos_encoding(S)

        # Key padding mask: True where we should NOT attend (padding positions)
        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = (attention_mask == 0)  # [B, S]

        # Transformer layers
        for layer in self.layers:
            x = layer(x, attn_bias=attn_bias, key_padding_mask=key_padding_mask)

        x = self.final_norm(x)  # [B, S, D]

        # Task-specific head
        if task == "pretrain_mlm":
            return self.mlm_head(x)  # [B, S, vocab_size]

        # For classify and ssp we use the [CLS] token representation
        cls_repr = x[:, 0, :]  # [B, D]

        if task == "pretrain_ssp":
            return self.ssp_head(cls_repr)  # [B, 2]

        # Default: classify
        return self.classifier(cls_repr)  # [B, num_classes]

    # ------------------------------------------------------------------
    # Convenience: end-to-end prediction from raw bytes
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_file(
        self,
        raw_bytes: bytes,
        device: Optional[torch.device] = None,
    ) -> Dict:
        """End-to-end prediction from raw bytes.

        Uses sliding window + max-confidence aggregation for files
        larger than ``config.max_seq_len`` bytes.

        Returns:
            dict with keys:
                prediction         : str   "malicious" | "benign"
                confidence         : float  probability of predicted class
                per_window_scores  : list[dict]  per-window breakdown
                label              : int   0=benign, 1=malicious
        """
        if device is None:
            device = next(self.parameters()).device

        self.eval()

        tokenizer = ByteTokenizer(self.config)
        windows = tokenizer.tokenize_sliding_window(raw_bytes)

        all_probs = []
        per_window: list = []

        for win in windows:
            ids = torch.tensor(win["input_ids"], dtype=torch.long, device=device).unsqueeze(0)
            mask = torch.tensor(win["attention_mask"], dtype=torch.long, device=device).unsqueeze(0)

            logits = self.forward(ids, mask, task="classify")  # [1, num_classes]
            probs = F.softmax(logits, dim=-1).squeeze(0)  # [num_classes]
            all_probs.append(probs)
            per_window.append({
                "benign_prob": probs[0].item(),
                "malicious_prob": probs[1].item() if probs.shape[0] > 1 else 0.0,
            })

        # Aggregate: use mean probability across windows
        stacked = torch.stack(all_probs, dim=0)  # [W, num_classes]
        mean_probs = stacked.mean(dim=0)  # [num_classes]

        predicted_label = int(mean_probs.argmax().item())
        confidence = float(mean_probs[predicted_label].item())

        label_names = {0: "benign", 1: "malicious"}
        prediction = label_names.get(predicted_label, f"class_{predicted_label}")

        return {
            "prediction": prediction,
            "confidence": confidence,
            "per_window_scores": per_window,
            "label": predicted_label,
            "class_probabilities": mean_probs.cpu().tolist(),
        }

    # ------------------------------------------------------------------
    # Attention weight extraction (for explainability)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_attention_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run a forward pass and capture attention weights from each layer.

        Returns:
            dict mapping ``"layer_{i}"`` to attention weight tensors of shape
            ``[B, n_heads, S, S]``.
        """
        device = next(self.parameters()).device
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        self.eval()

        B, S = input_ids.shape
        x = self.byte_embedding(input_ids) * self.embed_scale
        attn_bias = self.pos_encoding(S)
        key_padding_mask = (attention_mask == 0) if attention_mask is not None else None

        weights: Dict[str, torch.Tensor] = {}

        for i, layer in enumerate(self.layers):
            normed = layer.norm1(x)
            _, w = layer.self_attn(
                normed, normed, normed,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=False,
            )
            weights[f"layer_{i}"] = w.cpu()  # [B, n_heads, S, S]

            # Continue the actual forward pass so subsequent layers
            # receive the correct input
            attn_out, _ = layer.self_attn(
                normed, normed, normed,
                key_padding_mask=key_padding_mask,
            )
            x = x + layer.dropout(attn_out)
            x = x + layer.ffn(layer.norm2(x))

        return weights
