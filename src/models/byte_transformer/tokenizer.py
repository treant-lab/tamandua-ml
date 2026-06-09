"""
Byte-level tokenizer for raw binary data.

Maps each byte value directly to a token ID (0..255).  Three special tokens
are appended to the vocabulary:
    256 -> [CLS]   prepended to every sequence
    257 -> [PAD]   fills remaining positions up to max_length
    258 -> [MASK]  used during MLM pre-training

For files longer than *max_length* bytes the tokenizer provides a
sliding-window method that returns multiple overlapping subsequences
so the caller can aggregate per-window predictions.
"""

from typing import Dict, List

import numpy as np

from src.models.byte_transformer.config import ByteTransformerConfig


class ByteTokenizer:
    """Byte-level tokenizer for raw binary data."""

    def __init__(self, config: ByteTransformerConfig | None = None):
        if config is None:
            config = ByteTransformerConfig()
        self.config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def tokenize(
        self,
        raw_bytes: bytes,
        max_length: int | None = None,
    ) -> Dict[str, np.ndarray]:
        """Convert raw bytes into model inputs for a single window.

        The sequence is constructed as:
            [CLS] byte_0 byte_1 ... byte_{n-1} [PAD] [PAD] ...

        If *raw_bytes* is longer than *max_length - 1* (accounting for CLS)
        it is truncated.

        Returns:
            dict with:
                input_ids      : int64  [max_length]
                attention_mask : int64  [max_length]  (1 for real tokens, 0 for padding)
        """
        max_length = max_length or self.config.max_seq_len
        cfg = self.config

        # Convert bytes to list of ints (0..255)
        byte_ids = list(raw_bytes)

        # Truncate to leave room for [CLS]
        max_content = max_length - 1
        byte_ids = byte_ids[:max_content]

        # Build sequence: [CLS] + byte tokens + padding
        input_ids = [cfg.cls_token_id] + byte_ids
        attention_mask = [1] * len(input_ids)

        # Pad
        pad_length = max_length - len(input_ids)
        if pad_length > 0:
            input_ids += [cfg.pad_token_id] * pad_length
            attention_mask += [0] * pad_length

        return {
            "input_ids": np.array(input_ids, dtype=np.int64),
            "attention_mask": np.array(attention_mask, dtype=np.int64),
        }

    def tokenize_sliding_window(
        self,
        raw_bytes: bytes,
        window_size: int | None = None,
        stride: int | None = None,
        max_windows: int | None = None,
    ) -> List[Dict[str, np.ndarray]]:
        """Extract multiple overlapping windows from a binary.

        Each window is independently tokenized (with its own [CLS] token).
        If the file is shorter than *window_size* a single padded window is
        returned.

        Args:
            raw_bytes:   The raw file content.
            window_size: Number of content bytes per window (default from config).
            stride:      Step between successive windows (default from config).
            max_windows: Maximum number of windows to extract (default from config).

        Returns:
            List of dicts, each containing ``input_ids`` and ``attention_mask``.
        """
        window_size = window_size or self.config.window_size
        stride = stride or self.config.window_stride
        max_windows = max_windows or self.config.max_windows

        n = len(raw_bytes)

        if n == 0:
            return [self.tokenize(b"", max_length=window_size)]

        # Short file -> single window
        # We compare against window_size - 1 because tokenize() reserves one
        # position for [CLS].
        if n <= window_size - 1:
            return [self.tokenize(raw_bytes, max_length=window_size)]

        windows: List[Dict[str, np.ndarray]] = []
        start = 0
        while start < n and len(windows) < max_windows:
            end = min(start + window_size - 1, n)  # -1 for CLS
            chunk = raw_bytes[start:end]
            windows.append(self.tokenize(chunk, max_length=window_size))
            start += stride

        return windows

    def apply_mlm_mask(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        mlm_probability: float | None = None,
    ) -> Dict[str, np.ndarray]:
        """Apply Masked Language Model masking to a tokenized sequence.

        Replaces *mlm_probability* fraction of non-special tokens with
        [MASK], keeping the original token IDs as labels.  Following
        the BERT convention:
            80% of selected positions -> [MASK]
            10% -> random byte token
            10% -> keep original

        Returns:
            dict with:
                input_ids      : int64  (masked version)
                attention_mask : int64  (unchanged)
                mlm_labels     : int64  (-100 for positions that should NOT be predicted)
        """
        cfg = self.config
        mlm_probability = mlm_probability or cfg.mlm_probability

        masked_ids = input_ids.copy()
        labels = np.full_like(input_ids, fill_value=-100)

        # Identify positions eligible for masking (skip CLS, PAD, MASK)
        special = {cfg.cls_token_id, cfg.pad_token_id, cfg.mask_token_id}
        eligible = np.array([
            (tid not in special) and (am == 1)
            for tid, am in zip(input_ids, attention_mask)
        ])
        eligible_indices = np.where(eligible)[0]

        if len(eligible_indices) == 0:
            return {
                "input_ids": masked_ids,
                "attention_mask": attention_mask.copy(),
                "mlm_labels": labels,
            }

        n_mask = max(1, int(len(eligible_indices) * mlm_probability))
        chosen = np.random.choice(eligible_indices, size=n_mask, replace=False)

        for idx in chosen:
            labels[idx] = input_ids[idx]  # label is original token
            r = np.random.random()
            if r < 0.8:
                masked_ids[idx] = cfg.mask_token_id
            elif r < 0.9:
                masked_ids[idx] = np.random.randint(0, 256)  # random byte
            # else: keep original (10%)

        return {
            "input_ids": masked_ids,
            "attention_mask": attention_mask.copy(),
            "mlm_labels": labels,
        }
