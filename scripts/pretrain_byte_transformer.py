#!/usr/bin/env python3
"""
Pre-train the ByteTransformer on unlabeled binary files.

Pre-training objectives:
    1. MLM (Masked Language Modeling)  -- randomly mask 15% of byte tokens and
       predict the original values.
    2. SSP (Same-Sequence Prediction)  -- given two subsequences, predict
       whether they originate from the same file.

Usage:
    python scripts/pretrain_byte_transformer.py \
        --data-dir data/ \
        --variant base \
        --epochs 20 \
        --batch-size 64 \
        --lr 1e-4 \
        --output-dir models/byte_transformer_pretrained \
        --log-tensorboard

The script works with *any* collection of binary files (PE, ELF, scripts,
documents).  Labels are NOT required -- the objectives are self-supervised.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Ensure project root is importable
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.model import ByteTransformerModel
from src.models.byte_transformer.tokenizer import ByteTokenizer

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class BinaryFileDataset(Dataset):
    """Loads raw binary files from a directory tree for self-supervised
    pre-training.  No labels are needed."""

    VALID_EXTENSIONS = {
        ".bin", ".exe", ".dll", ".so", ".dylib", ".bytes",
        ".dat", ".elf", ".pdf", ".doc", ".docx", ".xls",
    }

    def __init__(
        self,
        root_dir: str,
        max_files: int = 0,
        max_file_bytes: int = 2_000_000,
    ):
        self.max_file_bytes = max_file_bytes
        self.file_paths: List[str] = []

        root = Path(root_dir)
        for path in sorted(root.rglob("*")):
            if path.is_file() and (
                path.suffix.lower() in self.VALID_EXTENSIONS or not path.suffix
            ):
                self.file_paths.append(str(path))

        if max_files > 0:
            self.file_paths = self.file_paths[:max_files]

        print(f"BinaryFileDataset: found {len(self.file_paths)} files under {root_dir}")

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> bytes:
        try:
            with open(self.file_paths[idx], "rb") as f:
                data = f.read(self.max_file_bytes)
            return data
        except Exception:
            # Return a small dummy payload so the training loop doesn't crash
            return os.urandom(512)


def collate_mlm(
    batch: List[bytes],
    tokenizer: ByteTokenizer,
    config: ByteTransformerConfig,
) -> dict:
    """Collate a batch of raw byte strings into MLM tensors."""
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    for raw in batch:
        tok = tokenizer.tokenize(raw, max_length=config.max_seq_len)
        masked = tokenizer.apply_mlm_mask(
            tok["input_ids"], tok["attention_mask"], config.mlm_probability,
        )
        input_ids_list.append(masked["input_ids"])
        attention_mask_list.append(masked["attention_mask"])
        labels_list.append(masked["mlm_labels"])

    return {
        "input_ids": torch.tensor(np.stack(input_ids_list), dtype=torch.long),
        "attention_mask": torch.tensor(np.stack(attention_mask_list), dtype=torch.long),
        "mlm_labels": torch.tensor(np.stack(labels_list), dtype=torch.long),
    }


def collate_ssp(
    batch: List[bytes],
    tokenizer: ByteTokenizer,
    config: ByteTransformerConfig,
) -> dict:
    """Collate a batch of raw byte strings into SSP (Same-Sequence Prediction)
    tensors.

    For each file we create a positive pair (two non-overlapping subsequences
    from the same file) and a negative pair (subsequence from a different
    random file).  We randomly assign each sample in the batch to one case.
    """
    half_len = config.max_seq_len // 2  # each sub-sequence length

    ids_a_list = []
    ids_b_list = []
    mask_a_list = []
    mask_b_list = []
    labels = []

    for i, raw in enumerate(batch):
        n = len(raw)

        # Pick two sub-sequences from *this* file
        if n >= 2 * half_len:
            start_a = random.randint(0, n - 2 * half_len)
            chunk_a = raw[start_a : start_a + half_len]
            chunk_b = raw[start_a + half_len : start_a + 2 * half_len]
        elif n >= half_len:
            chunk_a = raw[:half_len]
            chunk_b = raw[half_len : 2 * half_len] if n >= 2 * half_len else raw[:half_len]
        else:
            chunk_a = raw
            chunk_b = raw

        if random.random() < 0.5:
            # Positive pair (same file)
            labels.append(1)
        else:
            # Negative pair: replace chunk_b with a random chunk from another file
            other_idx = random.choice([j for j in range(len(batch)) if j != i] or [i])
            other = batch[other_idx]
            on = len(other)
            start_b = random.randint(0, max(on - half_len, 0))
            chunk_b = other[start_b : start_b + half_len]
            labels.append(0)

        tok_a = tokenizer.tokenize(chunk_a, max_length=half_len)
        tok_b = tokenizer.tokenize(chunk_b, max_length=half_len)

        ids_a_list.append(tok_a["input_ids"])
        ids_b_list.append(tok_b["input_ids"])
        mask_a_list.append(tok_a["attention_mask"])
        mask_b_list.append(tok_b["attention_mask"])

    return {
        "input_ids_a": torch.tensor(np.stack(ids_a_list), dtype=torch.long),
        "input_ids_b": torch.tensor(np.stack(ids_b_list), dtype=torch.long),
        "attention_mask_a": torch.tensor(np.stack(mask_a_list), dtype=torch.long),
        "attention_mask_b": torch.tensor(np.stack(mask_b_list), dtype=torch.long),
        "ssp_labels": torch.tensor(labels, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch_mlm(
    model: ByteTransformerModel,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 50,
) -> float:
    """Train one epoch with MLM objective.  Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for step, batch in enumerate(loader):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["mlm_labels"].to(device)

        logits = model(ids, mask, task="pretrain_mlm")  # [B, S, V]

        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if (step + 1) % log_interval == 0:
            avg = total_loss / n_batches
            print(f"  [MLM] epoch {epoch}  step {step + 1}  loss={avg:.4f}")

    return total_loss / max(n_batches, 1)


def train_one_epoch_ssp(
    model: ByteTransformerModel,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 50,
) -> float:
    """Train one epoch with SSP objective.  Returns average loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for step, batch in enumerate(loader):
        # Concatenate the two sub-sequences along the sequence dimension
        # so we get a single input: [CLS] chunk_a [CLS] chunk_b  [PAD]...
        ids_a = batch["input_ids_a"].to(device)      # [B, S/2]
        ids_b = batch["input_ids_b"].to(device)      # [B, S/2]
        mask_a = batch["attention_mask_a"].to(device)
        mask_b = batch["attention_mask_b"].to(device)
        labels = batch["ssp_labels"].to(device)       # [B]

        # Concatenate to form full input
        ids = torch.cat([ids_a, ids_b], dim=1)    # [B, S]
        mask = torch.cat([mask_a, mask_b], dim=1)

        logits = model(ids, mask, task="pretrain_ssp")  # [B, 2]
        loss = nn.functional.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        if (step + 1) % log_interval == 0:
            avg = total_loss / n_batches
            print(f"  [SSP] epoch {epoch}  step {step + 1}  loss={avg:.4f}")

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Learning rate scheduler helpers
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer: optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay to zero."""
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Pre-train ByteTransformer with MLM + SSP objectives"
    )
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Root directory containing binary files for pre-training")
    parser.add_argument("--variant", type=str, choices=["small", "base"], default="base",
                        help="Model variant: small (~8M params) or base (~29M params)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-files", type=int, default=0,
                        help="Limit number of files (0 = no limit)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=5,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--output-dir", type=str, default="models/byte_transformer_pretrained")
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--log-tensorboard", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Config
    if args.variant == "small":
        config = ByteTransformerConfig.small()
    else:
        config = ByteTransformerConfig.base()

    print(f"ByteTransformer config: variant={config.name}, d_model={config.d_model}, "
          f"n_layers={config.n_layers}, n_heads={config.n_heads}")

    # Dataset
    dataset = BinaryFileDataset(
        args.data_dir,
        max_files=args.max_files,
    )
    if len(dataset) == 0:
        print("ERROR: No files found.  Check --data-dir.")
        sys.exit(1)

    # Model
    model = ByteTransformerModel(config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Tokenizer (for collation)
    tokenizer = ByteTokenizer(config)

    # Data loaders -- one for MLM, one for SSP
    mlm_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=lambda b: collate_mlm(b, tokenizer, config),
    )
    ssp_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=lambda b: collate_ssp(b, tokenizer, config),
    )

    # Optimizer + scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * (len(mlm_loader) + len(ssp_loader))
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)

    # Optional TensorBoard
    writer = None
    if args.log_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "logs"))
        except ImportError:
            print("WARNING: tensorboard not installed, skipping logging")

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    best_total_loss = float("inf")

    print(f"\nStarting pre-training for {args.epochs} epochs "
          f"({len(mlm_loader)} MLM batches + {len(ssp_loader)} SSP batches per epoch)\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        mlm_loss = train_one_epoch_mlm(
            model, mlm_loader, optimizer, device, epoch, args.log_interval,
        )
        ssp_loss = train_one_epoch_ssp(
            model, ssp_loader, optimizer, device, epoch, args.log_interval,
        )

        scheduler.step()

        elapsed = time.time() - t0
        total_loss = mlm_loss + ssp_loss

        print(f"Epoch {epoch}/{args.epochs}  "
              f"MLM={mlm_loss:.4f}  SSP={ssp_loss:.4f}  "
              f"total={total_loss:.4f}  time={elapsed:.1f}s  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if writer:
            writer.add_scalar("pretrain/mlm_loss", mlm_loss, epoch)
            writer.add_scalar("pretrain/ssp_loss", ssp_loss, epoch)
            writer.add_scalar("pretrain/total_loss", total_loss, epoch)
            writer.add_scalar("pretrain/lr", optimizer.param_groups[0]["lr"], epoch)

        # Checkpoint
        if epoch % args.save_every == 0 or epoch == args.epochs:
            ckpt_path = output_dir / f"checkpoint_epoch_{epoch}.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": {
                    "variant": config.variant,
                    "d_model": config.d_model,
                    "n_heads": config.n_heads,
                    "n_layers": config.n_layers,
                    "d_ff": config.d_ff,
                    "dropout": config.dropout,
                    "num_classes": config.num_classes,
                    "max_seq_len": config.max_seq_len,
                },
                "mlm_loss": mlm_loss,
                "ssp_loss": ssp_loss,
            }, ckpt_path)
            print(f"  Saved checkpoint -> {ckpt_path}")

        # Track best
        if total_loss < best_total_loss:
            best_total_loss = total_loss
            best_path = output_dir / "byte_transformer.pt"
            torch.save(model.state_dict(), best_path)
            print(f"  New best model (loss={total_loss:.4f}) -> {best_path}")

    # Save metadata
    meta = {
        "model_type": "byte_transformer",
        "variant": config.name,
        "d_model": config.d_model,
        "n_heads": config.n_heads,
        "n_layers": config.n_layers,
        "d_ff": config.d_ff,
        "dropout": config.dropout,
        "num_classes": config.num_classes,
        "max_seq_len": config.max_seq_len,
        "epochs": args.epochs,
        "best_loss": best_total_loss,
        "pretrained": True,
        "finetuned": False,
        "version": "0.1.0",
    }
    with open(output_dir / "byte_transformer_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    if writer:
        writer.close()

    print(f"\nPre-training complete.  Best loss: {best_total_loss:.4f}")
    print(f"Outputs at: {output_dir}")


if __name__ == "__main__":
    main()
