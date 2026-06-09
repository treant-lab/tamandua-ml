#!/usr/bin/env python3
"""
Fine-tune a pre-trained ByteTransformer for malware classification.

Usage:
    python scripts/finetune_byte_transformer.py \
        --pretrained-dir models/byte_transformer_pretrained \
        --data-dir data/ \
        --epochs 30 \
        --batch-size 32 \
        --lr 2e-5 \
        --output-dir models/byte_transformer_finetuned

The data directory must contain ``malware/`` and ``goodware/`` subdirectories
with binary samples.
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.models.byte_transformer.config import ByteTransformerConfig
from src.models.byte_transformer.model import ByteTransformerModel
from src.models.byte_transformer.tokenizer import ByteTokenizer


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

VALID_EXTENSIONS = {
    ".bin", ".exe", ".dll", ".so", ".dylib", ".bytes", ".dat",
}


class MalwareBinaryDataset(Dataset):
    """Labeled dataset: each sample is (raw_bytes, label).

    label 0 = benign  (from goodware/ subdir)
    label 1 = malicious (from malware/ subdir)
    """

    def __init__(
        self,
        root_dir: str,
        max_bytes: int = 2_000_000,
        max_per_class: int = 0,
    ):
        self.max_bytes = max_bytes
        self.samples: List[Tuple[str, int]] = []

        root = Path(root_dir)
        malware_dir = root / "malware"
        goodware_dir = root / "goodware"

        mal_files = self._list_files(malware_dir, max_per_class)
        good_files = self._list_files(goodware_dir, max_per_class)

        self.samples = [(p, 1) for p in mal_files] + [(p, 0) for p in good_files]
        random.shuffle(self.samples)

        self.class_counts = {0: len(good_files), 1: len(mal_files)}
        print(f"MalwareBinaryDataset: {len(mal_files)} malware, "
              f"{len(good_files)} goodware, total={len(self.samples)}")

    @staticmethod
    def _list_files(directory: Path, limit: int = 0) -> List[str]:
        if not directory.exists():
            return []
        files = sorted([
            str(p)
            for p in directory.iterdir()
            if p.is_file() and (p.suffix.lower() in VALID_EXTENSIONS or not p.suffix)
        ])
        if limit > 0:
            files = files[:limit]
        return files

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[bytes, int]:
        path, label = self.samples[idx]
        try:
            with open(path, "rb") as f:
                data = f.read(self.max_bytes)
            return data, label
        except Exception:
            return os.urandom(512), label

    def get_sampler(self) -> WeightedRandomSampler:
        total = len(self.samples)
        weights = []
        for _, label in self.samples:
            cc = self.class_counts.get(label, 1)
            weights.append(total / (2.0 * max(cc, 1)))
        return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def collate_classify(
    batch: List[Tuple[bytes, int]],
    tokenizer: ByteTokenizer,
    config: ByteTransformerConfig,
) -> Dict[str, torch.Tensor]:
    """Collate raw (bytes, label) pairs into classification tensors."""
    ids_list = []
    mask_list = []
    labels = []

    for raw, label in batch:
        tok = tokenizer.tokenize(raw, max_length=config.max_seq_len)
        ids_list.append(tok["input_ids"])
        mask_list.append(tok["attention_mask"])
        labels.append(label)

    return {
        "input_ids": torch.tensor(np.stack(ids_list), dtype=torch.long),
        "attention_mask": torch.tensor(np.stack(mask_list), dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------

def train_epoch(
    model: ByteTransformerModel,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler,
    device: torch.device,
    epoch: int,
    log_interval: int = 50,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0

    for step, batch in enumerate(loader):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(ids, mask, task="classify")
        loss = nn.functional.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        n += 1

        if (step + 1) % log_interval == 0:
            print(f"  epoch {epoch}  step {step + 1}  loss={total_loss / n:.4f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}")

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(
    model: ByteTransformerModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict:
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    n = 0

    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(ids, mask, task="classify")
        loss = nn.functional.cross_entropy(logits, labels)
        total_loss += loss.item()
        n += 1

        probs = torch.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_probs.extend(probs[:, 1].cpu().tolist())  # prob of malicious

    avg_loss = total_loss / max(n, 1)
    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0,
    )
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc_roc": auc,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# LR scheduler
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(
    optimizer: optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune ByteTransformer for malware classification"
    )
    parser.add_argument("--pretrained-dir", type=str, default="models/byte_transformer_pretrained",
                        help="Directory with pre-trained weights (byte_transformer.pt)")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Root dir with malware/ and goodware/ subdirectories")
    parser.add_argument("--variant", type=str, choices=["small", "base"], default=None,
                        help="Override model variant (auto-detected from pretrained metadata)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--early-stopping", type=int, default=7,
                        help="Stop after N epochs without val improvement")
    parser.add_argument("--max-per-class", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="models/byte_transformer_finetuned")
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Determine config
    pretrained_dir = Path(args.pretrained_dir)
    meta_path = pretrained_dir / "byte_transformer_meta.json"

    if args.variant:
        config = ByteTransformerConfig.small() if args.variant == "small" else ByteTransformerConfig.base()
    elif meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        config = ByteTransformerConfig(
            d_model=meta.get("d_model", 512),
            n_heads=meta.get("n_heads", 8),
            n_layers=meta.get("n_layers", 6),
            d_ff=meta.get("d_ff", 2048),
            dropout=meta.get("dropout", 0.1),
            num_classes=meta.get("num_classes", 2),
            max_seq_len=meta.get("max_seq_len", 512),
            variant=meta.get("variant"),
        )
        print(f"Loaded config from {meta_path}")
    else:
        config = ByteTransformerConfig.base()

    print(f"Config: variant={config.name}, d_model={config.d_model}, "
          f"n_layers={config.n_layers}, n_heads={config.n_heads}")

    # Model
    model = ByteTransformerModel(config).to(device)

    # Load pre-trained weights
    weights_path = pretrained_dir / "byte_transformer.pt"
    if weights_path.exists():
        state_dict = torch.load(weights_path, map_location=device)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded pre-trained weights from {weights_path}")
    else:
        print(f"WARNING: No pre-trained weights at {weights_path}, training from scratch")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    # Tokenizer
    tokenizer = ByteTokenizer(config)

    # Dataset
    full_dataset = MalwareBinaryDataset(
        args.data_dir, max_per_class=args.max_per_class,
    )
    if len(full_dataset) == 0:
        print("ERROR: No samples found.")
        sys.exit(1)

    # Train / val split (80/20)
    n_total = len(full_dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    train_ds, val_ds = torch.utils.data.random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=lambda b: collate_classify(b, tokenizer, config),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda b: collate_classify(b, tokenizer, config),
    )

    print(f"Splits: {n_train} train, {n_val} val")

    # Optimizer + scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = args.epochs * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)

    # Output
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_f1 = 0.0
    no_improve = 0
    history = []

    print(f"\nFine-tuning for up to {args.epochs} epochs "
          f"(early-stopping patience={args.early_stopping})\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, device, epoch, args.log_interval,
        )
        val_metrics = evaluate(model, val_loader, device)

        elapsed = time.time() - t0

        print(f"Epoch {epoch}/{args.epochs}  "
              f"train_loss={train_loss:.4f}  "
              f"val_loss={val_metrics['loss']:.4f}  "
              f"acc={val_metrics['accuracy']:.4f}  "
              f"prec={val_metrics['precision']:.4f}  "
              f"rec={val_metrics['recall']:.4f}  "
              f"F1={val_metrics['f1']:.4f}  "
              f"AUC={val_metrics['auc_roc']:.4f}  "
              f"time={elapsed:.1f}s")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics,
        })

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            no_improve = 0
            torch.save(model.state_dict(), output_dir / "byte_transformer.pt")
            print(f"  -> New best model (F1={best_val_f1:.4f})")
        else:
            no_improve += 1

        if no_improve >= args.early_stopping:
            print(f"Early stopping after {epoch} epochs (no improvement for {no_improve})")
            break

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
        "pretrained": True,
        "finetuned": True,
        "best_val_f1": best_val_f1,
        "epochs_trained": len(history),
        "version": "1.0.0",
    }
    with open(output_dir / "byte_transformer_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # Save history
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nFine-tuning complete.  Best val F1: {best_val_f1:.4f}")
    print(f"Outputs at: {output_dir}")


if __name__ == "__main__":
    main()
