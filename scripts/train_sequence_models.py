#!/usr/bin/env python3
"""
Training script for LSTM and Transformer sequence models.

This script trains behavioral sequence learning models to detect
malicious patterns from telemetry event sequences.

Usage:
    python scripts/train_sequence_models.py --model lstm --epochs 50 --batch-size 32
    python scripts/train_sequence_models.py --model transformer --epochs 30 --batch-size 16

Dataset:
    - Benign sequences: 10K+ samples from normal system activity
    - Malicious sequences: 5K+ samples from known attacks
    - Sequence length: 10-50 events
    - Train/val/test split: 70/15/15
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, **kwargs):
        return iterable

try:
    import structlog
    logger = structlog.get_logger()
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

from src.models.sequence import (
    SequenceEncoder,
    LSTMSequenceClassifier,
    TransformerSequenceClassifier,
)
from src.models.sequence.lstm import LSTMTrainer
from src.models.sequence.transformer import TransformerTrainer


class SequenceDataset(Dataset):
    """Dataset for telemetry event sequences."""

    def __init__(
        self,
        sequences: List[List[Dict[str, Any]]],
        labels: List[int],
        encoder: SequenceEncoder,
    ):
        """
        Args:
            sequences: List of event sequences
            labels: List of labels (0=benign, 1=malicious)
            encoder: Sequence encoder
        """
        self.sequences = sequences
        self.labels = labels
        self.encoder = encoder

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Returns:
            features: (seq_len, feature_dim)
            mask: (seq_len,)
            label: 0 or 1
        """
        features, mask, label = self.encoder.encode_sequence(
            self.sequences[idx],
            self.labels[idx],
        )
        return features, mask, label


def load_dataset(data_dir: Path) -> Tuple[List, List, List, List, List, List]:
    """
    Load train/val/test sequences from disk.

    Expected directory structure:
        data_dir/
            sequences_train.json
            sequences_val.json
            sequences_test.json

    Each JSON file contains:
        {
            "sequences": [[event1, event2, ...], ...],
            "labels": [0, 1, 0, ...]
        }

    Returns:
        train_seqs, train_labels, val_seqs, val_labels, test_seqs, test_labels
    """
    logger.info("Loading dataset", data_dir=str(data_dir))

    def load_split(split_name: str):
        path = data_dir / f"sequences_{split_name}.json"
        if not path.exists():
            logger.warning(f"Split not found: {path}, using empty")
            return [], []

        with open(path) as f:
            data = json.load(f)

        seqs = data.get("sequences", [])
        labels = data.get("labels", [])

        logger.info(
            f"Loaded {split_name} split",
            num_sequences=len(seqs),
            num_malicious=sum(labels),
            num_benign=len(labels) - sum(labels),
        )

        return seqs, labels

    train_seqs, train_labels = load_split("train")
    val_seqs, val_labels = load_split("val")
    test_seqs, test_labels = load_split("test")

    return train_seqs, train_labels, val_seqs, val_labels, test_seqs, test_labels


def generate_synthetic_dataset(
    num_benign: int = 10000,
    num_malicious: int = 5000,
    min_seq_len: int = 10,
    max_seq_len: int = 50,
) -> Tuple[List, List, List, List, List, List]:
    """
    Generate synthetic dataset for initial testing.

    Creates simple patterns:
    - Benign: Normal process chains (explorer.exe -> chrome.exe)
    - Malicious: Suspicious patterns (cmd.exe -> powershell.exe -> net.exe)
    """
    logger.info(
        "Generating synthetic dataset",
        num_benign=num_benign,
        num_malicious=num_malicious,
    )

    benign_templates = [
        ["explorer.exe", "chrome.exe", "notepad.exe"],
        ["svchost.exe", "taskhost.exe"],
        ["System", "smss.exe", "csrss.exe"],
    ]

    malicious_templates = [
        ["cmd.exe", "powershell.exe", "net.exe", "whoami.exe"],
        ["winword.exe", "cmd.exe", "certutil.exe", "mshta.exe"],
        ["rundll32.exe", "regsvr32.exe", "powershell.exe"],
        ["cmd.exe", "wmic.exe", "bitsadmin.exe"],
    ]

    def create_sequence(template: List[str], is_malicious: bool) -> List[Dict]:
        seq_len = np.random.randint(min_seq_len, max_seq_len + 1)
        sequence = []
        base_time = time.time() * 1000  # ms

        for i in range(seq_len):
            # Pick a process name
            if i < len(template):
                process_name = template[i]
            else:
                process_name = np.random.choice(template)

            # Create event
            event = {
                "event_type": "process",
                "timestamp": int(base_time + i * 1000 * np.random.uniform(0.1, 5)),
                "severity": "high" if is_malicious else "info",
                "payload": {
                    "pid": 1000 + i,
                    "ppid": 1000 + i - 1 if i > 0 else 500,
                    "name": process_name,
                    "path": f"C:\\Windows\\System32\\{process_name}",
                    "cmdline": f"{process_name} --flag",
                    "user": "SYSTEM" if is_malicious else "user",
                    "sha256": b"0" * 32,
                    "entropy": 7.5 if is_malicious else 4.5,
                    "is_elevated": is_malicious,
                    "is_signed": not is_malicious,
                    "parent_name": template[i - 1] if i > 0 else None,
                },
            }

            # Add network event occasionally for malicious
            if is_malicious and np.random.random() < 0.3:
                event = {
                    "event_type": "network",
                    "timestamp": int(base_time + i * 1000 + 500),
                    "severity": "high",
                    "payload": {
                        "remote_ip": "192.0.2.1",  # Public IP
                        "remote_port": 443,
                        "direction": "outbound",
                        "protocol": "tcp",
                        "bytes_sent": 10000,
                        "bytes_received": 50000,
                    },
                }

            sequence.append(event)

        return sequence

    # Generate benign sequences
    benign_seqs = []
    for _ in range(num_benign):
        template = np.random.choice(benign_templates)
        benign_seqs.append(create_sequence(template, is_malicious=False))

    # Generate malicious sequences
    malicious_seqs = []
    for _ in range(num_malicious):
        template = np.random.choice(malicious_templates)
        malicious_seqs.append(create_sequence(template, is_malicious=True))

    # Combine and shuffle
    all_seqs = benign_seqs + malicious_seqs
    all_labels = [0] * num_benign + [1] * num_malicious

    indices = np.random.permutation(len(all_seqs))
    all_seqs = [all_seqs[i] for i in indices]
    all_labels = [all_labels[i] for i in indices]

    # Split into train/val/test (70/15/15)
    train_end = int(0.7 * len(all_seqs))
    val_end = int(0.85 * len(all_seqs))

    train_seqs = all_seqs[:train_end]
    train_labels = all_labels[:train_end]
    val_seqs = all_seqs[train_end:val_end]
    val_labels = all_labels[train_end:val_end]
    test_seqs = all_seqs[val_end:]
    test_labels = all_labels[val_end:]

    logger.info(
        "Generated synthetic dataset",
        train_size=len(train_seqs),
        val_size=len(val_seqs),
        test_size=len(test_seqs),
    )

    return train_seqs, train_labels, val_seqs, val_labels, test_seqs, test_labels


def train_epoch(
    model: nn.Module,
    trainer: Any,
    dataloader: DataLoader,
    epoch: int,
) -> Dict[str, float]:
    """Train for one epoch."""
    total_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [train]")
    for features, mask, labels in pbar:
        metrics = trainer.train_step(features, mask, labels)

        total_loss += metrics["loss"]
        total_acc += metrics["accuracy"]
        num_batches += 1

        pbar.set_postfix(
            loss=f"{metrics['loss']:.4f}",
            acc=f"{metrics['accuracy']:.4f}",
        )

    return {
        "loss": total_loss / num_batches,
        "accuracy": total_acc / num_batches,
    }


def eval_epoch(
    model: nn.Module,
    trainer: Any,
    dataloader: DataLoader,
    split: str = "val",
) -> Dict[str, float]:
    """Evaluate for one epoch."""
    total_loss = 0.0
    total_acc = 0.0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"[{split}]")
    for features, mask, labels in pbar:
        metrics = trainer.eval_step(features, mask, labels)

        total_loss += metrics["loss"]
        total_acc += metrics["accuracy"]
        total_tp += metrics["tp"]
        total_fp += metrics["fp"]
        total_fn += metrics["fn"]
        total_tn += metrics["tn"]
        num_batches += 1

        pbar.set_postfix(
            loss=f"{metrics['loss']:.4f}",
            acc=f"{metrics['accuracy']:.4f}",
        )

    # Aggregate metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "loss": total_loss / num_batches,
        "accuracy": total_acc / num_batches,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    parser = argparse.ArgumentParser(description="Train sequence models")
    parser.add_argument(
        "--model",
        type=str,
        choices=["lstm", "transformer"],
        default="lstm",
        help="Model type",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset directory (if None, uses synthetic)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--seq-len", type=int, default=50, help="Max sequence length"
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device (cuda/cpu)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/sequence"),
        help="Output directory",
    )

    args = parser.parse_args()

    logger.info("Training configuration", **vars(args))

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load or generate dataset
    if args.data_dir is not None and args.data_dir.exists():
        train_seqs, train_labels, val_seqs, val_labels, test_seqs, test_labels = (
            load_dataset(args.data_dir)
        )
    else:
        logger.warning("No dataset provided, generating synthetic data")
        train_seqs, train_labels, val_seqs, val_labels, test_seqs, test_labels = (
            generate_synthetic_dataset()
        )

    # Create encoder
    encoder = SequenceEncoder(max_sequence_length=args.seq_len)

    # Create datasets
    train_dataset = SequenceDataset(train_seqs, train_labels, encoder)
    val_dataset = SequenceDataset(val_seqs, val_labels, encoder)
    test_dataset = SequenceDataset(test_seqs, test_labels, encoder)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=4)

    # Create model
    if args.model == "lstm":
        model = LSTMSequenceClassifier(
            input_dim=60,
            hidden_dim=128,
            num_layers=2,
            dropout=0.3,
            bidirectional=True,
            use_attention=True,
        )
        trainer = LSTMTrainer(model, learning_rate=args.lr, device=args.device)
    else:
        model = TransformerSequenceClassifier(
            input_dim=60,
            d_model=256,
            nhead=8,
            num_layers=4,
            dim_feedforward=512,
            dropout=0.1,
            max_seq_len=args.seq_len,
        )
        trainer = TransformerTrainer(
            model, learning_rate=args.lr, warmup_steps=1000, device=args.device
        )

    logger.info(
        "Model created",
        model_type=args.model,
        num_parameters=model.count_parameters(),
    )

    # Training loop
    best_val_f1 = 0.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        # Train
        train_metrics = train_epoch(model, trainer, train_loader, epoch)
        logger.info(f"Epoch {epoch} train", **train_metrics)

        # Validate
        val_metrics = eval_epoch(model, trainer, val_loader, split="val")
        logger.info(f"Epoch {epoch} val", **val_metrics)

        # Save best model
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch

            model_path = args.output_dir / f"{args.model}_best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": trainer.optimizer.state_dict(),
                    "val_f1": best_val_f1,
                    "config": {
                        "model_type": args.model,
                        "seq_len": args.seq_len,
                        "input_dim": 60,
                    },
                },
                model_path,
            )
            logger.info(
                f"Saved best model",
                path=str(model_path),
                val_f1=best_val_f1,
            )

    # Final test evaluation
    logger.info("Running final test evaluation...")
    test_metrics = eval_epoch(model, trainer, test_loader, split="test")
    logger.info("Test results", **test_metrics)

    # Save test results
    results = {
        "model": args.model,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "test_metrics": test_metrics,
        "num_parameters": model.count_parameters(),
    }

    results_path = args.output_dir / f"{args.model}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Training complete", results=results)


if __name__ == "__main__":
    main()
