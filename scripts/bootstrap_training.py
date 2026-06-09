#!/usr/bin/env python3
"""
Comprehensive ML training bootstrap script for Tamandua EDR.

Orchestrates the full pipeline:
  1. Data Acquisition  - download malware (MalwareBazaar) + collect goodware
  2. Training          - Malware-SMELL encoder + ByteTransformer + ensemble
  3. Validation        - quality gates (detection rate >= 90%, FP rate <= 5%)
  4. Export            - ONNX, state dicts, model manifest

Usage:
    python scripts/bootstrap_training.py --samples-per-class 10000
    python scripts/bootstrap_training.py --skip-acquisition --data-dir data/training
    python scripts/bootstrap_training.py --epochs 100 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so src.* imports resolve
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import structlog

logger = structlog.get_logger(__name__)


# ===================================================================
# Phase 1 -- Data Acquisition
# ===================================================================

def phase_acquisition(
    data_dir: str,
    samples_per_class: int,
    malware_tag: Optional[str] = None,
    skip: bool = False,
) -> Dict[str, Any]:
    """
    Download malware samples from MalwareBazaar and collect goodware
    from the local system.

    Returns a summary dict with counts and paths.
    """
    if skip:
        logger.info("Skipping acquisition phase (--skip-acquisition)")
        malware_dir = Path(data_dir) / "malware"
        goodware_dir = Path(data_dir) / "goodware"
        malware_count = len(list(malware_dir.glob("*"))) if malware_dir.exists() else 0
        goodware_count = len(list(goodware_dir.glob("*"))) if goodware_dir.exists() else 0
        return {
            "skipped": True,
            "malware_count": malware_count,
            "goodware_count": goodware_count,
            "data_dir": data_dir,
        }

    logger.info(
        "=== Phase 1: Data Acquisition ===",
        samples_per_class=samples_per_class,
        data_dir=data_dir,
    )

    malware_dir = Path(data_dir) / "malware"
    goodware_dir = Path(data_dir) / "goodware"
    malware_dir.mkdir(parents=True, exist_ok=True)
    goodware_dir.mkdir(parents=True, exist_ok=True)

    # ---- Malware from MalwareBazaar ----
    malware_count = 0
    try:
        from acquire_malware_bazaar import MalwareBazaarAcquirer

        acquirer = MalwareBazaarAcquirer(
            output_dir=str(malware_dir),
            max_workers=4,
            timeout=120,
        )
        kwargs: Dict[str, Any] = {"count": samples_per_class}
        if malware_tag:
            kwargs["tag"] = malware_tag
        samples = acquirer.acquire(**kwargs)
        malware_count = len(samples)
        logger.info("Malware acquisition complete", count=malware_count)
    except Exception as exc:
        logger.warning(
            "MalwareBazaar acquisition failed, checking existing files",
            error=str(exc),
        )
        malware_count = len(list(malware_dir.glob("*")))

    # ---- Goodware from system binaries ----
    goodware_count = 0
    try:
        from acquire_goodware import GoodwareAcquirer

        gw_acquirer = GoodwareAcquirer(
            output_dir=str(goodware_dir),
            verify_signatures=False,
        )
        collected = gw_acquirer.collect_from_system(max_samples=samples_per_class)
        goodware_count = len(collected)
        logger.info("Goodware collection complete", count=goodware_count)
    except Exception as exc:
        logger.warning(
            "Goodware collection failed, checking existing files",
            error=str(exc),
        )
        goodware_count = len(list(goodware_dir.glob("*")))

    summary = {
        "skipped": False,
        "malware_count": malware_count,
        "goodware_count": goodware_count,
        "data_dir": data_dir,
    }
    logger.info("Acquisition summary", **summary)
    return summary


# ===================================================================
# Phase 2 -- Training
# ===================================================================

def _train_smell(
    data_dir: str,
    model_dir: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    image_size: int,
    latent_dim: int,
    device: Optional[str],
) -> Dict[str, Any]:
    """
    Train the Malware-SMELL (VGG-19 encoder + S-Space markers) model.

    Returns training result dict with metrics and paths.
    """
    import numpy as np
    import torch

    from src.models.malware_smell.encoder import VGG19Encoder
    from src.models.malware_smell.markers import MarkerSet
    from src.training.dataset import get_dataloaders
    from src.training.trainer import Trainer

    logger.info(
        "--- Training Malware-SMELL ---",
        epochs=epochs,
        batch_size=batch_size,
        lr=learning_rate,
    )

    # Resolve device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device", device=device)

    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    encoder_save = str(model_path / "encoder.pt")
    markers_save = str(model_path / "markers.pkl")

    # Create data loaders
    train_loader, val_loader, test_loader = get_dataloaders(
        root_dir=data_dir,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=min(4, os.cpu_count() or 1),
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
        balance_classes=True,
    )

    logger.info(
        "Data loaders ready",
        train_batches=len(train_loader),
        val_batches=len(val_loader),
        test_batches=len(test_loader) if test_loader else 0,
    )

    # Initialize encoder
    encoder = VGG19Encoder(
        latent_dim=latent_dim,
        pretrained=True,
        freeze_backbone=False,
    )

    # Initialize markers
    marker_set = MarkerSet(
        latent_dim=latent_dim,
        num_similarity=3,
        num_dissimilarity=2,
    )
    marker_set.initialize_random(seed=42)

    sim_markers = torch.from_numpy(
        np.array(marker_set.similarity_markers, dtype=np.float32)
    )
    dissim_markers = torch.from_numpy(
        np.array(marker_set.dissimilarity_markers, dtype=np.float32)
    )

    # Create trainer
    trainer = Trainer(
        encoder=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        epochs=epochs,
        device=device,
        model_save_path=encoder_save,
        markers_save_path=markers_save,
        early_stopping_patience=10,
        scheduler_patience=5,
        contrastive_margin=1.0,
        similarity_markers=sim_markers,
        dissimilarity_markers=dissim_markers,
    )

    # Train
    start_time = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start_time

    # Update markers from trained embeddings
    logger.info("Updating markers from trained embeddings")
    encoder.eval()
    encoder.to(device)

    all_embeddings: List[np.ndarray] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch_data, batch_labels in train_loader:
            # Handle grayscale -> 3-channel conversion
            if batch_data.ndim == 3:
                batch_data = batch_data.unsqueeze(1)
            if batch_data.shape[1] == 1:
                batch_data = batch_data.expand(-1, 3, -1, -1)

            batch_data = batch_data.to(device)
            embeddings = encoder(batch_data)
            all_embeddings.append(embeddings.cpu().numpy())
            all_labels.extend(batch_labels.tolist())

    if all_embeddings:
        embeddings_np = np.concatenate(all_embeddings, axis=0)
        labels_np = np.array(all_labels)

        # Compute S-vectors (pairwise absolute differences)
        similar_s_vectors = []
        dissimilar_s_vectors = []

        n_samples = min(len(embeddings_np), 2000)
        indices = np.random.choice(len(embeddings_np), n_samples, replace=False)
        sampled_emb = embeddings_np[indices]
        sampled_lbl = labels_np[indices]

        for i in range(0, len(sampled_emb) - 1, 2):
            s_vec = np.abs(sampled_emb[i] - sampled_emb[i + 1])
            if sampled_lbl[i] == sampled_lbl[i + 1]:
                similar_s_vectors.append(s_vec)
            else:
                dissimilar_s_vectors.append(s_vec)

        if similar_s_vectors and dissimilar_s_vectors:
            marker_set.initialize_from_data(
                similar_s_vectors=np.array(similar_s_vectors),
                dissimilar_s_vectors=np.array(dissimilar_s_vectors),
            )
            marker_set.save(markers_save)
            logger.info(
                "Markers updated from data",
                similar_count=len(similar_s_vectors),
                dissimilar_count=len(dissimilar_s_vectors),
            )

    # Save reference embeddings
    ref_path = str(model_path / "reference_embeddings.npz")
    if all_embeddings:
        np.savez_compressed(
            ref_path,
            embeddings=embeddings_np,
            labels=labels_np,
        )

    result = {
        "model": "malware_smell",
        "best_val_loss": train_result.get("best_val_loss"),
        "final_epoch": train_result.get("final_epoch"),
        "training_time_seconds": round(elapsed, 1),
        "encoder_path": encoder_save,
        "markers_path": markers_save,
        "reference_embeddings_path": ref_path,
        "device": device,
    }
    logger.info("SMELL training complete", **result)
    return result


def _train_byte_transformer(
    data_dir: str,
    model_dir: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    variant: str,
    device: Optional[str],
    pretrain_epochs: int = 5,
) -> Dict[str, Any]:
    """
    Pre-train (MLM + SSP) then fine-tune the ByteTransformer model.

    Returns training result dict with metrics and paths.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    from src.models.byte_transformer.config import ByteTransformerConfig
    from src.models.byte_transformer.model import ByteTransformerModel
    from src.models.byte_transformer.tokenizer import ByteTokenizer

    logger.info(
        "--- Training ByteTransformer ---",
        variant=variant,
        epochs=epochs,
        pretrain_epochs=pretrain_epochs,
        batch_size=batch_size,
        lr=learning_rate,
    )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(model_dir) / "byte_transformer"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Select config variant
    if variant == "small":
        config = ByteTransformerConfig.small()
    else:
        config = ByteTransformerConfig.base()

    tokenizer = ByteTokenizer(config=config)

    # ---- Build dataset of raw binary files ----
    class _BinaryFileDataset(Dataset):
        """Reads raw binary files for transformer training."""

        VALID_EXT = {".bin", ".exe", ".dll", ".bytes", ".dat", ".so", ".dylib"}

        def __init__(self, root_dir: str, label: int, max_samples: int = 0):
            self.files: List[Tuple[str, int]] = []
            root = Path(root_dir)
            if not root.exists():
                return
            for f in root.iterdir():
                if f.is_file() and (f.suffix.lower() in self.VALID_EXT or f.suffix == ""):
                    self.files.append((str(f), label))
                    if 0 < max_samples <= len(self.files):
                        break

        def __len__(self) -> int:
            return len(self.files)

        def __getitem__(self, idx: int) -> Tuple[bytes, int]:
            path, label = self.files[idx]
            try:
                with open(path, "rb") as fh:
                    data = fh.read(config.max_seq_len * 4)
            except OSError:
                data = b"\x00" * 256
            return data, label

    malware_ds = _BinaryFileDataset(str(Path(data_dir) / "malware"), label=1)
    goodware_ds = _BinaryFileDataset(str(Path(data_dir) / "goodware"), label=0)

    from torch.utils.data import ConcatDataset

    full_ds = ConcatDataset([malware_ds, goodware_ds])

    if len(full_ds) == 0:
        logger.warning("No binary files found for ByteTransformer training")
        return {"model": "byte_transformer", "skipped": True, "reason": "no data"}

    # Split into train / val
    n_total = len(full_ds)
    n_val = max(1, int(n_total * 0.1))
    n_train = n_total - n_val

    train_ds, val_ds = torch.utils.data.random_split(full_ds, [n_train, n_val])

    def _collate_classify(batch: List[Tuple[bytes, int]]) -> Dict[str, torch.Tensor]:
        input_ids_list = []
        labels = []
        for raw_bytes, label in batch:
            tokens = tokenizer.tokenize(raw_bytes, max_length=config.max_seq_len)
            input_ids_list.append(torch.tensor(tokens, dtype=torch.long))
            labels.append(label)

        padded = nn.utils.rnn.pad_sequence(
            input_ids_list, batch_first=True, padding_value=config.pad_token_id
        )
        attention_mask = (padded != config.pad_token_id).long()
        return {
            "input_ids": padded,
            "attention_mask": attention_mask,
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def _collate_mlm(batch: List[Tuple[bytes, int]]) -> Dict[str, torch.Tensor]:
        input_ids_list = []
        for raw_bytes, _ in batch:
            tokens = tokenizer.tokenize(raw_bytes, max_length=config.max_seq_len)
            input_ids_list.append(torch.tensor(tokens, dtype=torch.long))

        padded = nn.utils.rnn.pad_sequence(
            input_ids_list, batch_first=True, padding_value=config.pad_token_id
        )
        attention_mask = (padded != config.pad_token_id).long()

        # Apply MLM masking
        masked_ids, mlm_labels = tokenizer.apply_mlm_mask(
            padded.numpy(), mask_prob=0.15
        )
        return {
            "input_ids": torch.tensor(masked_ids, dtype=torch.long),
            "attention_mask": attention_mask,
            "mlm_labels": torch.tensor(mlm_labels, dtype=torch.long),
        }

    train_loader_cls = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate_classify,
        num_workers=0,
    )
    val_loader_cls = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_classify,
        num_workers=0,
    )

    # ---- Phase A: MLM Pre-training (optional) ----
    model = ByteTransformerModel(config)
    model.to(device)

    if pretrain_epochs > 0:
        logger.info("ByteTransformer MLM pre-training", epochs=pretrain_epochs)
        pretrain_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_collate_mlm,
            num_workers=0,
        )
        optimizer_pt = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        model.train()
        for ep in range(pretrain_epochs):
            total_loss = 0.0
            n_batches = 0
            for batch in pretrain_loader:
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                mlm_labels = batch["mlm_labels"].to(device)

                optimizer_pt.zero_grad()
                outputs = model(input_ids, attention_mask=attn_mask, task="pretrain_mlm")

                # MLM loss: cross-entropy on masked positions
                logits = outputs  # shape [B, seq_len, vocab_size]
                loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fn(
                    logits.view(-1, config.vocab_size),
                    mlm_labels.view(-1),
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer_pt.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            logger.info(
                "MLM pre-train epoch",
                epoch=ep + 1,
                avg_loss=round(avg_loss, 4),
            )

        # Save pre-trained checkpoint
        pretrain_save = str(output_dir / "pretrained.pt")
        torch.save(model.state_dict(), pretrain_save)
        logger.info("Pre-trained checkpoint saved", path=pretrain_save)

    # ---- Phase B: Fine-tuning for classification ----
    logger.info("ByteTransformer fine-tuning", epochs=epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate * 0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )
    loss_fn = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    early_stop_patience = 10

    start_time = time.time()

    for ep in range(epochs):
        # -- Train --
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in train_loader_cls:
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask=attn_mask, task="classify")
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * labels.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        avg_train_loss = train_loss / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # -- Validate --
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader_cls:
                input_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                logits = model(input_ids, attention_mask=attn_mask, task="classify")
                loss = loss_fn(logits, labels)

                val_loss += loss.item() * labels.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        scheduler.step(avg_val_loss)

        if (ep + 1) % 5 == 1 or ep == epochs - 1:
            logger.info(
                "Fine-tune epoch",
                epoch=ep + 1,
                train_loss=round(avg_train_loss, 4),
                train_acc=round(train_acc, 4),
                val_loss=round(avg_val_loss, 4),
                val_acc=round(val_acc, 4),
            )

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = ep + 1
            patience_counter = 0
            torch.save(model.state_dict(), str(output_dir / "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                logger.info("Early stopping triggered", epoch=ep + 1)
                break

    elapsed = time.time() - start_time

    # Save final model
    final_path = str(output_dir / "byte_transformer.pt")
    torch.save(model.state_dict(), final_path)

    # Save config
    config_path = str(output_dir / "config.json")
    with open(config_path, "w") as f:
        json.dump(
            {
                "variant": variant,
                "vocab_size": config.vocab_size,
                "max_seq_len": config.max_seq_len,
                "d_model": config.d_model,
                "n_heads": config.n_heads,
                "n_layers": config.n_layers,
                "d_ff": config.d_ff,
                "dropout": config.dropout,
                "num_classes": config.num_classes,
            },
            f,
            indent=2,
        )

    result = {
        "model": "byte_transformer",
        "best_val_loss": round(best_val_loss, 6),
        "best_epoch": best_epoch,
        "final_val_acc": round(val_acc, 4),
        "training_time_seconds": round(elapsed, 1),
        "model_path": final_path,
        "config_path": config_path,
        "variant": variant,
        "device": device,
    }
    logger.info("ByteTransformer training complete", **result)
    return result


def _calibrate_ensemble(
    data_dir: str,
    model_dir: str,
    device: Optional[str],
) -> Dict[str, Any]:
    """
    Calibrate ensemble weights between SMELL and ByteTransformer using
    a held-out validation set.

    Returns calibration result dict.
    """
    import torch

    logger.info("--- Calibrating Ensemble ---")

    try:
        from src.models.malware_smell.model import MalwareSMELLModel
        from src.models.byte_transformer.inference import ByteTransformerInference
        from src.models.ensemble import EnsemblePredictor
    except ImportError as exc:
        logger.warning("Ensemble calibration skipped: missing imports", error=str(exc))
        return {"model": "ensemble", "skipped": True, "reason": str(exc)}

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load models
    smell_model = MalwareSMELLModel(model_path=model_dir, device=device)
    try:
        smell_model.load()
    except Exception as exc:
        logger.warning("SMELL model load failed for ensemble", error=str(exc))
        return {"model": "ensemble", "skipped": True, "reason": f"SMELL load: {exc}"}

    bt_path = str(Path(model_dir) / "byte_transformer" / "byte_transformer.pt")
    bt_model = None
    if Path(bt_path).exists():
        try:
            bt_model = ByteTransformerInference(
                model_path=bt_path,
                config_size="small",
                device=device,
            )
            bt_model.load()
        except Exception as exc:
            logger.warning("ByteTransformer load failed for ensemble", error=str(exc))
            bt_model = None

    models: Dict[str, Any] = {"malware_smell": smell_model}
    weights = {"malware_smell": 0.6}
    if bt_model is not None:
        models["byte_transformer"] = bt_model
        weights = {"malware_smell": 0.4, "byte_transformer": 0.6}

    ensemble = EnsemblePredictor(
        models=models,
        strategy="weighted_average",
        weights=weights,
    )

    # Build validation set from files
    validation_set: List[Dict[str, Any]] = []

    for label_val, subdir in [(0, "goodware"), (1, "malware")]:
        sample_dir = Path(data_dir) / subdir
        if not sample_dir.exists():
            continue
        count = 0
        for f in sample_dir.iterdir():
            if not f.is_file():
                continue
            try:
                raw = f.read_bytes()
                validation_set.append({"raw_bytes": raw, "label": label_val})
                count += 1
                if count >= 200:
                    break
            except OSError:
                continue

    if len(validation_set) < 10:
        logger.warning("Too few samples for ensemble calibration", count=len(validation_set))
        return {
            "model": "ensemble",
            "skipped": True,
            "reason": "insufficient validation data",
            "weights": weights,
        }

    try:
        ensemble.calibrate(validation_set)
        final_weights = ensemble.weights if hasattr(ensemble, "weights") else weights
    except Exception as exc:
        logger.warning("Ensemble calibration failed", error=str(exc))
        final_weights = weights

    # Save ensemble config
    ensemble_config = {
        "models": list(models.keys()),
        "strategy": "weighted_average",
        "weights": final_weights,
        "calibrated_at": datetime.now(timezone.utc).isoformat(),
        "validation_samples": len(validation_set),
    }
    config_path = str(Path(model_dir) / "ensemble_config.json")
    with open(config_path, "w") as f:
        json.dump(ensemble_config, f, indent=2)

    result = {
        "model": "ensemble",
        "weights": final_weights,
        "validation_samples": len(validation_set),
        "config_path": config_path,
    }
    logger.info("Ensemble calibration complete", **result)
    return result


def phase_training(
    data_dir: str,
    model_dir: str,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    image_size: int,
    latent_dim: int,
    bt_variant: str,
    bt_pretrain_epochs: int,
    device: Optional[str],
) -> Dict[str, Any]:
    """
    Train Malware-SMELL and ByteTransformer models, then calibrate ensemble.
    """
    logger.info("=== Phase 2: Training ===")

    results: Dict[str, Any] = {}

    # Train SMELL
    try:
        results["smell"] = _train_smell(
            data_dir=data_dir,
            model_dir=model_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            image_size=image_size,
            latent_dim=latent_dim,
            device=device,
        )
    except Exception as exc:
        logger.error("SMELL training failed", error=str(exc))
        results["smell"] = {"model": "malware_smell", "error": str(exc)}
        traceback.print_exc()

    # Train ByteTransformer
    try:
        results["byte_transformer"] = _train_byte_transformer(
            data_dir=data_dir,
            model_dir=model_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            variant=bt_variant,
            device=device,
            pretrain_epochs=bt_pretrain_epochs,
        )
    except Exception as exc:
        logger.error("ByteTransformer training failed", error=str(exc))
        results["byte_transformer"] = {"model": "byte_transformer", "error": str(exc)}
        traceback.print_exc()

    # Calibrate ensemble
    try:
        results["ensemble"] = _calibrate_ensemble(
            data_dir=data_dir,
            model_dir=model_dir,
            device=device,
        )
    except Exception as exc:
        logger.error("Ensemble calibration failed", error=str(exc))
        results["ensemble"] = {"model": "ensemble", "error": str(exc)}

    return results


# ===================================================================
# Phase 3 -- Validation
# ===================================================================

def phase_validation(
    data_dir: str,
    model_dir: str,
    device: Optional[str],
    detection_rate_threshold: float = 0.90,
    fp_rate_threshold: float = 0.05,
) -> Dict[str, Any]:
    """
    Evaluate trained models against quality gates.

    Quality gates:
      - Detection rate (recall for malware) >= 90%
      - False positive rate <= 5%

    Returns validation results with pass/fail for each gate.
    """
    import numpy as np
    import torch

    logger.info(
        "=== Phase 3: Validation ===",
        detection_rate_threshold=detection_rate_threshold,
        fp_rate_threshold=fp_rate_threshold,
    )

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    results: Dict[str, Any] = {"gates_passed": False}

    # ---- Evaluate SMELL ----
    smell_metrics = _evaluate_smell(data_dir, model_dir, device)
    results["smell"] = smell_metrics

    # ---- Evaluate ByteTransformer ----
    bt_metrics = _evaluate_byte_transformer(data_dir, model_dir, device)
    results["byte_transformer"] = bt_metrics

    # ---- Aggregate: use best model's metrics for gate check ----
    best_detection = max(
        smell_metrics.get("detection_rate", 0),
        bt_metrics.get("detection_rate", 0),
    )
    best_fp_rate = min(
        smell_metrics.get("fp_rate", 1.0),
        bt_metrics.get("fp_rate", 1.0),
    )

    results["best_detection_rate"] = best_detection
    results["best_fp_rate"] = best_fp_rate
    results["detection_gate"] = best_detection >= detection_rate_threshold
    results["fp_gate"] = best_fp_rate <= fp_rate_threshold
    results["gates_passed"] = results["detection_gate"] and results["fp_gate"]

    if results["gates_passed"]:
        logger.info(
            "Quality gates PASSED",
            detection_rate=round(best_detection, 4),
            fp_rate=round(best_fp_rate, 4),
        )
    else:
        logger.warning(
            "Quality gates FAILED",
            detection_rate=round(best_detection, 4),
            fp_rate=round(best_fp_rate, 4),
            detection_gate=results["detection_gate"],
            fp_gate=results["fp_gate"],
        )

    return results


def _evaluate_smell(
    data_dir: str,
    model_dir: str,
    device: str,
) -> Dict[str, Any]:
    """Evaluate Malware-SMELL on the test split."""
    import numpy as np
    import torch

    from src.models.malware_smell.encoder import VGG19Encoder
    from src.models.malware_smell.markers import MarkerSet
    from src.training.dataset import get_dataloaders

    logger.info("Evaluating Malware-SMELL model")

    encoder_path = Path(model_dir) / "encoder.pt"
    markers_path = Path(model_dir) / "markers.pkl"

    if not encoder_path.exists():
        logger.warning("SMELL encoder not found, skipping evaluation")
        return {"detection_rate": 0, "fp_rate": 1.0, "skipped": True}

    encoder = VGG19Encoder(latent_dim=256, pretrained=False, freeze_backbone=False)
    state = torch.load(str(encoder_path), map_location="cpu")
    encoder.load_state_dict(state)
    encoder.eval()
    encoder.to(device)

    marker_set = MarkerSet(latent_dim=256, num_similarity=3, num_dissimilarity=2)
    if markers_path.exists():
        marker_set.load(str(markers_path))
    else:
        marker_set.initialize_random()

    sim_markers = torch.from_numpy(
        np.array(marker_set.similarity_markers, dtype=np.float32)
    ).to(device)
    dissim_markers = torch.from_numpy(
        np.array(marker_set.dissimilarity_markers, dtype=np.float32)
    ).to(device)

    _, _, test_loader = get_dataloaders(
        root_dir=data_dir,
        image_size=64,
        batch_size=32,
        num_workers=0,
        train_ratio=0.8,
        validation_ratio=0.1,
        test_ratio=0.1,
    )

    if test_loader is None or len(test_loader) == 0:
        logger.warning("No test data available for SMELL evaluation")
        return {"detection_rate": 0, "fp_rate": 1.0, "skipped": True}

    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch_data, batch_labels in test_loader:
            if batch_data.ndim == 3:
                batch_data = batch_data.unsqueeze(1)
            if batch_data.shape[1] == 1:
                batch_data = batch_data.expand(-1, 3, -1, -1)

            batch_data = batch_data.to(device)
            embeddings = encoder(batch_data)

            # Cauchy similarity scoring
            sim_diff = embeddings.unsqueeze(1) - sim_markers.unsqueeze(0)
            sim_dist = 1.0 / (1.0 + (sim_diff**2).sum(dim=2))
            sim_score = sim_dist.sum(dim=1)

            dissim_diff = embeddings.unsqueeze(1) - dissim_markers.unsqueeze(0)
            dissim_dist = 1.0 / (1.0 + (dissim_diff**2).sum(dim=2))
            dissim_score = dissim_dist.sum(dim=1)

            # malicious if dissimilarity score > similarity score
            preds = (dissim_score > sim_score).long()
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch_labels.tolist())

    return _compute_metrics(all_labels, all_preds, "malware_smell")


def _evaluate_byte_transformer(
    data_dir: str,
    model_dir: str,
    device: str,
) -> Dict[str, Any]:
    """Evaluate ByteTransformer on test samples."""
    import torch
    import torch.nn as nn

    from src.models.byte_transformer.config import ByteTransformerConfig
    from src.models.byte_transformer.model import ByteTransformerModel
    from src.models.byte_transformer.tokenizer import ByteTokenizer

    logger.info("Evaluating ByteTransformer model")

    bt_dir = Path(model_dir) / "byte_transformer"
    model_path = bt_dir / "best_model.pt"
    if not model_path.exists():
        model_path = bt_dir / "byte_transformer.pt"
    if not model_path.exists():
        logger.warning("ByteTransformer model not found, skipping evaluation")
        return {"detection_rate": 0, "fp_rate": 1.0, "skipped": True}

    # Load config
    config_path = bt_dir / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            cfg = json.load(f)
        variant = cfg.get("variant", "small")
    else:
        variant = "small"

    config = ByteTransformerConfig.small() if variant == "small" else ByteTransformerConfig.base()
    tokenizer = ByteTokenizer(config=config)

    model = ByteTransformerModel(config)
    model.load_state_dict(torch.load(str(model_path), map_location="cpu"))
    model.eval()
    model.to(device)

    # Collect test files (last 10% of each class, sorted by name for determinism)
    all_preds: List[int] = []
    all_labels: List[int] = []
    valid_ext = {".bin", ".exe", ".dll", ".bytes", ".dat", ".so", ".dylib", ""}

    for label_val, subdir in [(0, "goodware"), (1, "malware")]:
        sample_dir = Path(data_dir) / subdir
        if not sample_dir.exists():
            continue

        files = sorted(
            [f for f in sample_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_ext]
        )
        # Use last 10% as test split (deterministic)
        split_idx = int(len(files) * 0.9)
        test_files = files[split_idx:]

        for fp in test_files:
            try:
                raw = fp.read_bytes()
                tokens = tokenizer.tokenize(raw, max_length=config.max_seq_len)
                input_ids = torch.tensor([tokens], dtype=torch.long).to(device)

                with torch.no_grad():
                    logits = model(input_ids, task="classify")
                    pred = logits.argmax(dim=1).item()

                all_preds.append(pred)
                all_labels.append(label_val)
            except Exception:
                continue

    if not all_labels:
        return {"detection_rate": 0, "fp_rate": 1.0, "skipped": True}

    return _compute_metrics(all_labels, all_preds, "byte_transformer")


def _compute_metrics(
    labels: List[int],
    preds: List[int],
    model_name: str,
) -> Dict[str, Any]:
    """Compute detection rate, FP rate, accuracy, precision, recall, F1."""
    import numpy as np

    labels_arr = np.array(labels)
    preds_arr = np.array(preds)

    tp = int(((preds_arr == 1) & (labels_arr == 1)).sum())
    fp = int(((preds_arr == 1) & (labels_arr == 0)).sum())
    tn = int(((preds_arr == 0) & (labels_arr == 0)).sum())
    fn = int(((preds_arr == 0) & (labels_arr == 1)).sum())

    total = len(labels)
    accuracy = (tp + tn) / max(total, 1)
    detection_rate = tp / max(tp + fn, 1)  # recall for malware
    fp_rate = fp / max(fp + tn, 1)
    precision = tp / max(tp + fp, 1)
    recall = detection_rate
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    metrics = {
        "model": model_name,
        "total_samples": total,
        "accuracy": round(accuracy, 4),
        "detection_rate": round(detection_rate, 4),
        "fp_rate": round(fp_rate, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }

    logger.info(f"{model_name} evaluation", **metrics)
    return metrics


# ===================================================================
# Phase 4 -- Export
# ===================================================================

def phase_export(
    model_dir: str,
    export_dir: Optional[str],
    version: Optional[str],
    quantize: bool = False,
) -> Dict[str, Any]:
    """
    Export trained models to ONNX + state dicts and generate a model manifest.

    Produces:
      - SMELL ONNX model
      - ByteTransformer ONNX model
      - Model cards (JSON) for each
      - Combined manifest.json
    """
    from src.training.model_exporter import ModelExporter
    from src.models.model_registry import ModelRegistry

    logger.info("=== Phase 4: Export ===")

    if version is None:
        version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")

    out_dir = export_dir or model_dir
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    exporter = ModelExporter(
        models_dir=out_dir,
        image_size=64,
        latent_dim=256,
        num_classes=8,
        opset_version=17,
    )

    results: Dict[str, Any] = {"version": version}

    # ---- SMELL ONNX ----
    try:
        smell_result = exporter.export_smell_onnx(
            version=version,
            model_dir=model_dir,
            quantize=quantize,
        )
        results["smell_onnx"] = smell_result
        logger.info("SMELL ONNX exported", path=smell_result["onnx_path"])
    except Exception as exc:
        logger.error("SMELL ONNX export failed", error=str(exc))
        results["smell_onnx"] = {"error": str(exc)}
        traceback.print_exc()

    # ---- ByteTransformer ONNX ----
    bt_model_path = str(Path(model_dir) / "byte_transformer" / "byte_transformer.pt")
    if Path(bt_model_path).exists():
        try:
            bt_result = exporter.export_transformer_onnx(
                version=version,
                model_path=bt_model_path,
            )
            results["byte_transformer_onnx"] = bt_result
            logger.info("ByteTransformer ONNX exported", path=bt_result["onnx_path"])
        except Exception as exc:
            logger.error("ByteTransformer ONNX export failed", error=str(exc))
            results["byte_transformer_onnx"] = {"error": str(exc)}
            traceback.print_exc()
    else:
        logger.warning("ByteTransformer weights not found, skipping ONNX export")
        results["byte_transformer_onnx"] = {"skipped": True}

    # ---- Model cards ----
    for model_type in ["malware_smell", "byte_transformer"]:
        try:
            card = exporter.generate_model_card(
                version=version,
                model_type=model_type,
            )
            results[f"{model_type}_card"] = card
        except Exception as exc:
            logger.warning(f"Model card generation failed for {model_type}", error=str(exc))

    # ---- Register in local registry ----
    try:
        registry = ModelRegistry(base_path=out_dir)
        reg_version = registry.register_trained_model(
            model_type="malware_smell",
            source_path=model_dir,
        )
        registry.update_status("malware_smell", reg_version, "exported")
        results["registry_version"] = reg_version
    except Exception as exc:
        logger.warning("Model registry update failed", error=str(exc))

    # ---- Combined manifest ----
    manifest = {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": {},
    }

    if "smell_onnx" in results and "error" not in results.get("smell_onnx", {}):
        manifest["models"]["malware_smell"] = {
            "onnx_path": results["smell_onnx"].get("onnx_path"),
            "sha256": results["smell_onnx"].get("sha256"),
            "file_size_bytes": results["smell_onnx"].get("file_size_bytes"),
        }

    if "byte_transformer_onnx" in results and "error" not in results.get("byte_transformer_onnx", {}):
        bt_info = results["byte_transformer_onnx"]
        if not bt_info.get("skipped"):
            manifest["models"]["byte_transformer"] = {
                "onnx_path": bt_info.get("onnx_path"),
                "sha256": bt_info.get("sha256"),
                "file_size_bytes": bt_info.get("file_size_bytes"),
            }

    # Add state dict references
    encoder_pt = Path(model_dir) / "encoder.pt"
    if encoder_pt.exists():
        manifest["models"].setdefault("malware_smell", {})["state_dict"] = str(encoder_pt)

    bt_pt = Path(model_dir) / "byte_transformer" / "byte_transformer.pt"
    if bt_pt.exists():
        manifest["models"].setdefault("byte_transformer", {})["state_dict"] = str(bt_pt)

    # Ensemble config
    ensemble_cfg = Path(model_dir) / "ensemble_config.json"
    if ensemble_cfg.exists():
        with open(ensemble_cfg) as f:
            manifest["ensemble"] = json.load(f)

    manifest_path = str(Path(out_dir) / f"manifest_{version}.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    results["manifest_path"] = manifest_path
    logger.info("Export complete", manifest=manifest_path, version=version)
    return results


# ===================================================================
# CLI Entry Point
# ===================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tamandua ML Training Bootstrap - full pipeline from data to deployment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/bootstrap_training.py --samples-per-class 10000
  python scripts/bootstrap_training.py --skip-acquisition --data-dir data/training
  python scripts/bootstrap_training.py --epochs 100 --batch-size 64 --device cuda
  python scripts/bootstrap_training.py --phase export --model-dir models
        """,
    )

    # Directories
    parser.add_argument(
        "--data-dir",
        default="data/training",
        help="Root directory for training data (default: data/training)",
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory to save trained model artifacts (default: models)",
    )
    parser.add_argument(
        "--export-dir",
        default=None,
        help="Directory for exported ONNX models (default: same as --model-dir)",
    )

    # Acquisition
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=5000,
        help="Number of samples to acquire per class (default: 5000)",
    )
    parser.add_argument(
        "--skip-acquisition",
        action="store_true",
        help="Skip data acquisition phase (use existing data)",
    )
    parser.add_argument(
        "--malware-tag",
        default=None,
        help="MalwareBazaar tag filter for acquisition",
    )

    # Training
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size (default: 32)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate (default: 0.0001)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=64,
        help="Image size for SMELL model (default: 64)",
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=256,
        help="Latent dimension for SMELL encoder (default: 256)",
    )
    parser.add_argument(
        "--bt-variant",
        choices=["small", "base"],
        default="small",
        help="ByteTransformer config variant (default: small)",
    )
    parser.add_argument(
        "--bt-pretrain-epochs",
        type=int,
        default=5,
        help="ByteTransformer MLM pre-training epochs (default: 5)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device: cuda, cpu, or auto (default: auto)",
    )

    # Validation
    parser.add_argument(
        "--detection-threshold",
        type=float,
        default=0.90,
        help="Minimum detection rate to pass quality gate (default: 0.90)",
    )
    parser.add_argument(
        "--fp-threshold",
        type=float,
        default=0.05,
        help="Maximum false positive rate to pass quality gate (default: 0.05)",
    )

    # Export
    parser.add_argument(
        "--version",
        default=None,
        help="Model version tag (default: auto-generated timestamp)",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Also produce INT8 quantized ONNX model",
    )

    # Phase selection
    parser.add_argument(
        "--phase",
        choices=["all", "acquire", "train", "validate", "export"],
        default="all",
        help="Run a specific phase only (default: all)",
    )

    # Output
    parser.add_argument(
        "--report",
        default=None,
        help="Path to save the final JSON report (default: <model-dir>/bootstrap_report.json)",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    start_time = time.time()
    report: Dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "phases": {},
    }

    logger.info(
        "Tamandua ML Training Bootstrap",
        phase=args.phase,
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        samples_per_class=args.samples_per_class,
        epochs=args.epochs,
    )

    exit_code = 0

    # ---- Phase 1: Acquisition ----
    if args.phase in ("all", "acquire"):
        try:
            report["phases"]["acquisition"] = phase_acquisition(
                data_dir=args.data_dir,
                samples_per_class=args.samples_per_class,
                malware_tag=args.malware_tag,
                skip=args.skip_acquisition,
            )
        except Exception as exc:
            logger.error("Acquisition phase failed", error=str(exc))
            report["phases"]["acquisition"] = {"error": str(exc)}
            traceback.print_exc()
            if args.phase == "acquire":
                exit_code = 1

    # ---- Phase 2: Training ----
    if args.phase in ("all", "train"):
        try:
            report["phases"]["training"] = phase_training(
                data_dir=args.data_dir,
                model_dir=args.model_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                image_size=args.image_size,
                latent_dim=args.latent_dim,
                bt_variant=args.bt_variant,
                bt_pretrain_epochs=args.bt_pretrain_epochs,
                device=args.device,
            )
        except Exception as exc:
            logger.error("Training phase failed", error=str(exc))
            report["phases"]["training"] = {"error": str(exc)}
            traceback.print_exc()
            if args.phase == "train":
                exit_code = 1

    # ---- Phase 3: Validation ----
    if args.phase in ("all", "validate"):
        try:
            validation = phase_validation(
                data_dir=args.data_dir,
                model_dir=args.model_dir,
                device=args.device,
                detection_rate_threshold=args.detection_threshold,
                fp_rate_threshold=args.fp_threshold,
            )
            report["phases"]["validation"] = validation

            if args.phase == "all" and not validation.get("gates_passed", False):
                logger.warning(
                    "Quality gates failed -- export will proceed but models "
                    "should be retrained with more data or tuned hyperparameters"
                )
        except Exception as exc:
            logger.error("Validation phase failed", error=str(exc))
            report["phases"]["validation"] = {"error": str(exc)}
            traceback.print_exc()
            if args.phase == "validate":
                exit_code = 1

    # ---- Phase 4: Export ----
    if args.phase in ("all", "export"):
        try:
            report["phases"]["export"] = phase_export(
                model_dir=args.model_dir,
                export_dir=args.export_dir,
                version=args.version,
                quantize=args.quantize,
            )
        except Exception as exc:
            logger.error("Export phase failed", error=str(exc))
            report["phases"]["export"] = {"error": str(exc)}
            traceback.print_exc()
            if args.phase == "export":
                exit_code = 1

    # ---- Final report ----
    elapsed = time.time() - start_time
    report["completed_at"] = datetime.now(timezone.utc).isoformat()
    report["total_time_seconds"] = round(elapsed, 1)
    report["exit_code"] = exit_code

    # Determine overall success
    validation_result = report.get("phases", {}).get("validation", {})
    report["quality_gates_passed"] = validation_result.get("gates_passed", False)

    # Save report
    report_path = args.report
    if report_path is None:
        Path(args.model_dir).mkdir(parents=True, exist_ok=True)
        report_path = str(Path(args.model_dir) / "bootstrap_report.json")

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(
        "Bootstrap complete",
        total_time=f"{elapsed:.1f}s",
        exit_code=exit_code,
        quality_gates=report["quality_gates_passed"],
        report=report_path,
    )

    # Print summary to stdout
    print("\n" + "=" * 60)
    print("  TAMANDUA ML TRAINING BOOTSTRAP - SUMMARY")
    print("=" * 60)
    print(f"  Total time:        {elapsed:.1f}s")
    print(f"  Quality gates:     {'PASSED' if report['quality_gates_passed'] else 'FAILED'}")

    acq = report.get("phases", {}).get("acquisition", {})
    if acq:
        print(f"  Malware samples:   {acq.get('malware_count', 'N/A')}")
        print(f"  Goodware samples:  {acq.get('goodware_count', 'N/A')}")

    val = report.get("phases", {}).get("validation", {})
    if val:
        print(f"  Detection rate:    {val.get('best_detection_rate', 'N/A')}")
        print(f"  FP rate:           {val.get('best_fp_rate', 'N/A')}")

    exp = report.get("phases", {}).get("export", {})
    if exp:
        print(f"  Model version:     {exp.get('version', 'N/A')}")
        print(f"  Manifest:          {exp.get('manifest_path', 'N/A')}")

    print(f"  Full report:       {report_path}")
    print("=" * 60 + "\n")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
