#!/usr/bin/env python3
"""
Scheduled training pipeline for Malware-SMELL.

Can be run as a cron job or called from the Elixir backend.
- Checks if new training data is available (new samples since last training)
- Splits data: 80% train, 10% validation, 10% test
- Runs the training pipeline with early stopping
- Evaluates on test set, generates metrics (accuracy, precision, recall, F1 per family)
- If metrics meet threshold (e.g., accuracy > 85%), promotes model
- Logs all metrics to models/training_history.json

Usage:
    # Check and train if needed
    python scripts/scheduled_training.py

    # Force training regardless of new data
    python scripts/scheduled_training.py --force

    # Use specific data directory
    python scripts/scheduled_training.py --data-dir data/training --output-dir models

    # Set minimum accuracy for promotion
    python scripts/scheduled_training.py --min-accuracy 0.85

    # Dry run (check but don't train)
    python scripts/scheduled_training.py --dry-run
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


class ScheduledTrainer:
    """
    Manages scheduled training runs for Malware-SMELL.

    Checks for new training data, runs the training pipeline,
    evaluates results, and promotes models that meet quality thresholds.
    """

    def __init__(
        self,
        data_dir: str = "data/training",
        output_dir: str = "models",
        min_accuracy: float = 0.85,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 0.0001,
        early_stopping_patience: int = 10,
    ):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.min_accuracy = min_accuracy
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.early_stopping_patience = early_stopping_patience

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.history_path = self.output_dir / "training_history.json"
        self.latest_path = self.output_dir / "latest.json"

    def _load_history(self) -> List[Dict[str, Any]]:
        """Load training history."""
        if self.history_path.exists():
            try:
                with open(self.history_path, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return []

    def _save_history(self, history: List[Dict[str, Any]]) -> None:
        """Save training history."""
        with open(self.history_path, "w") as f:
            json.dump(history, f, indent=2)

    def _load_latest(self) -> Dict[str, Any]:
        """Load latest model info."""
        if self.latest_path.exists():
            try:
                with open(self.latest_path, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {}

    def _get_manifest(self) -> Dict[str, Any]:
        """Load the dataset manifest."""
        manifest_path = self.data_dir / "manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {"samples": {}}

    def check_new_data(self) -> Tuple[bool, int, str]:
        """
        Check if new training data is available since the last training.

        Returns:
            (has_new_data, new_sample_count, reason)
        """
        manifest = self._get_manifest()
        latest = self._load_latest()

        total_samples = len(manifest.get("samples", {}))
        if total_samples == 0:
            return False, 0, "No training data available"

        last_training_samples = latest.get("training_samples", 0)
        new_samples = total_samples - last_training_samples

        if new_samples > 0:
            return True, new_samples, f"{new_samples} new samples since last training"

        # Check if last training was long ago
        last_trained = latest.get("trained_at", "")
        if last_trained:
            try:
                last_date = datetime.fromisoformat(last_trained)
                days_since = (datetime.now() - last_date).days
                if days_since >= 30:
                    return True, 0, f"Last training was {days_since} days ago"
            except (ValueError, TypeError):
                pass

        return False, 0, "No new data available"

    def _collect_samples(self) -> Tuple[List[str], List[int], List[str]]:
        """
        Collect all sample file paths and labels from the data directory.

        Returns:
            (file_paths, labels, families)
        """
        file_paths = []
        labels = []
        families = []

        manifest = self._get_manifest()
        samples = manifest.get("samples", {})

        # Collect malware samples
        malware_dir = self.data_dir / "malware"
        if malware_dir.exists():
            for family_dir in malware_dir.iterdir():
                if family_dir.is_dir():
                    family_name = family_dir.name
                    for sample_file in family_dir.glob("*.bin"):
                        sha256 = sample_file.stem
                        file_paths.append(str(sample_file))
                        labels.append(1)
                        # Use family from manifest if available
                        sample_info = samples.get(sha256, {})
                        families.append(
                            sample_info.get("family", family_name)
                        )

        # Collect clean samples
        clean_dir = self.data_dir / "clean"
        if clean_dir.exists():
            for sample_file in clean_dir.glob("*.bin"):
                file_paths.append(str(sample_file))
                labels.append(0)
                families.append("benign")

        return file_paths, labels, families

    def _split_data(
        self,
        file_paths: List[str],
        labels: List[int],
        families: List[str],
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> Dict[str, Dict]:
        """
        Split data into train/val/test sets with stratification.

        Returns:
            Dict with 'train', 'val', 'test' keys, each containing
            'files', 'labels', 'families'.
        """
        np.random.seed(seed)

        indices = np.arange(len(file_paths))
        np.random.shuffle(indices)

        # Stratify by label
        splits = {"train": [], "val": [], "test": []}

        for label in [0, 1]:
            label_indices = [i for i in indices if labels[i] == label]
            n = len(label_indices)

            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            splits["train"].extend(label_indices[:train_end])
            splits["val"].extend(label_indices[train_end:val_end])
            splits["test"].extend(label_indices[val_end:])

        result = {}
        for split_name, split_indices in splits.items():
            np.random.shuffle(split_indices)
            result[split_name] = {
                "files": [file_paths[i] for i in split_indices],
                "labels": [labels[i] for i in split_indices],
                "families": [families[i] for i in split_indices],
            }

        return result

    def train(self, force: bool = False) -> Optional[Dict[str, Any]]:
        """
        Run the full training pipeline.

        Args:
            force: Force training even without new data

        Returns:
            Training result dict or None if skipped
        """
        # Check for new data
        has_new, new_count, reason = self.check_new_data()
        logger.info("Data check: %s (new=%d)", reason, new_count)

        if not has_new and not force:
            logger.info("No new data, skipping training")
            return None

        # Collect samples
        file_paths, labels, families = self._collect_samples()
        total_samples = len(file_paths)

        if total_samples < 20:
            logger.warning("Insufficient training data: %d samples", total_samples)
            return None

        malware_count = sum(1 for l in labels if l == 1)
        clean_count = sum(1 for l in labels if l == 0)
        logger.info(
            "Training data: %d total (%d malware, %d clean)",
            total_samples,
            malware_count,
            clean_count,
        )

        # Split data
        splits = self._split_data(file_paths, labels, families)
        logger.info(
            "Splits: train=%d, val=%d, test=%d",
            len(splits["train"]["files"]),
            len(splits["val"]["files"]),
            len(splits["test"]["files"]),
        )

        # Generate version
        version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        version_dir = self.output_dir / f"malware_smell_{version}"
        version_dir.mkdir(parents=True, exist_ok=True)

        # Run training
        start_time = time.time()
        result = self._run_training(splits, version_dir, version)
        training_time = time.time() - start_time

        if result is None:
            logger.error("Training failed")
            return None

        result["version"] = version
        result["training_time_seconds"] = training_time
        result["total_samples"] = total_samples
        result["malware_count"] = malware_count
        result["clean_count"] = clean_count
        result["trained_at"] = datetime.now().isoformat()

        # Evaluate on test set
        test_metrics = self._evaluate(splits["test"], version_dir)
        result["test_metrics"] = test_metrics

        logger.info(
            "Training complete: accuracy=%.4f, precision=%.4f, recall=%.4f, f1=%.4f",
            test_metrics.get("accuracy", 0),
            test_metrics.get("precision", 0),
            test_metrics.get("recall", 0),
            test_metrics.get("f1", 0),
        )

        # Check if model meets promotion threshold
        accuracy = test_metrics.get("accuracy", 0)
        promoted = False

        if accuracy >= self.min_accuracy:
            self._promote_model(version, version_dir, result)
            promoted = True
            logger.info("Model %s promoted (accuracy=%.4f >= %.4f)", version, accuracy, self.min_accuracy)
        else:
            logger.warning(
                "Model %s NOT promoted (accuracy=%.4f < %.4f)",
                version,
                accuracy,
                self.min_accuracy,
            )

        result["promoted"] = promoted

        # Save to history
        history = self._load_history()
        history.append(result)
        self._save_history(history)

        return result

    def _run_training(
        self,
        splits: Dict[str, Dict],
        output_dir: Path,
        version: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Run the actual training loop.

        Returns:
            Dict with training metrics or None on failure.
        """
        try:
            import torch
            import torch.optim as optim
            from src.models.malware_smell.encoder import VGG19Encoder
            from src.models.malware_smell.markers import MarkerSet
            from src.preprocessing.binary_to_image import binary_to_image
        except ImportError as e:
            logger.error("Missing dependency: %s", e)
            return None

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Training on device: %s", device)

        # Initialize model
        encoder = VGG19Encoder(
            latent_dim=256, pretrained=True, freeze_backbone=False
        ).to(device)

        markers = MarkerSet(latent_dim=256, num_similarity=3, num_dissimilarity=2)
        markers.initialize_random(seed=42)

        optimizer = optim.Adam(encoder.parameters(), lr=self.learning_rate)
        margin = 1.0

        # Load training images
        def load_split_images(split_data, max_per_split=None):
            images, lbls = [], []
            files = split_data["files"]
            labels = split_data["labels"]
            if max_per_split:
                files = files[:max_per_split]
                labels = labels[:max_per_split]
            for fpath, label in zip(files, labels):
                try:
                    with open(fpath, "rb") as f:
                        data = f.read()
                    img = binary_to_image(data, size=64)
                    images.append(img)
                    lbls.append(label)
                except Exception:
                    continue
            return images, lbls

        logger.info("Loading training images...")
        train_images, train_labels = load_split_images(splits["train"])
        val_images, val_labels = load_split_images(splits["val"])

        if len(train_images) < 10:
            logger.error("Too few training images: %d", len(train_images))
            return None

        logger.info("Loaded %d train, %d val images", len(train_images), len(val_images))

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        train_losses = []
        val_losses = []

        for epoch in range(1, self.epochs + 1):
            # Train epoch
            encoder.train()
            epoch_loss = 0.0
            n_batches = 0

            indices = np.random.permutation(len(train_images))
            for i in range(0, len(indices) - self.batch_size, self.batch_size):
                batch_idx = indices[i : i + self.batch_size]
                if len(batch_idx) < 2:
                    continue

                batch_tensors = []
                batch_labels = []
                for idx in batch_idx:
                    img = train_images[idx]
                    t = torch.from_numpy(img).float().unsqueeze(0).repeat(3, 1, 1)
                    batch_tensors.append(t)
                    batch_labels.append(train_labels[idx])

                batch = torch.stack(batch_tensors).to(device)
                lbl_tensor = torch.tensor(batch_labels, device=device)

                # Create pairs
                idx1 = torch.arange(0, len(batch_idx) - 1)
                idx2 = torch.arange(1, len(batch_idx))
                pair_labels = (lbl_tensor[idx1] != lbl_tensor[idx2]).float()

                optimizer.zero_grad()
                z1 = encoder(batch[idx1])
                z2 = encoder(batch[idx2])

                distances = torch.norm(z1 - z2, p=2, dim=1)
                same_loss = (1 - pair_labels) * distances ** 2
                diff_loss = pair_labels * torch.clamp(margin - distances, min=0) ** 2
                loss = torch.mean(same_loss + diff_loss)

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            train_loss = epoch_loss / max(n_batches, 1)
            train_losses.append(train_loss)

            # Validation
            encoder.eval()
            val_loss = 0.0
            val_batches = 0

            with torch.no_grad():
                for i in range(0, len(val_images) - self.batch_size, self.batch_size):
                    batch_imgs = val_images[i : i + self.batch_size]
                    batch_lbls = val_labels[i : i + self.batch_size]
                    if len(batch_imgs) < 2:
                        continue

                    tensors = [
                        torch.from_numpy(img).float().unsqueeze(0).repeat(3, 1, 1)
                        for img in batch_imgs
                    ]
                    batch = torch.stack(tensors).to(device)
                    lbl_t = torch.tensor(batch_lbls, device=device)

                    idx1 = torch.arange(0, len(batch_imgs) - 1)
                    idx2 = torch.arange(1, len(batch_imgs))
                    pair_labels = (lbl_t[idx1] != lbl_t[idx2]).float()

                    z1 = encoder(batch[idx1])
                    z2 = encoder(batch[idx2])

                    distances = torch.norm(z1 - z2, p=2, dim=1)
                    same_loss = (1 - pair_labels) * distances ** 2
                    diff_loss = pair_labels * torch.clamp(margin - distances, min=0) ** 2
                    loss = torch.mean(same_loss + diff_loss)

                    val_loss += loss.item()
                    val_batches += 1

            val_loss = val_loss / max(val_batches, 1)
            val_losses.append(val_loss)

            if epoch % 5 == 0 or epoch == 1:
                logger.info(
                    "Epoch %d/%d: train_loss=%.4f, val_loss=%.4f",
                    epoch, self.epochs, train_loss, val_loss,
                )

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(encoder.state_dict(), output_dir / "encoder.pt")
            else:
                patience_counter += 1
                if patience_counter >= self.early_stopping_patience:
                    logger.info("Early stopping at epoch %d", epoch)
                    break

        # Load best encoder
        encoder.load_state_dict(
            torch.load(output_dir / "encoder.pt", map_location=device)
        )
        encoder.eval()

        # Update markers from embeddings
        logger.info("Updating markers from learned embeddings...")
        all_embeddings = []
        all_labels = []

        with torch.no_grad():
            for img, label in zip(train_images, train_labels):
                t = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
                t = t.repeat(1, 3, 1, 1).to(device)
                z = encoder(t).cpu().numpy().flatten()
                all_embeddings.append(z)
                all_labels.append(label)

        embeddings = np.array(all_embeddings, dtype=np.float32)
        labels_arr = np.array(all_labels, dtype=np.int32)

        # Compute S-vectors for marker optimization
        sim_vectors, dissim_vectors = [], []
        for i in range(min(500, len(embeddings))):
            for j in range(i + 1, min(i + 10, len(embeddings))):
                s_vec = np.abs(embeddings[i] - embeddings[j])
                if labels_arr[i] == labels_arr[j]:
                    sim_vectors.append(s_vec)
                else:
                    dissim_vectors.append(s_vec)

        if sim_vectors and dissim_vectors:
            markers.initialize_from_data(
                np.array(sim_vectors), np.array(dissim_vectors)
            )

        # Save markers
        markers.save(output_dir / "markers.pkl")

        # Save reference embeddings
        np.savez(
            output_dir / "reference_embeddings.npz",
            embeddings=embeddings,
            labels=labels_arr,
        )

        # Save metadata
        metadata = {
            "version": version,
            "encoder": "VGG-19",
            "latent_dim": 256,
            "num_similarity_markers": 3,
            "num_dissimilarity_markers": 2,
            "training_samples": len(train_images),
            "trained": True,
            "best_val_loss": float(best_val_loss),
            "epochs_run": len(train_losses),
        }
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        return {
            "best_val_loss": float(best_val_loss),
            "epochs_run": len(train_losses),
            "train_losses": [float(l) for l in train_losses],
            "val_losses": [float(l) for l in val_losses],
        }

    def _evaluate(
        self,
        test_data: Dict,
        model_dir: Path,
    ) -> Dict[str, Any]:
        """
        Evaluate the trained model on the test set.

        Returns metrics: accuracy, precision, recall, F1, per-family breakdown.
        """
        try:
            import torch
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.metrics import (
                accuracy_score,
                precision_score,
                recall_score,
                f1_score,
                classification_report,
            )
            from src.models.malware_smell.encoder import VGG19Encoder
            from src.preprocessing.binary_to_image import binary_to_image
        except ImportError as e:
            logger.error("Missing dependency for evaluation: %s", e)
            return {"accuracy": 0, "error": str(e)}

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load trained encoder
        encoder = VGG19Encoder(latent_dim=256, pretrained=True).to(device)
        encoder_path = model_dir / "encoder.pt"
        if encoder_path.exists():
            encoder.load_state_dict(
                torch.load(encoder_path, map_location=device)
            )
        encoder.eval()

        # Load reference embeddings
        ref_path = model_dir / "reference_embeddings.npz"
        if not ref_path.exists():
            return {"accuracy": 0, "error": "No reference embeddings"}

        ref_data = np.load(ref_path)
        ref_embeddings = ref_data["embeddings"]
        ref_labels = ref_data["labels"]

        # Build KNN
        knn = KNeighborsClassifier(n_neighbors=3, metric="euclidean")
        knn.fit(ref_embeddings, ref_labels)

        # Encode test samples
        test_embeddings = []
        test_labels = []

        with torch.no_grad():
            for fpath, label in zip(test_data["files"], test_data["labels"]):
                try:
                    with open(fpath, "rb") as f:
                        data = f.read()
                    img = binary_to_image(data, size=64)
                    t = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
                    t = t.repeat(1, 3, 1, 1).to(device)
                    z = encoder(t).cpu().numpy().flatten()
                    test_embeddings.append(z)
                    test_labels.append(label)
                except Exception:
                    continue

        if len(test_embeddings) < 2:
            return {"accuracy": 0, "error": "Too few test samples"}

        test_embeddings = np.array(test_embeddings)
        test_labels = np.array(test_labels)

        # Predict
        predictions = knn.predict(test_embeddings)

        # Calculate metrics
        accuracy = float(accuracy_score(test_labels, predictions))
        precision = float(
            precision_score(test_labels, predictions, average="binary", zero_division=0)
        )
        recall = float(
            recall_score(test_labels, predictions, average="binary", zero_division=0)
        )
        f1 = float(
            f1_score(test_labels, predictions, average="binary", zero_division=0)
        )

        # Per-family metrics
        family_metrics = {}
        test_families = test_data.get("families", [])
        if test_families and len(test_families) == len(test_labels):
            unique_families = set(test_families)
            for family in unique_families:
                family_mask = np.array(
                    [f == family for f in test_families[: len(test_labels)]]
                )
                if family_mask.sum() > 0:
                    family_acc = float(
                        accuracy_score(
                            test_labels[family_mask], predictions[family_mask]
                        )
                    )
                    family_metrics[family] = {
                        "accuracy": family_acc,
                        "count": int(family_mask.sum()),
                    }

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "test_samples": len(test_labels),
            "family_metrics": family_metrics,
        }

    def _promote_model(
        self,
        version: str,
        version_dir: Path,
        result: Dict[str, Any],
    ) -> None:
        """
        Promote a trained model to production.

        - Copies model files to the main models directory
        - Exports to ONNX format
        - Updates latest.json
        """
        # Copy model files to main models directory
        for fname in ["encoder.pt", "markers.pkl", "reference_embeddings.npz", "metadata.json"]:
            src = version_dir / fname
            dst = self.output_dir / fname
            if src.exists():
                import shutil
                shutil.copy2(src, dst)

        # Export ONNX
        try:
            onnx_path = version_dir / f"malware_smell_{version}.onnx"
            self._export_onnx(version_dir, str(onnx_path))

            # Also copy ONNX to main models dir
            import shutil
            shutil.copy2(onnx_path, self.output_dir / "malware_smell.onnx")
        except Exception as e:
            logger.warning("ONNX export failed: %s", e)

        # Update latest.json
        latest = {
            "version": version,
            "model_path": str(version_dir),
            "onnx_path": str(self.output_dir / "malware_smell.onnx"),
            "trained_at": datetime.now().isoformat(),
            "training_samples": result.get("total_samples", 0),
            "metrics": result.get("test_metrics", {}),
        }

        with open(self.latest_path, "w") as f:
            json.dump(latest, f, indent=2)

        logger.info("Model %s promoted to production", version)

    def _export_onnx(self, model_dir: Path, output_path: str) -> None:
        """Export model to ONNX format."""
        try:
            import torch
            from src.models.malware_smell.encoder import VGG19Encoder
            from src.models.malware_smell.markers import MarkerSet

            # Use the export_onnx script logic
            sys.path.insert(0, str(Path(__file__).parent))
            from export_onnx import load_model, export_onnx

            model = load_model(str(model_dir))
            export_onnx(model, output_path)
            logger.info("ONNX model exported to %s", output_path)
        except ImportError as e:
            logger.warning("Cannot export ONNX: %s", e)
        except Exception as e:
            logger.warning("ONNX export error: %s", e)


def main():
    parser = argparse.ArgumentParser(
        description="Scheduled training for Malware-SMELL",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/training",
        help="Training data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Model output directory",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.85,
        help="Minimum accuracy for model promotion",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate")
    parser.add_argument(
        "--patience", type=int, default=10, help="Early stopping patience"
    )
    parser.add_argument(
        "--force", action="store_true", help="Force training even without new data"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check for new data but do not train",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Output result as JSON (for backend integration)",
    )

    args = parser.parse_args()

    trainer = ScheduledTrainer(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        min_accuracy=args.min_accuracy,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        early_stopping_patience=args.patience,
    )

    if args.dry_run:
        has_new, count, reason = trainer.check_new_data()
        result = {"should_train": has_new, "new_samples": count, "reason": reason}
        if args.json_output:
            print(json.dumps(result))
        else:
            print(f"Should train: {has_new}")
            print(f"New samples: {count}")
            print(f"Reason: {reason}")
        return

    result = trainer.train(force=args.force)

    if result is None:
        output = {"status": "skipped", "reason": "No new data or insufficient data"}
    else:
        output = {
            "status": "completed",
            "version": result.get("version"),
            "promoted": result.get("promoted", False),
            "metrics": result.get("test_metrics", {}),
            "training_time": result.get("training_time_seconds"),
            "samples": result.get("total_samples"),
        }

    if args.json_output:
        print(json.dumps(output))
    else:
        print("\n" + "=" * 60)
        print("Training Result")
        print("=" * 60)
        for k, v in output.items():
            print(f"  {k}: {v}")
        print("=" * 60)


if __name__ == "__main__":
    main()
