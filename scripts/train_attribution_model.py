#!/usr/bin/env python3
"""
Train Attribution Model

Trains the threat actor attribution ML model using:
- Historical attribution data
- Threat actor profiles (130+ groups)
- Synthetic campaign generation
- Cross-validation and evaluation
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.attribution.feature_extractor import AttributionFeatureExtractor
from src.attribution.ttp_embedder import TTPEmbedder
from src.attribution.classifier import AttributionClassifier
from src.attribution.explainer import AttributionExplainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class AttributionModelTrainer:
    """Trainer for attribution models"""

    def __init__(
        self,
        output_dir: str = "models/attribution",
        use_synthetic: bool = True,
    ):
        """
        Initialize trainer

        Args:
            output_dir: Directory to save trained models
            use_synthetic: Whether to generate synthetic training data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.use_synthetic = use_synthetic

        # Initialize components
        self.feature_extractor = AttributionFeatureExtractor()
        self.ttp_embedder = TTPEmbedder()

        logger.info("Attribution model trainer initialized")

    def load_training_data(
        self,
        data_path: str = None,
    ) -> Tuple[List[Dict], List[str]]:
        """
        Load training data from file or generate synthetic

        Args:
            data_path: Path to training data JSON

        Returns:
            (alert_data_list, labels_list)
        """
        if data_path and Path(data_path).exists():
            logger.info(f"Loading training data from {data_path}")
            with open(data_path, "r") as f:
                data = json.load(f)

            alert_data = data["alerts"]
            labels = data["labels"]

            logger.info(f"Loaded {len(alert_data)} training samples")
            return alert_data, labels

        elif self.use_synthetic:
            logger.info("Generating synthetic training data")
            return self.generate_synthetic_data()

        else:
            raise ValueError("No training data available")

    def generate_synthetic_data(
        self,
        samples_per_actor: int = 50,
    ) -> Tuple[List[Dict], List[str]]:
        """
        Generate synthetic training data for threat actors

        Args:
            samples_per_actor: Number of samples per threat actor

        Returns:
            (alert_data_list, labels_list)
        """
        logger.info(f"Generating {samples_per_actor} samples per actor")

        # Threat actor profiles with characteristic TTPs and tools
        actor_profiles = {
            "APT29": {
                "ttps": ["T1059.001", "T1047", "T1071.001", "T1003.001", "T1021.002"],
                "tools": ["mimikatz", "cobalt_strike", "powershell"],
                "targets": ["government", "defense", "technology"],
                "regions": ["north_america", "europe"],
            },
            "APT28": {
                "ttps": ["T1566", "T1059.001", "T1003", "T1071.001", "T1105"],
                "tools": ["metasploit", "empire", "mimikatz"],
                "targets": ["government", "defense", "media"],
                "regions": ["north_america", "europe"],
            },
            "Lazarus_Group": {
                "ttps": ["T1566", "T1190", "T1047", "T1105", "T1486"],
                "tools": ["cobalt_strike", "mimikatz"],
                "targets": ["finance", "technology", "government"],
                "regions": ["asia_pacific", "north_america"],
            },
            "FIN7": {
                "ttps": ["T1566", "T1059.001", "T1003", "T1021", "T1560"],
                "tools": ["mimikatz", "cobalt_strike", "carbanak"],
                "targets": ["retail", "finance", "hospitality"],
                "regions": ["north_america", "europe"],
            },
            "Conti": {
                "ttps": ["T1486", "T1490", "T1003", "T1021", "T1569"],
                "tools": ["mimikatz", "cobalt_strike"],
                "targets": ["healthcare", "manufacturing", "government"],
                "regions": ["north_america", "europe"],
            },
            "LockBit": {
                "ttps": ["T1486", "T1490", "T1070", "T1105", "T1053"],
                "tools": ["mimikatz", "cobalt_strike"],
                "targets": ["manufacturing", "technology", "finance"],
                "regions": ["north_america", "europe", "asia_pacific"],
            },
        }

        # Add more actors with variations
        for i in range(10, 40):
            actor_name = f"APT{i}"
            actor_profiles[actor_name] = self._generate_random_profile()

        alert_data = []
        labels = []

        for actor, profile in actor_profiles.items():
            for _ in range(samples_per_actor):
                alert = self._generate_synthetic_alert(actor, profile)
                alert_data.append(alert)
                labels.append(actor)

        logger.info(f"Generated {len(alert_data)} synthetic samples for {len(actor_profiles)} actors")

        return alert_data, labels

    def _generate_random_profile(self) -> Dict:
        """Generate random threat actor profile"""
        import random

        all_ttps = self.feature_extractor.MITRE_TECHNIQUES
        all_tools = self.feature_extractor.KNOWN_TOOLS
        all_targets = self.feature_extractor.INDUSTRIES
        all_regions = self.feature_extractor.REGIONS

        return {
            "ttps": random.sample(all_ttps, k=random.randint(3, 8)),
            "tools": random.sample(all_tools, k=random.randint(2, 5)),
            "targets": random.sample(all_targets, k=random.randint(1, 3)),
            "regions": random.sample(all_regions, k=random.randint(1, 3)),
        }

    def _generate_synthetic_alert(
        self,
        actor: str,
        profile: Dict,
    ) -> Dict:
        """Generate synthetic alert data for an actor"""
        import random
        from datetime import datetime, timedelta

        # Select TTPs
        ttps = random.sample(profile["ttps"], k=random.randint(2, len(profile["ttps"])))

        # Select tools
        tools = random.sample(profile["tools"], k=random.randint(1, len(profile["tools"])))

        # Generate alert
        alert = {
            "ttps": ttps,
            "mitre_techniques": ttps,
            "tools": tools,
            "process_name": random.choice(tools + ["svchost.exe", "explorer.exe"]),
            "command_line": f"powershell.exe -enc {random.randbytes(20).hex()}",
            "target_industry": random.choice(profile["targets"]),
            "target_region": random.choice(profile["regions"]),
            "organization_size": random.randint(1, 3),
            "timestamp": datetime.now() - timedelta(days=random.randint(0, 30)),
            "src_ip": f"10.0.{random.randint(0, 255)}.{random.randint(1, 254)}",
            "dst_ip": f"192.168.{random.randint(0, 255)}.{random.randint(1, 254)}",
            "domain": f"c2-{random.randbytes(8).hex()}.com",
            "file_path": f"C:\\Windows\\Temp\\{random.randbytes(8).hex()}.exe",
            "file_hash": random.randbytes(32).hex(),
            "file_size": random.randint(10000, 10000000),
            "entropy": random.uniform(6.0, 8.0),
            "is_signed": random.random() < 0.3,
            "kill_chain_stage": random.choice([
                "reconnaissance", "delivery", "exploitation",
                "installation", "command_and_control", "actions_on_objectives"
            ]),
            "protocol": random.choice(["http", "https", "dns", "smb"]),
            "bytes_sent": random.randint(1000, 1000000),
            "bytes_received": random.randint(1000, 1000000),
            "beaconing": random.random() < 0.5,
            "metadata": {
                "remote_login": random.random() < 0.4,
                "privilege_elevation": random.random() < 0.5,
                "lateral_movement": random.random() < 0.3,
            },
        }

        return alert

    def prepare_features(
        self,
        alert_data: List[Dict],
    ) -> np.ndarray:
        """
        Extract features from alert data

        Args:
            alert_data: List of alert dictionaries

        Returns:
            Feature matrix (n_samples, n_features)
        """
        logger.info("Extracting features...")

        features_list = []
        for alert in alert_data:
            features = self.feature_extractor.extract_features(alert)

            # Flatten features
            flattened = np.concatenate([
                features["ttp"],
                features["tool"],
                features["malware"],
                features["target"],
                features["timing"],
                features["infrastructure"],
                features["behavior"],
                features["artifact"],
                features["communication"],
            ])

            features_list.append(flattened)

        X = np.array(features_list)
        logger.info(f"Feature matrix shape: {X.shape}")

        return X

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        val_size: float = 0.1,
    ) -> AttributionClassifier:
        """
        Train attribution classifier

        Args:
            X: Feature matrix
            y: Labels
            test_size: Test set proportion
            val_size: Validation set proportion

        Returns:
            Trained classifier
        """
        logger.info("Splitting data...")

        # Split into train/val/test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val,
            test_size=val_size / (1 - test_size),
            random_state=42,
            stratify=y_train_val
        )

        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        # Initialize classifier
        classifier = AttributionClassifier(
            feature_dim=X.shape[1],
            rf_n_estimators=500,
            gb_n_estimators=300,
        )

        # Train
        logger.info("Training models...")
        classifier.fit(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            nn_epochs=100,
            nn_batch_size=64,
            nn_lr=0.001,
        )

        # Evaluate
        logger.info("Evaluating on test set...")
        metrics = classifier.evaluate(X_test, y_test)

        logger.info(f"Test Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Test Top-3 Accuracy: {metrics['top3_accuracy']:.4f}")

        # Detailed evaluation
        predictions = classifier.predict(X_test, top_k=1)
        y_pred = np.array([pred[0][0] if pred else "Unknown" for pred in predictions])

        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(y_test, y_pred, zero_division=0))

        # Save metrics
        metrics_path = self.output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logger.info(f"Metrics saved to {metrics_path}")

        return classifier

    def save_models(self, classifier: AttributionClassifier):
        """Save trained models"""
        logger.info(f"Saving models to {self.output_dir}")

        classifier.save(str(self.output_dir))

        # Save feature extractor metadata
        feature_names = self.feature_extractor.get_feature_names()
        feature_metadata = {
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "extractor_version": "1.0.0",
        }

        with open(self.output_dir / "feature_metadata.json", "w") as f:
            json.dump(feature_metadata, f, indent=2)

        # Save TTP embeddings
        self.ttp_embedder.save_embeddings(str(self.output_dir / "ttp_embeddings.npz"))

        logger.info("Models saved successfully")

    def run_training_pipeline(self, data_path: str = None):
        """Run complete training pipeline"""
        logger.info("Starting attribution model training pipeline")

        # Load data
        alert_data, labels = self.load_training_data(data_path)

        # Extract features
        X = self.prepare_features(alert_data)
        y = np.array(labels)

        # Train
        classifier = self.train(X, y)

        # Save
        self.save_models(classifier)

        logger.info("Training pipeline complete!")

        return classifier


def main():
    parser = argparse.ArgumentParser(description="Train attribution model")
    parser.add_argument(
        "--data",
        type=str,
        help="Path to training data JSON",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/attribution",
        help="Output directory for trained models",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=True,
        help="Generate synthetic training data",
    )
    parser.add_argument(
        "--samples-per-actor",
        type=int,
        default=50,
        help="Samples per actor for synthetic data",
    )

    args = parser.parse_args()

    # Initialize trainer
    trainer = AttributionModelTrainer(
        output_dir=args.output,
        use_synthetic=args.synthetic,
    )

    # Run pipeline
    trainer.run_training_pipeline(data_path=args.data)


if __name__ == "__main__":
    main()
