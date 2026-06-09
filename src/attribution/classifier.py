"""
Attribution Classifier

Multi-label ensemble classifier for threat actor attribution:
- Random Forest ensemble
- Gradient Boosting ensemble
- Neural Network classifier
- Ensemble voting for final predictions

Supports 130+ threat actor classes with confidence scoring.
"""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer


class NeuralAttributionClassifier(nn.Module):
    """Neural network classifier for attribution"""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: List[int] = [512, 256, 128],
        dropout: float = 0.3,
    ):
        """
        Initialize neural classifier

        Args:
            input_dim: Input feature dimension
            num_classes: Number of threat actor classes
            hidden_dims: Hidden layer dimensions
            dropout: Dropout rate
        """
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass

        Args:
            x: Input features (batch_size, input_dim)

        Returns:
            Logits (batch_size, num_classes)
        """
        return self.network(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict class probabilities

        Args:
            x: Input features

        Returns:
            Probabilities (batch_size, num_classes)
        """
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)


class AttributionClassifier:
    """
    Ensemble classifier for threat actor attribution

    Combines Random Forest, Gradient Boosting, and Neural Network
    for robust multi-label classification.
    """

    # Known threat actors (130+ groups)
    THREAT_ACTORS = [
        # APT Groups
        "APT1", "APT3", "APT10", "APT12", "APT17", "APT19", "APT28", "APT29",
        "APT32", "APT33", "APT34", "APT37", "APT38", "APT39", "APT40", "APT41",
        "Lazarus_Group", "Kimsuky", "Andariel", "BlueNoroff",
        "Turla", "Gamaredon", "Sandworm", "Fancy_Bear", "Cozy_Bear", "Voodoo_Bear",
        "Charming_Kitten", "MuddyWater", "OilRig", "APT33", "Elfin",
        "Winnti", "APT10", "Stone_Panda", "Mustang_Panda", "Naikon",
        "Ocean_Lotus", "APT32", "Sea_Turtle", "DarkHotel", "Equation_Group",
        # Ransomware Groups
        "REvil", "Sodinokibi", "DarkSide", "BlackMatter", "Conti", "LockBit",
        "BlackCat", "ALPHV", "Hive", "Cuba", "BlackByte", "Karakurt",
        "Vice_Society", "Royal", "Play", "Rhysida", "Akira", "Cactus",
        "Ryuk", "Dharma", "Phobos", "STOP", "Maze", "Egregor", "Netwalker",
        # Cybercrime Groups
        "FIN6", "FIN7", "FIN8", "FIN11", "Carbanak", "Cobalt_Group",
        "TA505", "TA551", "TA570", "Magecart", "Silence", "Evil_Corp",
        "Wizard_Spider", "Trickbot_Group", "Emotet_Group", "Dridex_Gang",
        # Hacktivist Groups
        "Anonymous", "LulzSec", "Syrian_Electronic_Army", "Cutting_Sword_of_Justice",
        "Lizard_Squad", "Ghost_Squad", "RedHack",
        # Nation-State Actors by Country
        "China_APT", "Russia_APT", "North_Korea_APT", "Iran_APT", "Israel_APT",
        "Vietnam_APT", "Pakistan_APT", "India_APT",
        # Other Notable Groups
        "Dragonfly", "Energetic_Bear", "Crouching_Yeti", "Berserk_Bear",
        "ScarCruft", "Silent_Chollima", "InkySquid", "TA551", "Molerats",
        "Transparent_Tribe", "Sidewinder", "Confucius", "Patchwork",
        "Gorgon_Group", "TA558", "TA544", "TA542", "TA546",
        # Emerging Threats
        "UAC_0056", "UAC_0082", "UAC_0114", "DEV_0586", "DEV_0832",
        "Storm_0558", "Storm_0978", "Storm_1101", "Volt_Typhoon",
        "Unknown", "Unattributed",
    ]

    def __init__(
        self,
        feature_dim: int,
        rf_n_estimators: int = 500,
        gb_n_estimators: int = 300,
        device: Optional[str] = None,
    ):
        """
        Initialize attribution classifier

        Args:
            feature_dim: Input feature dimension
            rf_n_estimators: Number of trees in Random Forest
            gb_n_estimators: Number of trees in Gradient Boosting
            device: Device for neural network (cuda/cpu)
        """
        self.feature_dim = feature_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Label encoder
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.THREAT_ACTORS)
        self.num_classes = len(self.THREAT_ACTORS)

        # Random Forest
        self.rf_classifier = RandomForestClassifier(
            n_estimators=rf_n_estimators,
            max_depth=30,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
            class_weight="balanced",
        )

        # Gradient Boosting
        self.gb_classifier = GradientBoostingClassifier(
            n_estimators=gb_n_estimators,
            max_depth=10,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )

        # Neural Network
        self.nn_classifier = NeuralAttributionClassifier(
            input_dim=feature_dim,
            num_classes=self.num_classes,
            hidden_dims=[512, 256, 128],
            dropout=0.3,
        ).to(self.device)

        # Ensemble weights (learned or fixed)
        self.ensemble_weights = np.array([0.35, 0.35, 0.30])  # RF, GB, NN

        # Training flag
        self.is_trained = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        nn_epochs: int = 100,
        nn_batch_size: int = 64,
        nn_lr: float = 0.001,
    ):
        """
        Train all ensemble models

        Args:
            X: Training features (n_samples, feature_dim)
            y: Training labels (n_samples,) - threat actor names or indices
            X_val: Validation features
            y_val: Validation labels
            nn_epochs: Neural network training epochs
            nn_batch_size: Neural network batch size
            nn_lr: Neural network learning rate
        """
        print(f"Training attribution classifiers on {len(X)} samples...")

        # Encode labels if they're strings
        if y.dtype == object or y.dtype.kind == 'U':
            y = self.label_encoder.transform(y)

        # Train Random Forest
        print("Training Random Forest...")
        self.rf_classifier.fit(X, y)

        # Train Gradient Boosting
        print("Training Gradient Boosting...")
        self.gb_classifier.fit(X, y)

        # Train Neural Network
        print("Training Neural Network...")
        self._train_neural_network(
            X, y, X_val, y_val,
            epochs=nn_epochs,
            batch_size=nn_batch_size,
            lr=nn_lr,
        )

        self.is_trained = True
        print("Training complete!")

    def _train_neural_network(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
        epochs: int,
        batch_size: int,
        lr: float,
    ):
        """Train neural network classifier"""
        # Convert to tensors
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)

        # Create data loader
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        # Optimizer and loss
        optimizer = torch.optim.Adam(self.nn_classifier.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        # Training loop
        self.nn_classifier.train()
        for epoch in range(epochs):
            total_loss = 0.0
            correct = 0
            total = 0

            for batch_X, batch_y in loader:
                optimizer.zero_grad()

                # Forward
                logits = self.nn_classifier(batch_X)
                loss = criterion(logits, batch_y)

                # Backward
                loss.backward()
                optimizer.step()

                # Stats
                total_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                correct += (predicted == batch_y).sum().item()
                total += batch_y.size(0)

            # Print progress
            if (epoch + 1) % 10 == 0:
                acc = 100.0 * correct / total
                print(f"Epoch {epoch + 1}/{epochs} - Loss: {total_loss:.4f}, Acc: {acc:.2f}%")

        self.nn_classifier.eval()

    def predict(
        self,
        X: np.ndarray,
        top_k: int = 3,
        confidence_threshold: float = 0.1,
    ) -> List[List[Tuple[str, float]]]:
        """
        Predict threat actors with confidence scores

        Args:
            X: Features (n_samples, feature_dim)
            top_k: Number of top predictions to return
            confidence_threshold: Minimum confidence to include

        Returns:
            List of [(threat_actor, confidence), ...] for each sample
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call fit() first.")

        # Get predictions from each model
        rf_proba = self.rf_classifier.predict_proba(X)
        gb_proba = self.gb_classifier.predict_proba(X)

        X_tensor = torch.FloatTensor(X).to(self.device)
        nn_proba = self.nn_classifier.predict_proba(X_tensor).cpu().numpy()

        # Ensemble predictions (weighted average)
        ensemble_proba = (
            self.ensemble_weights[0] * rf_proba +
            self.ensemble_weights[1] * gb_proba +
            self.ensemble_weights[2] * nn_proba
        )

        # Get top-K predictions
        predictions = []
        for proba in ensemble_proba:
            # Sort by confidence
            top_indices = np.argsort(proba)[::-1][:top_k]
            top_confidences = proba[top_indices]

            # Filter by threshold and decode labels
            top_predictions = [
                (self.label_encoder.inverse_transform([idx])[0], float(conf))
                for idx, conf in zip(top_indices, top_confidences)
                if conf >= confidence_threshold
            ]

            predictions.append(top_predictions)

        return predictions

    def predict_single(
        self,
        features: Dict[str, np.ndarray],
        top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        """
        Predict for single sample

        Args:
            features: Feature dictionary from FeatureExtractor
            top_k: Number of top predictions

        Returns:
            List of (threat_actor, confidence) tuples
        """
        # Flatten features
        X = self._flatten_features(features)
        X = X.reshape(1, -1)

        predictions = self.predict(X, top_k=top_k)
        return predictions[0]

    def _flatten_features(self, features: Dict[str, np.ndarray]) -> np.ndarray:
        """Flatten feature dictionary to single vector"""
        return np.concatenate([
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

    def get_feature_importance(
        self,
        method: str = "rf",
        top_k: int = 20,
    ) -> List[Tuple[str, float]]:
        """
        Get feature importance scores

        Args:
            method: Method to use (rf, gb)
            top_k: Number of top features to return

        Returns:
            List of (feature_name, importance) tuples
        """
        if not self.is_trained:
            raise ValueError("Model not trained.")

        if method == "rf":
            importances = self.rf_classifier.feature_importances_
        elif method == "gb":
            importances = self.gb_classifier.feature_importances_
        else:
            raise ValueError(f"Unknown method: {method}")

        # Get top-K
        top_indices = np.argsort(importances)[::-1][:top_k]
        return [
            (f"feature_{idx}", float(importances[idx]))
            for idx in top_indices
        ]

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Dict[str, float]:
        """
        Evaluate classifier performance

        Args:
            X: Test features
            y: Test labels

        Returns:
            Dictionary of metrics
        """
        if not self.is_trained:
            raise ValueError("Model not trained.")

        # Encode labels if needed
        if y.dtype == object or y.dtype.kind == 'U':
            y = self.label_encoder.transform(y)

        # Get predictions
        predictions = self.predict(X, top_k=1)
        y_pred = np.array([
            self.label_encoder.transform([pred[0][0]])[0] if pred else -1
            for pred in predictions
        ])

        # Calculate metrics
        accuracy = np.mean(y_pred == y)

        # Top-3 accuracy
        predictions_top3 = self.predict(X, top_k=3)
        top3_correct = 0
        for i, preds in enumerate(predictions_top3):
            true_actor = self.label_encoder.inverse_transform([y[i]])[0]
            pred_actors = [p[0] for p in preds]
            if true_actor in pred_actors:
                top3_correct += 1
        top3_accuracy = top3_correct / len(y)

        return {
            "accuracy": float(accuracy),
            "top3_accuracy": float(top3_accuracy),
            "num_samples": len(y),
        }

    def save(self, output_dir: str):
        """Save all models to directory"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save sklearn models
        with open(output_path / "rf_classifier.pkl", "wb") as f:
            pickle.dump(self.rf_classifier, f)

        with open(output_path / "gb_classifier.pkl", "wb") as f:
            pickle.dump(self.gb_classifier, f)

        # Save neural network
        torch.save(
            self.nn_classifier.state_dict(),
            output_path / "nn_classifier.pt"
        )

        # Save metadata
        metadata = {
            "feature_dim": self.feature_dim,
            "num_classes": self.num_classes,
            "threat_actors": self.THREAT_ACTORS,
            "ensemble_weights": self.ensemble_weights.tolist(),
            "is_trained": self.is_trained,
        }

        with open(output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Models saved to {output_dir}")

    def load(self, input_dir: str):
        """Load all models from directory"""
        input_path = Path(input_dir)

        # Load metadata
        with open(input_path / "metadata.json", "r") as f:
            metadata = json.load(f)

        self.feature_dim = metadata["feature_dim"]
        self.num_classes = metadata["num_classes"]
        self.ensemble_weights = np.array(metadata["ensemble_weights"])
        self.is_trained = metadata["is_trained"]

        # Load sklearn models
        with open(input_path / "rf_classifier.pkl", "rb") as f:
            self.rf_classifier = pickle.load(f)

        with open(input_path / "gb_classifier.pkl", "rb") as f:
            self.gb_classifier = pickle.load(f)

        # Load neural network
        self.nn_classifier = NeuralAttributionClassifier(
            input_dim=self.feature_dim,
            num_classes=self.num_classes,
        ).to(self.device)

        self.nn_classifier.load_state_dict(
            torch.load(input_path / "nn_classifier.pt", map_location=self.device)
        )
        self.nn_classifier.eval()

        print(f"Models loaded from {input_dir}")

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the classifier"""
        return {
            "feature_dim": self.feature_dim,
            "num_classes": self.num_classes,
            "num_threat_actors": len(self.THREAT_ACTORS),
            "is_trained": self.is_trained,
            "ensemble_weights": self.ensemble_weights.tolist(),
            "models": {
                "random_forest": {
                    "n_estimators": self.rf_classifier.n_estimators,
                    "max_depth": self.rf_classifier.max_depth,
                },
                "gradient_boosting": {
                    "n_estimators": self.gb_classifier.n_estimators,
                    "max_depth": self.gb_classifier.max_depth,
                },
                "neural_network": {
                    "parameters": sum(p.numel() for p in self.nn_classifier.parameters()),
                    "device": self.device,
                },
            },
        }
