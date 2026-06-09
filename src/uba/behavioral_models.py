"""
ML models for User Behavior Analytics.

Implements:
- Isolation Forest for anomaly detection
- LSTM for sequence analysis (login patterns)
- Autoencoder for behavioral modeling
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional
import joblib
from pathlib import Path


class IsolationForestDetector:
    """
    Isolation Forest for anomaly detection in user behavior.

    Useful for detecting outliers in numerical behavioral features
    like data transfer volumes, login times, etc.
    """

    def __init__(self, contamination: float = 0.1, n_estimators: int = 100):
        """
        Initialize Isolation Forest detector.

        Args:
            contamination: Expected proportion of outliers (0.0 to 0.5)
            n_estimators: Number of trees in the forest
        """
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, X: np.ndarray):
        """
        Fit the model on normal behavior data.

        Args:
            X: Feature matrix (n_samples, n_features)
        """
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Array of predictions: 1 for normal, -1 for anomaly
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores for samples.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Array of anomaly scores (lower is more anomalous)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before scoring")

        X_scaled = self.scaler.transform(X)
        return self.model.score_samples(X_scaled)

    def save(self, path: Path):
        """Save model to disk."""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'is_fitted': self.is_fitted
        }, path)

    def load(self, path: Path):
        """Load model from disk."""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.is_fitted = data['is_fitted']


class BehavioralLSTM(nn.Module):
    """
    LSTM model for sequence analysis of user behavior.

    Learns temporal patterns in user activity (e.g., login times,
    application usage sequences) and detects deviations.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        """
        Initialize LSTM model.

        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units in LSTM
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc = nn.Linear(hidden_size, input_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, seq_len, input_size)

        Returns:
            Predicted next values (batch_size, seq_len, input_size)
        """
        lstm_out, _ = self.lstm(x)
        lstm_out = self.dropout(lstm_out)
        output = self.fc(lstm_out)
        return output


class BehavioralAutoencoder(nn.Module):
    """
    Autoencoder for learning compressed representations of user behavior.

    Learns to reconstruct normal behavior patterns. High reconstruction
    error indicates anomalous behavior.
    """

    def __init__(
        self,
        input_size: int,
        encoding_dim: int = 32,
        hidden_dims: List[int] = [64, 32]
    ):
        """
        Initialize autoencoder.

        Args:
            input_size: Number of input features
            encoding_dim: Dimension of encoded representation
            hidden_dims: Dimensions of hidden layers
        """
        super().__init__()

        # Encoder
        encoder_layers = []
        prev_dim = input_size
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim

        encoder_layers.append(nn.Linear(prev_dim, encoding_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        prev_dim = encoding_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim

        decoder_layers.append(nn.Linear(prev_dim, input_size))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent representation."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent representation to output."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor (batch_size, input_size)

        Returns:
            Tuple of (reconstructed output, latent encoding)
        """
        z = self.encode(x)
        x_reconstructed = self.decode(z)
        return x_reconstructed, z


class UBAModelTrainer:
    """Trainer for UBA models."""

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        learning_rate: float = 0.001
    ):
        """
        Initialize trainer.

        Args:
            model: PyTorch model to train
            device: Device to use for training ('cpu' or 'cuda')
            learning_rate: Learning rate for optimizer
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()

    def train_epoch(
        self,
        train_loader: torch.utils.data.DataLoader
    ) -> float:
        """
        Train for one epoch.

        Args:
            train_loader: DataLoader for training data

        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0

        for batch in train_loader:
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(self.device)
            else:
                x = batch.to(self.device)

            self.optimizer.zero_grad()

            # Forward pass
            if isinstance(self.model, BehavioralAutoencoder):
                x_reconstructed, _ = self.model(x)
                loss = self.criterion(x_reconstructed, x)
            elif isinstance(self.model, BehavioralLSTM):
                # For LSTM, predict next value in sequence
                output = self.model(x[:, :-1, :])
                target = x[:, 1:, :]
                loss = self.criterion(output, target)
            else:
                raise ValueError(f"Unsupported model type: {type(self.model)}")

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def evaluate(
        self,
        test_loader: torch.utils.data.DataLoader
    ) -> float:
        """
        Evaluate model on test data.

        Args:
            test_loader: DataLoader for test data

        Returns:
            Average loss on test data
        """
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for batch in test_loader:
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(self.device)
                else:
                    x = batch.to(self.device)

                if isinstance(self.model, BehavioralAutoencoder):
                    x_reconstructed, _ = self.model(x)
                    loss = self.criterion(x_reconstructed, x)
                elif isinstance(self.model, BehavioralLSTM):
                    output = self.model(x[:, :-1, :])
                    target = x[:, 1:, :]
                    loss = self.criterion(output, target)
                else:
                    raise ValueError(f"Unsupported model type: {type(self.model)}")

                total_loss += loss.item()

        return total_loss / len(test_loader)

    def save_model(self, path: Path):
        """Save model state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict()
        }, path)

    def load_model(self, path: Path):
        """Load model state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])


class UBAInference:
    """Inference engine for UBA models."""

    def __init__(self, model_path: Path, device: str = "cpu"):
        """
        Initialize inference engine.

        Args:
            model_path: Path to saved model
            device: Device to use for inference
        """
        self.device = device
        self.model = None
        self.model_type = None
        self.load_model(model_path)

    def load_model(self, model_path: Path):
        """Load model from disk."""
        # Model type is determined by file extension or metadata
        if "isolation_forest" in str(model_path):
            self.model = IsolationForestDetector()
            self.model.load(model_path)
            self.model_type = "isolation_forest"
        elif "lstm" in str(model_path):
            # Load LSTM (would need to know architecture)
            checkpoint = torch.load(model_path, map_location=self.device)
            # Placeholder - would need architecture info
            self.model_type = "lstm"
        elif "autoencoder" in str(model_path):
            # Load autoencoder (would need to know architecture)
            checkpoint = torch.load(model_path, map_location=self.device)
            # Placeholder - would need architecture info
            self.model_type = "autoencoder"

    def detect_anomaly(
        self,
        features: np.ndarray,
        threshold: Optional[float] = None
    ) -> Dict:
        """
        Detect anomaly in user behavior.

        Args:
            features: Behavioral features
            threshold: Anomaly score threshold (model-specific)

        Returns:
            Dictionary with anomaly prediction and score
        """
        if self.model_type == "isolation_forest":
            prediction = self.model.predict(features.reshape(1, -1))[0]
            score = self.model.score_samples(features.reshape(1, -1))[0]

            return {
                'is_anomaly': prediction == -1,
                'anomaly_score': float(score),
                'model_type': 'isolation_forest'
            }
        elif self.model_type in ["lstm", "autoencoder"]:
            # PyTorch model inference
            self.model.eval()
            with torch.no_grad():
                x = torch.tensor(features, dtype=torch.float32).to(self.device)

                if self.model_type == "autoencoder":
                    x_reconstructed, _ = self.model(x.unsqueeze(0))
                    reconstruction_error = torch.mean((x - x_reconstructed[0]) ** 2).item()

                    # Use threshold or percentile-based detection
                    is_anomaly = reconstruction_error > (threshold or 0.1)

                    return {
                        'is_anomaly': is_anomaly,
                        'anomaly_score': reconstruction_error,
                        'model_type': 'autoencoder'
                    }
                elif self.model_type == "lstm":
                    # LSTM prediction
                    output = self.model(x.unsqueeze(0).unsqueeze(0))
                    # Calculate prediction error
                    # Implementation depends on specific use case
                    return {
                        'is_anomaly': False,
                        'anomaly_score': 0.0,
                        'model_type': 'lstm'
                    }

        raise ValueError(f"Unsupported model type: {self.model_type}")


def extract_behavioral_features(
    user_behaviors: List[Dict],
    feature_type: str = "all"
) -> np.ndarray:
    """
    Extract features from user behavior data.

    Args:
        user_behaviors: List of behavior dictionaries
        feature_type: Type of features to extract ('all', 'temporal', 'volume')

    Returns:
        Feature matrix
    """
    features = []

    for behavior in user_behaviors:
        behavior_features = []

        if feature_type in ["all", "temporal"]:
            # Temporal features
            timestamp = behavior.get('timestamp')
            if timestamp:
                hour = timestamp.hour if hasattr(timestamp, 'hour') else 0
                day_of_week = timestamp.weekday() if hasattr(timestamp, 'weekday') else 0
                behavior_features.extend([hour, day_of_week])

        if feature_type in ["all", "volume"]:
            # Volume features
            value = behavior.get('value', 0)
            behavior_features.append(value)

        features.append(behavior_features)

    return np.array(features)
