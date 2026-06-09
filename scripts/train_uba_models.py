#!/usr/bin/env python3
"""
Train UBA ML models for behavioral anomaly detection.

Usage:
    python scripts/train_uba_models.py --data /path/to/behavior_data.csv --model all
"""

import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from uba.behavioral_models import (
    IsolationForestDetector,
    BehavioralLSTM,
    BehavioralAutoencoder,
    UBAModelTrainer,
    extract_behavioral_features
)


def load_behavior_data(data_path: Path) -> pd.DataFrame:
    """Load behavior data from CSV."""
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} behavior records")
    return df


def prepare_features(df: pd.DataFrame, feature_type: str = "all") -> np.ndarray:
    """Prepare features for model training."""
    print(f"Preparing {feature_type} features...")

    features = []
    for _, row in df.iterrows():
        behavior_features = []

        if feature_type in ["all", "temporal"]:
            # Temporal features
            hour = pd.to_datetime(row['timestamp']).hour
            day_of_week = pd.to_datetime(row['timestamp']).dayofweek
            behavior_features.extend([hour, day_of_week])

        if feature_type in ["all", "volume"]:
            # Volume features
            value = row.get('value', 0)
            behavior_features.append(value)

        if feature_type in ["all", "location"]:
            # Location features (one-hot encoded)
            # Simplified - in production, use proper encoding
            location = row.get('location', 'unknown')
            behavior_features.append(hash(location) % 100)

        features.append(behavior_features)

    return np.array(features)


def train_isolation_forest(X: np.ndarray, output_path: Path):
    """Train Isolation Forest model."""
    print("\nTraining Isolation Forest...")

    model = IsolationForestDetector(contamination=0.1, n_estimators=100)
    model.fit(X)

    # Test predictions
    predictions = model.predict(X)
    anomalies = np.sum(predictions == -1)
    print(f"Detected {anomalies} anomalies in training data ({anomalies/len(X)*100:.1f}%)")

    # Save model
    model.save(output_path)
    print(f"Saved Isolation Forest model to {output_path}")


def train_lstm(X: np.ndarray, output_path: Path, epochs: int = 50):
    """Train LSTM model."""
    print("\nTraining LSTM...")

    # Reshape for LSTM (batch_size, seq_len, input_size)
    # Here we use sliding windows
    seq_len = 10
    sequences = []
    for i in range(len(X) - seq_len):
        sequences.append(X[i:i+seq_len])

    X_seq = np.array(sequences)
    print(f"Created {len(X_seq)} sequences of length {seq_len}")

    # Split data
    X_train, X_test = train_test_split(X_seq, test_size=0.2, random_state=42)

    # Create data loaders
    train_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train)
    )
    test_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_test)
    )

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Initialize model
    input_size = X.shape[1]
    model = BehavioralLSTM(input_size=input_size, hidden_size=128, num_layers=2, dropout=0.2)

    # Train
    trainer = UBAModelTrainer(model, device="cuda" if torch.cuda.is_available() else "cpu")

    for epoch in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
        test_loss = trainer.evaluate(test_loader)
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")

    # Save model
    trainer.save_model(output_path)
    print(f"Saved LSTM model to {output_path}")


def train_autoencoder(X: np.ndarray, output_path: Path, epochs: int = 50):
    """Train Autoencoder model."""
    print("\nTraining Autoencoder...")

    # Split data
    X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

    # Create data loaders
    train_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train)
    )
    test_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_test)
    )

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Initialize model
    input_size = X.shape[1]
    model = BehavioralAutoencoder(
        input_size=input_size,
        encoding_dim=32,
        hidden_dims=[64, 32]
    )

    # Train
    trainer = UBAModelTrainer(model, device="cuda" if torch.cuda.is_available() else "cpu")

    for epoch in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
        test_loss = trainer.evaluate(test_loader)
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")

    # Save model
    trainer.save_model(output_path)
    print(f"Saved Autoencoder model to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Train UBA ML models")
    parser.add_argument("--data", type=str, required=True, help="Path to behavior data CSV")
    parser.add_argument("--model", type=str, default="all",
                       choices=["all", "isolation_forest", "lstm", "autoencoder"],
                       help="Model to train")
    parser.add_argument("--output-dir", type=str, default="models/uba",
                       help="Output directory for trained models")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of training epochs for neural models")
    args = parser.parse_args()

    # Load data
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return

    df = load_behavior_data(data_path)

    # Prepare output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare features
    X = prepare_features(df, feature_type="all")
    print(f"Feature matrix shape: {X.shape}")

    # Train models
    if args.model in ["all", "isolation_forest"]:
        output_path = output_dir / "isolation_forest.pkl"
        train_isolation_forest(X, output_path)

    if args.model in ["all", "lstm"]:
        output_path = output_dir / "lstm.pt"
        train_lstm(X, output_path, epochs=args.epochs)

    if args.model in ["all", "autoencoder"]:
        output_path = output_dir / "autoencoder.pt"
        train_autoencoder(X, output_path, epochs=args.epochs)

    print("\n✓ Training complete!")


if __name__ == "__main__":
    main()
