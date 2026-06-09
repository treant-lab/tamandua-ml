"""
Example usage of anomaly detection models.

Demonstrates how to:
1. Train anomaly models on benign data
2. Make predictions on unknown samples
3. Calibrate ensemble weights
4. Save and load models
"""

import sys
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.anomaly import (
    IsolationForestDetector,
    VAEDetector,
    OneClassSVMDetector,
    AnomalyEnsemble,
)
from src.preprocessing.binary_to_image import binary_to_image


def example_1_isolation_forest():
    """Example 1: Train and use Isolation Forest."""
    print("\n" + "="*60)
    print("Example 1: Isolation Forest")
    print("="*60)

    # Generate synthetic goodware data (normal distribution)
    np.random.seed(42)
    n_train = 500
    n_features = 4096

    goodware_features = np.random.normal(0.5, 0.1, size=(n_train, n_features))
    goodware_features = np.clip(goodware_features, 0, 1)

    # Train Isolation Forest
    print("\nTraining Isolation Forest on goodware...")
    detector = IsolationForestDetector(
        n_estimators=100,
        contamination=0.01,
    )
    stats = detector.train(goodware_features)
    print(f"Training completed in {stats['training_time_seconds']:.2f}s")
    print(f"Trained on {stats['n_samples']} samples")

    # Test on goodware sample (should be benign)
    print("\nTesting on goodware sample:")
    test_goodware = goodware_features[0]
    result = detector.predict(test_goodware)
    print(f"  Prediction: {result['prediction']}")
    print(f"  Anomaly Score: {result['anomaly_score']:.3f}")
    print(f"  Confidence: {result['confidence']:.3f}")

    # Test on malware sample (different distribution - should be anomalous)
    print("\nTesting on anomalous sample:")
    test_malware = np.random.normal(0.8, 0.2, size=(n_features,))
    test_malware = np.clip(test_malware, 0, 1)
    result = detector.predict(test_malware)
    print(f"  Prediction: {result['prediction']}")
    print(f"  Anomaly Score: {result['anomaly_score']:.3f}")
    print(f"  Confidence: {result['confidence']:.3f}")


def example_2_vae():
    """Example 2: Train and use VAE."""
    print("\n" + "="*60)
    print("Example 2: Variational Autoencoder")
    print("="*60)

    # Generate synthetic goodware images
    np.random.seed(42)
    n_train = 300

    goodware_images = np.random.normal(0.5, 0.1, size=(n_train, 64, 64))
    goodware_images = np.clip(goodware_images, 0, 1)

    # Train VAE
    print("\nTraining VAE on goodware images...")
    detector = VAEDetector(latent_dim=64)
    stats = detector.train(goodware_images, epochs=10, batch_size=32)
    print(f"Training completed in {stats['training_time_seconds']:.2f}s")
    print(f"Final loss: {stats['final_loss']:.4f}")

    # Test on goodware
    print("\nTesting on goodware image:")
    test_goodware = goodware_images[0]
    result = detector.predict(test_goodware)
    print(f"  Prediction: {result['prediction']}")
    print(f"  Anomaly Score: {result['anomaly_score']:.3f}")
    print(f"  Reconstruction Loss: {result['reconstruction_loss']:.4f}")
    print(f"  KL Divergence: {result['kl_divergence']:.4f}")

    # Test on malware
    print("\nTesting on anomalous image:")
    test_malware = np.random.normal(0.8, 0.2, size=(64, 64))
    test_malware = np.clip(test_malware, 0, 1)
    result = detector.predict(test_malware)
    print(f"  Prediction: {result['prediction']}")
    print(f"  Anomaly Score: {result['anomaly_score']:.3f}")
    print(f"  Reconstruction Loss: {result['reconstruction_loss']:.4f}")
    print(f"  KL Divergence: {result['kl_divergence']:.4f}")


def example_3_ensemble():
    """Example 3: Train and use ensemble."""
    print("\n" + "="*60)
    print("Example 3: Anomaly Detection Ensemble")
    print("="*60)

    # Generate training data
    np.random.seed(42)
    n_train = 200

    goodware_images = np.random.normal(0.5, 0.1, size=(n_train, 64, 64))
    goodware_images = np.clip(goodware_images, 0, 1)
    goodware_features = goodware_images.reshape(n_train, -1)

    # Train ensemble
    print("\nTraining ensemble (IF + VAE + SVM)...")
    ensemble = AnomalyEnsemble()
    stats = ensemble.train(
        features=goodware_features,
        images=goodware_images,
        if_params={"n_estimators": 50},
        vae_params={"latent_dim": 64},
        svm_params={"nu": 0.05},
    )
    print(f"Ensemble training completed in {stats['ensemble_training_time_seconds']:.2f}s")
    print(f"Available models: {ensemble.available_models}")

    # Test on goodware
    print("\nTesting on goodware sample:")
    test_goodware_img = goodware_images[0]
    test_goodware_feat = goodware_features[0]
    result = ensemble.predict(features=test_goodware_feat, image=test_goodware_img)

    print(f"  Prediction: {result['prediction']}")
    print(f"  Ensemble Anomaly Score: {result['ensemble_anomaly_score']:.3f}")
    print(f"  Confidence: {result['confidence']:.3f}")
    print(f"  Agreement: {result['agreement']}")
    print("  Individual Scores:")
    for model_name, score in result["individual_scores"].items():
        print(f"    {model_name}: {score:.3f}")

    # Test on malware
    print("\nTesting on anomalous sample:")
    test_malware_img = np.random.normal(0.8, 0.2, size=(64, 64))
    test_malware_img = np.clip(test_malware_img, 0, 1)
    test_malware_feat = test_malware_img.reshape(-1)
    result = ensemble.predict(features=test_malware_feat, image=test_malware_img)

    print(f"  Prediction: {result['prediction']}")
    print(f"  Ensemble Anomaly Score: {result['ensemble_anomaly_score']:.3f}")
    print(f"  Confidence: {result['confidence']:.3f}")
    print(f"  Agreement: {result['agreement']}")
    print("  Individual Scores:")
    for model_name, score in result["individual_scores"].items():
        print(f"    {model_name}: {score:.3f}")


def example_4_calibration():
    """Example 4: Ensemble calibration."""
    print("\n" + "="*60)
    print("Example 4: Ensemble Calibration")
    print("="*60)

    # Generate training data (goodware only)
    np.random.seed(42)
    n_train = 200

    goodware_images = np.random.normal(0.5, 0.1, size=(n_train, 64, 64))
    goodware_images = np.clip(goodware_images, 0, 1)
    goodware_features = goodware_images.reshape(n_train, -1)

    # Train ensemble
    print("\nTraining ensemble...")
    ensemble = AnomalyEnsemble()
    ensemble.train(
        features=goodware_features,
        images=goodware_images,
        if_params={"n_estimators": 50},
        vae_params={"latent_dim": 64},
        svm_params={"nu": 0.05},
    )
    print(f"Initial weights: {ensemble.weights}")

    # Generate validation data (mixed: goodware + malware)
    n_val_per_class = 30

    val_goodware_images = np.random.normal(0.5, 0.1, size=(n_val_per_class, 64, 64))
    val_goodware_images = np.clip(val_goodware_images, 0, 1)

    val_malware_images = np.random.normal(0.8, 0.2, size=(n_val_per_class, 64, 64))
    val_malware_images = np.clip(val_malware_images, 0, 1)

    val_images = np.vstack([val_goodware_images, val_malware_images])
    val_features = val_images.reshape(len(val_images), -1)
    val_labels = np.array([0] * n_val_per_class + [1] * n_val_per_class)

    # Calibrate
    print("\nCalibrating ensemble on validation set...")
    cal_stats = ensemble.calibrate(
        features_val=val_features,
        images_val=val_images,
        labels_val=val_labels,
    )

    print(f"Old weights: {cal_stats['old_weights']}")
    print(f"New weights: {cal_stats['new_weights']}")
    print(f"Accuracy: {cal_stats['accuracy']:.3f}")
    print(f"Precision: {cal_stats['precision']:.3f}")
    print(f"Recall: {cal_stats['recall']:.3f}")
    print(f"F1 Score: {cal_stats['f1_score']:.3f}")


def example_5_real_binary():
    """Example 5: Analyze real binary file."""
    print("\n" + "="*60)
    print("Example 5: Analyze Real Binary")
    print("="*60)

    # This example requires a real binary file
    binary_path = Path("test_sample.bin")

    if not binary_path.exists():
        print(f"\nSkipping: {binary_path} not found")
        print("Create a test binary or point to an existing one to run this example.")
        return

    # Read binary
    with open(binary_path, "rb") as f:
        binary_data = f.read()

    print(f"\nAnalyzing: {binary_path}")
    print(f"Size: {len(binary_data)} bytes")

    # Convert to image
    image = binary_to_image(binary_data, size=64)
    features = image.reshape(-1)

    print(f"Image shape: {image.shape}")
    print(f"Features shape: {features.shape}")

    # For this example, we'll create a simple detector
    # In practice, you'd load a pre-trained model
    print("\nNote: In production, load pre-trained models with:")
    print("  ensemble = AnomalyEnsemble()")
    print("  ensemble.load('models/anomaly')")


def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("ANOMALY DETECTION EXAMPLES")
    print("="*70)

    try:
        example_1_isolation_forest()
    except Exception as e:
        print(f"Example 1 failed: {e}")

    try:
        example_2_vae()
    except Exception as e:
        print(f"Example 2 failed: {e}")

    try:
        example_3_ensemble()
    except Exception as e:
        print(f"Example 3 failed: {e}")

    try:
        example_4_calibration()
    except Exception as e:
        print(f"Example 4 failed: {e}")

    try:
        example_5_real_binary()
    except Exception as e:
        print(f"Example 5 failed: {e}")

    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
