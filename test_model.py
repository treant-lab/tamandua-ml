#!/usr/bin/env python3
"""
Test script to verify the Malware-SMELL model works correctly.

Usage:
    cd /mnt/d/treant/tamandua/apps/tamandua_ml
    python test_model.py
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch


def test_model_load():
    """Test that the model loads correctly."""
    print("=" * 60)
    print("Test 1: Model Loading")
    print("=" * 60)

    from src.models.malware_smell.model import MalwareSMELLModel

    model = MalwareSMELLModel(
        model_path="models",
        device="auto",
        latent_dim=256,
    )

    print(f"Device: {model.device}")
    print(f"Latent dim: {model.latent_dim}")

    # Try to load trained weights
    try:
        model.load()
        print(f"Model loaded successfully!")
        print(f"  - Version: {model.version}")
        print(f"  - Training samples: {model.training_samples}")
        print(f"  - Accuracy: {model.accuracy}")
        print(f"  - Encoder loaded: {model.encoder is not None}")
        print(f"  - Markers loaded: {model.markers is not None}")
        print(f"  - KNN available: {model.knn is not None}")
        return model
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Trying fallback initialization...")
        model._initialize_untrained()
        print("Fallback initialization successful!")
        return model


def test_encoding(model):
    """Test that the encoder produces correct output shapes."""
    print("\n" + "=" * 60)
    print("Test 2: Encoding")
    print("=" * 60)

    # Create a test input (batch of 2 grayscale images)
    test_input = torch.randn(2, 3, 64, 64).to(model.device)

    with torch.no_grad():
        embedding = model.encoder(test_input)

    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {embedding.shape}")
    print(f"Expected: [2, {model.latent_dim}]")

    assert embedding.shape == (2, model.latent_dim), f"Shape mismatch: {embedding.shape}"
    print("Encoding test PASSED!")


def test_prediction_synthetic():
    """Test prediction on synthetic data."""
    print("\n" + "=" * 60)
    print("Test 3: Prediction on Synthetic Data")
    print("=" * 60)

    from src.models.malware_smell.model import MalwareSMELLModel

    model = MalwareSMELLModel(model_path="models")
    model.load()

    # Create synthetic malware-like data (high entropy)
    malware_bytes = os.urandom(50000)

    # Create synthetic goodware-like data (structured, lower entropy)
    goodware_bytes = bytearray()
    goodware_bytes.extend(b'MZ')  # PE header
    goodware_bytes.extend(b'\x00' * 58)
    for _ in range(3000):
        goodware_bytes.extend(bytes([0x55, 0x8B, 0xEC, 0x83, 0xEC]))  # x86 prologue
        goodware_bytes.extend(b'\x00' * 11)

    # Test malware prediction
    print("\nTesting malware sample (high entropy random data):")
    result_mal = model.predict(malware_bytes, file_type="unknown", entropy=7.9)
    print(f"  Prediction: {result_mal['prediction']}")
    print(f"  Confidence: {result_mal['confidence']:.4f}")
    print(f"  S-space distance: {result_mal['s_space_distance']:.4f}")
    print(f"  Processing time: {result_mal['processing_time_ms']:.2f} ms")

    # Test goodware prediction
    print("\nTesting goodware sample (structured data):")
    result_good = model.predict(bytes(goodware_bytes), file_type="pe", entropy=5.2)
    print(f"  Prediction: {result_good['prediction']}")
    print(f"  Confidence: {result_good['confidence']:.4f}")
    print(f"  S-space distance: {result_good['s_space_distance']:.4f}")
    print(f"  Processing time: {result_good['processing_time_ms']:.2f} ms")

    print("\nPrediction test completed!")
    return result_mal, result_good


def test_batch_prediction():
    """Test batch prediction."""
    print("\n" + "=" * 60)
    print("Test 4: Batch Prediction")
    print("=" * 60)

    from src.models.malware_smell.model import MalwareSMELLModel

    model = MalwareSMELLModel(model_path="models")
    model.load()

    # Create batch of samples
    batch = [
        {"binary_data": os.urandom(10000), "file_type": "unknown", "entropy": 7.8, "sha256": "sample1"},
        {"binary_data": os.urandom(15000), "file_type": "unknown", "entropy": 7.9, "sha256": "sample2"},
        {"binary_data": bytes([0x55, 0x8B, 0xEC] * 5000), "file_type": "pe", "entropy": 2.1, "sha256": "sample3"},
    ]

    results = model.predict_batch(batch)

    print(f"Batch size: {len(batch)}")
    print("\nResults:")
    for r in results:
        print(f"  {r['sha256']}: {r['prediction']} (confidence: {r['confidence']:.4f})")

    assert len(results) == len(batch), "Batch result count mismatch"
    print("\nBatch prediction test PASSED!")


def test_with_real_data():
    """Test with real data files if available."""
    print("\n" + "=" * 60)
    print("Test 5: Prediction on Data Files")
    print("=" * 60)

    from src.models.malware_smell.model import MalwareSMELLModel

    model = MalwareSMELLModel(model_path="models")
    model.load()

    # Check if data directory exists
    malware_dir = "data/malware"
    goodware_dir = "data/goodware"

    tested = 0

    if os.path.exists(malware_dir):
        files = os.listdir(malware_dir)[:3]
        print(f"\nTesting {len(files)} malware samples:")
        for f in files:
            filepath = os.path.join(malware_dir, f)
            with open(filepath, 'rb') as fp:
                data = fp.read()
            result = model.predict(data)
            print(f"  {f}: {result['prediction']} ({result['confidence']:.4f})")
            tested += 1

    if os.path.exists(goodware_dir):
        files = os.listdir(goodware_dir)[:3]
        print(f"\nTesting {len(files)} goodware samples:")
        for f in files:
            filepath = os.path.join(goodware_dir, f)
            with open(filepath, 'rb') as fp:
                data = fp.read()
            result = model.predict(data)
            print(f"  {f}: {result['prediction']} ({result['confidence']:.4f})")
            tested += 1

    if tested == 0:
        print("No data files found in data/malware or data/goodware")
    else:
        print(f"\nTested {tested} files successfully!")


def test_markers():
    """Test marker functionality."""
    print("\n" + "=" * 60)
    print("Test 6: Markers")
    print("=" * 60)

    from src.models.malware_smell.markers import MarkerSet

    markers = MarkerSet(latent_dim=256, num_similarity=3, num_dissimilarity=2)
    markers.initialize_random()

    print(f"Similarity markers shape: {markers.similarity_markers.shape}")
    print(f"Dissimilarity markers shape: {markers.dissimilarity_markers.shape}")

    # Check normalization
    sim_norms = np.linalg.norm(markers.similarity_markers, axis=1)
    print(f"Similarity marker norms: {sim_norms}")

    # Test save/load
    import tempfile
    with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
        temp_path = f.name

    markers.save(Path(temp_path))
    print(f"Saved markers to {temp_path}")

    markers2 = MarkerSet(latent_dim=256)
    markers2.load(Path(temp_path))
    print(f"Loaded markers successfully")

    os.unlink(temp_path)

    assert np.allclose(markers.similarity_markers, markers2.similarity_markers)
    print("Markers test PASSED!")


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Tamandua ML - Malware-SMELL Model Tests")
    print("=" * 60 + "\n")

    # Run tests
    try:
        model = test_model_load()
        test_encoding(model)
        test_prediction_synthetic()
        test_batch_prediction()
        test_with_real_data()
        test_markers()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED!")
        print("=" * 60)
        return 0

    except Exception as e:
        print(f"\n\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
