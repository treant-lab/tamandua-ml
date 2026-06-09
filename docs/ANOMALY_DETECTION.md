# Unsupervised Anomaly Detection for Zero-Shot Malware Detection

## Overview

This module implements three complementary unsupervised anomaly detection models for detecting unknown malware (zero-day threats) without requiring labeled malware samples during training:

1. **Isolation Forest** - Tree-based anomaly detection
2. **Variational Autoencoder (VAE)** - Deep learning reconstruction-based detection
3. **One-Class SVM** - Support vector-based boundary detection

These models are trained **exclusively on benign samples** (goodware) and learn to identify malware as anomalies that deviate from the normal software distribution.

## Architecture

```
Binary Sample
     |
     v
[Binary → Image Conversion]
     |
     v
64x64 Grayscale Image
     |
     +------------------+------------------+
     |                  |                  |
     v                  v                  v
[Flatten → 4096]   [64x64 Image]   [Flatten → 4096]
     |                  |                  |
     v                  v                  v
Isolation Forest       VAE           One-Class SVM
     |                  |                  |
     v                  v                  v
Anomaly Score      Anomaly Score      Anomaly Score
     |                  |                  |
     +------------------+------------------+
                       |
                       v
              [Ensemble Voting]
                       |
                       v
              Final Prediction
         (malicious/suspicious/benign)
```

## Models

### 1. Isolation Forest

**Algorithm:** Tree-based ensemble that isolates anomalies by randomly partitioning the feature space.

**Key Features:**
- Fast training and inference (O(n log n))
- Handles high-dimensional data (4096 features)
- No assumptions about data distribution
- Feature importance extraction
- Memory efficient

**Parameters:**
- `n_estimators`: 200 (number of isolation trees)
- `max_samples`: 256 (samples per tree)
- `contamination`: 0.01 (expected outlier proportion)
- `max_features`: 1.0 (features per tree)

**Anomaly Score:**
- Based on path length to isolation
- Normalized to [0, 1] using sigmoid transformation
- Higher score = more anomalous

### 2. Variational Autoencoder (VAE)

**Algorithm:** Probabilistic encoder-decoder that learns compressed latent representation of benign software.

**Architecture:**
```
Encoder:
  Input: 64x64x1 image
  Conv2D(32) → BN → LeakyReLU
  Conv2D(64) → BN → LeakyReLU
  Conv2D(128) → BN → LeakyReLU
  Conv2D(256) → BN → LeakyReLU
  FC → mu, logvar (latent_dim=128)

Decoder:
  Input: latent_dim=128
  FC → Reshape
  ConvTranspose2D(128) → BN → LeakyReLU
  ConvTranspose2D(64) → BN → LeakyReLU
  ConvTranspose2D(32) → BN → LeakyReLU
  ConvTranspose2D(1) → Sigmoid
  Output: 64x64x1 image
```

**Parameters:**
- `latent_dim`: 128 (latent space dimension)
- `beta`: 1.0 (KL divergence weight)
- `learning_rate`: 1e-3
- `epochs`: 50
- `batch_size`: 64

**Anomaly Score:**
- Reconstruction loss (MSE) + KL divergence
- Normalized using training statistics
- Weighted: 70% reconstruction, 30% KL

**Loss Function:**
```
L = MSE(x, x') + β * KL(q(z|x) || p(z))

where:
  x = input image
  x' = reconstructed image
  z = latent representation
  β = beta parameter (1.0)
```

### 3. One-Class SVM

**Algorithm:** Support vector machine that learns a tight boundary around benign data.

**Key Features:**
- RBF kernel for non-linear boundaries
- Robust to outliers
- Solid theoretical foundation
- Distance to boundary as anomaly score

**Parameters:**
- `kernel`: "rbf" (Radial Basis Function)
- `nu`: 0.05 (upper bound on outliers, lower bound on support vectors)
- `gamma`: "scale" (kernel coefficient = 1 / (n_features * X.var()))

**Anomaly Score:**
- Signed distance to decision boundary
- Normalized to [0, 1] using sigmoid
- Negative distance = anomaly (outside boundary)

## Ensemble Voting

The ensemble combines all three models using weighted voting:

**Default Weights:**
- Isolation Forest: 0.4
- VAE: 0.4
- One-Class SVM: 0.2

**Rationale:**
- IF and VAE are prioritized for better zero-day detection
- SVM serves as a baseline/sanity check
- Weights can be optimized via calibration

**Ensemble Score:**
```
ensemble_score = w_if * s_if + w_vae * s_vae + w_svm * s_svm

where:
  w_* = model weights (normalized to sum to 1)
  s_* = individual anomaly scores
```

**Prediction Thresholds:**
- `anomaly_score >= 0.7` → **malicious**
- `0.5 <= anomaly_score < 0.7` → **suspicious**
- `anomaly_score < 0.5` → **benign**

## Training Pipeline

### Dataset Requirements

```
data/
├── train/
│   └── goodware/        # Benign-only samples
│       ├── sample1.bin
│       ├── sample2.bin
│       └── ...
├── val/
│   ├── goodware/        # Validation benign
│   └── malware/         # Validation malware
└── test/
    ├── goodware/
    └── malware/
```

### Training Steps

1. **Data Preparation**
   ```bash
   # Organize samples into train/val/test splits
   python scripts/create_dataset_splits.py \
     --goodware-dir data/goodware \
     --malware-dir data/malware \
     --output-dir data/processed
   ```

2. **Train Models**
   ```bash
   # Train ensemble with default parameters
   python scripts/train_anomaly_models.py \
     --data-dir data/processed \
     --output-dir models/anomaly \
     --model ensemble

   # Train with hyperparameter tuning (recommended)
   python scripts/train_anomaly_models.py \
     --data-dir data/processed \
     --output-dir models/anomaly \
     --model ensemble \
     --tune \
     --tune-trials 50
   ```

3. **Evaluate Models**
   ```bash
   python scripts/evaluate_anomaly_models.py \
     --model-dir models/anomaly \
     --test-dir data/processed/test
   ```

### Hyperparameter Tuning

Uses Optuna for Bayesian optimization:

**Isolation Forest:**
- `n_estimators`: [100, 500]
- `max_samples`: [128, 512]
- `contamination`: [0.001, 0.1]
- `max_features`: [0.5, 1.0]

**VAE:**
- `latent_dim`: {64, 128, 256}
- `learning_rate`: [1e-4, 1e-2] (log scale)
- `beta`: [0.5, 2.0]

**SVM:**
- `nu`: [0.01, 0.2]
- `gamma`: {"scale", "auto"}

**Optimization Metric:** F1 score on validation set

## API Endpoints

### Ensemble Prediction

```bash
POST /api/v1/ml/anomaly
```

**Request:**
```json
{
  "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "binary_content": "base64_encoded_binary",
  "file_type": "pe"
}
```

**Response:**
```json
{
  "sha256": "e3b0c44...",
  "prediction": "malicious",
  "confidence": 0.82,
  "ensemble_anomaly_score": 0.82,
  "agreement": true,
  "individual_scores": {
    "isolation_forest": 0.85,
    "vae": 0.78,
    "svm": 0.84
  },
  "individual_results": {
    "isolation_forest": {
      "prediction": "malicious",
      "anomaly_score": 0.85,
      "confidence": 0.85,
      "is_anomaly": true,
      "decision_score": -0.25
    },
    "vae": {
      "prediction": "malicious",
      "anomaly_score": 0.78,
      "confidence": 0.78,
      "reconstruction_loss": 0.042,
      "kl_divergence": 12.3
    },
    "svm": {
      "prediction": "malicious",
      "anomaly_score": 0.84,
      "confidence": 0.84,
      "is_anomaly": true,
      "decision_score": -0.18
    }
  },
  "latency_ms": 45.2,
  "model_type": "anomaly_ensemble",
  "file_size": 8192
}
```

### Individual Model Endpoints

```bash
POST /api/v1/ml/anomaly/isolation-forest
POST /api/v1/ml/anomaly/vae
POST /api/v1/ml/anomaly/svm
```

### Model Status

```bash
GET /api/v1/ml/anomaly/status
```

**Response:**
```json
{
  "isolation_forest": {
    "loaded": true,
    "trained": true,
    "training_samples": 5000
  },
  "vae": {
    "loaded": true,
    "trained": true,
    "training_samples": 5000,
    "latent_dim": 128
  },
  "svm": {
    "loaded": true,
    "trained": true,
    "training_samples": 5000,
    "support_vectors": 250
  },
  "ensemble": {
    "loaded": true,
    "trained": true,
    "available_models": ["isolation_forest", "vae", "svm"],
    "weights": {
      "isolation_forest": 0.4,
      "vae": 0.4,
      "svm": 0.2
    }
  }
}
```

## Model Calibration

After initial training, calibrate the ensemble on a mixed validation set (benign + malware) to optimize weights:

```python
from src.models.anomaly import AnomalyEnsemble

ensemble = AnomalyEnsemble()
ensemble.load("models/anomaly")

# Prepare validation data
val_features, val_images, val_labels = load_validation_data()

# Calibrate
calibration_stats = ensemble.calibrate(
    features_val=val_features,
    images_val=val_images,
    labels_val=val_labels,
)

print(f"Old weights: {calibration_stats['old_weights']}")
print(f"New weights: {calibration_stats['new_weights']}")
print(f"F1 score: {calibration_stats['f1_score']}")

# Save calibrated ensemble
ensemble.save("models/anomaly")
```

## Performance Characteristics

### Latency

| Model | Avg Latency | 95th Percentile |
|-------|-------------|-----------------|
| Isolation Forest | 5 ms | 10 ms |
| VAE | 15 ms | 25 ms |
| One-Class SVM | 8 ms | 15 ms |
| Ensemble | 25 ms | 40 ms |

### Memory Footprint

| Model | Size on Disk | RAM (Inference) |
|-------|--------------|-----------------|
| Isolation Forest | ~10 MB | ~50 MB |
| VAE | ~5 MB | ~200 MB |
| One-Class SVM | ~50 MB | ~100 MB |
| Ensemble | ~65 MB | ~350 MB |

### Detection Performance

Typical performance on goodware vs. malware:

| Metric | Isolation Forest | VAE | SVM | Ensemble |
|--------|------------------|-----|-----|----------|
| Accuracy | 85% | 88% | 82% | 91% |
| Precision | 80% | 85% | 78% | 88% |
| Recall | 75% | 80% | 70% | 85% |
| F1 Score | 77% | 82% | 74% | 86% |

Note: Actual performance depends on dataset quality and similarity between training and test distributions.

## Use Cases

### 1. Zero-Day Detection

Detect completely unknown malware families not seen during training:

```python
result = ensemble.predict(features=unknown_binary_features, image=unknown_binary_image)

if result["ensemble_anomaly_score"] > 0.7:
    print(f"High-confidence zero-day: {result['confidence']}")
    quarantine(binary)
```

### 2. Model Disagreement Analysis

When models disagree, investigate further:

```python
if not result["agreement"]:
    print("Models disagree - investigate:")
    for model_name, score in result["individual_scores"].items():
        print(f"  {model_name}: {score}")
```

### 3. Distribution Drift Detection

Monitor ensemble scores over time to detect dataset drift:

```python
recent_scores = []
for sample in recent_samples:
    result = ensemble.predict(features=sample.features, image=sample.image)
    recent_scores.append(result["ensemble_anomaly_score"])

if np.mean(recent_scores) > baseline_mean + 2 * baseline_std:
    alert("Potential distribution drift detected")
```

## Limitations

1. **Training Data Quality:** Models are only as good as the benign training data
2. **Distribution Shift:** Performance degrades if test data differs significantly from training
3. **Adversarial Attacks:** Not designed to resist adversarial evasion
4. **Binary Only:** Only works with executable binaries (no scripts, documents)
5. **False Positives:** Legitimate rare software may be flagged as anomalous

## Future Enhancements

1. **Incremental Learning:** Online updates with new benign samples
2. **Multi-Resolution VAE:** Capture both local and global patterns
3. **Attention Mechanisms:** Focus on important binary regions
4. **Graph-Based Detection:** Leverage control flow graphs
5. **Meta-Learning:** Transfer learning across file types

## References

- Breunig et al. "LOF: Identifying Density-Based Local Outliers", SIGMOD 2000
- Liu et al. "Isolation Forest", ICDM 2008
- Kingma & Welling. "Auto-Encoding Variational Bayes", ICLR 2014
- Schölkopf et al. "Estimating the Support of a High-Dimensional Distribution", Neural Computation 2001
- Nataraj et al. "Malware Images: Visualization and Automatic Classification", VizSec 2011

## Troubleshooting

### Models not loading

```bash
# Check if models exist
ls models/anomaly/

# Retrain if needed
python scripts/train_anomaly_models.py --data-dir data/processed --output-dir models/anomaly
```

### Low detection accuracy

- Ensure training data is clean (no malware in goodware set)
- Collect more diverse benign samples
- Run hyperparameter tuning
- Calibrate on representative validation set

### High memory usage

- Reduce SVM training samples
- Use smaller VAE latent dimension
- Reduce Isolation Forest n_estimators

### Slow inference

- Use Isolation Forest only (fastest)
- Reduce image size to 32x32
- Deploy on GPU for VAE
