# ML Model Training Guide

Guide for training Malware-SMELL model candidates for Tamandua EDR. Production
model claims require the governed ML-1..ML-6 evidence chain: sanitized dataset
manifest, ML-1 quality report and model card, PyTorch/ONNX parity, Rust agent
parity, live service benchmark, full Tamandua replay, and cross-time holdout.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Dataset Acquisition](#dataset-acquisition)
- [Dataset Preparation](#dataset-preparation)
- [Training Pipeline](#training-pipeline)
- [Model Evaluation](#model-evaluation)
- [Model Deployment](#model-deployment)
- [Troubleshooting](#troubleshooting)

---

## Overview

The Malware-SMELL model is a deep learning malware detection system based on:
- **Architecture**: VGG-19 encoder with S-Space learning
- **Input**: Binary files converted to grayscale images (64x64 default)
- **Output**: Malware/goodware classification + family identification
- **Training**: Contrastive loss for similarity learning
- **Features**: Zero-shot detection of unseen malware families

**Target Training Goals (not current production evidence):**
- \>95% accuracy on test set
- \>90% recall on zero-shot families
- <5% false positive rate on goodware
- <50ms inference time per sample

---

## Prerequisites

### Hardware Requirements

**Minimum (for development):**
- CPU: 4 cores
- RAM: 16GB
- Storage: 50GB free
- GPU: Optional (CPU training supported)

**Recommended (for production):**
- CPU: 8+ cores
- RAM: 32GB+
- Storage: 200GB+ SSD
- GPU: NVIDIA GPU with 8GB+ VRAM (RTX 3060 or better)

### Software Requirements

```bash
# Python 3.10+
python --version

# Install dependencies
cd apps/tamandua_ml
pip install -r requirements.txt

# Additional for dataset download
pip install kaggle requests pillow

# For GPU training (optional)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### API Keys (Optional)

- **Kaggle API**: For Malimg dataset download
  - Create account at https://www.kaggle.com
  - Get API key from Account Settings
  - Save to `~/.kaggle/kaggle.json`

- **VirusTotal API**: For sample validation (optional)
  - Get free API key from https://www.virustotal.com
  - Rate limit: 4 requests/minute (free tier)

---

## Dataset Acquisition

Production-candidate training must start from the sanitized
`ml-prod-candidate-v1-dataset-manifest.json` produced by the guarded Wave 1
acquisition and manifest-publish launchers. Any `data/production` path in this
legacy guide is a local placeholder for historical script examples; replace it
with the external lab data root for experiments, and do not use those examples
as ML-1..ML-6 evidence unless the generated launchers and validators produced
the required receipts.

### Option 1: Real Malware Datasets (Recommended for Production)

#### Step 1: Download Malimg Dataset (9,339 samples, 25 families)

```bash
cd apps/tamandua_ml/scripts

# With Kaggle API
python download_malimg.py \
    --output ../data/malimg \
    --kaggle \
    --prepare-for-training \
    --create-splits

# Or manual download
# 1. Download from https://www.kaggle.com/datasets/keerthicheepurupalli/malimg-dataset
# 2. Extract with:
python download_malimg.py \
    --input ~/Downloads/malimg.zip \
    --output ../data/malimg \
    --extract-only \
    --prepare-for-training \
    --create-splits
```

**Expected output:**
```
Total samples: 9,339
Families: 25
Train: 6,537 samples
Val: 1,401 samples
Test: 1,401 samples
```

#### Step 2: Download MaleVis Dataset (Optional)

If you have access to MaleVis or want synthetic data:

```bash
# Synthetic dataset (for development)
python download_malevis.py \
    --output ../data/malevis \
    --synthetic \
    --count 5000 \
    --prepare-for-training \
    --create-splits

# Or from archive
python download_malevis.py \
    --input ~/Downloads/malevis.tar.gz \
    --output ../data/malevis \
    --prepare-for-training \
    --create-splits
```

#### Step 3: Acquire Goodware Samples

```bash
# Collect from local system (Windows/Linux/macOS)
python acquire_goodware.py \
    --output ../data/goodware \
    --source system \
    --count 10000 \
    --verify-signatures

# Expected: 10,000+ signed system binaries
```

#### Step 4: (Optional) Download from MalwareBazaar

```bash
# Download recent malware samples
python acquire_malware_bazaar.py \
    --output ../data/malware_bazaar \
    --count 5000 \
    --file-type pe

# WARNING: Downloads REAL MALWARE
# Only run in isolated/sandbox environments
```

### Option 2: Quick Start with Synthetic Data

For development and testing only:

```bash
# Generate synthetic dataset
python download_malevis.py \
    --output ../data/synthetic \
    --synthetic \
    --count 10000 \
    --prepare-for-training \
    --create-splits

# Note: NOT suitable for production models
```

---

## Dataset Preparation

### Merge Multiple Datasets

Combine Malimg + goodware + optional sources:

```bash
python prepare_datasets.py \
    --malimg ../data/malimg/processed \
    --goodware ../data/goodware \
    --output ../data/production \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15

# With additional sources
python prepare_datasets.py \
    --malimg ../data/malimg/processed \
    --malevis ../data/malevis/processed \
    --malware-bazaar ../data/malware_bazaar \
    --goodware ../data/goodware \
    --output ../data/production
```

**Expected output:**
```
Total samples: 20,000+
  Malware: 10,000
  Goodware: 10,000
Duplicates removed: 234
Families: 25+

Splits:
  Train: 14,000 (70%)
  Val: 3,000 (15%)
  Test: 3,000 (15%)

Dataset preparation complete!
```

### Validate Dataset

```bash
python prepare_datasets.py --validate ../data/production

# Should report:
# - Class balance within 20% of 50/50
# - All splits have samples
# - Minimum 1000 samples total
# - Family distribution
```

---

## Training Pipeline

### Quick Training (Testing)

Fast training with small dataset for testing:

```bash
cd apps/tamandua_ml

# Generate synthetic data and train
python scripts/training_pipeline.py \
    --mode quick \
    --output_dir models/quick_test \
    --epochs 10

# Expected: ~10 minutes on CPU, <1 minute on GPU
```

### Full Training (Production)

Train production model on prepared dataset:

```bash
# Standard training (50 epochs, batch size 32)
python scripts/training_pipeline.py \
    --mode full \
    --data_dir data/production \
    --output_dir models/production \
    --epochs 50 \
    --batch_size 32

# Expected: 4-12 hours depending on hardware
```

### Large-Scale Training (100K+ samples)

For large datasets with memory optimization:

```bash
# Large-scale training with gradient accumulation
python scripts/training_pipeline.py \
    --mode large \
    --data_dir data/production \
    --output_dir models/production_large \
    --epochs 30 \
    --batch_size 64

# Features:
# - Mixed precision (FP16) training
# - Gradient accumulation
# - Periodic checkpointing
# - Memory-efficient data loading
```

### Custom Configuration

```bash
# Custom hyperparameters
python scripts/training_pipeline.py \
    --mode full \
    --data_dir data/production \
    --output_dir models/custom \
    --config configs/custom_training.json \
    --epochs 100 \
    --batch_size 16

# Example config file (configs/custom_training.json):
{
  "model": {
    "latent_dim": 512,
    "num_similarity_markers": 5,
    "num_dissimilarity_markers": 3,
    "image_size": 128
  },
  "training": {
    "learning_rate": 0.00005,
    "early_stopping_patience": 15,
    "contrastive_margin": 1.5,
    "mixed_precision": true
  }
}
```

### Distributed Training (Multi-GPU)

```bash
# Using PyTorch DistributedDataParallel
torchrun --nproc_per_node=4 scripts/training_pipeline.py \
    --mode large \
    --data_dir data/production \
    --output_dir models/distributed \
    --distributed

# Automatically scales learning rate and batch size
```

### Resume from Checkpoint

```bash
python scripts/training_pipeline.py \
    --mode full \
    --data_dir data/production \
    --output_dir models/production \
    --resume models/production/checkpoint_epoch_25.pt
```

---

## Model Evaluation

### Comprehensive Evaluation

```bash
python scripts/evaluate_model.py \
    --model models/production \
    --test-data data/production/test \
    --full-report \
    --output-dir evaluation_reports/production

# Generates:
# - evaluation_report.json (detailed metrics)
# - evaluation_summary.txt (human-readable)
# - confusion_matrix.png
# - family_detection_rates.png
# - threshold_analysis.png
```

### Metrics Reported

```
Overall Metrics:
  Accuracy:            0.9645
  Precision:           0.9523
  Recall:              0.9801
  F1 Score:            0.9660
  AUC-ROC:             0.9912
  AUC-PR:              0.9887

Error Analysis:
  False Positive Rate: 0.0312 (94/3000)
  False Negative Rate: 0.0199 (60/3000)

Zero-Shot Detection:
  Unseen families:     5
  Zero-shot recall:    0.8734
  Samples:             412

Performance:
  Avg inference time:  42.3 ms

Top Family Detection Rates:
  emotet                     0.98 (234/239)
  trickbot                   0.96 (192/200)
  cobalt_strike              0.99 (198/200)
  ...
```

### Quick Evaluation

```bash
# Basic metrics without plots
python scripts/evaluate_model.py \
    --model models/production \
    --test-data data/production/test

# Limit samples for faster evaluation
python scripts/evaluate_model.py \
    --model models/production \
    --test-data data/production/test \
    --max-samples 1000
```

### Zero-Shot Evaluation

Test on completely unseen malware families:

```bash
# Evaluate on held-out families
python scripts/evaluate_model.py \
    --model models/production \
    --test-data data/zero_shot_families \
    --full-report \
    --output-dir evaluation_reports/zero_shot

# Should achieve >80% recall on unknown families
```

---

## Model Deployment

### Export for Production

After training, export the model:

```bash
# Models are automatically saved during training:
models/production/
├── encoder.pt              # Model weights
├── markers.pkl             # Similarity/dissimilarity markers
├── reference_embeddings.npz  # Reference database (SHA256 + embeddings)
├── metadata.json           # Model metadata
└── training_config.json    # Training configuration

# Verify export
python -c "
import torch
from pathlib import Path
from src.models.malware_smell.model import MalwareSMELLModel

model = MalwareSMELLModel(model_path='models/production')
model.load()
print(f'Model loaded: v{model.version}')
print(f'Accuracy: {model.accuracy:.4f}')
print(f'Training samples: {model.training_samples}')
"
```

### ONNX Export (Optional)

For optimized inference:

```bash
python scripts/export_onnx.py \
    --model models/production \
    --output models/production/model.onnx \
    --opset-version 14

# Benchmark ONNX vs PyTorch
python scripts/export_onnx.py \
    --model models/production \
    --output models/production/model.onnx \
    --benchmark
```

### Create Model Card

Document model for production use:

```bash
# Generate model card
cat > models/production/MODEL_CARD.md << 'EOF'
# Malware-SMELL Production Model

## Model Details
- **Version**: 1.0.0
- **Date**: 2026-02-26
- **Architecture**: VGG-19 encoder + S-Space learning
- **Training Samples**: 20,000 (50% malware, 50% goodware)
- **Malware Families**: 25

## Performance
- **Accuracy**: 96.45%
- **Precision**: 95.23%
- **Recall**: 98.01%
- **F1 Score**: 96.60%
- **False Positive Rate**: 3.12%
- **Zero-Shot Recall**: 87.34%
- **Inference Time**: 42.3ms (avg)

## Dataset
- Malimg (9,339 samples, 25 families)
- System goodware (10,000+ samples)
- Train/Val/Test: 70/15/15 split

## Limitations
- Optimized for PE/ELF executables
- May have reduced accuracy on packed binaries
- Zero-shot performance varies by family similarity
- Trained primarily on Windows malware

## Intended Use
- Real-time malware scanning in Tamandua EDR
- Pre-execution file analysis
- Threat hunting and investigation
- NOT for: Legal determinations, standalone security

## Ethical Considerations
- Model trained on real malware samples
- May produce false positives on benign software
- Should be used with human review in critical contexts
EOF
```

### Production Deployment

```bash
# Copy model to ML service
cp -r models/production/* /path/to/tamandua_ml/models/

# Update ML service config
cat > config/model_config.json << 'EOF'
{
  "model_path": "models/production",
  "device": "cuda",
  "latent_dim": 256,
  "image_size": 64,
  "inference_batch_size": 32,
  "enable_caching": true
}
EOF

# Restart ML service
cd apps/tamandua_ml
uvicorn src.api.main:app --reload
```

---

## Troubleshooting

### Training Issues

**Problem: Out of memory during training**
```bash
# Solution 1: Reduce batch size
python scripts/training_pipeline.py \
    --mode full \
    --data_dir data/production \
    --output_dir models/production \
    --batch_size 16  # Reduced from 32

# Solution 2: Use gradient accumulation
python scripts/training_pipeline.py \
    --mode large \
    --data_dir data/production \
    --output_dir models/production \
    --batch_size 8 \
    --config configs/low_memory.json

# low_memory.json:
{
  "large_scale": {
    "gradient_accumulation_steps": 8,  # Effective batch size = 8 * 8 = 64
    "mixed_precision": true
  }
}
```

**Problem: Training not improving**
```bash
# Check learning rate
# Try lower LR for fine-tuning
python scripts/training_pipeline.py \
    --mode full \
    --data_dir data/production \
    --output_dir models/production \
    --config configs/lower_lr.json

# lower_lr.json:
{
  "training": {
    "learning_rate": 0.00001,  # 10x lower
    "scheduler_patience": 10
  }
}

# Or check if data is sufficient
python prepare_datasets.py --validate data/production
```

**Problem: Overfitting (train loss << val loss)**
```bash
# Add regularization
{
  "training": {
    "dropout": 0.3,
    "weight_decay": 0.01,
    "early_stopping_patience": 5
  }
}

# Or get more data
python acquire_malware_bazaar.py --count 10000
```

### Dataset Issues

**Problem: Class imbalance**
```bash
# Auto-balance during preparation
python prepare_datasets.py \
    --malimg data/malimg/processed \
    --goodware data/goodware \
    --output data/production
    # Automatically balances to 50/50

# Or manual balancing
python prepare_datasets.py \
    --malimg data/malimg/processed \
    --goodware data/goodware \
    --output data/production \
    --no-balance  # Keep original distribution
```

**Problem: Corrupted samples**
```bash
# Validate dataset
python prepare_datasets.py --validate data/production

# Check individual files
python -c "
from pathlib import Path
for f in Path('data/production/train/malware').glob('*'):
    try:
        data = f.read_bytes()
        if len(data) == 0:
            print(f'Empty: {f.name}')
    except:
        print(f'Corrupted: {f.name}')
"
```

### Evaluation Issues

**Problem: Low accuracy on test set**
```bash
# Check if test set is too different from training
python scripts/evaluate_model.py \
    --model models/production \
    --test-data data/production/test \
    --full-report \
    --output-dir evaluation_reports

# Review family_detection_rates.png for patterns
# May need to retrain with more diverse data
```

**Problem: High false positive rate**
```bash
# Adjust classification threshold
# (Post-processing, not retraining)

# Analyze threshold sweep
# See threshold_analysis.png from evaluation

# Use higher threshold for lower FPR
# Update in ML service config
```

### Performance Issues

**Problem: Slow inference**
```bash
# Export to ONNX for faster inference
python scripts/export_onnx.py \
    --model models/production \
    --output models/production/model.onnx \
    --optimize

# Benchmark
python scripts/export_onnx.py \
    --model models/production \
    --output models/production/model.onnx \
    --benchmark

# Expected: 2-3x speedup with ONNX
```

---

## Best Practices

1. **Always use real malware for production models**
   - Synthetic data is for development only
   - Aim for 10,000+ real malware samples
   - Include diverse families

2. **Validate before training**
   ```bash
   python prepare_datasets.py --validate data/production
   ```

3. **Monitor training closely**
   - Watch train vs val loss divergence
   - Enable early stopping (patience=10)
   - Save checkpoints every 5 epochs

4. **Evaluate comprehensively**
   - Test on held-out families (zero-shot)
   - Measure false positive rate on diverse goodware
   - Benchmark inference time

5. **Version your models**
   - Use semantic versioning (1.0.0, 1.1.0, etc.)
   - Keep training config with model
   - Document changes in MODEL_CARD.md

6. **Security considerations**
   - Train on isolated systems
   - Validate downloaded datasets
   - Never execute malware samples
   - Use VMs/containers for malware handling

---

## Next Steps

After successful training:

1. **Deploy to ML service**
   ```bash
   cp -r models/production/* /path/to/tamandua_ml/models/
   systemctl restart tamandua-ml
   ```

2. **Integrate with EDR**
   - Update detection engine config
   - Enable ML predictions in alerts
   - Set up monitoring/metrics

3. **Continuous improvement**
   - Collect false positives/negatives
   - Retrain periodically with new samples
   - A/B test model versions

4. **Monitor in production**
   - Track prediction distribution
   - Watch for drift
   - Alert on anomalies

---

## References

- [Malware-SMELL Paper](https://arxiv.org/abs/2103.05757)
- [Malimg Dataset](https://www.kaggle.com/datasets/keerthicheepurupalli/malimg-dataset)
- [MalwareBazaar](https://bazaar.abuse.ch/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Model Card Guidelines](https://huggingface.co/docs/hub/model-cards)
