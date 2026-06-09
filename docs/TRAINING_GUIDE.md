# Malware-SMELL Model Training Guide

This guide covers the complete process for training the Malware-SMELL model for malware detection.

## Table of Contents

1. [Overview](#overview)
2. [Dataset Requirements](#dataset-requirements)
3. [Data Acquisition](#data-acquisition)
4. [Data Processing](#data-processing)
5. [Training](#training)
6. [Evaluation](#evaluation)
7. [Deployment](#deployment)
8. [Continuous Learning](#continuous-learning)

---

## Overview

Malware-SMELL (Similarity Metric-based ELLiptic Latent Learning) is a deep learning model for malware detection that:

- Converts binary executables to grayscale images
- Uses a VGG-19 encoder to map images to a latent space
- Employs contrastive learning with S-Space markers
- Supports zero-shot detection of novel malware families

### Architecture

```
Binary File --> Grayscale Image --> VGG-19 Encoder --> Latent Vector (256-dim)
                                                              |
                                                              v
                                        Similarity Markers <--> S-Space Classification
                                        Dissimilarity Markers
```

### Training Targets

| Scale | Malware Samples | Goodware Samples | Training Time | GPU Memory |
|-------|-----------------|------------------|---------------|------------|
| Quick | 500 | 500 | 10 min | 4 GB |
| Standard | 10,000 | 5,000 | 2-4 hours | 8 GB |
| Large | 100,000 | 50,000 | 12-24 hours | 16 GB |
| Production | 1,000,000+ | 50,000+ | 2-3 days | 32 GB+ |

---

## Dataset Requirements

### Minimum Requirements

- **Malware samples**: At least 1,000 unique samples
- **Goodware samples**: At least 500 unique samples (ideally 1:1 ratio)
- **Diversity**: Multiple malware families for generalization
- **File types**: PE (Windows), ELF (Linux), or Mach-O (macOS)

### Recommended Dataset Composition

```
data/
├── malware/           # Malicious samples
│   ├── trojan/        # (optional) organized by family
│   ├── ransomware/
│   └── ...
├── goodware/          # Clean samples
│   ├── system/        # System binaries
│   ├── applications/  # Known-good applications
│   └── ...
└── metadata/          # Sample metadata (optional)
    └── *.json
```

### Data Sources

| Source | Type | Access | API Key Required |
|--------|------|--------|------------------|
| MalwareBazaar | Malware | Free | No |
| VirusShare | Malware | Free (account) | Yes |
| VirusTotal | Malware + Metadata | Premium | Yes |
| Hybrid Analysis | Malware + Reports | Free (account) | Yes |
| System Binaries | Goodware | Local | No |

---

## Data Acquisition

### 1. MalwareBazaar (Recommended Start)

```bash
# Download recent samples
python scripts/acquire_malware_bazaar.py \
    --output data/malware \
    --count 10000

# Download specific malware families
python scripts/acquire_malware_bazaar.py \
    --output data/malware \
    --tag ransomware \
    --count 5000

# Download by signature
python scripts/acquire_malware_bazaar.py \
    --output data/malware \
    --signature Emotet \
    --count 1000
```

### 2. VirusShare

```bash
# Set API key
export VIRUSSHARE_API_KEY=your_key

# Download from archive
python scripts/acquire_virusshare.py \
    --output data/malware \
    --archive 00400 \
    --count 10000
```

### 3. VirusTotal (Premium)

```bash
# Set API key
export VT_API_KEY=your_premium_key

# Search and download with behavioral data
python scripts/acquire_virustotal.py \
    --output data/malware \
    --premium \
    --search "type:peexe positives:50+ size:100kb-" \
    --count 10000 \
    --enrich
```

### 4. Hybrid Analysis

```bash
# Set API key
export HA_API_KEY=your_key

# Search and download with sandbox reports
python scripts/acquire_hybrid_analysis.py \
    --output data/malware \
    --search "filetype:pe verdict:malicious" \
    --count 5000 \
    --sandbox-reports
```

### 5. Goodware Collection

```bash
# Collect from local system
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source system \
    --count 10000

# Verify signatures (Windows)
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source system \
    --verify-signatures \
    --count 5000
```

---

## Data Processing

### Process Samples

Convert raw binaries to training-ready format:

```bash
python scripts/process_samples.py \
    --malware data/malware \
    --goodware data/goodware \
    --output data/processed \
    --image-size 64 \
    --train-ratio 0.8 \
    --val-ratio 0.1 \
    --test-ratio 0.1
```

Options:
- `--image-size`: Output image dimensions (64 recommended)
- `--workers`: Parallel processing workers
- `--max-malware`: Limit malware samples
- `--max-goodware`: Limit goodware samples

### Dataset Manager (Advanced)

For large-scale dataset management with versioning:

```python
from src.data.dataset_manager import DatasetManager

# Initialize
manager = DatasetManager("data/datasets")

# Create dataset version
manager.create_version("v1.0.0", description="Initial production dataset")

# Add samples
manager.add_samples_from_directory("data/malware", label=1, source="malwarebazaar")
manager.add_samples_from_directory("data/goodware", label=0, source="system")

# Balance classes
manager.balance_classes(strategy="undersample", target_ratio=1.0)

# Assign train/val/test splits
manager.assign_splits(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, stratify=True)

# Export for training
manager.export_training_data("data/training_v1")

# Print statistics
manager.print_stats()
```

---

## Training

### Quick Training (Testing)

For pipeline testing with synthetic data:

```bash
python scripts/training_pipeline.py \
    --mode quick \
    --output_dir models/test
```

### Standard Training

For standard dataset sizes (10K-100K samples):

```bash
python scripts/training_pipeline.py \
    --mode full \
    --data_dir data/processed \
    --output_dir models/v1.0 \
    --epochs 50 \
    --batch_size 32
```

### Large-Scale Training

For production datasets (100K+ samples):

```bash
python scripts/training_pipeline.py \
    --mode full \
    --data_dir data/processed \
    --output_dir models/production \
    --config configs/large_scale.json
```

Example `configs/large_scale.json`:

```json
{
    "model": {
        "latent_dim": 256,
        "freeze_backbone": true
    },
    "training": {
        "epochs": 30,
        "batch_size": 64,
        "learning_rate": 0.0001,
        "gradient_accumulation_steps": 4,
        "mixed_precision": true,
        "num_workers": 8
    },
    "checkpointing": {
        "save_every_n_epochs": 5,
        "max_checkpoints": 3
    }
}
```

### Distributed Training

For multi-GPU training:

```bash
# Single node, multiple GPUs
torchrun --nproc_per_node=4 scripts/training_pipeline.py \
    --mode full \
    --data_dir data/processed \
    --output_dir models/distributed \
    --distributed
```

### Training Tips

1. **Start with frozen backbone**: Set `freeze_backbone: true` initially, then fine-tune
2. **Use mixed precision**: Enables larger batch sizes with less memory
3. **Monitor validation loss**: Early stopping prevents overfitting
4. **Balance classes**: Use weighted sampling or undersampling
5. **Checkpoint frequently**: For large datasets, save every 5 epochs

---

## Evaluation

### Basic Evaluation

```bash
python scripts/evaluate_model.py \
    --model models/v1.0 \
    --test-data data/processed/test
```

### Full Evaluation Report

```bash
python scripts/evaluate_model.py \
    --model models/v1.0 \
    --test-data data/processed/test \
    --full-report \
    --output-dir reports/v1.0
```

This generates:
- `evaluation_report.json`: Detailed metrics
- `evaluation_summary.txt`: Human-readable summary
- `confusion_matrix.png`: Confusion matrix visualization
- `family_detection_rates.png`: Per-family detection rates
- `threshold_analysis.png`: Threshold vs. metrics curves

### Key Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| Accuracy | > 95% | Overall classification accuracy |
| Precision | > 95% | Minimize false positives |
| Recall | > 90% | Maximize malware detection |
| F1 Score | > 92% | Balanced precision/recall |
| AUC-ROC | > 0.98 | Discrimination ability |
| FP Rate | < 1% | Critical for production |
| Zero-shot Recall | > 70% | Novel family detection |

### Per-Family Analysis

```bash
# Evaluate specific families
python scripts/evaluate_model.py \
    --model models/v1.0 \
    --test-data data/processed/test \
    --metadata data/processed/test/labels.json \
    --full-report
```

---

## Deployment

### Export Model for Production

The training pipeline automatically exports:

```
models/v1.0/
├── encoder.pt           # Encoder weights
├── markers.pkl          # S-Space markers
├── metadata.json        # Model metadata
└── reference_embeddings.npz  # KNN reference (optional)
```

### Integration with Tamandua

Copy model to the ML service:

```bash
cp -r models/v1.0/* /path/to/tamandua_ml/models/
```

Configure the service (`config.json`):

```json
{
    "model_path": "/models",
    "device": "cuda",
    "latent_dim": 256
}
```

### Model Versioning

Use semantic versioning:
- `v1.0.0`: Initial production model
- `v1.1.0`: Added new families
- `v1.1.1`: Bug fixes/minor improvements
- `v2.0.0`: Architecture changes

---

## Continuous Learning

### Setup

```python
from src.continuous_learning import ContinuousLearningPipeline

pipeline = ContinuousLearningPipeline(
    model_dir="models/",
    data_dir="data/continuous/"
)
```

### Ingest Production Samples

```python
# Add samples from production detections
pipeline.ingest_sample(
    sample_data=binary_data,
    label=1,  # Confirmed malware
    family="emotet",
    source="production"
)

# Record analyst feedback
pipeline.record_feedback(
    sample_sha256="abc123...",
    predicted_label=0,
    actual_label=1,  # False negative
    confidence=0.45,
    feedback_source="analyst"
)
```

### Automated Retraining

```python
# Check if retraining needed
should_retrain, reason = pipeline.should_retrain()

if should_retrain:
    # Trigger retraining
    new_version = pipeline.retrain()

    # Deploy with A/B testing
    pipeline.deploy_model(new_version, ab_test_percentage=10)

    # After validation, promote to full deployment
    pipeline.promote_ab_test(new_version)
```

### Retraining Triggers

| Trigger | Default | Description |
|---------|---------|-------------|
| New samples | 1,000 | Minimum new samples to trigger |
| FP rate | > 5% | False positive threshold |
| FN rate | > 10% | False negative threshold |
| Max days | 30 | Maximum days without retraining |

### A/B Testing

```python
# Deploy new model to 10% of traffic
pipeline.deploy_model("v2.0.0", ab_test_percentage=10)

# Check results
results = pipeline.get_ab_test_results()
print(results["recommendation"])

# If better, promote
if results["ab_test_model"]["metrics"]["accuracy"] > \
   results["active_model"]["metrics"]["accuracy"]:
    pipeline.promote_ab_test("v2.0.0")
```

---

## Troubleshooting

### Common Issues

**Out of Memory**
- Reduce batch size
- Enable gradient accumulation
- Use mixed precision training
- Freeze backbone layers

**Poor Validation Accuracy**
- Check class balance
- Increase training data
- Add data augmentation
- Reduce learning rate

**High False Positive Rate**
- Add more goodware samples
- Verify goodware is actually clean
- Adjust classification threshold
- Add signed binary verification

**Slow Training**
- Enable mixed precision
- Increase num_workers
- Use SSD storage
- Enable pin_memory

### Logging

Enable debug logging:

```bash
LOGLEVEL=DEBUG python scripts/training_pipeline.py ...
```

### Support

For issues:
1. Check logs in `logs/training.log`
2. Verify data format with `python scripts/process_samples.py --verify`
3. Test with synthetic data first
4. Open issue with full error traceback

---

## References

- [Malware-SMELL Paper](https://arxiv.org/abs/xxxx.xxxxx)
- [Binary Visualization Techniques](https://ieeexplore.ieee.org/document/6234406)
- [Contrastive Learning for Security](https://arxiv.org/abs/xxxx.xxxxx)

---

*Last updated: January 2026*
