# Tamandua ML Scripts

Collection of scripts for dataset acquisition, model training, and deployment.

## Dataset Acquisition Scripts

### Production Pipeline

**`download_production_dataset.py`** - Production dataset orchestration helper
- Plans/downloads malware samples from the selected governed source
- Collects 10K+ goodware samples from system
- Validates with VirusTotal (optional)
- Creates stratified train/val/test splits
- Generates manifest

Production-candidate runs must use the current source-aware generated Wave 1
launchers from the repository root so transcript capture, guard checks, and
receipts are produced:

```powershell
$env:TAMANDUA_ML_DATA_ROOT = 'D:\treant\tamandua_ml_lab_data'
$env:VIRUSSHARE_API_KEY = '<from-lab-secret-store>'
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_virusshare_fallback_readiness_launcher.ps1
```

Direct `download_production_dataset.py` calls are for dry-run/debugging only
unless followed by the governed launcher/receipt flow.
Guarded acquisition uses the same launcher with explicit execution and guard:

```powershell
$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute
Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue
Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue
```

VirusShare fallback is the current post-403 route; the MalwareBazaar launcher is
historical route evidence unless a future source decision selects it again.

### Individual Acquisition

**`acquire_malware_bazaar.py`** - Download malware from MalwareBazaar
- Recent samples, by tag, signature, or file type
- Automatic retry and rate limiting
- Metadata collection

```bash
export TAMANDUA_MALWAREBAZAAR_AUTH_KEY=<from-lab-secret-store>
python acquire_malware_bazaar.py --output ../data/malware --tag ransomware --count 1000
```

**`acquire_goodware.py`** - Collect clean samples
- System binaries (Windows/Linux/macOS)
- Office applications
- Custom directories
- Digital signature verification

```bash
python acquire_goodware.py --output ../data/goodware --source system --count 5000
```

**`acquire_virustotal.py`** - Download from VirusTotal
- Requires premium API key
- Query by hash, family, or behavioral traits

**`acquire_virusshare.py`** - Download from VirusShare
- Requires account and credentials
- Large malware repository

**`acquire_hybrid_analysis.py`** - Download from Hybrid Analysis
- Sandbox reports and samples
- Requires API key

### Dataset Processing

**`validate_dataset.py`** - Comprehensive dataset validation
- SHA256 integrity
- File type checks
- Duplicate detection
- VirusTotal consensus
- Quality metrics

```bash
python validate_dataset.py --dataset ../data/production --report validation_report.json
```

**`create_dataset_splits.py`** - Create train/val/test splits
- Stratified by malware family
- Class balancing
- Reproducible seeds
- Symlink or copy modes

```bash
python create_dataset_splits.py --input ../data/raw --output ../data/production
```

**`process_samples.py`** - Extract features and generate images
- PE/ELF feature extraction
- Binary-to-image conversion
- Entropy calculation
- Label file generation

```bash
python process_samples.py --malware ../data/malware --goodware ../data/goodware --output ../data/processed
```

## Training Scripts

**`bootstrap_training.py`** - Complete training pipeline
- Data acquisition
- Model training (Malware-SMELL + ByteTransformer)
- Validation with quality gates
- ONNX export

```bash
python bootstrap_training.py --samples-per-class 10000 --epochs 100
```

**`training_pipeline.py`** - Advanced training orchestration
- Multi-stage training
- Hyperparameter tuning
- Model ensembling
- Experiment tracking

**`scheduled_training.py`** - Scheduled retraining
- Cron-compatible
- Dataset updates
- Model versioning
- Automated deployment

**`quick_train.py`** - Fast training for testing
- Minimal epochs
- Small batch sizes
- CPU-compatible

```bash
python quick_train.py --data ../data/test --epochs 5
```

## Model Training Components

**`pretrain_byte_transformer.py`** - Pre-train ByteTransformer
- Self-supervised learning on bytes
- MLM (Masked Language Modeling)
- Saves pre-trained weights

**`finetune_byte_transformer.py`** - Fine-tune ByteTransformer
- Classification head
- Transfer learning
- Few-shot adaptation

## Model Export & Deployment

**`export_onnx.py`** - Export Malware-SMELL to ONNX
- CPU/GPU compatible
- Quantization support
- Validation tests

```bash
python export_onnx.py --model ../models/malware_smell_model.pt --output ../models/malware_smell.onnx
```

**`export_byte_transformer_onnx.py`** - Export ByteTransformer to ONNX

**`export_ensemble_onnx.py`** - Export ensemble model to ONNX
- Combines SMELL + ByteTransformer
- Optimized inference graph

## Evaluation & Testing

**`evaluate_model.py`** - Comprehensive model evaluation
- Test set metrics
- Confusion matrix
- Per-family performance
- ROC curves

```bash
python evaluate_model.py --model ../models/malware_smell_model.pt --test-dir ../data/production/test
```

**`generate_pretrained_weights.py`** - Generate synthetic pre-trained weights
- For testing without full training
- Random initialization with correct shapes

## Utility Scripts

**`acquire_dataset.py`** - Multi-source dataset acquisition
- Combines multiple sources
- Unified configuration
- Progress tracking

**`download_dataset.py`** - Simple dataset downloader
- Pre-packaged datasets
- Automatic extraction
- Checksum verification

## Script Categories

### 🔴 Production (Use for real deployments)
- `download_production_dataset.py`
- `validate_dataset.py`
- `bootstrap_training.py`
- `training_pipeline.py`
- `export_onnx.py`
- `evaluate_model.py`

### 🟡 Development (For experimentation)
- `create_dataset_splits.py`
- `process_samples.py`
- `quick_train.py`
- `pretrain_byte_transformer.py`
- `finetune_byte_transformer.py`

### 🟢 Acquisition (Data sources)
- `acquire_malware_bazaar.py`
- `acquire_goodware.py`
- `acquire_virustotal.py`
- `acquire_virusshare.py`
- `acquire_hybrid_analysis.py`

## Environment Variables

```bash
# API Keys
export VT_API_KEY="your_virustotal_api_key"
export HYBRID_ANALYSIS_API_KEY="your_hybrid_analysis_key"
export VIRUSSHARE_USER="username"
export VIRUSSHARE_PASS="password"

# Paths
export TAMANDUA_DATA_ROOT="../data"
export TAMANDUA_MODEL_ROOT="../models"

# Training
export CUDA_VISIBLE_DEVICES="0,1"  # GPU selection
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:512"
```

## Configuration Files

Many scripts support JSON config files:

```bash
# Create config
cat > config.json <<EOF
{
  "data_root": "../data/production",
  "batch_size": 64,
  "learning_rate": 0.001,
  "epochs": 100,
  "model_save_path": "../models/malware_smell.pt"
}
EOF

# Use config
python bootstrap_training.py --config config.json
```

## Logging

All scripts write logs to:
- Console: INFO level
- File: DEBUG level

```bash
# View logs
tail -f dataset_download.log
tail -f training.log

# Increase verbosity
python download_production_dataset.py --verbose
```

## Error Handling

Scripts support graceful interruption and resume:

```bash
# Ctrl+C to interrupt
# Progress is saved automatically

# Resume
python download_production_dataset.py --resume
```

## Docker Support

Run scripts in containers:

```bash
# Build image
docker build -t tamandua-ml:latest -f ../Dockerfile ..

# Run acquisition
docker run -it --rm \
    -v $(pwd)/../data:/data \
    tamandua-ml:latest \
    python scripts/download_production_dataset.py --output /data/production

# Run training with GPU
docker run -it --rm \
    --gpus all \
    -v $(pwd)/../data:/data \
    -v $(pwd)/../models:/models \
    tamandua-ml:latest \
    python scripts/bootstrap_training.py --data-dir /data/production
```

## Testing Scripts

```bash
# Unit tests
pytest test_*.py

# Integration tests
pytest --integration

# Smoke test all scripts
./test_all_scripts.sh
```

## Performance Tips

### Dataset Acquisition
- Use `--workers 8` for parallel downloads (if network allows)
- Use `--skip-vt-validation` for faster initial download
- Resume interrupted downloads with `--resume`

### Training
- Use `--num-workers 8` for data loading
- Enable mixed precision: `--fp16`
- Use gradient checkpointing for large models
- Monitor with `--tensorboard`

### Export
- Quantize models for faster inference: `--quantize`
- Use ONNX Runtime for optimization
- Profile exported models

## Getting Help

```bash
# Script help
python SCRIPT_NAME.py --help

# Examples
python SCRIPT_NAME.py --examples

# Debug mode
python SCRIPT_NAME.py --debug
```

## Security Notes

**CRITICAL**: Dataset acquisition scripts download real malware!

- ✅ Use isolated VMs or containers
- ✅ Disconnect from production networks
- ✅ Enable antivirus exclusions for dataset directories
- ✅ Verify hashes before execution
- ❌ Never run on production systems
- ❌ Never extract samples to public directories

## Documentation

See [DATASET_ACQUISITION.md](../docs/DATASET_ACQUISITION.md) for complete guide.

## Support

- Issues: https://github.com/treant-lab/tamandua-ml/issues
- Docs: https://tamandua-docs.readthedocs.io
- Slack: #tamandua-ml

## License

See LICENSE file in project root.
