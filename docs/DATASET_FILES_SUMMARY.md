# Dataset Acquisition Files Summary

Complete reference of all files created for the production dataset acquisition pipeline.

## Scripts Created

### Primary Scripts

| Script | Purpose | Usage | Runtime |
|--------|---------|-------|---------|
| `download_production_dataset.py` | Complete production pipeline | `python download_production_dataset.py --output data/production --samples-per-class 10000` | 12-24h |
| `validate_dataset.py` | Dataset validation and quality checks | `python validate_dataset.py --dataset data/production` | 10-30m |
| `create_dataset_splits.py` | Stratified train/val/test splitting | `python create_dataset_splits.py --input data/raw --output data/production` | 5-15m |
| `acquire_production_dataset.sh` | Bash wrapper for full pipeline | `./acquire_production_dataset.sh --samples 10000` | 12-24h |

### Existing Scripts (Enhanced)

| Script | Purpose | Location |
|--------|---------|----------|
| `acquire_malware_bazaar.py` | Download malware from MalwareBazaar | `scripts/` |
| `acquire_goodware.py` | Collect clean system binaries | `scripts/` |
| `process_samples.py` | Extract features and generate images | `scripts/` |
| `bootstrap_training.py` | Complete training pipeline | `scripts/` |

## Documentation Created

### User Guides

| Document | Purpose | Audience |
|----------|---------|----------|
| `DATASET_ACQUISITION.md` | Complete acquisition guide (6000+ words) | All users |
| `DATASET_QUICKSTART.md` | Quick start guide (3 commands) | New users |
| `scripts/README.md` | Script reference | Developers |
| `DATASET_FILES_SUMMARY.md` | This file | Reference |

### Configuration

| File | Purpose |
|------|---------|
| `config/dataset_config.example.json` | Example configuration with all options |
| `requirements.txt` | Updated with `requests` and `pefile` |

## File Structure

```
apps/tamandua_ml/
├── scripts/
│   ├── download_production_dataset.py    # NEW: Production pipeline
│   ├── validate_dataset.py                # NEW: Validation script
│   ├── create_dataset_splits.py           # NEW: Splitting script
│   ├── acquire_production_dataset.sh      # NEW: Bash wrapper
│   ├── acquire_malware_bazaar.py          # Existing: Malware download
│   ├── acquire_goodware.py                # Existing: Goodware collection
│   ├── process_samples.py                 # Existing: Feature extraction
│   ├── bootstrap_training.py              # Existing: Training pipeline
│   └── README.md                          # NEW: Script documentation
│
├── docs/
│   ├── DATASET_ACQUISITION.md             # NEW: Complete guide
│   ├── DATASET_QUICKSTART.md              # NEW: Quick start
│   └── DATASET_FILES_SUMMARY.md           # NEW: This file
│
├── config/
│   └── dataset_config.example.json        # NEW: Example config
│
├── data/                                  # Dataset directory (created)
│   └── production/                        # Production dataset
│       ├── malware/                       # Raw malware samples
│       ├── goodware/                      # Raw goodware samples
│       ├── train/                         # Training set (70%)
│       ├── val/                           # Validation set (15%)
│       ├── test/                          # Test set (15%)
│       ├── manifest.json                  # Dataset manifest
│       ├── split_summary.json             # Quick reference
│       ├── progress.json                  # Resume checkpoint
│       └── validation_report.json         # Validation results
│
└── requirements.txt                       # Updated dependencies
```

## Quick Reference

### Three Ways to Acquire Dataset

#### 1. Automated (Recommended)
```bash
./scripts/acquire_production_dataset.sh --samples 10000 --vt-key YOUR_KEY
```

#### 2. Python Script
```bash
python scripts/download_production_dataset.py \
    --output data/production \
    --samples-per-class 10000 \
    --vt-api-key YOUR_KEY
```

#### 3. Manual (Step-by-step)
```bash
# Step 1: Acquire malware
python scripts/acquire_malware_bazaar.py --output data/malware --count 10000

# Step 2: Acquire goodware
python scripts/acquire_goodware.py --output data/goodware --count 10000

# Step 3: Validate
python scripts/validate_dataset.py --dataset data/raw

# Step 4: Create splits
python scripts/create_dataset_splits.py --input data/raw --output data/production
```

## Features Implemented

### Dataset Acquisition
- ✅ MalwareBazaar API integration with rate limiting
- ✅ Multi-family malware targeting (10+ families)
- ✅ System binary collection (Windows/Linux/macOS)
- ✅ Digital signature verification
- ✅ Automatic retry on failures
- ✅ Resume support for interrupted downloads
- ✅ Progress tracking and logging

### Validation
- ✅ SHA256 integrity verification
- ✅ File type detection (PE/ELF/Mach-O)
- ✅ Duplicate detection and removal
- ✅ VirusTotal consensus validation
- ✅ Size distribution analysis
- ✅ Entropy calculation
- ✅ Label consistency checks
- ✅ Family distribution analysis
- ✅ Quality gate enforcement

### Dataset Splitting
- ✅ Stratified sampling by malware family
- ✅ Class balancing (50/50 malware/goodware)
- ✅ Configurable split ratios (default 70/15/15)
- ✅ Reproducible random seeds
- ✅ Copy or symlink modes
- ✅ Metadata preservation
- ✅ Manifest generation

### Documentation
- ✅ Comprehensive user guide (6000+ words)
- ✅ Quick start guide
- ✅ Script reference
- ✅ Example configurations
- ✅ Troubleshooting guide
- ✅ Best practices
- ✅ Security warnings

## Usage Examples

### Production Dataset (Full)
```bash
# 20K samples, VirusTotal validation, 12-24 hours
python scripts/download_production_dataset.py \
    --output data/production \
    --samples-per-class 10000 \
    --vt-api-key YOUR_VT_API_KEY
```

### Fast Dataset (No VT)
```bash
# 20K samples, no validation, 4-8 hours
python scripts/download_production_dataset.py \
    --output data/production \
    --samples-per-class 10000 \
    --skip-vt-validation
```

### Test Dataset (Quick)
```bash
# 200 samples, 5-10 minutes
./scripts/acquire_production_dataset.sh --test
```

### Resume Interrupted
```bash
python scripts/download_production_dataset.py \
    --output data/production \
    --samples-per-class 10000 \
    --resume
```

### Validate Existing Dataset
```bash
python scripts/validate_dataset.py \
    --dataset data/production \
    --vt-api-key YOUR_KEY \
    --report validation_report.json
```

### Re-split with Different Ratios
```bash
python scripts/create_dataset_splits.py \
    --input data/production \
    --output data/production_v2 \
    --train 0.8 --val 0.1 --test 0.1
```

## Expected Outputs

### Console Output
```
============================================
   Tamandua Production Dataset Pipeline
============================================

Phase 1/5: Malware Acquisition
  Target: 10000 samples across 10 families
  Acquiring emotet samples (target: 1000)...
  ✓ Acquired 1200 emotet samples
  ...

Phase 2/5: Goodware Acquisition
  Target: 10000 clean samples
  Collecting system binaries (target: 7000)...
  ✓ Collected 7500 system binaries
  ...

Phase 3/5: Validation
  Deduplicating samples...
  Removed 50 duplicates
  Validating with VirusTotal...
  ✓ VT validation complete: 9950 validated, 50 rejected

Phase 4/5: Dataset Splitting
  Splitting malware samples (stratified by family)...
  Train: 14000 samples (7000 malware, 7000 goodware)
  Val:   3000 samples (1500 malware, 1500 goodware)
  Test:  3000 samples (1500 malware, 1500 goodware)

Phase 5/5: Manifest Generation
  ✓ Manifest saved to data/production/manifest.json

============================================
           PIPELINE COMPLETE
============================================
Total time: 8.5 hours
Train samples: 14000
Val samples: 3000
Test samples: 3000
```

### Files Created
```
data/production/
├── malware/                    # 10K files, ~15GB
├── goodware/                   # 10K files, ~15GB
├── train/                      # 14K files, ~21GB
├── val/                        # 3K files, ~4.5GB
├── test/                       # 3K files, ~4.5GB
├── manifest.json               # 2-5MB (detailed metadata)
├── split_summary.json          # <1KB (quick reference)
├── progress.json               # <1KB (resume checkpoint)
├── validation_report.json      # 100KB-1MB (validation details)
└── dataset_download.log        # 1-10MB (acquisition log)
```

## Quality Metrics

### Minimum Standards
- Total samples: ≥ 10,000 per class
- Unique samples: ≥ 95%
- Malware families: ≥ 10
- Family balance: No family > 30%
- File types: PE (60%), ELF (30%), Mach-O (10%)
- VT validation: Malware >50%, Goodware <10%

### Validation Criteria
- ✅ PASSED: 0 errors
- ⚠️ WARNINGS: Acceptable, review details
- ❌ FAILED: Errors found, fix required

## Dependencies Added

```requirements.txt
requests>=2.31.0    # HTTP client for APIs
pefile>=2023.2.7    # PE file analysis
```

## Next Steps After Acquisition

1. **Validate Dataset**
   ```bash
   python scripts/validate_dataset.py --dataset data/production
   ```

2. **Review Manifest**
   ```bash
   cat data/production/manifest.json | jq '.statistics'
   ```

3. **Train Model**
   ```bash
   python train.py --data_root_dir data/production --epochs 100
   ```

4. **Evaluate Model**
   ```bash
   python scripts/evaluate_model.py \
       --model models/malware_smell_model.pt \
       --test-dir data/production/test
   ```

## Troubleshooting

See `DATASET_ACQUISITION.md` section "Troubleshooting" for:
- Download failures
- VirusTotal rate limits
- Disk space issues
- Permission errors
- Duplicate detection
- Validation failures

## Support

- Documentation: `docs/DATASET_ACQUISITION.md`
- Quick Start: `docs/DATASET_QUICKSTART.md`
- Script Reference: `scripts/README.md`
- GitHub Issues: https://github.com/treant-lab/tamandua-ml/issues

## License

See LICENSE file in project root.

---

**Last Updated:** 2026-02-20
**Version:** 1.0.0
**Status:** Production Ready ✅
