# Production Dataset Acquisition Guide

Guide for acquiring, validating, and preparing a governed production-candidate
malware detection dataset for Tamandua EDR. The current authoritative execution
path is the generated Wave 1 handoff under
`docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/`; direct script
commands are implementation details unless wrapped by those launchers.

For the end-to-end ML roadmap, benchmark gates, ONNX/agent path, and
vx-underground/InTheWild policy, see
`docs/benchmarks/ML_TRAINING_PIPELINE_ROADMAP.md`.

## Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Quick Start](#quick-start)
4. [Detailed Pipeline](#detailed-pipeline)
5. [Dataset Structure](#dataset-structure)
6. [Validation](#validation)
7. [Troubleshooting](#troubleshooting)
8. [Best Practices](#best-practices)

## Overview

The production-candidate dataset pipeline consists of five phases:

```
Phase 1: Malware Acquisition    → Download from MalwareBazaar (10K samples, 10+ families)
Phase 2: Goodware Acquisition   → Collect from system binaries (10K samples)
Phase 3: Validation             → SHA256, VirusTotal, integrity checks
Phase 4: Stratified Splitting   → 70/15/15 train/val/test split
Phase 5: Manifest Generation    → external raw manifest plus sanitized repo manifest
```

Current production claims require the guarded Wave 1 transcript, acquisition
receipt, manifest publish receipt, acceptance checklist, and canonical
`ml-prod-candidate-v1-dataset-manifest.json`. A direct script run alone is not
enough evidence for ML-1..ML-6.

**Expected Timeline:**
- Without VirusTotal: 4-8 hours
- With VirusTotal: 12-24 hours (due to API rate limits)

**Disk Space Required:**
- Minimum: 30GB
- Recommended: 50GB+ (for future versions)

## Prerequisites

### 1. System Requirements

- **OS**: Windows 10/11, Linux, or macOS
- **Python**: 3.11+
- **RAM**: 8GB minimum, 16GB recommended
- **Disk**: 50GB+ free space
- **Network**: Stable internet connection

### 2. Python Dependencies

```bash
cd apps/tamandua_ml
pip install -r requirements.txt

# Additional dependencies for dataset acquisition
pip install requests tqdm pefile
```

### 3. API Keys

- **MalwareBazaar Auth-Key**: Historical governed route credential after the
  latest metadata probe returned HTTP 403
  - Set as `TAMANDUA_MALWAREBAZAAR_AUTH_KEY` only for legacy MalwareBazaar
    debugging or if a future source-decision artifact selects MalwareBazaar
    again
  - Do not pass it on the command line in governed runs
- **VirusShare API Key**: Current post-403 fallback credential
  - Set as `VIRUSSHARE_API_KEY` in the isolated lab shell
  - Do not pass it on the command line in governed runs
  - Placeholder or missing values block readiness and authorization
- **VirusTotal API Key**: For validation
  - Sign up: https://www.virustotal.com/gui/join-us
  - Free tier: 4 requests/minute, 500/day
  - Get key: https://www.virustotal.com/gui/user/YOUR_USERNAME/apikey

### 4. Security Setup

**CRITICAL**: Only run dataset acquisition in isolated environments!

- Use a dedicated VM or sandbox
- Disconnect from production networks
- Enable antivirus exclusions for dataset directories
- Use a separate disk partition if possible

```bash
# Recommended: use an external malware-lab data root outside the Git checkout
mkdir -p /mnt/isolated/tamandua_ml_lab
cd /mnt/isolated/tamandua_ml_lab
```

## Quick Start

The commands in this section are legacy direct-script examples. For the current
production-candidate path, run the generated Wave 1 launcher from the repository
root and keep `$TAMANDUA_ML_DATA_ROOT` outside Git. If a later example still
uses `../data/production` or `data/production`, treat it as a historical
placeholder and replace it with an external isolated lab path; do not commit raw
sample trees or manifests containing raw storage refs.

Current post-403 guarded route:

```powershell
$env:TAMANDUA_ML_DATA_ROOT = "D:\treant\tamandua_ml_lab_data"
$env:VIRUSSHARE_API_KEY = "<from-lab-secret-store>"
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_virusshare_fallback_readiness_launcher.ps1

$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = "1"
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute
Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue
Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue
```

### Option 1: Full Automated Pipeline

```bash
cd apps/tamandua_ml/scripts
export TAMANDUA_MALWAREBAZAAR_AUTH_KEY=<from-lab-secret-store>

# Download 10K samples per class with VirusTotal validation
python download_production_dataset.py \
    --output /mnt/isolated/tamandua_ml_lab/production \
    --samples-per-class 10000 \
    --vt-api-key YOUR_VT_API_KEY

# This will take 12-24 hours
```

### Option 2: Fast Pipeline (No VirusTotal)

```bash
cd apps/tamandua_ml/scripts
export TAMANDUA_MALWAREBAZAAR_AUTH_KEY=<from-lab-secret-store>

# Download without VirusTotal (much faster)
python download_production_dataset.py \
    --output /mnt/isolated/tamandua_ml_lab/production \
    --samples-per-class 10000 \
    --skip-vt-validation

# This will take 4-8 hours
```

### Option 3: Small Test Dataset

```bash
# Create a small dataset for testing (5 minutes)
python download_production_dataset.py \
    --output ../data/test_dataset \
    --samples-per-class 100 \
    --skip-vt-validation
```

## Detailed Pipeline

### Phase 1: Malware Acquisition

Downloads malware samples from MalwareBazaar API targeting diverse families.

**Target Families:**
- emotet
- cobalt_strike
- ransomware
- trojan
- backdoor
- miner
- loader
- stealer
- downloader
- botnet

**Configuration:**
```bash
# Acquire specific family
python acquire_malware_bazaar.py \
    --output ../data/malware \
    --signature emotet \
    --count 1000

# Acquire by tag
python acquire_malware_bazaar.py \
    --output ../data/malware \
    --tag ransomware \
    --count 1000

# Acquire by file type
python acquire_malware_bazaar.py \
    --output ../data/malware \
    --file-type pe \
    --count 5000
```

**Rate Limits:**
- MalwareBazaar: 60 requests/minute
- Automatic retry on failures
- Progress is saved (can resume)

**Output Structure:**
```
data/malware/
├── <sha256>.bin              # Binary samples
└── metadata/
    └── <sha256>.json         # Per-sample metadata
```

### Phase 2: Goodware Acquisition

Collects clean samples from trusted sources.

**Sources:**
- System binaries (70%): C:\Windows\System32, /usr/bin, etc.
- Office binaries (20%): Microsoft Office suite
- Developer tools (10%): Git, Python, Node.js, etc.

**Configuration:**
```bash
# Collect system binaries
python acquire_goodware.py \
    --output ../data/goodware \
    --source system \
    --count 7000

# Collect Office binaries (Windows only)
python acquire_goodware.py \
    --output ../data/goodware \
    --source office \
    --count 2000

# Collect from custom directory
python acquire_goodware.py \
    --output ../data/goodware \
    --source custom \
    --directory /opt/apps \
    --count 1000

# With signature verification (slower but more trusted)
python acquire_goodware.py \
    --output ../data/goodware \
    --source system \
    --verify-signatures \
    --count 5000
```

**Filters Applied:**
- File size: 1KB - 50MB
- File types: PE, ELF, Mach-O only
- Signature verification (optional)
- Deduplication by SHA256

**Output Structure:**
```
data/goodware/
├── <sha256>.bin              # Binary samples
└── metadata/
    └── <sha256>.json         # Per-sample metadata
```

### Phase 3: Validation

Validates dataset quality and removes problematic samples.

**Validation Checks:**
1. SHA256 integrity verification
2. File type validation (PE/ELF/Mach-O)
3. Duplicate detection
4. Size distribution analysis
5. VirusTotal consensus (optional)
6. Label consistency

```bash
# Basic validation
python validate_dataset.py \
    --dataset ../data/production

# With VirusTotal validation
python validate_dataset.py \
    --dataset ../data/production \
    --vt-api-key YOUR_VT_API_KEY

# Generate detailed report
python validate_dataset.py \
    --dataset ../data/production \
    --report validation_report.json

# Auto-fix issues
python validate_dataset.py \
    --dataset ../data/production \
    --auto-fix
```

**VirusTotal Validation Rules:**
- Malware: Detection rate > 50%
- Goodware: Detection rate < 10%
- Unknown files: Included with warning

**Validation Report:**
```json
{
  "passed": true,
  "total_samples": 20000,
  "unique_samples": 19950,
  "duplicates": 50,
  "issue_summary": {
    "errors": 0,
    "warnings": 12,
    "info": 5
  },
  "statistics": {
    "file_types": {
      "pe": 15000,
      "elf": 4000,
      "macho": 1000
    },
    "size_stats": {
      "min": 1024,
      "max": 52428800,
      "mean": 2458624,
      "median": 1048576
    }
  }
}
```

### Phase 4: Stratified Splitting

Creates train/val/test splits with stratification by malware family.

**Split Strategy:**
- **Malware**: Stratified by family (ensures balanced family distribution)
- **Goodware**: Random sampling
- **Class Balance**: 50/50 malware/goodware in each split
- **Reproducible**: Fixed random seed (42)

```bash
# Standard 70/15/15 split
python create_dataset_splits.py \
    --input ../data/raw \
    --output ../data/production

# Custom split ratios
python create_dataset_splits.py \
    --input ../data/raw \
    --output ../data/production \
    --train 0.8 --val 0.1 --test 0.1

# Different random seed
python create_dataset_splits.py \
    --input ../data/raw \
    --output ../data/production \
    --seed 123

# Use symlinks (faster, saves space)
python create_dataset_splits.py \
    --input ../data/raw \
    --output ../data/production \
    --symlink
```

**Output Structure:**
```
data/production/
├── train/
│   └── <sha256>.bin          # 14,000 samples (7K malware, 7K goodware)
├── val/
│   └── <sha256>.bin          # 3,000 samples (1.5K malware, 1.5K goodware)
├── test/
│   └── <sha256>.bin          # 3,000 samples (1.5K malware, 1.5K goodware)
├── manifest.json             # Complete dataset metadata
└── split_summary.json        # Quick reference
```

### Phase 5: Manifest Generation

Creates comprehensive JSON manifest for dataset tracking.

**Manifest Contents:**
- Dataset version and metadata
- Sample counts and distributions
- SHA256 hashes and labels
- Family/source information
- VirusTotal detection rates
- Split configuration

**Example Manifest:**
```json
{
  "version": "1.0.0",
  "created_at": "2026-02-20T10:30:00Z",
  "dataset_name": "Tamandua Production Dataset",
  "description": "Production malware detection training dataset",
  "statistics": {
    "total_samples": 20000,
    "train_samples": 14000,
    "val_samples": 3000,
    "test_samples": 3000,
    "malware_families": {
      "emotet": 1200,
      "cobalt_strike": 1100,
      "ransomware": 1500,
      "trojan": 2000,
      "backdoor": 1000,
      "miner": 800,
      "loader": 700,
      "stealer": 900,
      "downloader": 600,
      "botnet": 200
    }
  },
  "splits": {
    "train": [
      {
        "sha256": "a1b2c3...",
        "label": "malware",
        "family": "emotet",
        "file_type": "pe",
        "file_size": 245632,
        "detection_rate": 0.87
      },
      ...
    ]
  }
}
```

## Dataset Structure

### Final Directory Layout

```
data/production/
├── malware/                   # Raw malware samples
│   ├── <sha256>.bin
│   └── metadata/
│       └── <sha256>.json
│
├── goodware/                  # Raw goodware samples
│   ├── <sha256>.bin
│   └── metadata/
│       └── <sha256>.json
│
├── train/                     # Training set (70%)
│   └── <sha256>.bin
│
├── val/                       # Validation set (15%)
│   └── <sha256>.bin
│
├── test/                      # Test set (15%)
│   └── <sha256>.bin
│
├── manifest.json              # Complete dataset manifest
├── split_summary.json         # Quick reference summary
├── progress.json              # Download progress (for resume)
└── dataset_download.log       # Acquisition log
```

### Metadata Schema

**Malware Sample Metadata:**
```json
{
  "sha256": "a1b2c3d4...",
  "sha1": "e5f6g7h8...",
  "md5": "i9j0k1l2...",
  "filename": "invoice.exe",
  "file_type": "pe",
  "file_size": 245632,
  "signature": "emotet",
  "tags": ["trojan", "downloader"],
  "first_seen": "2026-01-15T08:30:00Z",
  "intelligence": {
    "campaigns": ["TA542"],
    "ttps": ["T1055", "T1071"]
  },
  "download_time": "2026-02-20T10:00:00Z",
  "detection_rate": 0.87
}
```

**Goodware Sample Metadata:**
```json
{
  "sha256": "m3n4o5p6...",
  "sha1": "q7r8s9t0...",
  "md5": "u1v2w3x4...",
  "file_size": 524288,
  "file_type": "pe",
  "original_path": "C:\\Windows\\System32\\notepad.exe",
  "original_name": "notepad.exe",
  "is_signed": true,
  "signer": "Microsoft Corporation",
  "platform": "Windows",
  "architecture": "x64",
  "collection_time": "2026-02-20T11:00:00Z",
  "label": "goodware"
}
```

## Validation

### Quality Metrics

**Minimum Quality Standards:**
- Total samples: >= 10,000 per class
- Unique samples: >= 95% (max 5% duplicates)
- Malware families: >= 10 distinct families
- Family balance: No family > 30% of malware samples
- File type support: PE (60%), ELF (30%), Mach-O (10%)
- VirusTotal validation (if enabled):
  - Malware detection rate: > 50%
  - Goodware detection rate: < 10%

### Running Validation

```bash
# Full validation suite
python validate_dataset.py \
    --dataset ../data/production \
    --vt-api-key YOUR_VT_API_KEY \
    --report validation_report.json

# Check validation results
cat validation_report.json | jq '.issue_summary'
# {
#   "errors": 0,
#   "warnings": 5,
#   "info": 3
# }
```

### Interpreting Results

**PASSED**: No errors, warnings are acceptable
- Safe to proceed with training
- Review warnings for potential issues

**FAILED**: Errors found
- Review error details in report
- Fix issues manually or use --auto-fix
- Re-run validation

**Common Warnings:**
- "Low VT detection rate for malware": Sample may be new/unknown
- "Class imbalance detected": Adjust balancing in split script
- "Family dominance": Single family > 30% of samples

## Troubleshooting

### Common Issues

#### 1. Download Failures

**Symptom:** MalwareBazaar downloads fail with HTTP errors

**Solutions:**
```bash
# Check network connectivity
curl https://mb-api.abuse.ch/api/v1/

# Reduce workers (slower but more reliable)
python download_production_dataset.py --workers 2

# Resume interrupted download
python download_production_dataset.py --resume
```

#### 2. VirusTotal Rate Limits

**Symptom:** "API rate limit exceeded"

**Solutions:**
```bash
# Use --skip-vt-validation for initial download
python download_production_dataset.py --skip-vt-validation

# Validate separately later
python validate_dataset.py --vt-api-key YOUR_KEY

# Upgrade to VirusTotal premium (1000 req/min)
```

#### 3. Disk Space Issues

**Symptom:** "No space left on device"

**Solutions:**
```bash
# Check available space
df -h

# Use symlinks instead of copies
python create_dataset_splits.py --symlink

# Clean up old datasets
rm -rf data/old_dataset
```

#### 4. Goodware Collection Fails (Linux/macOS)

**Symptom:** "Permission denied" errors

**Solutions:**
```bash
# Run with sudo for system directories
sudo python acquire_goodware.py --output data/goodware

# Or collect from user directories only
python acquire_goodware.py \
    --source custom \
    --directory ~/Applications
```

#### 5. Duplicate Detection

**Symptom:** High duplicate count in validation

**Solutions:**
```bash
# Validation will automatically skip duplicates
# Check manifest for duplicate details
cat validation_report.json | jq '.issues[] | select(.category=="integrity")'

# Remove duplicates manually
python -c "
import json
from pathlib import Path

manifest = json.load(open('data/production/manifest.json'))
seen = set()
for split in manifest['splits'].values():
    unique = []
    for sample in split:
        if sample['sha256'] not in seen:
            seen.add(sample['sha256'])
            unique.append(sample)
    split[:] = unique
json.dump(manifest, open('data/production/manifest_dedup.json', 'w'), indent=2)
"
```

## Best Practices

### 1. Dataset Versioning

Always version your datasets for reproducibility:

```bash
# Version format: v{major}.{minor}.{patch}
mkdir -p data/production_v1.0.0

python download_production_dataset.py \
    --output data/production_v1.0.0

# Tag in git
git add data/production_v1.0.0/manifest.json
git commit -m "feat: Production dataset v1.0.0"
git tag dataset-v1.0.0
```

### 2. Progressive Acquisition

For large datasets, acquire progressively:

```bash
# Week 1: 2K samples per class
python download_production_dataset.py \
    --output data/production \
    --samples-per-class 2000

# Week 2: Add 3K more samples
python download_production_dataset.py \
    --output data/production \
    --samples-per-class 5000 \
    --resume

# Week 3: Final 5K samples
python download_production_dataset.py \
    --output data/production \
    --samples-per-class 10000 \
    --resume
```

### 3. Backup Strategy

**Before training:**
```bash
# Create backup
tar -czf production_dataset_backup.tar.gz data/production/

# Upload to cloud storage
aws s3 cp production_dataset_backup.tar.gz s3://tamandua-datasets/
```

### 4. Family Diversity

Ensure diverse malware family representation:

```bash
# Check family distribution
cat data/production/manifest.json | \
    jq '.statistics.malware_families'

# If imbalanced, acquire more samples for underrepresented families
python acquire_malware_bazaar.py \
    --signature loader \
    --count 500 \
    --output data/production/malware
```

### 5. Continuous Updates

Plan for dataset refreshes:

```bash
# Every 3 months: plan a governed refresh
# - New malware families emerge
# - Existing families evolve
# - System binaries update
#
# Production-candidate refreshes must use the generated Wave 1 launcher and
# guards so transcript/receipt/manifest evidence is created. Direct cron jobs
# against download_production_dataset.py are suitable only for isolated dry-run
# or lab-debug experiments, not production ML claims.
```

### 6. Documentation

Document dataset provenance:

```markdown
# data/production/README.md

## Dataset: Tamandua Production v1.0.0

**Created:** 2026-02-20
**Samples:** 20,000 (10K malware, 10K goodware)
**Families:** 10
**VirusTotal:** Validated

### Sources
- Malware: MalwareBazaar API
- Goodware: Windows 10/11 System32, Office 2021

### Known Issues
- Family 'emotet' slightly overrepresented (12%)
- 50 samples failed VT validation (low detection)

### Training Results
- Best epoch: 15
- Validation accuracy: 94.2%
- Test accuracy: 93.8%
```

## Next Steps

After acquiring the dataset:

1. **Validate:**
   ```bash
   python validate_dataset.py --dataset data/production
   ```

2. **Review manifest:**
   ```bash
   cat data/production/manifest.json | jq '.statistics'
   ```

3. **Train model:**
   ```bash
   python train.py --data_root_dir data/production
   ```

4. **Evaluate:**
   ```bash
   python scripts/evaluate_model.py \
       --model models/malware_smell_model.pt \
       --test-dir data/production/test
   ```

## References

- MalwareBazaar API: https://bazaar.abuse.ch/api/
- VirusTotal API: https://developers.virustotal.com/reference
- Malware-SMELL Paper: https://arxiv.org/abs/1810.08280
- Dataset Best Practices: https://www.microsoft.com/en-us/research/publication/datasheets-for-datasets/

## Support

For issues or questions:
- GitHub Issues: https://github.com/treant-lab/tamandua-ml/issues
- Documentation: https://tamandua-docs.readthedocs.io
- Slack: #tamandua-ml
