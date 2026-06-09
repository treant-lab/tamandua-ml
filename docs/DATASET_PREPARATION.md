# Dataset Preparation Guide

Comprehensive guide for acquiring, preparing, and validating malware detection training datasets.

## Table of Contents

- [Overview](#overview)
- [Dataset Requirements](#dataset-requirements)
- [Data Sources](#data-sources)
- [Acquisition Scripts](#acquisition-scripts)
- [Data Preparation](#data-preparation)
- [Quality Validation](#quality-validation)
- [Best Practices](#best-practices)

---

## Overview

Quality training data is critical for effective malware detection. This guide covers:
- Where to get malware and goodware samples
- How to download and organize datasets
- Deduplication and validation
- Creating balanced train/val/test splits

**Goal**: 20,000+ balanced samples (50% malware, 50% goodware) with diverse families.

---

## Dataset Requirements

### Minimum Requirements

| Component | Minimum | Recommended | Notes |
|-----------|---------|-------------|-------|
| **Total Samples** | 1,000 | 20,000+ | More is better |
| **Malware Samples** | 500 | 10,000+ | Diverse families |
| **Goodware Samples** | 500 | 10,000+ | Real binaries |
| **Malware Families** | 5 | 25+ | For stratification |
| **Disk Space** | 10GB | 100GB+ | Raw + processed |
| **Processing Time** | 1 hour | 6-24 hours | Network dependent |

### Quality Criteria

- ✅ **Balanced Classes**: 40-60% malware/goodware ratio
- ✅ **Diverse Families**: No single family >20% of dataset
- ✅ **No Duplicates**: SHA256 deduplication
- ✅ **Verified Goodware**: Digitally signed preferred
- ✅ **File Size Range**: 1KB - 50MB (avoid extremes)
- ✅ **Recent Samples**: Prefer samples from last 5 years

---

## Data Sources

### Malware Sources

#### 1. Malimg Dataset (Recommended)

**Description**: Academic malware visualization dataset
- **Samples**: 9,339
- **Families**: 25
- **Format**: PNG images (need conversion)
- **Cost**: Free
- **Quality**: High (curated by researchers)

**Acquisition**:
```bash
# Via Kaggle API
python scripts/download_malimg.py \
    --output data/malimg \
    --kaggle \
    --prepare-for-training \
    --create-splits

# Manual download
# 1. Go to https://www.kaggle.com/datasets/keerthicheepurupalli/malimg-dataset
# 2. Download ZIP file
# 3. Extract with script:
python scripts/download_malimg.py \
    --input ~/Downloads/malimg.zip \
    --output data/malimg \
    --extract-only \
    --prepare-for-training
```

**Families Included**:
- Trojans: Agent.FYI, Rbot!gen, VB.AT
- Worms: Allaple.A, Allaple.L, Lolyda.AA1/AA2/AA3/AT
- Adware: Adialer.C, Dialplatform.B, Instantaccess
- Downloaders: Dontovo.A, Swizzor.gen!E/I
- Backdoors: Malex.gen!J
- Others: 10+ additional families

#### 2. MalwareBazaar (Recommended)

**Description**: Live malware sample feed from abuse.ch
- **Samples**: Unlimited (100K+)
- **Families**: 500+
- **Format**: Raw binaries in password-protected ZIP
- **Cost**: Free
- **Quality**: Variable (crowdsourced)

**Acquisition**:
```bash
# Download recent samples (last 30 days)
python scripts/acquire_malware_bazaar.py \
    --output data/malware_bazaar \
    --count 5000 \
    --file-type pe

# Download by family
python scripts/acquire_malware_bazaar.py \
    --output data/malware_bazaar \
    --signature Emotet \
    --count 500

# Download by tag
python scripts/acquire_malware_bazaar.py \
    --output data/malware_bazaar \
    --tag ransomware \
    --count 1000
```

**WARNING**: Downloads REAL, ACTIVE malware. Only run in isolated environments.

**Rate Limits**:
- 60 requests/minute
- No authentication required
- Download password: `infected`

#### 3. MaleVis Dataset (Optional)

**Description**: Malware visualization research dataset
- **Samples**: Variable
- **Families**: 20+
- **Format**: Images
- **Cost**: Free (academic access)
- **Quality**: High

**Acquisition**:
```bash
# If you have the archive
python scripts/download_malevis.py \
    --input ~/Downloads/malevis.tar.gz \
    --output data/malevis \
    --prepare-for-training \
    --create-splits

# Or generate synthetic (for dev/testing only)
python scripts/download_malevis.py \
    --output data/malevis \
    --synthetic \
    --count 5000 \
    --prepare-for-training
```

#### 4. VirusShare (Advanced)

**Description**: Massive malware repository
- **Samples**: 50M+
- **Access**: Requires application
- **Format**: Password-protected archives
- **Cost**: Free (researchers/security professionals)
- **Quality**: Very high

**Acquisition**:
```bash
# After receiving access
python scripts/acquire_virusshare.py \
    --output data/virusshare \
    --pack-id 123 \
    --password infected

# Process specific hashes
python scripts/acquire_virusshare.py \
    --output data/virusshare \
    --hash-list malware_hashes.txt
```

**Access**: https://virusshare.com/

#### 5. Hybrid Analysis (Optional)

**Description**: Malware analysis sandbox with sample sharing
- **Samples**: Millions
- **API**: Free tier available
- **Format**: Raw binaries
- **Cost**: Free (limited) / Paid (unlimited)

**Acquisition**:
```bash
python scripts/acquire_hybrid_analysis.py \
    --output data/hybrid_analysis \
    --api-key YOUR_API_KEY \
    --count 1000 \
    --verdict malicious
```

### Goodware Sources

#### 1. System Binaries (Recommended)

**Description**: Collect from local operating system
- **Samples**: 10,000+
- **Platforms**: Windows/Linux/macOS
- **Format**: Executables, DLLs, shared libraries
- **Cost**: Free
- **Quality**: Very high (signed by OS vendors)

**Acquisition**:
```bash
# Collect from current system
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source system \
    --count 10000 \
    --verify-signatures

# Collect from specific directories
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source custom \
    --directories "C:\Windows\System32,C:\Program Files" \
    --count 5000
```

**Sources by Platform**:

**Windows**:
- `C:\Windows\System32` (4,500+ files)
- `C:\Windows\SysWOW64` (2,000+ files)
- `C:\Windows\WinSxS` (10,000+ files)
- `C:\Program Files` (varies)
- `C:\Program Files (x86)` (varies)

**Linux**:
- `/usr/bin` (2,000+ files)
- `/usr/sbin` (1,000+ files)
- `/usr/lib` (5,000+ files)
- `/lib` (1,000+ files)

**macOS**:
- `/usr/bin` (1,000+ files)
- `/usr/sbin` (200+ files)
- `/Applications` (varies)
- `/System/Library` (10,000+ files)

#### 2. Microsoft Office Binaries

**Description**: Office suite components (Windows only)
- **Samples**: 1,500+
- **Format**: EXE, DLL
- **Cost**: Requires Office installation
- **Quality**: Very high (Microsoft signed)

**Acquisition**:
```bash
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source office \
    --count 1500
```

**Locations**:
- `C:\Program Files\Microsoft Office`
- `C:\Program Files (x86)\Microsoft Office`

#### 3. Open Source Software (Optional)

**Description**: Download from package repositories
- **Samples**: Unlimited
- **Platforms**: Cross-platform
- **Format**: Varies
- **Cost**: Free
- **Quality**: Good (some signed)

**Examples**:
- Python packages (PyPI)
- Node.js modules (npm)
- Debian packages (.deb)
- RPM packages (.rpm)

---

## Acquisition Scripts

### Quick Start: All-in-One

```bash
#!/bin/bash
# Download and prepare complete dataset

# 1. Download Malimg (9,339 samples)
python scripts/download_malimg.py \
    --output data/malimg \
    --kaggle \
    --prepare-for-training

# 2. Download from MalwareBazaar (5,000 samples)
python scripts/acquire_malware_bazaar.py \
    --output data/malware_bazaar \
    --count 5000 \
    --file-type pe

# 3. Collect goodware (10,000 samples)
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source system \
    --count 10000 \
    --verify-signatures

# 4. Merge and prepare
python scripts/prepare_datasets.py \
    --malimg data/malimg/processed \
    --malware-bazaar data/malware_bazaar \
    --goodware data/goodware \
    --output data/production \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15

# 5. Validate
python scripts/prepare_datasets.py --validate data/production

echo "Dataset ready at: data/production"
```

### Script Overview

| Script | Purpose | Input | Output |
|--------|---------|-------|--------|
| `download_malimg.py` | Download Malimg dataset | Kaggle API / ZIP | Binary files by family |
| `download_malevis.py` | Download MaleVis / Generate synthetic | Archive / None | Binary files by family |
| `acquire_malware_bazaar.py` | Download from MalwareBazaar API | API query | Raw malware + metadata |
| `acquire_goodware.py` | Collect system binaries | File system | Clean binaries + metadata |
| `prepare_datasets.py` | Merge and create splits | Multiple sources | Train/val/test splits |

---

## Data Preparation

### Step-by-Step Workflow

#### Step 1: Download Raw Data

```bash
# Terminal 1: Malware (WARNING: Real malware)
python scripts/download_malimg.py \
    --output data/malimg \
    --kaggle \
    --prepare-for-training

# Terminal 2: Goodware (Safe)
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source system \
    --count 10000
```

**Expected time**: 30 minutes - 2 hours

#### Step 2: Verify Downloads

```bash
# Check Malimg
ls -lh data/malimg/processed/*/ | head -20
# Should show 25 family directories

# Check goodware
ls -lh data/goodware/ | wc -l
# Should show ~10,000 files

# Check metadata
cat data/malimg/malimg_metadata.json
cat data/goodware/goodware_metadata.json
```

#### Step 3: Merge Datasets

```bash
python scripts/prepare_datasets.py \
    --malimg data/malimg/processed \
    --goodware data/goodware \
    --output data/production \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15

# Monitor progress
# - Deduplication by SHA256
# - Class balancing (50/50 malware/goodware)
# - Stratified family splitting
# - File copying to train/val/test
```

**Expected time**: 10-30 minutes

**Output Structure**:
```
data/production/
├── train/
│   ├── malware/
│   │   └── {sha256}.bin (×9,800)
│   └── goodware/
│       └── {sha256}.bin (×9,800)
├── val/
│   ├── malware/
│   │   └── {sha256}.bin (×2,100)
│   └── goodware/
│       └── {sha256}.bin (×2,100)
├── test/
│   ├── malware/
│   │   └── {sha256}.bin (×2,100)
│   └── goodware/
│       └── {sha256}.bin (×2,100)
├── manifest.json
├── samples.json
└── dataset_summary.json
```

#### Step 4: Validate Prepared Dataset

```bash
python scripts/prepare_datasets.py --validate data/production

# Checks:
# ✓ All splits exist and are non-empty
# ✓ Class balance within acceptable range
# ✓ Minimum sample count met
# ✓ No file corruption
# ✓ Metadata integrity
```

---

## Quality Validation

### Automated Validation

The `prepare_datasets.py --validate` command checks:

1. **Split Completeness**
   ```
   ✓ train/malware: 9,800 samples
   ✓ train/goodware: 9,800 samples
   ✓ val/malware: 2,100 samples
   ✓ val/goodware: 2,100 samples
   ✓ test/malware: 2,100 samples
   ✓ test/goodware: 2,100 samples
   ```

2. **Class Balance**
   ```
   ✓ Malware: 50.0%
   ✓ Goodware: 50.0%
   ✓ Imbalance: 0.0% (acceptable <20%)
   ```

3. **Sample Count**
   ```
   ✓ Total: 28,000 samples (minimum: 1,000)
   ```

4. **Family Distribution**
   ```
   ✓ Families: 25
   ✓ Max family size: 1,591 (11.4%, acceptable <20%)
   ✓ Min family size: 800 (5.7%, acceptable >1%)
   ```

### Manual Validation

#### Check File Integrity

```bash
# Verify all files are readable
find data/production -type f -name "*.bin" -exec file {} \; | head -20

# Check for 0-byte files
find data/production -type f -name "*.bin" -size 0

# Calculate SHA256 hashes
find data/production -type f -name "*.bin" | \
    head -100 | \
    xargs sha256sum > checksums.txt
```

#### Inspect Samples

```bash
# View file hexdump
xxd data/production/train/malware/*.bin | head -100

# Check PE header (Windows executables)
python -c "
import sys
with open(sys.argv[1], 'rb') as f:
    header = f.read(2)
    print('PE file' if header == b'MZ' else 'Not PE')
" data/production/train/malware/*.bin

# File type distribution
for f in data/production/train/malware/*.bin; do
    file $f
done | cut -d: -f2 | sort | uniq -c
```

#### Analyze Family Distribution

```bash
# Count samples per family (from manifest)
python -c "
import json
with open('data/production/manifest.json') as f:
    manifest = json.load(f)
    families = manifest['families']
    for family, data in sorted(families.items(), key=lambda x: x[1]['count'], reverse=True):
        print(f'{family:30s} {data[\"count\"]:5d} ({data[\"percentage\"]:5.2f}%)')
"
```

#### Size Distribution

```bash
# File size statistics
find data/production/train/malware -type f -exec wc -c {} \; | \
    awk '{sum+=$1; sumsq+=$1*$1; count++} END {
        print "Count:", count;
        print "Min:", min;
        print "Max:", max;
        print "Mean:", sum/count;
        print "Median: (run with sort)";
    }'

# Histogram
find data/production -type f -exec wc -c {} \; | \
    awk '{print $1}' | \
    python -c "
import sys
import numpy as np
sizes = [int(line.strip()) for line in sys.stdin]
hist, bins = np.histogram(sizes, bins=[0, 1024, 10240, 102400, 1048576, 10485760, 104857600])
for i, count in enumerate(hist):
    print(f'{bins[i]:>10d} - {bins[i+1]:>10d}: {count:>6d}')
"
```

---

## Best Practices

### 1. Dataset Diversity

✅ **Do**:
- Include samples from multiple sources (Malimg + MalwareBazaar)
- Collect goodware from different platforms (Windows + Linux)
- Ensure diverse malware families (25+)
- Include different file types (PE, ELF, scripts)

❌ **Don't**:
- Rely on single source (overfitting risk)
- Use only synthetic data for production
- Include only one malware family
- Ignore file type diversity

### 2. Class Balance

✅ **Do**:
- Aim for 50/50 malware/goodware split
- Allow ±10% deviation (40-60% range)
- Balance within families (stratified sampling)

❌ **Don't**:
- Create 90/10 imbalanced datasets
- Have one family dominate (>20%)
- Ignore validation set balance

### 3. Data Quality

✅ **Do**:
- Verify file integrity (hash checking)
- Use digitally signed goodware when possible
- Remove duplicates (SHA256 deduplication)
- Validate with VirusTotal (optional)

❌ **Don't**:
- Include corrupted files
- Use unsigned/suspicious goodware
- Keep duplicate samples
- Skip validation steps

### 4. Data Hygiene

✅ **Do**:
- Work in isolated VM/container
- Never execute malware samples
- Use strong passwords on malware archives
- Hash check all downloads

❌ **Don't**:
- Work on production systems
- Double-click malware files
- Leave malware unprotected
- Trust downloads blindly

### 5. Version Control

✅ **Do**:
- Version datasets (v1.0, v1.1, v2.0)
- Keep manifest files with metadata
- Document dataset changes
- Track SHA256 hashes

❌ **Don't**:
- Overwrite previous datasets
- Lose provenance information
- Mix dataset versions
- Delete manifests

### 6. Storage

✅ **Do**:
- Use fast SSD for training
- Keep raw data separate from processed
- Compress archived datasets
- Backup critical datasets

❌ **Don't**:
- Train from slow HDD
- Delete raw data after processing
- Fill up disk space
- Lose datasets without backup

---

## Troubleshooting

### Common Issues

**Issue: Kaggle download fails**
```bash
# Solution: Check credentials
cat ~/.kaggle/kaggle.json
# Should have valid API key

# Regenerate key at: https://www.kaggle.com/account
```

**Issue: Too few goodware samples**
```bash
# Solution: Expand search directories
python scripts/acquire_goodware.py \
    --output data/goodware \
    --source custom \
    --directories "/usr/bin,/usr/lib,/usr/local/bin" \
    --count 10000
```

**Issue: Class imbalance**
```bash
# Solution: Automatically balance during preparation
python scripts/prepare_datasets.py \
    --malimg data/malimg/processed \
    --goodware data/goodware \
    --output data/production
    # Balances to 50/50 automatically
```

**Issue: Duplicate samples**
```bash
# Solution: Deduplication is automatic
# But you can verify:
find data/production -type f -exec sha256sum {} \; | \
    awk '{print $1}' | sort | uniq -d
# Should be empty
```

**Issue: Corrupted downloads**
```bash
# Solution: Re-download specific samples
# Check logs for failed downloads
grep "ERROR\|FAIL" dataset_download.log

# Or validate all files
find data/malware_bazaar -type f -exec file {} \; | grep -i error
```

---

## Next Steps

After preparing your dataset:

1. **Review manifest**:
   ```bash
   cat data/production/manifest.json | jq '.'
   ```

2. **Start training**:
   ```bash
   python scripts/training_pipeline.py \
       --mode full \
       --data_dir data/production \
       --output_dir models/production
   ```

3. **Monitor training**:
   - Watch train/val loss divergence
   - Check family detection rates
   - Evaluate on test set

4. **Iterate if needed**:
   - Add more samples from underrepresented families
   - Expand goodware diversity
   - Collect recent malware samples

---

## References

- [Malimg Dataset Paper](https://www.sciencedirect.com/science/article/pii/S0167404811000422)
- [MalwareBazaar Documentation](https://bazaar.abuse.ch/api/)
- [VirusShare Access](https://virusshare.com/)
- [Kaggle API Documentation](https://www.kaggle.com/docs/api)
