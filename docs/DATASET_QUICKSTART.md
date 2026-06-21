# Dataset Acquisition Quick Start

Prepare a governed production-candidate dataset in an isolated lab. This
quickstart is retained for script orientation; the current source-aware
production path is the generated Wave 1 handoff under
`docs/benchmarks/runs/20260604T-ml-execution-plan.handoff/`.

Do not run raw malware acquisition inside this Git checkout. Use an external
lab data root such as `D:\treant\tamandua_ml_lab_data`, run validation-only
first, and execute only through
`wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute` with
`$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = '1'` and a real
`$env:VIRUSSHARE_API_KEY`. MalwareBazaar remains historical route evidence
unless a later source decision selects it again.

## Prerequisites

```bash
cd apps/tamandua_ml
pip install -r requirements.txt
pip install requests tqdm pefile
```

## Current Post-403 VirusShare Fallback Path (Recommended)

From the repository root:

```powershell
$env:TAMANDUA_ML_DATA_ROOT = "D:\treant\tamandua_ml_lab_data"
$env:VIRUSSHARE_API_KEY = "<from-lab-secret-store>"
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_virusshare_fallback_readiness_launcher.ps1
```

The command above validates contracts without downloading malware or collecting
goodware. Real acquisition requires `-Execute`, the explicit guard env, and the
VirusShare API key in the isolated lab, after readiness is green and refreshed
authorization selects `launch_package`:

```powershell
$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = "1"
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute
Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue
Remove-Item Env:VIRUSSHARE_API_KEY -ErrorAction SilentlyContinue
```

After the external manifest exists, use the generated post-acquisition refresh
and manifest-publish launchers. ML-1 training remains blocked until the
sanitized `ml-prod-candidate-v1-dataset-manifest.json` exists and validates.

## Legacy Direct Script Path (Do Not Use For Production Claims)

The direct script commands below are useful for understanding script arguments
or isolated experiments. They bypass the current handoff receipts, transcript,
guard-drift checks, and manifest publication chain, so they are not sufficient
for production ML claims.

### Option 1: Full Dataset Script

**Time:** 12-24 hours | **Size:** ~30GB | **Samples:** 20,000

```bash
cd scripts

# 1. Download dataset with VirusTotal validation
python download_production_dataset.py \
    --output /path/to/external/lab/production \
    --samples-per-class 10000 \
    --vt-api-key YOUR_VT_API_KEY

# 2. Validate
python validate_dataset.py \
    --dataset /path/to/external/lab/production \
    --report validation_report.json

# 3. Train
cd ..
python train.py --data_root_dir /path/to/external/lab/production
```

### Option 2: Fast Dataset Script (No VirusTotal)

**Time:** 4-8 hours | **Size:** ~30GB | **Samples:** 20,000

```bash
cd scripts

# 1. Download dataset (skip VirusTotal)
python download_production_dataset.py \
    --output /path/to/external/lab/production \
    --samples-per-class 10000 \
    --skip-vt-validation

# 2. Basic validation
python validate_dataset.py --dataset /path/to/external/lab/production

# 3. Train
cd ..
python train.py --data_root_dir /path/to/external/lab/production
```

### Option 3: Test Dataset (Quick)

**Time:** 5-10 minutes | **Size:** ~500MB | **Samples:** 200

```bash
cd scripts

# 1. Small test dataset
python download_production_dataset.py \
    --output ../data/test \
    --samples-per-class 100 \
    --skip-vt-validation

# 2. Quick train
cd ..
python train.py \
    --data_root_dir data/test \
    --epochs 5 \
    --batch_size 16
```

## Resume Interrupted Download

For production-candidate evidence, resume through the guarded launcher, not a
direct script call:

```powershell
$env:VIRUSSHARE_API_KEY = "<from-lab-secret-store>"
$env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION = "1"
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_virusshare_fallback_acquisition_launcher.ps1 -Execute
Remove-Item Env:TAMANDUA_ALLOW_ML_REAL_ACQUISITION -ErrorAction SilentlyContinue
```

The underlying script still uses `--resume`; the launcher owns that command and
the required transcript/receipt chain. The older MalwareBazaar launcher remains
historical evidence after the 403 response; do not use it as the current
production-candidate acquisition path.

## Check Progress

```bash
# View download log
tail -f dataset_download.log

# Check current counts
ls -1 ../data/production/malware/*.bin | wc -l
ls -1 ../data/production/goodware/*.bin | wc -l

# View manifest
cat ../data/production/manifest.json | jq '.statistics'
```

## Common Issues

### "No space left on device"
```bash
df -h  # Check free space (need 50GB+)
```

### "Rate limit exceeded"
```bash
# Wait 15 minutes or use --skip-vt-validation
```

### Permission errors (Linux/macOS)
```bash
sudo python acquire_goodware.py --output ../data/goodware
```

## Next Steps

See [DATASET_ACQUISITION.md](DATASET_ACQUISITION.md) for detailed documentation.

## Security Warning

Only run in isolated environments! These scripts download real malware.

```bash
# Recommended: Use VM or container
docker run -it --rm \
    -v $(pwd)/data:/data \
    tamandua-ml:latest \
    python scripts/download_production_dataset.py --output /data/production
```
