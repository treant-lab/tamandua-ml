# Critical Step 20: missing_env:TAMANDUA_ML_TRAINING_CUTOFF

Phase: `06-cross-time-holdout`
Category: `env`
Target: `missing_env:TAMANDUA_ML_TRAINING_CUTOFF`
Impacted lanes: `ML-6`
Pending items: `ml-benchmark-unblock-031`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Set the training cutoff before ML-6 holdout evaluation.

## Expected Evidence

Required non-placeholder input for `missing_env:TAMANDUA_ML_TRAINING_CUTOFF` exists in the operator environment.

## Evidence Status

- `none`

## Resolution Plan

- kind=`ml6_training_cutoff_env_validation` command_available=`True` guard=`None` source_items=`ml-benchmark-unblock-031`
  - Validate that TAMANDUA_ML_TRAINING_CUTOFF is set out-of-band, non-placeholder, and parseable as an ISO-8601 timestamp before ML-6 holdout.

```powershell
powershell -NoProfile -Command "$value=[Environment]::GetEnvironmentVariable('TAMANDUA_ML_TRAINING_CUTOFF','Process'); if ([string]::IsNullOrWhiteSpace($value) -or $value -eq '<candidate-training-cutoff-iso8601>' -or $value.StartsWith('<')) { throw 'TAMANDUA_ML_TRAINING_CUTOFF missing or placeholder' }; try { [DateTimeOffset]::Parse($value) | Out-Null } catch { throw 'TAMANDUA_ML_TRAINING_CUTOFF must be ISO-8601' }; Write-Host 'TAMANDUA_ML_TRAINING_CUTOFF present and parseable'"
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
