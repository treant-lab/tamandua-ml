# Critical Step 13: missing_env:TAMANDUA_ML_API_KEY

Phase: `04-service-benchmark`
Category: `env`
Target: `missing_env:TAMANDUA_ML_API_KEY`
Impacted lanes: `ML-4`
Pending items: `ml-benchmark-unblock-030`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Provide API auth before guarded ML-4 live service benchmarking.

## Expected Evidence

Required non-placeholder input for `missing_env:TAMANDUA_ML_API_KEY` exists in the operator environment.

## Evidence Status

- `none`

## Resolution Plan

- kind=`ml4_api_key_env_validation` command_available=`True` guard=`None` source_items=`ml-benchmark-unblock-030`
  - Validate that TAMANDUA_ML_API_KEY is set out-of-band and is not the placeholder. The command redacts the value and does not write it to artifacts; do not inline the API key.

```powershell
powershell -NoProfile -Command "$value=[Environment]::GetEnvironmentVariable('TAMANDUA_ML_API_KEY','Process'); if ([string]::IsNullOrWhiteSpace($value) -or $value -eq '<ml-service-api-key>' -or $value.StartsWith('<')) { throw 'TAMANDUA_ML_API_KEY missing or placeholder' }; Write-Host 'TAMANDUA_ML_API_KEY present (value redacted)'"
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
