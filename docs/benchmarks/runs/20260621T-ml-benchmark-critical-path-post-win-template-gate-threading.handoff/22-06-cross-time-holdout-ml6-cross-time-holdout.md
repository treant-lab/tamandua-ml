# Critical Step 22: ml6_cross_time_holdout

Phase: `06-cross-time-holdout`
Category: `other`
Target: `ml6_cross_time_holdout`
Impacted lanes: `ML-6`
Pending items: `ml-benchmark-unblock-040`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Complete cross-time holdout before robustness claims.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-predictions.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-predictions.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`wave3_ml6_holdout` command_available=`True` guard=`TAMANDUA_ALLOW_ML_HOLDOUT` source_items=`ml-benchmark-unblock-040`
  - Run the wave3_ml6_holdout launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `TAMANDUA_ALLOW_ML_HOLDOUT` is set in the isolated lab. Resolve upstream benchmark blocker `ml6_cross_time_holdout`.

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_3_ml6_holdout_launcher.ps1
```

Guarded execute requires `TAMANDUA_ALLOW_ML_HOLDOUT`:

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_3_ml6_holdout_launcher.ps1 -Execute
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
