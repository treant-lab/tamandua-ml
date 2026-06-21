# Critical Step 21: missing_ml6_holdout_prediction_outcomes

Phase: `06-cross-time-holdout`
Category: `artifact`
Target: `missing_ml6_holdout_prediction_outcomes`
Impacted lanes: `ML-6`
Pending items: `ml-benchmark-unblock-032`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Produce holdout prediction outcomes before ML-6 benchmark execution.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.template.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-results.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-results.template.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.template.json` present=`True` status=`template_only` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-results.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml6-holdout-results.template.json` present=`True` status=`template_only` usable_for_goal=`False`

## Resolution Plan

- kind=`ml6_outcome_builder` command_available=`True` guard=`None` source_items=`ml-benchmark-unblock-032`
  - Build metadata-only ML-6 holdout prediction outcomes from governed holdout result metadata after the explicit ISO-8601 training cutoff is set. VX/InTheWild remains metadata-only holdout_candidate evidence and raw samples are excluded.

```powershell
python apps\tamandua_ml\scripts\build_ml_replay_holdout_outcomes.py --kind ml6 --input docs\benchmarks\runs\ml-prod-candidate-v1-ml6-holdout-results.json --output docs\benchmarks\runs\ml-prod-candidate-v1-ml6-holdout-prediction-outcomes.json --dataset-id ml-prod-candidate-v1 --training-cutoff $env:TAMANDUA_ML_TRAINING_CUTOFF --model-report-ref docs\benchmarks\runs\ml-prod-candidate-v1-ml1.json
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
