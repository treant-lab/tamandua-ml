# Critical Step 17: missing_ml5_replay_outcomes

Phase: `05-platform-replay`
Category: `artifact`
Target: `missing_ml5_replay_outcomes`
Impacted lanes: `ML-5`
Pending items: `ml-benchmark-unblock-028`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Produce controlled replay outcomes before ML-5 benchmark execution.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.template.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-results.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-results.template.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-outcomes.template.json` present=`True` status=`template_only` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-results.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml5-replay-results.template.json` present=`True` status=`template_only` usable_for_goal=`False`

## Resolution Plan

- kind=`ml5_outcome_builder` command_available=`True` guard=`None` source_items=`ml-benchmark-unblock-028`
  - Build metadata-only ML-5 replay outcomes from governed replay result metadata after ML-3 and ML-4 are green. The builder validates malicious/benign coverage, deterministic_detected/ml_detected verdicts, and raw-sample exclusion before writing the artifact.

```powershell
python apps\tamandua_ml\scripts\build_ml_replay_holdout_outcomes.py --kind ml5 --input docs\benchmarks\runs\ml-prod-candidate-v1-ml5-replay-results.json --output docs\benchmarks\runs\ml-prod-candidate-v1-ml5-replay-outcomes.json --dataset-id ml-prod-candidate-v1 --model-report-ref docs\benchmarks\runs\ml-prod-candidate-v1-ml1.json --ml-service-report-ref docs\benchmarks\runs\ml-prod-candidate-v1-ml4-api.json --agent-parity-report-ref docs\benchmarks\runs\ml-prod-candidate-v1-ml3-agent-parity.json
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
