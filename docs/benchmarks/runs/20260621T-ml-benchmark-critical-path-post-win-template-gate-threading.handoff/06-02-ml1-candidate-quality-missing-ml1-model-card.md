# Critical Step 6: missing_ml1_model_card

Phase: `02-ml1-candidate-quality`
Category: `artifact`
Target: `missing_ml1_model_card`
Impacted lanes: `ML-4`, `ML-5`, `ML-6`
Pending items: `ml-benchmark-unblock-018`, `ml-benchmark-unblock-021`, `ml-benchmark-unblock-027`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Generate the ML-1 model card from the governed benchmark, dataset manifest, and candidate model contract.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-model-card.md`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-model-card.md` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`ml1_model_card_builder` command_available=`True` guard=`None` source_items=`ml-benchmark-unblock-018,ml-benchmark-unblock-021,ml-benchmark-unblock-027`
  - Run the ml1_model_card_builder launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `None` is set in the isolated lab. Produce `ml-prod-candidate-v1-model-card.md` from the canonical ML-1 benchmark, dataset manifest, and generated model contract; the card must reference the candidate contract and readiness.

```powershell
python apps\tamandua_ml\scripts\generate_model_card.py --benchmark-report docs\benchmarks\runs\ml-prod-candidate-v1-ml1.json --dataset-manifest docs\benchmarks\runs\ml-prod-candidate-v1-dataset-manifest.json --model-contract docs\benchmarks\runs\ml-prod-candidate-v1-model-contract.json --output docs\benchmarks\runs\ml-prod-candidate-v1-model-card.md
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
