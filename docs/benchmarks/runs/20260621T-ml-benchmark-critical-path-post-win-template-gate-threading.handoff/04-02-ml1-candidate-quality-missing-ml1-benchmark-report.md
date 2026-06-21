# Critical Step 4: missing_ml1_benchmark_report

Phase: `02-ml1-candidate-quality`
Category: `artifact`
Target: `missing_ml1_benchmark_report`
Impacted lanes: `ML-1`, `ML-2`, `ML-3`, `ML-4`, `ML-5`, `ML-6`
Pending items: `ml-benchmark-unblock-011`, `ml-benchmark-unblock-015`, `ml-benchmark-unblock-017`, `ml-benchmark-unblock-020`, `ml-benchmark-unblock-026`, `ml-benchmark-unblock-032`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Produce the governed ML-1 report; it unblocks parity, service, replay, and holdout lanes.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-model-card.md`, `docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-ml1.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-model-card.md` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`wave2_ml1_candidate` command_available=`True` guard=`TAMANDUA_ALLOW_ML_TRAINING` source_items=`ml-benchmark-unblock-011,ml-benchmark-unblock-015,ml-benchmark-unblock-017,ml-benchmark-unblock-020,ml-benchmark-unblock-026`
  - Run the wave2_ml1_candidate launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `TAMANDUA_ALLOW_ML_TRAINING` is set in the isolated lab. Produce `ml-prod-candidate-v1-ml1.json` with lane ML-1, dataset_id `ml-prod-candidate-v1`, canonical manifest ref, malware/goodware sample coverage, and quality_gate.status=pass.

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml1_candidate_launcher.ps1
```

Guarded execute requires `TAMANDUA_ALLOW_ML_TRAINING`:

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml1_candidate_launcher.ps1 -Execute
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
