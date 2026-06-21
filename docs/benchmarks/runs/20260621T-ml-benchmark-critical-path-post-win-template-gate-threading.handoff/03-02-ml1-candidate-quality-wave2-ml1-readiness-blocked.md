# Critical Step 3: wave2_ml1_readiness_blocked

Phase: `02-ml1-candidate-quality`
Category: `dependency`
Target: `wave2_ml1_readiness_blocked`
Impacted lanes: `ML-2`, `ML-3`, `ML-4`, `ML-6`
Pending items: `ml-benchmark-unblock-002`, `ml-benchmark-unblock-003`, `ml-benchmark-unblock-004`, `ml-benchmark-unblock-007`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Clear ML-1 readiness so candidate quality can be measured once, then reused downstream.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/20260604T-ml-wave2-ml1-readiness-probe.json`

## Evidence Status

- `docs/benchmarks/runs/20260604T-ml-wave2-ml1-readiness-probe.json` present=`True` status=`coordination_only` usable_for_goal=`False`

## Resolution Plan

- kind=`wave2_ml1_candidate` command_available=`True` guard=`TAMANDUA_ALLOW_ML_TRAINING` source_items=`ml-benchmark-unblock-002,ml-benchmark-unblock-003,ml-benchmark-unblock-004,ml-benchmark-unblock-007`
  - Run the wave2_ml1_candidate launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `TAMANDUA_ALLOW_ML_TRAINING` is set in the isolated lab. Resolve upstream benchmark blocker `wave2_ml1_readiness_blocked`.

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
