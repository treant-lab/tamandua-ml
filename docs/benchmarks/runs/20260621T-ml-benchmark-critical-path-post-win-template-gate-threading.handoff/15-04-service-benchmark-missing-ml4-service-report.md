# Critical Step 15: missing_ml4_service_report

Phase: `04-service-benchmark`
Category: `artifact`
Target: `missing_ml4_service_report`
Impacted lanes: `ML-5`
Pending items: `ml-benchmark-unblock-027`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Produce service benchmark evidence before ML-5 replay.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-ml4-api.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-ml4-api.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`wave2_ml4_service` command_available=`True` guard=`TAMANDUA_ALLOW_ML_SERVICE_BENCH` source_items=`ml-benchmark-unblock-027`
  - Run the wave2_ml4_service launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `TAMANDUA_ALLOW_ML_SERVICE_BENCH` is set in the isolated lab. Produce `ml-prod-candidate-v1-ml4-api.json` from the guarded FastAPI benchmark with a clean http/https base URL origin, API auth, ML-1 candidate evidence, and quality_gate.status=pass.

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml4_service_launcher.ps1
```

Guarded execute requires `TAMANDUA_ALLOW_ML_SERVICE_BENCH`:

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml4_service_launcher.ps1 -Execute
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
