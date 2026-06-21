# Critical Step 8: missing_candidate_onnx_metadata

Phase: `03-onnx-agent-parity`
Category: `artifact`
Target: `missing_candidate_onnx_metadata`
Impacted lanes: `ML-2`, `ML-3`
Pending items: `ml-benchmark-unblock-012`, `ml-benchmark-unblock-016`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Export the candidate ONNX metadata sidecar that binds ML-2/ML-3 parity to the generated model contract.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`wave2_ml1_candidate` command_available=`True` guard=`TAMANDUA_ALLOW_ML_TRAINING` source_items=`ml-benchmark-unblock-012,ml-benchmark-unblock-016`
  - Run the wave2_ml1_candidate launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `TAMANDUA_ALLOW_ML_TRAINING` is set in the isolated lab. Export canonical `ml-prod-candidate-v1-artifacts/malware_smell.json` beside the ONNX model; the sidecar must reference `ml-prod-candidate-v1-model-contract.json`, use malware_smell_onnx, and record input/output/preprocessing contract fields before ML-2/ML-3 parity can run.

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
