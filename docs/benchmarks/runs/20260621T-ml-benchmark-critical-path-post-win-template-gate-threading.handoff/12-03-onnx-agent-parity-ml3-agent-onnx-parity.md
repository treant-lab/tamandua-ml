# Critical Step 12: ml3_agent_onnx_parity

Phase: `03-onnx-agent-parity`
Category: `other`
Target: `ml3_agent_onnx_parity`
Impacted lanes: `ML-3`
Pending items: `ml-benchmark-unblock-039`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Complete agent-side ONNX parity before platform replay can claim agent-linked ML evidence.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.onnx`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-artifacts/malware_smell.onnx` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json` present=`False` status=`missing` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`wave2_ml2_ml3_parity` command_available=`True` guard=`TAMANDUA_ALLOW_ML_PARITY` source_items=`ml-benchmark-unblock-039`
  - Run the wave2_ml2_ml3_parity launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `TAMANDUA_ALLOW_ML_PARITY` is set in the isolated lab. Resolve upstream benchmark blocker `ml3_agent_onnx_parity`.

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml2_ml3_parity_launcher.ps1
```

Guarded execute requires `TAMANDUA_ALLOW_ML_PARITY`:

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_2_ml2_ml3_parity_launcher.ps1 -Execute
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
