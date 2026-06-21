# Critical Step 5: missing_ml1_model_contract

Phase: `02-ml1-candidate-quality`
Category: `artifact`
Target: `missing_ml1_model_contract`
Impacted lanes: `ML-2`, `ML-3`, `ML-4`, `ML-5`, `ML-6`
Pending items: `ml-benchmark-unblock-015`, `ml-benchmark-unblock-019`, `ml-benchmark-unblock-022`, `ml-benchmark-unblock-025`, `ml-benchmark-unblock-031`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Generate the ML-1 model contract from the governed benchmark, dataset manifest, and ONNX artifact.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json`

## Evidence Status

- `docs/benchmarks/runs/ml-prod-candidate-v1-model-contract.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`ml1_model_contract_builder` command_available=`True` guard=`None` source_items=`ml-benchmark-unblock-015,ml-benchmark-unblock-019,ml-benchmark-unblock-022,ml-benchmark-unblock-025,ml-benchmark-unblock-031`
  - Run the ml1_model_contract_builder launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `None` is set in the isolated lab. Produce `ml-prod-candidate-v1-model-contract.json` from the canonical ML-1 benchmark, dataset manifest, and ONNX artifact; the contract must validate against schemas/ml_model_contract_v1.schema.json.

```powershell
python apps\tamandua_ml\scripts\generate_model_contract.py --benchmark-report docs\benchmarks\runs\ml-prod-candidate-v1-ml1.json --dataset-manifest docs\benchmarks\runs\ml-prod-candidate-v1-dataset-manifest.json --onnx-model docs\benchmarks\runs\ml-prod-candidate-v1-artifacts\malware_smell.onnx --output docs\benchmarks\runs\ml-prod-candidate-v1-model-contract.json
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
