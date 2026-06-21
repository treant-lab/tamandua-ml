# Critical Step 10: missing_ml3_agent_parity_report

Phase: `03-onnx-agent-parity`
Category: `artifact`
Target: `missing_ml3_agent_parity_report`
Impacted lanes: `ML-5`
Pending items: `ml-benchmark-unblock-023`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Produce the canonical production-candidate ML-3 agent parity report before ML-5 can claim platform replay quality; existing synthetic agent-side evidence is context only.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/20260620T-ml3-agent-parity-with-win-template.json`, `docs/benchmarks/runs/20260621T-ml3-agent-parity-with-win-template-local-inference.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json`

## Evidence Status

- `docs/benchmarks/runs/20260620T-ml3-agent-parity-with-win-template.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260621T-ml3-agent-parity-with-win-template-local-inference.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-ml3-agent-parity.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`wave2_ml2_ml3_parity` command_available=`True` guard=`TAMANDUA_ALLOW_ML_PARITY` source_items=`ml-benchmark-unblock-023`
  - Run the wave2_ml2_ml3_parity launcher in validation-only mode first. Guarded execute is allowed only after upstream evidence exists and `TAMANDUA_ALLOW_ML_PARITY` is set in the isolated lab. Produce canonical `ml-prod-candidate-v1-ml3-agent-parity.json`; the report must prove production-candidate fixture consumption, sample_count, verdict agreement, probability delta limits, and Rust agent ONNX parity evidence. `20260621T-ml3-agent-parity-with-win-template-local-inference.json` is useful synthetic agent-side evidence and records the current WIN-TEMPLATE false-positive candidate, but it does not satisfy this candidate artifact gate.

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
