# Critical Step 1: manifest_publish_receipt_incomplete

Phase: `01-wave1-manifest-publication`
Category: `dependency`
Target: `manifest_publish_receipt_incomplete`
Impacted lanes: `ML-1`
Pending items: `ml-benchmark-unblock-001`, `ml-benchmark-unblock-036`

## Claim Boundary

No-execution critical-path handoff. This file coordinates blocker resolution only and does not run acquisition, publication, training, inference, benchmarks, or live services.

## Source

`docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

## Why Now

Complete Wave 1 acquisition receipt and sanitized manifest publication before any candidate benchmark.

## Expected Evidence

Expected evidence path(s): `docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json`, `docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json`, `docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json`, `docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json`, `docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json`, `docs/benchmarks/runs/20260604T-ml-wave1-operator-go-no-go-summary.json`, `docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json`, `docs/benchmarks/runs/20260604T-ml-wave1-pre-execution-checklist.json`, `docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json`, `docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json`, `docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json`

## Evidence Status

- `docs/benchmarks/runs/20260604T-ml-wave1-acceptance-checklist.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-acquisition-receipt.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-guarded-run-command-packet.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-lab-run-intake.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-manifest-publish-receipt.json` present=`True` status=`blocked_artifact` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-operator-go-no-go-summary.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-operator-handoff-index.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-pre-execution-checklist.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.json` present=`True` status=`coordination_only` usable_for_goal=`False`
- `docs/benchmarks/runs/20260604T-ml-wave1-real-acquisition-transcript.template.json` present=`True` status=`template_only` usable_for_goal=`False`
- `docs/benchmarks/runs/ml-prod-candidate-v1-dataset-manifest.json` present=`False` status=`missing` usable_for_goal=`False`

## Resolution Plan

- kind=`wave1_governed_acquisition` command_available=`True` guard=`TAMANDUA_ALLOW_ML_REAL_ACQUISITION` source_items=`ml-benchmark-unblock-001,ml-benchmark-unblock-036`
  - Run Wave 1 validation-only first. Guarded execute is allowed only in the isolated lab with the real acquisition guard set; post-acquisition refresh and guarded manifest publication remain governed by the Wave 1 operator sequence. Keep TAMANDUA_ALLOW_VX_UNDERGROUND_DOWNLOAD unset; VX/InTheWild remains metadata-only holdout_candidate context and must not enter train/validation/test splits.

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_real_acquisition_launcher.ps1
```

Guarded execute requires `TAMANDUA_ALLOW_ML_REAL_ACQUISITION`:

```powershell
.\docs\benchmarks\runs\20260604T-ml-execution-plan.handoff\wave_1_real_acquisition_launcher.ps1 -Execute
```

## Validation Command

```powershell
python apps\tamandua_ml\scripts\ml_benchmark_lane_rollup.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python apps\tamandua_ml\scripts\ml_benchmark_critical_path.py; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; python tools\detection_validation\validate_ml_contracts.py --ml-benchmark-critical-path docs\benchmarks\runs\20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json --ml-benchmark-lane-rollup docs\benchmarks\runs\20260621T-ml-benchmark-lane-rollup-post-win-template-gate-threading.json
```
SHA-256: `0df2cac59c6e6d5672bad45cdafcb70cdc46754530be4b9557082671af7a7fe6`
