# ML Benchmark Critical Path Handoffs

Report: `20260604T_ml_benchmark_critical_path_handoff_bundle`
Source critical path: `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.json`

This directory is a no-execution coordination bundle. Follow files in numeric order; each one maps a critical-path step to expected evidence and validation-only checks.

## Upstream Work Summary

- `upstream_ready_validation_only`: `1`
- `upstream_blocked`: `5`

## Handoff Files

- `01` phase=`01-wave1-manifest-publication` target=`manifest_publish_receipt_incomplete` lanes=ML-1 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/01-01-wave1-manifest-publication-manifest-publish-receipt-incomplete.md`
- `02` phase=`01-wave1-manifest-publication` target=`missing_canonical_dataset_manifest` lanes=ML-1 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/02-01-wave1-manifest-publication-missing-canonical-dataset-manifest.md`
- `03` phase=`02-ml1-candidate-quality` target=`wave2_ml1_readiness_blocked` lanes=ML-2,ML-3,ML-4,ML-6 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/03-02-ml1-candidate-quality-wave2-ml1-readiness-blocked.md`
- `04` phase=`02-ml1-candidate-quality` target=`missing_ml1_benchmark_report` lanes=ML-1,ML-2,ML-3,ML-4,ML-5,ML-6 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/04-02-ml1-candidate-quality-missing-ml1-benchmark-report.md`
- `05` phase=`02-ml1-candidate-quality` target=`missing_ml1_model_contract` lanes=ML-2,ML-3,ML-4,ML-5,ML-6 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/05-02-ml1-candidate-quality-missing-ml1-model-contract.md`
- `06` phase=`02-ml1-candidate-quality` target=`missing_ml1_model_card` lanes=ML-4,ML-5,ML-6 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/06-02-ml1-candidate-quality-missing-ml1-model-card.md`
- `07` phase=`03-onnx-agent-parity` target=`missing_candidate_onnx_model` lanes=ML-2,ML-3 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/07-03-onnx-agent-parity-missing-candidate-onnx-model.md`
- `08` phase=`03-onnx-agent-parity` target=`missing_candidate_onnx_metadata` lanes=ML-2,ML-3 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/08-03-onnx-agent-parity-missing-candidate-onnx-metadata.md`
- `09` phase=`03-onnx-agent-parity` target=`wave2_ml2_ml3_readiness_blocked` lanes=ML-5 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/09-03-onnx-agent-parity-wave2-ml2-ml3-readiness-blocked.md`
- `10` phase=`03-onnx-agent-parity` target=`missing_ml3_agent_parity_report` lanes=ML-5 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/10-03-onnx-agent-parity-missing-ml3-agent-parity-report.md`
- `11` phase=`03-onnx-agent-parity` target=`ml2_pytorch_onnx_parity` lanes=ML-2 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/11-03-onnx-agent-parity-ml2-pytorch-onnx-parity.md`
- `12` phase=`03-onnx-agent-parity` target=`ml3_agent_onnx_parity` lanes=ML-3 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/12-03-onnx-agent-parity-ml3-agent-onnx-parity.md`
- `13` phase=`04-service-benchmark` target=`missing_env:TAMANDUA_ML_API_KEY` lanes=ML-4 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/13-04-service-benchmark-missing-env-tamandua-ml-api-key.md`
- `14` phase=`04-service-benchmark` target=`wave2_ml4_readiness_blocked` lanes=ML-5 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/14-04-service-benchmark-wave2-ml4-readiness-blocked.md`
- `15` phase=`04-service-benchmark` target=`missing_ml4_service_report` lanes=ML-5 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/15-04-service-benchmark-missing-ml4-service-report.md`
- `16` phase=`04-service-benchmark` target=`ml4_service_benchmark` lanes=ML-4 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/16-04-service-benchmark-ml4-service-benchmark.md`
- `17` phase=`05-platform-replay` target=`missing_ml5_replay_outcomes` lanes=ML-5 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/17-05-platform-replay-missing-ml5-replay-outcomes.md`
- `18` phase=`05-platform-replay` target=`ml5_pipeline_report` lanes=ML-5 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/18-05-platform-replay-ml5-pipeline-report.md`
- `19` phase=`05-platform-replay` target=`ml5_tamandua_replay` lanes=ML-5 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/19-05-platform-replay-ml5-tamandua-replay.md`
- `20` phase=`06-cross-time-holdout` target=`missing_env:TAMANDUA_ML_TRAINING_CUTOFF` lanes=ML-6 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/20-06-cross-time-holdout-missing-env-tamandua-ml-training-cutoff.md`
- `21` phase=`06-cross-time-holdout` target=`missing_ml6_holdout_prediction_outcomes` lanes=ML-6 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/21-06-cross-time-holdout-missing-ml6-holdout-prediction-outcomes.md`
- `22` phase=`06-cross-time-holdout` target=`ml6_cross_time_holdout` lanes=ML-6 resolution_commands=`1` evidence_usable_for_goal=`0` -> `docs/benchmarks/runs/20260621T-ml-benchmark-critical-path-post-win-template-gate-threading.handoff/22-06-cross-time-holdout-ml6-cross-time-holdout.md`
