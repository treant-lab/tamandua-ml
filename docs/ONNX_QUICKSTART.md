# ONNX Quick Start Guide

## Overview

Get started with ONNX export for candidate and smoke-test artifacts. This quickstart is for local validation and benchmark preparation; it is not production evidence for `ml-prod-candidate-v1`.

Governance boundary: enabling ONNX in the API or agent is only a local experiment until the candidate has ML-1 training evidence, ML-2 server parity, ML-3 agent ONNX parity, ML-4 service benchmark, ML-5 report, and ML-6 signed rollout decision.

## Prerequisites

```bash
pip install onnx onnxruntime
# OR for GPU support
pip install onnx onnxruntime-gpu
```

## Quick Export

### Step 1: Export Model

```bash
cd apps/tamandua_ml

# Basic export
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell.onnx

# Export with optimization + quantization for validation
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell.onnx \
    --optimize all \
    --quantize int8
```

### Step 2: Verify Export

The script automatically validates the export. Look for:

```
✓ ONNX export successful (2.3s, 88.7 MB)
✓ Validation passed (max_diff: 0.0001)
✓ Model saved to: <candidate-artifacts-dir>/malware_smell.onnx
```

### Step 3: Benchmark Performance

```bash
python scripts/benchmark_inference.py \
    --pytorch-model <candidate-model-dir> \
    --onnx-model <candidate-artifacts-dir>/malware_smell.onnx
```

Illustrative output only. Candidate metrics must come from the governed ML-2/ML-3 benchmark reports:
```
Backend                   Mean (ms)    Throughput (samples/s)
pytorch_cpu               45.2         22.1
onnx_cpu                  18.7         53.5  (2.4x faster)
onnx_cuda                 12.3         81.3  (3.7x faster)
onnx_tensorrt             8.1          123.5 (5.6x faster)
```

### Step 4: Local API Experiment

Enable ONNX inference in `.env` only for local validation:

```bash
TAMANDUA_ML_USE_ONNX=true
TAMANDUA_ML_ONNX_MODEL_PATH=<candidate-artifacts-dir>/malware_smell_int8.onnx
```

Restart the ML service:

```bash
uvicorn src.api.server:app --reload
```

## Python API

### Load ONNX Model

```python
from src.inference.onnx_runtime import ONNXRuntimeEngine

# Load model (auto-selects best provider)
engine = ONNXRuntimeEngine(
    model_path="<candidate-artifacts-dir>/malware_smell.onnx"
)

# Check provider
print(f"Using: {engine.session.get_providers()[0]}")
# Output: TensorrtExecutionProvider (or CUDAExecutionProvider, CPUExecutionProvider)
```

### Single Prediction

```python
import numpy as np

# Prepare input (preprocessed image)
input_data = np.random.randn(1, 3, 64, 64).astype(np.float32)

# Run inference
result = engine.predict(input_data)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Latency: {result['inference_time_ms']:.2f}ms")
```

### Batch Prediction

```python
# Prepare batch
batch_data = np.random.randn(16, 3, 64, 64).astype(np.float32)

# Run batch inference
results = engine.predict_batch(batch_data)

for i, result in enumerate(results):
    print(f"Sample {i}: {result['prediction']} ({result['confidence']:.2%})")
```

### Benchmark

```python
# Run comprehensive benchmark
benchmark_results = engine.benchmark(
    num_iterations=100,
    batch_sizes=[1, 2, 4, 8, 16]
)

# Print results
for batch_size, stats in benchmark_results['results'].items():
    print(f"Batch {stats['batch_size']}: {stats['mean_ms']:.2f}ms, {stats['throughput']:.1f} samples/s")
```

## CLI Tools

### Export Tool

```bash
# Full help
python scripts/export_to_onnx.py --help

# Common options
--model-dir       # PyTorch model directory
--output          # ONNX output path
--optimize        # Graph optimization: none, basic, extended, all
--quantize        # Quantization: none, int8, fp16
--opset           # ONNX opset version (default: 17)
--fallback        # Try multiple export strategies
--no-validation   # Skip accuracy validation
```

### Benchmark Tool

```bash
# Full help
python scripts/benchmark_inference.py --help

# Common options
--pytorch-model   # PyTorch model directory
--onnx-model      # ONNX model path
--batch-sizes     # Comma-separated list (e.g., 1,8,16)
--iterations      # Number of iterations per test
--output          # Save results to JSON
```

## Configuration

### Environment Variables

```bash
# Enable ONNX Runtime
TAMANDUA_ML_USE_ONNX=true

# Candidate model path
TAMANDUA_ML_ONNX_MODEL_PATH=<candidate-artifacts-dir>/malware_smell_int8.onnx

# Provider selection (leave empty for auto-select)
TAMANDUA_ML_ONNX_PROVIDERS=TensorrtExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider

# Optimization
TAMANDUA_ML_ONNX_GRAPH_OPTIMIZATION_LEVEL=all

# Threading
TAMANDUA_ML_INTRA_OP_THREADS=4
TAMANDUA_ML_INTER_OP_THREADS=4

# CPU optimization
OMP_NUM_THREADS=8
```

### API Server

Update `src/api/server.py` to use ONNX (already integrated):

```python
# ONNX engine is automatically loaded if use_onnx=True
# Check status at GET /
```

## Optimization Recipes

### CPU Candidate Validation (Intel)

```bash
# Export with INT8 quantization
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell_int8.onnx \
    --optimize all \
    --quantize int8

# Configure environment
export TAMANDUA_ML_USE_ONNX=true
export TAMANDUA_ML_ONNX_MODEL_PATH=<candidate-artifacts-dir>/malware_smell_int8.onnx
export TAMANDUA_ML_ONNX_PROVIDERS=OpenVINOExecutionProvider,CPUExecutionProvider
export OMP_NUM_THREADS=8
```

**Target**: candidate-specific speedup measured by ML-2/ML-3 benchmarks.

### GPU Candidate Validation (NVIDIA)

```bash
# Export with FP16 quantization
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell_fp16.onnx \
    --optimize all \
    --quantize fp16

# Configure environment
export TAMANDUA_ML_USE_ONNX=true
export TAMANDUA_ML_ONNX_MODEL_PATH=<candidate-artifacts-dir>/malware_smell_fp16.onnx
export TAMANDUA_ML_ONNX_PROVIDERS=TensorrtExecutionProvider,CUDAExecutionProvider
export CUDA_VISIBLE_DEVICES=0
```

**Target**: candidate-specific speedup measured by ML-2/ML-3 benchmarks.

### Edge Deployment (Low Memory)

```bash
# Export with aggressive quantization
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell_edge.onnx \
    --optimize all \
    --quantize int8

# Measure model size and memory usage in ML-3 on the target agent runtime.
```

## Common Issues

### Issue: "Model file not found"

**Solution**: Ensure trained model exists at specified path

```bash
ls -lh models/encoder.pt models/markers.pkl
# If missing, train model first
python train.py
```

### Issue: "Validation failed - large differences"

**Solution**: Quantization may be too aggressive

```bash
# Try FP16 instead of INT8
python scripts/export_to_onnx.py \
    --model-dir models/ \
    --output models/malware_smell_fp16.onnx \
    --quantize fp16
```

### Issue: "CUDA provider not available"

**Solution**: Install ONNX Runtime GPU version

```bash
pip install onnxruntime-gpu
```

### Issue: "No speedup observed"

**Possible Causes**:
1. Using wrong provider (check with `engine.session.get_providers()`)
2. Small batch size on GPU
3. Model not optimized

**Solutions**:
```bash
# 1. Verify provider
python -c "import onnxruntime; print(onnxruntime.get_available_providers())"

# 2. Optimize candidate model
python scripts/export_to_onnx.py --model-dir <candidate-model-dir> --output <candidate-artifacts-dir>/malware_smell.onnx --optimize all

# 3. Benchmark different batch sizes
python scripts/benchmark_inference.py --pytorch-model <candidate-model-dir> --onnx-model <candidate-artifacts-dir>/malware_smell.onnx --batch-sizes 1,8,16,32
```

## Next Steps

1. **Read Full Guide**: [ONNX_EXPORT_GUIDE.md](ONNX_EXPORT_GUIDE.md)
2. **Optimization**: [INFERENCE_OPTIMIZATION.md](INFERENCE_OPTIMIZATION.md)
3. **Governed Promotion**: Generate ML-2, ML-3, ML-4, ML-5, and ML-6 evidence before deployment
4. **Monitor Performance**: Track latency metrics only after promotion

## Quick Reference

| Task | Command |
|------|---------|
| Export model | `python scripts/export_to_onnx.py --model-dir <candidate-model-dir> --output <candidate-artifacts-dir>/malware_smell.onnx` |
| Export + optimize | `python scripts/export_to_onnx.py --model-dir <candidate-model-dir> --output <candidate-artifacts-dir>/malware_smell.onnx --optimize all` |
| Export + quantize | `python scripts/export_to_onnx.py --model-dir <candidate-model-dir> --output <candidate-artifacts-dir>/malware_smell.onnx --quantize int8` |
| Benchmark | `python scripts/benchmark_inference.py --pytorch-model <candidate-model-dir> --onnx-model <candidate-artifacts-dir>/malware_smell.onnx` |
| Check providers | `python -c "import onnxruntime; print(onnxruntime.get_available_providers())"` |

## Illustrative Performance Summary

These numbers are historical examples, not current `ml-prod-candidate-v1` evidence. Use ML-2/ML-3 benchmark reports for candidate claims.

| Configuration | Latency | Speedup | Model Size | Accuracy |
|--------------|---------|---------|------------|----------|
| PyTorch CPU | 45.2ms | 1.0x | 89.2 MB | Baseline |
| ONNX CPU | 18.7ms | 2.4x | 88.7 MB | Example parity |
| ONNX CPU INT8 | 14.2ms | 3.2x | 22.8 MB | Example parity |
| ONNX CUDA | 12.3ms | 3.7x | 88.7 MB | Example parity |
| ONNX TensorRT | 8.1ms | 5.6x | 44.4 MB (FP16) | Example parity |
