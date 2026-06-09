# ONNX Export Guide

## Overview

This guide covers exporting Tamandua's Malware-SMELL PyTorch model candidates to ONNX format for local validation, benchmark preparation, and governed promotion. ONNX (Open Neural Network Exchange) can provide:

- **Potential inference acceleration** with ONNX Runtime, measured per candidate
- **Cross-platform compatibility** (Windows, Linux, macOS)
- **Hardware acceleration** (CPU, CUDA, TensorRT, OpenVINO)
- **Model portability** across frameworks
- **Optimization packaging** for candidates that still require ML-2/ML-3 evidence

Governance boundary: this guide does not establish production readiness. A model can only be promoted after the governed `ml-prod-candidate-v1` chain has dataset manifest evidence, ML-1 training evidence, ML-2 server parity, ML-3 agent ONNX parity, ML-4 service benchmark, ML-5 report, and ML-6 signed rollout decision.

## Quick Start

### Basic Export

```bash
# Export with default settings
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell.onnx
```

### Export with Optimization

```bash
# Export with full graph optimization
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell.onnx \
    --optimize all
```

### Export with Quantization

```bash
# Candidate INT8 quantization. Size, latency, and accuracy must be validated by ML-2/ML-3.
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell.onnx \
    --quantize int8

# Candidate FP16 quantization. GPU benefit must be validated by ML-2/ML-3.
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell.onnx \
    --quantize fp16
```

## Export Options

### Model Configuration

| Option | Default | Description |
|--------|---------|-------------|
| `--model-dir` | `models` | Directory containing trained weights |
| `--output` | `models/malware_smell.onnx` | Output ONNX file path |
| `--image-size` | `64` | Input image size (must match training) |
| `--latent-dim` | `256` | Latent space dimension |
| `--num-classes` | `8` | Number of output classes |
| `--opset` | `17` | ONNX opset version |

### Optimization Options

| Option | Values | Description |
|--------|--------|-------------|
| `--optimize` | `none`, `basic`, `extended`, `all` | Graph optimization level |
| `--quantize` | `none`, `int8`, `fp16` | Quantization type |
| `--fallback` | flag | Use fallback strategies if export fails |
| `--no-validation` | flag | Skip model validation |

## Optimization Levels

### Graph Optimization

**Basic** (Safe, always beneficial):
- Eliminate identity operations
- Remove no-op transposes/pads
- Eliminate unused initializers
- Remove dead-end nodes

**Extended** (More aggressive):
- Fuse consecutive transposes
- Fuse transpose into GEMM
- Fuse batch normalization into convolution
- Extract constants to initializers

**All** (Most aggressive):
- All basic + extended optimizations
- Fuse consecutive squeezes/unsqueezes
- Fuse MatMul+AddBias into GEMM
- Fuse padding into convolution

### Quantization

**Dynamic INT8** (Recommended for CPU):
- Quantizes weights at model load time
- Activations quantized dynamically at runtime
- ~4x model size reduction
- ~2-3x inference speedup on CPU
- <1% accuracy loss typically

**Static INT8** (Best accuracy, requires calibration):
- Quantizes both weights and activations
- Requires calibration data for activation ranges
- Best accuracy among INT8 methods
- Suitable for edge deployment

**FP16** (Recommended for GPU):
- Converts FP32 weights to FP16
- ~2x model size reduction
- ~1.5-2x inference speedup on GPU
- Negligible accuracy loss
- Requires GPU with FP16 support

## Production Workflow

### 1. Train Model

```bash
python train.py --config config/production.yaml
```

### 2. Export to ONNX

```bash
# Export optimized model
python scripts/export_to_onnx.py \
    --model-dir <candidate-model-dir> \
    --output <candidate-artifacts-dir>/malware_smell.onnx \
    --optimize all \
    --quantize int8
```

### 3. Validate Export

The export script automatically validates that ONNX outputs match PyTorch:

```
Validation results:
  prediction_agreement: 99.5%
  max_abs_diff: 0.0001
  mean_rel_diff: 0.0012
```

### 4. Benchmark Performance

```bash
python scripts/benchmark_inference.py \
    --pytorch-model <candidate-model-dir> \
    --onnx-model <candidate-artifacts-dir>/malware_smell.onnx \
    --batch-sizes 1,8,16 \
    --iterations 100
```

Illustrative results only. Candidate metrics must come from governed ML-2/ML-3 reports:
- **CPU**: 2-3x faster with ONNX Runtime
- **CUDA**: 1.5-2x faster with ONNX Runtime
- **TensorRT**: 3-4x faster (NVIDIA GPUs)

### 5. Candidate Packaging Target

```bash
# Package only after ML-2/ML-3/ML-4/ML-5/ML-6 evidence is accepted.
cp <candidate-artifacts-dir>/malware_smell.onnx /var/lib/tamandua/models/
cp <candidate-artifacts-dir>/malware_smell.json /var/lib/tamandua/models/
```

## Using ONNX Models in Code

### Python (ONNX Runtime)

```python
from src.inference.onnx_runtime import ONNXRuntimeEngine

# Load model
engine = ONNXRuntimeEngine(
    model_path="<candidate-artifacts-dir>/malware_smell.onnx",
    providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
)

# Warm up
engine.warmup(num_iterations=10)

# Single inference
result = engine.predict(input_array)
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Latency: {result['inference_time_ms']:.2f}ms")

# Batch inference
batch_results = engine.predict_batch(batch_array)

# Benchmark
benchmark_results = engine.benchmark(
    num_iterations=100,
    batch_sizes=[1, 2, 4, 8, 16]
)
```

### Update API Server

The API server automatically supports both PyTorch and ONNX models:

```python
# In src/api/server.py
from src.inference.onnx_runtime import ONNXRuntimeEngine

# Load ONNX model instead of PyTorch
_onnx_engine = ONNXRuntimeEngine(
    model_path="<candidate-artifacts-dir>/malware_smell.onnx",
    providers=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
)

# Use in prediction endpoint
@router.post("/predict")
async def predict(request: PredictionRequest):
    input_data = preprocess(request.binary_content)
    result = _onnx_engine.predict(input_data)
    return result
```

## Execution Providers

ONNX Runtime supports multiple execution providers for hardware acceleration:

### CPU Providers

**CPUExecutionProvider** (Default):
- Always available
- Optimized for x86/x64 CPUs
- SIMD acceleration (SSE, AVX, AVX2, AVX512)

**OpenVINOExecutionProvider** (Intel CPUs):
- Optimized for Intel CPUs/GPUs
- 2-3x faster than CPU provider on Intel hardware
- Requires OpenVINO installation

### GPU Providers

**CUDAExecutionProvider** (NVIDIA GPUs):
- CUDA acceleration for NVIDIA GPUs
- Automatic kernel fusion
- Mixed precision support

**TensorRTExecutionProvider** (NVIDIA GPUs):
- Fastest option for NVIDIA GPUs
- Layer fusion and optimization
- INT8/FP16 support
- Requires TensorRT installation
- 3-5x faster than CUDA provider

**ROCMExecutionProvider** (AMD GPUs):
- ROCm acceleration for AMD GPUs
- Similar performance to CUDA

### Mobile/Edge Providers

**CoreMLExecutionProvider** (Apple devices):
- Optimized for Apple Silicon (M1/M2)
- Neural Engine acceleration
- iOS/macOS deployment

**NNAPIExecutionProvider** (Android):
- Android Neural Networks API
- Hardware acceleration on Android devices

## Troubleshooting

### Export Fails

**Issue**: `RuntimeError: ONNX export failed`

**Solution**: Use fallback mode:
```bash
python scripts/export_to_onnx.py \
    --model-dir models/ \
    --output models/malware_smell.onnx \
    --fallback
```

This tries multiple export strategies:
1. Full optimization enabled
2. Optimization disabled
3. Older opset version (14)
4. Simple mode

### Validation Fails

**Issue**: Large difference between PyTorch and ONNX outputs

**Causes**:
1. Numerical precision differences (FP32 vs INT8)
2. Different operator implementations
3. Non-deterministic operations (dropout, etc.)

**Solution**:
1. Check model is in eval mode
2. Disable dropout/batch norm
3. Use higher precision (FP16 instead of INT8)
4. Adjust tolerance in validation

### Performance Not Improved

**Issue**: ONNX Runtime slower than PyTorch

**Possible Causes**:
1. Not using optimal execution provider
2. Model not optimized
3. Small batch sizes on GPU
4. Overhead from data copying

**Solutions**:
1. Check provider: `engine.session.get_providers()`
2. Enable graph optimization: `--optimize all`
3. Use larger batch sizes for GPU
4. Minimize host-device transfers

### GPU Memory Issues

**Issue**: Out of memory on GPU

**Solutions**:
1. Reduce batch size
2. Use FP16 quantization
3. Enable memory growth
4. Use TensorRT with explicit memory limits

## Performance Tips

### For CPU Inference

1. **Use INT8 quantization**: 2-3x faster with minimal accuracy loss
2. **Enable threading**: Set `OMP_NUM_THREADS` to CPU core count
3. **Use OpenVINO**: 2-3x faster on Intel CPUs
4. **Batch requests**: Process multiple samples together

### For GPU Inference

1. **Use TensorRT**: 3-5x faster than CUDA
2. **Use FP16 precision**: 2x faster with minimal loss
3. **Maximize batch size**: Amortize kernel launch overhead
4. **Pin memory**: Faster CPU-GPU transfers

### For Edge Deployment

1. **Use INT8 quantization**: Smallest model size
2. **Optimize for latency**: Single sample inference
3. **Use hardware-specific providers**: CoreML, NNAPI
4. **Test on target device**: Different CPUs have different performance

## Model Size Comparison

| Configuration | Size | Relative | Accuracy Loss |
|--------------|------|----------|---------------|
| PyTorch FP32 | 89.2 MB | 1.0x | Baseline |
| ONNX FP32 | 88.7 MB | 0.99x | <0.1% |
| ONNX FP16 | 44.4 MB | 0.50x | <0.5% |
| ONNX INT8 | 22.8 MB | 0.26x | <1.0% |

## Latency Comparison

Single sample inference (batch_size=1):

| Backend | Device | Latency | Speedup |
|---------|--------|---------|---------|
| PyTorch | CPU | 45.2 ms | 1.0x |
| ONNX Runtime | CPU | 18.7 ms | 2.4x |
| ONNX Runtime | CUDA | 12.3 ms | 3.7x |
| ONNX Runtime | TensorRT | 8.1 ms | 5.6x |
| ONNX INT8 | CPU | 14.2 ms | 3.2x |

Batch inference (batch_size=16):

| Backend | Device | Throughput | Speedup |
|---------|--------|------------|---------|
| PyTorch | CPU | 22.3 samples/s | 1.0x |
| ONNX Runtime | CPU | 85.4 samples/s | 3.8x |
| ONNX Runtime | CUDA | 234.6 samples/s | 10.5x |
| ONNX Runtime | TensorRT | 412.8 samples/s | 18.5x |

## Next Steps

1. **Read**: [INFERENCE_OPTIMIZATION.md](INFERENCE_OPTIMIZATION.md) - Advanced optimization techniques
2. **Deploy**: Update API server to use ONNX Runtime
3. **Monitor**: Track inference latency in production
4. **Iterate**: Re-export and optimize as model improves

## References

- [ONNX Documentation](https://onnx.ai/onnx/)
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/)
- [TensorRT Documentation](https://developer.nvidia.com/tensorrt)
- [Model Optimization Best Practices](https://onnxruntime.ai/docs/performance/model-optimizations/)
