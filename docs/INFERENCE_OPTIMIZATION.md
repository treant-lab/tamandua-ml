# Inference Optimization Guide

## Overview

This guide covers advanced inference optimization techniques for Tamandua's ML service candidates. Use it to prepare ONNX/quantized artifacts for benchmark evidence, not to claim production readiness by itself.

**Target**: candidate-specific latency and parity improvements measured by ML-2 server parity, ML-3 agent ONNX parity, and ML-4 service benchmarks.

Governance boundary: production or agent rollout requires the full `ml-prod-candidate-v1` evidence chain: dataset manifest, ML-1 training, ML-2 parity, ML-3 agent parity, ML-4 benchmark, ML-5 report, and ML-6 signed rollout decision.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    ML Service Architecture                   │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐         ┌──────────────┐                  │
│  │   PyTorch    │         │ ONNX Runtime │                  │
│  │   (Training) │────────▶│ (Inference)  │                  │
│  └──────────────┘         └──────────────┘                  │
│                                  │                            │
│                    ┌─────────────┴─────────────┐            │
│                    │                             │            │
│            ┌───────▼──────┐           ┌────────▼────────┐   │
│            │  CPU Provider │           │  GPU Provider   │   │
│            │  - OpenVINO   │           │  - CUDA         │   │
│            │  - AVX512     │           │  - TensorRT     │   │
│            └───────────────┘           └─────────────────┘   │
│                                                               │
│  ┌───────────────────────────────────────────────────────┐  │
│  │            Optimization Layers                        │  │
│  ├───────────────────────────────────────────────────────┤  │
│  │  • Graph Optimization (Constant Folding, Fusion)     │  │
│  │  • Quantization (INT8, FP16)                         │  │
│  │  • Dynamic Batching                                   │  │
│  │  • Kernel Optimization                                │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

## Optimization Strategies

### 1. Model Export & Graph Optimization

#### Constant Folding

Pre-compute constant operations during export:

```python
from src.optimization.graph_optimizer import ONNXGraphOptimizer

optimizer = ONNXGraphOptimizer()
results = optimizer.optimize(
    model_path="<candidate-artifacts-dir>/malware_smell.onnx",
    output_path="<candidate-artifacts-dir>/malware_smell_optimized.onnx",
    optimization_level="all"  # Apply all optimizations
)
```

**Benefits**:
- Reduces runtime computation
- Smaller model size
- Faster initialization

**Optimizations Applied**:
- Constant folding: Pre-compute constant expressions
- Dead node elimination: Remove unused operations
- Operator fusion: Combine multiple ops (Conv+BN+ReLU → ConvReLU)
- Layout optimization: Optimize tensor memory layout

#### Illustrative Improvements

Actual improvements must be measured for each governed candidate.

| Optimization | Latency Reduction | Model Size Reduction |
|--------------|-------------------|----------------------|
| Basic | 5-10% | 2-5% |
| Extended | 15-25% | 5-10% |
| All | 25-35% | 10-15% |

### 2. Quantization

#### Dynamic INT8 Quantization

Best for CPU inference with minimal setup:

```python
from src.optimization.quantizer import ONNXQuantizer, QuantizationType

quantizer = ONNXQuantizer()
results = quantizer.quantize(
    model_path="<candidate-artifacts-dir>/malware_smell.onnx",
    output_path="<candidate-artifacts-dir>/malware_smell_int8.onnx",
    quantization_type=QuantizationType.DYNAMIC_INT8,
    per_channel=True,  # More accurate
)
```

**Characteristics**:
- Weights quantized at load time
- Activations quantized dynamically at runtime
- No calibration data required
- Size, CPU speedup, and accuracy impact must be measured by candidate benchmark reports

#### Static INT8 Quantization

Best accuracy for INT8, requires calibration:

```python
# Generate calibration data
calibration_data = generate_calibration_samples(num_samples=100)

# Quantize with calibration
results = quantizer.quantize(
    model_path="<candidate-artifacts-dir>/malware_smell.onnx",
    output_path="<candidate-artifacts-dir>/malware_smell_static_int8.onnx",
    quantization_type=QuantizationType.STATIC_INT8,
    calibration_data=calibration_data,
    per_channel=True,
)
```

**Calibration Data Requirements**:
- Representative samples (100-1000)
- Cover distribution of production data
- Include edge cases
- No labels required (inference only)

#### FP16 Quantization

Best for GPU inference:

```python
results = quantizer.quantize(
    model_path="models/malware_smell.onnx",
    output_path="models/malware_smell_fp16.onnx",
    quantization_type=QuantizationType.FP16,
)
```

**Characteristics**:
- ~2x model size reduction
- 1.5-2x inference speedup on GPU
- Negligible accuracy loss (<0.1%)
- Requires GPU with FP16 support (Tensor Cores)

#### Quantization Accuracy

Validate quantized model accuracy:

```python
# Generate test data
test_data = generate_test_samples(num_samples=100)

# Validate
validation_results = quantizer.validate_quantized_model(
    original_model_path="models/malware_smell.onnx",
    quantized_model_path="models/malware_smell_int8.onnx",
    test_data=test_data,
    tolerance=0.01,  # 1% tolerance
)

print(f"Prediction agreement: {validation_results['prediction_agreement']:.2%}")
print(f"Mean relative diff: {validation_results['mean_rel_diff']:.4f}")
```

### 3. Execution Provider Selection

#### Automatic Provider Selection

ONNX Runtime automatically selects the best provider:

```python
from src.inference.onnx_runtime import ONNXRuntimeEngine

# Auto-select best provider
engine = ONNXRuntimeEngine(
    model_path="models/malware_smell.onnx",
    providers=None,  # Auto-select
)

# Check selected provider
print(f"Using provider: {engine.session.get_providers()[0]}")
```

**Selection Priority**:
1. TensorRT (NVIDIA GPUs with TensorRT)
2. CUDA (NVIDIA GPUs)
3. OpenVINO (Intel CPUs)
4. CPU (fallback)

#### Manual Provider Configuration

Explicit provider configuration for production:

```python
# For NVIDIA GPU with TensorRT
engine = ONNXRuntimeEngine(
    model_path="models/malware_smell.onnx",
    providers=[
        "TensorrtExecutionProvider",
        "CUDAExecutionProvider",  # Fallback
        "CPUExecutionProvider",    # Fallback
    ],
    session_options={
        "graph_optimization_level": "ORT_ENABLE_ALL",
        "intra_op_num_threads": 4,
        "inter_op_num_threads": 4,
    }
)
```

#### Provider-Specific Optimizations

**TensorRT** (NVIDIA GPUs):
```python
engine = ONNXRuntimeEngine(
    model_path="models/malware_smell_fp16.onnx",
    providers=[
        ("TensorrtExecutionProvider", {
            "trt_fp16_enable": True,
            "trt_max_workspace_size": 2147483648,  # 2GB
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": "/tmp/trt_cache",
        })
    ]
)
```

**OpenVINO** (Intel CPUs):
```python
engine = ONNXRuntimeEngine(
    model_path="models/malware_smell.onnx",
    providers=[
        ("OpenVINOExecutionProvider", {
            "device_type": "CPU_FP32",
            "num_of_threads": 8,
        })
    ]
)
```

### 4. Dynamic Batching

#### Batch Inference

Process multiple samples together for higher throughput:

```python
# Single sample (latency-optimized)
result = engine.predict(single_input)

# Batch (throughput-optimized)
batch_results = engine.predict_batch(batch_input)
```

**Batch Size Guidelines**:
- CPU: 4-8 samples
- GPU: 16-32 samples
- TensorRT: 32-64 samples

#### Adaptive Batching

Implement adaptive batching in API server:

```python
from collections import deque
import asyncio

class AdaptiveBatcher:
    def __init__(self, max_batch_size=32, max_wait_ms=50):
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.queue = deque()

    async def predict(self, sample):
        # Add to queue
        future = asyncio.Future()
        self.queue.append((sample, future))

        # Trigger batch if full
        if len(self.queue) >= self.max_batch_size:
            await self._process_batch()

        # Wait for result or timeout
        try:
            result = await asyncio.wait_for(
                future,
                timeout=self.max_wait_ms / 1000
            )
            return result
        except asyncio.TimeoutError:
            await self._process_batch()
            return await future

    async def _process_batch(self):
        if not self.queue:
            return

        # Extract batch
        batch = []
        futures = []
        while self.queue and len(batch) < self.max_batch_size:
            sample, future = self.queue.popleft()
            batch.append(sample)
            futures.append(future)

        # Run batch inference
        results = engine.predict_batch(np.array(batch))

        # Return results
        for future, result in zip(futures, results):
            future.set_result(result)
```

### 5. Memory Optimization

#### Input Preprocessing

Optimize preprocessing pipeline:

```python
import numpy as np
from PIL import Image

def preprocess_efficient(binary_data: bytes) -> np.ndarray:
    """Efficient preprocessing with minimal copies."""
    # Convert to image (in-place when possible)
    image = binary_to_image(binary_data, size=64)

    # Stack channels (use view when possible)
    image_3ch = np.stack([image, image, image], axis=0)

    # Convert to float32 (in-place)
    image_3ch = image_3ch.astype(np.float32, copy=False)

    # Normalize (in-place)
    image_3ch /= 255.0

    return image_3ch
```

#### Memory Pooling

Reuse buffers to reduce allocations:

```python
class BufferPool:
    def __init__(self, buffer_size, pool_size=10):
        self.pool = [
            np.empty(buffer_size, dtype=np.float32)
            for _ in range(pool_size)
        ]
        self.available = list(range(pool_size))

    def acquire(self):
        if not self.available:
            # Allocate new buffer if pool exhausted
            return np.empty(self.pool[0].shape, dtype=np.float32)
        idx = self.available.pop()
        return self.pool[idx]

    def release(self, buffer):
        # Find buffer in pool
        for idx, pool_buffer in enumerate(self.pool):
            if buffer is pool_buffer:
                self.available.append(idx)
                return
```

### 6. Multi-Threading & Parallelization

#### Configure Thread Pools

```python
import os

# CPU inference
os.environ["OMP_NUM_THREADS"] = "8"  # Number of CPU cores
os.environ["MKL_NUM_THREADS"] = "8"

# ONNX Runtime session options
engine = ONNXRuntimeEngine(
    model_path="models/malware_smell.onnx",
    session_options={
        "intra_op_num_threads": 4,  # Threads per operator
        "inter_op_num_threads": 4,  # Parallel operators
        "execution_mode": "parallel",
    }
)
```

#### Parallel Request Handling

Use async workers for concurrent inference:

```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

class ParallelInferenceEngine:
    def __init__(self, model_path, num_workers=4):
        self.executor = ThreadPoolExecutor(max_workers=num_workers)
        # Create engine per worker (thread-local)
        self.engines = [
            ONNXRuntimeEngine(model_path)
            for _ in range(num_workers)
        ]
        self.worker_idx = 0

    async def predict(self, input_data):
        # Round-robin worker selection
        engine = self.engines[self.worker_idx % len(self.engines)]
        self.worker_idx += 1

        # Run in executor
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self.executor,
            engine.predict,
            input_data
        )
        return result
```

## Performance Benchmarking

### Comprehensive Benchmark

```bash
python scripts/benchmark_inference.py \
    --pytorch-model models/ \
    --onnx-model models/malware_smell.onnx \
    --batch-sizes 1,2,4,8,16,32 \
    --iterations 100 \
    --output benchmark_results.json
```

### Metrics to Track

**Latency Metrics**:
- Mean latency (avg response time)
- P50, P95, P99 latency (percentiles)
- Min/max latency
- Standard deviation

**Throughput Metrics**:
- Samples per second
- Requests per second
- GPU utilization
- CPU utilization

**Quality Metrics**:
- Prediction agreement (vs baseline)
- Confidence distribution
- False positive/negative rates
- Per-class accuracy

### Production Monitoring

Add metrics to API endpoints:

```python
from prometheus_client import Histogram, Counter

INFERENCE_LATENCY = Histogram(
    "tamandua_inference_latency_seconds",
    "Inference latency in seconds",
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
    labelnames=["backend", "batch_size"]
)

INFERENCE_THROUGHPUT = Counter(
    "tamandua_inference_total",
    "Total number of inferences",
    labelnames=["backend", "result"]
)

@router.post("/predict")
async def predict(request: PredictionRequest):
    with INFERENCE_LATENCY.labels(backend="onnx", batch_size=1).time():
        result = engine.predict(request.binary_content)

    INFERENCE_THROUGHPUT.labels(
        backend="onnx",
        result=result["prediction"]
    ).inc()

    return result
```

## Production Configuration

### API Server Integration

Update `src/api/server.py` to use ONNX Runtime:

```python
from src.inference.onnx_runtime import ONNXRuntimeEngine

# Global engine instance
_onnx_engine: Optional[ONNXRuntimeEngine] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _onnx_engine

    logger.info("Loading ONNX model")

    # Load ONNX model with optimal configuration
    _onnx_engine = ONNXRuntimeEngine(
        model_path=settings.onnx_model_path,
        providers=None,  # Auto-select
        session_options={
            "graph_optimization_level": "ORT_ENABLE_ALL",
            "intra_op_num_threads": settings.intra_op_threads,
            "inter_op_num_threads": settings.inter_op_threads,
        },
        enable_profiling=settings.debug,
    )

    # Warmup
    _onnx_engine.warmup(num_iterations=10)

    logger.info(
        "ONNX model loaded",
        provider=_onnx_engine.session.get_providers()[0]
    )

    yield

    _onnx_engine = None

def get_onnx_engine() -> ONNXRuntimeEngine:
    if _onnx_engine is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return _onnx_engine
```

### Environment Configuration

```bash
# .env for local candidate validation
ONNX_MODEL_PATH=<candidate-artifacts-dir>/malware_smell_int8.onnx
INTRA_OP_THREADS=4
INTER_OP_THREADS=4

# CPU optimization
OMP_NUM_THREADS=8
MKL_NUM_THREADS=8

# GPU configuration (if using CUDA)
CUDA_VISIBLE_DEVICES=0
```

### Docker Configuration Template

Use this only after ML-2/ML-3/ML-4/ML-5/ML-6 evidence accepts the candidate for rollout.

```dockerfile
# Dockerfile.onnx
FROM python:3.11-slim

# Install ONNX Runtime with GPU support
RUN pip install onnxruntime-gpu==1.16.0

# Copy promoted candidate models
COPY <candidate-artifacts-dir>/malware_smell_int8.onnx /models/
COPY <candidate-artifacts-dir>/malware_smell_int8.json /models/

# Copy application
COPY src/ /app/src/
WORKDIR /app

# Run with optimized settings
ENV OMP_NUM_THREADS=8
ENV INTRA_OP_THREADS=4
ENV INTER_OP_THREADS=4

CMD ["uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
```

## Performance Targets

These are targets for candidate evaluation, not measured evidence for the current `ml-prod-candidate-v1`.

### Target Metrics

| Metric | Target | Stretch Goal |
|--------|--------|--------------|
| Latency (P50) | <20ms | <10ms |
| Latency (P95) | <50ms | <25ms |
| Latency (P99) | <100ms | <50ms |
| Throughput | >100 samples/s | >200 samples/s |
| Accuracy | Candidate parity threshold | Candidate stretch threshold |
| Model Size | <50MB | <25MB |

### Optimization Checklist

- [ ] Export model to ONNX with opset 17+
- [ ] Apply graph optimization (level: all)
- [ ] Apply quantization (INT8 or FP16)
- [ ] Validate parity using ML-2/ML-3 thresholds
- [ ] Select optimal execution provider
- [ ] Configure thread pools
- [ ] Implement dynamic batching
- [ ] Add memory pooling
- [ ] Warmup model at startup
- [ ] Monitor latency after governed promotion
- [ ] Set up alerting for performance degradation

## Troubleshooting

### High Latency

**Symptoms**: Inference takes longer than expected

**Diagnosis**:
```python
# Profile inference
import cProfile
cProfile.run('engine.predict(input_data)', 'profile.stats')

# Analyze results
import pstats
p = pstats.Stats('profile.stats')
p.sort_stats('cumulative').print_stats(20)
```

**Common Causes**:
1. Using CPU provider on GPU machine
2. Not using optimal batch size
3. Preprocessing overhead
4. Memory allocations

### Low Throughput

**Symptoms**: Can't handle expected request rate

**Diagnosis**:
```python
# Benchmark throughput
results = engine.benchmark(
    num_iterations=1000,
    batch_sizes=[1, 8, 16, 32]
)
print(f"Max throughput: {max(r['throughput'] for r in results['results'].values())}")
```

**Common Causes**:
1. Single-threaded processing
2. Small batch sizes
3. Synchronous request handling
4. Resource contention

### Accuracy Degradation

**Symptoms**: Quantized model produces different results

**Diagnosis**:
```python
# Validate quantized model
validation_results = quantizer.validate_quantized_model(
    original_model_path="models/malware_smell.onnx",
    quantized_model_path="models/malware_smell_int8.onnx",
    test_data=test_samples,
    tolerance=0.01
)
```

**Solutions**:
1. Use static INT8 with calibration
2. Use FP16 instead of INT8
3. Use per-channel quantization
4. Exclude sensitive layers from quantization

## References

- [ONNX Runtime Performance Tuning](https://onnxruntime.ai/docs/performance/tune-performance.html)
- [Model Optimization Techniques](https://onnxruntime.ai/docs/performance/model-optimizations/)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)
- [OpenVINO Optimization Guide](https://docs.openvino.ai/latest/openvino_docs_optimization_guide_dldt_optimization_guide.html)
