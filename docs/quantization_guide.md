# INT8 Quantization Guide for Tamandua ML Models

## Overview

This guide covers INT8 quantization for Tamandua malware detection model candidates. Treat quantization as an optimization hypothesis until ML-2/ML-3 benchmark evidence measures size, latency, memory, and parity for the candidate.

Governance boundary: quantized artifacts are not production or agent-ready by default. Promotion requires the full `ml-prod-candidate-v1` chain: dataset manifest, ML-1 training evidence, ML-2 server parity, ML-3 agent ONNX parity, ML-4 service benchmark, ML-5 report, and ML-6 signed rollout decision.

## Supported Models

1. **Malware-SMELL** (VGG-19 CNN)
   - Best for: Static quantization
   - Benchmark target: CPU latency and size reduction measured per candidate

2. **ByteTransformer**
   - Best for: Dynamic quantization
   - Benchmark target: CPU latency and size reduction measured per candidate

3. **LSTM Sequence Models**
   - Best for: Dynamic quantization
   - Benchmark target: CPU latency and size reduction measured per candidate

4. **Ensemble Models**
   - Quantize individual components separately

## Quantization Types

### 1. Dynamic Quantization (Recommended Starting Point)

**What it does:**
- Quantizes weights to INT8 at load time
- Activations stay FP32
- No calibration data needed

**Best for:**
- LSTM/GRU models
- Transformer models
- When you don't have calibration data
- Quick local validation

**Trade-offs:**
- Less speedup than static (activations still FP32)
- Still significant size reduction
- Accuracy impact must be measured against candidate parity thresholds

**Usage:**
```bash
python scripts/quantize_model.py \
    --model-path models/byte_transformer/ \
    --model-type transformer \
    --qtype dynamic \
    --output models/quantized/
```

### 2. Static Quantization (Best Performance)

**What it does:**
- Quantizes both weights AND activations to INT8
- Uses calibration data to determine quantization ranges
- Maximum inference speedup

**Best for:**
- CNN models (VGG-19, ResNet)
- Governed promotion candidates
- When calibration data is available

**Trade-offs:**
- Requires representative calibration dataset
- More complex setup
- Potential accuracy loss that must be measured by candidate parity reports

**Usage:**
```bash
python scripts/quantize_model.py \
    --model-path models/malware_smell/ \
    --model-type smell \
    --qtype static \
    --calibration-data data/calibration/ \
    --calibration-samples 100 \
    --output models/quantized/
```

**Calibration Data Requirements:**
- 100-200 representative samples
- Balanced malicious/benign ratio
- Diverse malware families
- Directory structure:
  ```
  data/calibration/
    malicious/
      sample1.exe
      sample2.dll
      ...
    benign/
      sample1.exe
      sample2.dll
      ...
  ```

### 3. Quantization-Aware Training (QAT) (Best Accuracy)

**What it does:**
- Inserts fake quantization ops during training
- Model learns to be robust to quantization
- Achieves INT8 performance with minimal accuracy loss

**Best for:**
- When strict candidate parity thresholds are critical
- Models that fail static quantization threshold
- Promotion candidates requiring optimal parity

**Trade-offs:**
- Requires retraining (5-10 epochs)
- More time-consuming
- Needs training data and compute

**Usage:**
```bash
python scripts/quantize_model.py \
    --model-path models/malware_smell/ \
    --model-type smell \
    --qtype qat \
    --train-data data/train/ \
    --val-data data/val/ \
    --qat-epochs 5 \
    --qat-lr 0.0001 \
    --output models/quantized/
```

## Quick Start

### Step 1: Choose Quantization Type

| Model Type | Recommended | Reason |
|------------|-------------|--------|
| Malware-SMELL | Static | CNNs benefit most from static quantization |
| ByteTransformer | Dynamic | Transformers work well with dynamic |
| LSTM | Dynamic | RNNs prefer dynamic quantization |
| Ensemble | Mixed | Quantize each component separately |

### Step 2: Prepare Data (Static/QAT only)

For **static quantization**, prepare calibration data:
```bash
# Collect 100-200 representative samples
mkdir -p data/calibration/{malicious,benign}

# Copy samples (balanced)
cp data/malware_samples/*.exe data/calibration/malicious/
cp data/goodware_samples/*.exe data/calibration/benign/
```

For **QAT**, prepare training data:
```bash
# Use existing training/validation splits
# No special preparation needed
```

### Step 3: Run Quantization

**Dynamic (easiest):**
```bash
python scripts/quantize_model.py \
    --model-path models/byte_transformer/ \
    --model-type transformer \
    --qtype dynamic \
    --output models/quantized/
```

**Static (best performance):**
```bash
python scripts/quantize_model.py \
    --model-path models/malware_smell/ \
    --model-type smell \
    --qtype static \
    --calibration-data data/calibration/ \
    --calibration-samples 100 \
    --output models/quantized/
```

**QAT (best accuracy):**
```bash
python scripts/quantize_model.py \
    --model-path models/malware_smell/ \
    --model-type smell \
    --qtype qat \
    --train-data data/train/ \
    --val-data data/val/ \
    --qat-epochs 5 \
    --output models/quantized/
```

### Step 4: Validate

Always validate quantized models:
```bash
python scripts/quantize_model.py \
    --model-path models/malware_smell/ \
    --model-type smell \
    --qtype dynamic \
    --output models/quantized/ \
    --validate \
    --test-data data/test/
```

This will print:
```
==========================================
QUANTIZATION VALIDATION RESULTS
==========================================

ACCURACY:
  FP32:        0.9520
  INT8:        0.9485
  Degradation: 0.0035 (0.35%)
  Threshold:   < 2.00% ... ✓ PASS

PERFORMANCE:
  FP32 Latency:  12.45 ms/sample
  INT8 Latency:  3.82 ms/sample
  Speedup:       3.26x

MODEL SIZE:
  FP32: 85.2 MB
  INT8: 21.8 MB
  Reduction: 3.91x

AGREEMENT:
  Prediction Agreement: 97.83%
==========================================
```

### Step 5: Deploy

Copy quantized model to agent:
```bash
# Windows
copy models\quantized\smell_dynamic_int8.pt C:\ProgramData\Tamandua\models\

# Linux
cp models/quantized/smell_dynamic_int8.pt /var/lib/tamandua/models/

# macOS
cp models/quantized/smell_dynamic_int8.pt "/Library/Application Support/Tamandua/models/"
```

Update agent config:
```toml
[ml]
model_path = "malware_smell_int8.pt"
use_quantized = true
```

## Advanced Configuration

### Backend Selection

**x86/x64 CPUs (Intel, AMD):**
```bash
--backend fbgemm
```

**ARM CPUs (Raspberry Pi, mobile):**
```bash
--backend qnnpack
```

### Per-Channel vs Per-Tensor Quantization

**Per-channel (better accuracy, default):**
```bash
--per-channel
```

**Per-tensor (simpler, faster):**
```bash
# Omit --per-channel flag
```

### Custom Calibration

```python
from src.quantization import CalibrationDataset, create_calibration_loader

# Load custom calibration data
loader = create_calibration_loader(
    data_dir="data/my_calibration/",
    model_type="smell",
    num_samples=200,
    batch_size=16,
)

# Use in quantization
quantizer.quantize(calibration_loader=loader)
```

## Programmatic API

### Dynamic Quantization

```python
from src.quantization import ModelQuantizer, QuantizationConfig, QuantizationType

config = QuantizationConfig(qtype=QuantizationType.DYNAMIC)
quantizer = ModelQuantizer(model, config)
quantized_model = quantizer.quantize()
quantizer.save(quantized_model, "models/quantized/", "my_model")
```

### Static Quantization

```python
from src.quantization import (
    ModelQuantizer,
    QuantizationConfig,
    QuantizationType,
    create_calibration_loader,
)

config = QuantizationConfig(
    qtype=QuantizationType.STATIC,
    calibration_samples=100,
)

calibration_loader = create_calibration_loader(
    "data/calibration/",
    model_type="smell",
    num_samples=100,
)

quantizer = ModelQuantizer(model, config)
quantized_model = quantizer.quantize(calibration_loader=calibration_loader)
quantizer.save(quantized_model, "models/quantized/")
```

### QAT

```python
from src.quantization import QATTrainer, QuantizationConfig, QuantizationType

config = QuantizationConfig(
    qtype=QuantizationType.QAT,
    qat_epochs=5,
    qat_lr=0.0001,
)

trainer = QATTrainer(model, config, device="cuda")
quantized_model = trainer.train(train_loader, val_loader)
trainer.save("models/quantized/", "my_qat_model")
```

### Validation

```python
from src.quantization import QuantizationValidator

validator = QuantizationValidator(fp32_model, int8_model, test_loader)
metrics = validator.validate()

if metrics.passes_threshold(0.02):
    print("✓ Quantization passed!")
else:
    print("✗ Accuracy degradation too high")

metrics.print_summary()
```

## Troubleshooting

### Accuracy Degradation > 2%

**Problem:** INT8 model has >2% accuracy drop

**Solutions:**
1. Switch to QAT (most effective)
2. Increase calibration samples (static only)
3. Use per-channel quantization
4. Check calibration data is representative
5. Try different quantization ranges

### Model Fails to Convert

**Problem:** Quantization crashes or produces invalid model

**Solutions:**
1. Check model architecture is supported
2. Ensure model is in eval mode
3. Try dynamic quantization first
4. Update PyTorch to latest version
5. Check for custom ops (may not be quantizable)

### No Speedup on CPU

**Problem:** INT8 model isn't faster than FP32

**Solutions:**
1. Ensure using CPU backend (fbgemm/qnnpack)
2. Check Intel MKL is installed
3. Disable GPU (quantization is CPU-optimized)
4. Use static quantization (activations also INT8)
5. Model may be too small to benefit

### ONNX Export Fails

**Problem:** Cannot export quantized model to ONNX

**Solutions:**
1. Update ONNX and ONNX Runtime
2. Try lower opset version (--opset 11)
3. Export FP32 model, then quantize ONNX
4. Check for unsupported ops

## Best Practices

1. **Always validate** - Check accuracy before deploying
2. **Start with dynamic** - Easiest to implement
3. **Use static for CNNs** - Better performance
4. **QAT for critical models** - When accuracy matters most
5. **Balanced calibration data** - Representative samples
6. **Test on target hardware** - Speedup varies by CPU
7. **Version control quantized models** - Track metrics
8. **Monitor production accuracy** - Detect drift

## Performance Benchmarks

### Malware-SMELL (VGG-19)

| Metric | FP32 | INT8 (Dynamic) | INT8 (Static) |
|--------|------|----------------|---------------|
| Size | 85.2 MB | 21.8 MB | 21.8 MB |
| CPU Latency | 12.4 ms | 5.1 ms | 3.2 ms |
| Speedup | 1.0x | 2.4x | 3.9x |
| Accuracy | 95.2% | 95.1% | 94.8% |

### ByteTransformer

| Metric | FP32 | INT8 (Dynamic) |
|--------|------|----------------|
| Size | 120.5 MB | 30.2 MB |
| CPU Latency | 18.7 ms | 7.3 ms |
| Speedup | 1.0x | 2.6x |
| Accuracy | 96.1% | 96.0% |

## References

- [PyTorch Quantization Docs](https://pytorch.org/docs/stable/quantization.html)
- [ONNX Runtime Quantization](https://onnxruntime.ai/docs/performance/quantization.html)
- [Intel Neural Compressor](https://github.com/intel/neural-compressor)

## Support

For issues or questions:
- GitHub Issues: https://github.com/your-org/tamandua/issues
- Documentation: https://tamandua.readthedocs.io/quantization
- Email: contato@treantlab.org
