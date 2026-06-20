# Model Explainability

Comprehensive model explainability for Tamandua ML service using SHAP and LIME.

## Overview

The explainability module provides transparency into why the ML model classifies a binary as malicious or benign. It combines multiple explanation techniques to give comprehensive insights:

- **SHAP (SHapley Additive exPlanations)**: Game theory-based feature importance
- **LIME (Local Interpretable Model-agnostic Explanations)**: Local linear approximations
- **Byte-level Importance**: Identifies suspicious bytes and regions in the binary
- **Visualizations**: Interactive plots and HTML reports

## Features

### 1. SHAP Analysis

SHAP values provide a unified measure of feature importance based on Shapley values from game theory.

**Variants:**
- **DeepSHAP**: Optimized for neural networks (VGG-19, ByteTransformer)
- **KernelSHAP**: Model-agnostic, works with any model

**Outputs:**
- Feature-level SHAP values
- Global feature importance (across many samples)
- Local explanations (single prediction)
- Force plots and waterfall plots

### 2. LIME Analysis

LIME explains predictions by approximating the model locally with an interpretable model.

**Features:**
- Image-based LIME for binary visualizations
- Superpixel segmentation (identifies important regions)
- Perturbation-based explanations
- Heatmap overlays showing malicious/benign regions

**Outputs:**
- Feature weights for superpixels
- Explanation masks (highlighting suspicious regions)
- Byte range importance analysis

### 3. Byte-Level Importance

Identifies which specific bytes contribute to malicious classification.

**Analysis includes:**
- Suspicious byte regions
- PE header and section analysis
- Import table scanning (detects suspicious APIs)
- String extraction and analysis
- Entropy mapping (identifies packed/encrypted regions)

**Outputs:**
- Byte importance scores
- Annotated hex dumps
- Suspicious strings with context
- Entropy visualization

### 4. Visualizations

**Available visualizations:**
- **Force plots**: Show feature contributions pushing prediction toward malicious/benign
- **Waterfall plots**: Cumulative feature contributions from base value to final prediction
- **Summary plots**: Global feature importance across multiple samples
- **LIME heatmaps**: Overlay suspicious regions on binary image
- **Entropy plots**: Visualize entropy across byte ranges
- **Hex dumps**: Annotated hex view with importance highlighting

## API Usage

### Full Explanation

```bash
POST /api/v1/ml/explain
```

Request:
```json
{
  "sha256": "abc123...",
  "binary_content": "TVqQAAMAAAAEAAA...",  // base64 encoded
  "methods": ["shap", "lime"],
  "generate_visualizations": true,
  "generate_html_report": false
}
```

Response:
```json
{
  "sha256": "abc123...",
  "prediction": "malicious",
  "confidence": 0.87,
  "shap_explanation": {
    "shap_values": [...],
    "base_value": 0.45,
    "feature_importance": {...},
    "top_features": [...],
    "method": "deep",
    "computation_time_ms": 234.5
  },
  "lime_explanation": {
    "feature_weights": {...},
    "top_features": [...],
    "explanation_mask": [...],
    "segments": [...],
    "computation_time_ms": 567.8
  },
  "byte_analysis": {
    "byte_scores": [...],
    "structure": {
      "size": 12345,
      "file_type": "PE",
      "entropy": 6.8
    },
    "suspicious_regions": [...],
    "suspicious_strings": [...],
    "entropy_map": [...]
  },
  "visualizations": {
    "force_plot": "iVBORw0KGgoAAAA...",  // base64 PNG
    "waterfall_plot": "iVBORw0KGgoAAAA...",
    "lime_heatmap": "iVBORw0KGgoAAAA...",
    "hex_dump": "<div>...</div>",  // HTML
    "entropy_plot": "iVBORw0KGgoAAAA..."
  },
  "computation_time_ms": 1234.5,
  "from_cache": false
}
```

### SHAP Only

```bash
POST /api/v1/ml/explain/shap?method=auto
```

Faster endpoint if you only need SHAP values.

### LIME Only

```bash
POST /api/v1/ml/explain/lime?num_superpixels=64
```

Faster endpoint if you only need LIME explanation.

### Byte Importance Only

```bash
POST /api/v1/ml/explain/byte-importance
```

Analyzes byte-level importance without SHAP/LIME.

### List Available Methods

```bash
GET /api/v1/ml/explain/methods
```

Returns available explanation methods and their descriptions.

### Clear Cache

```bash
DELETE /api/v1/ml/explain/cache
```

Clears cached explanations (useful for freeing memory).

### Get Statistics

```bash
GET /api/v1/ml/explain/stats
```

Returns cache statistics and performance metrics.

## Python Usage

### Direct Usage

```python
from src.explainability import (
    SHAPExplainer,
    LIMEExplainer,
    ByteImportanceAnalyzer,
    ExplainabilityVisualizer,
)
from src.models.malware_smell import MalwareSMELLModel

# Load model
model = MalwareSMELLModel(model_path="models")
model.load()

# Create explainers
shap_explainer = SHAPExplainer(model, model_type="smell")
lime_explainer = LIMEExplainer(model, model_type="smell")
byte_analyzer = ByteImportanceAnalyzer(model)
visualizer = ExplainabilityVisualizer()

# Read binary
with open("malware.exe", "rb") as f:
    binary_data = f.read()

# Generate SHAP explanation
shap_result = shap_explainer.explain(binary_data, method="auto")
print(f"Top features: {shap_result['top_features'][:5]}")

# Generate LIME explanation
lime_result = lime_explainer.explain(binary_data, num_superpixels=64)
print(f"Top regions: {lime_result['top_features'][:5]}")

# Analyze bytes
byte_result = byte_analyzer.analyze(
    binary_data,
    shap_values=shap_result['shap_values'],
    lime_weights=lime_result['feature_weights'],
)
print(f"Suspicious regions: {byte_result['suspicious_regions'][:3]}")

# Create visualization
force_plot = visualizer.create_force_plot(
    shap_result['shap_values'],
    shap_result['base_value'],
    prediction="malicious",
)

# Create HTML report
html = visualizer.create_html_report(
    sample_info={
        "sha256": "abc...",
        "prediction": "malicious",
        "confidence": 0.87,
        "file_size": len(binary_data),
    },
    shap_explanation=shap_result,
    lime_explanation=lime_result,
    byte_analysis=byte_result,
    visualizations={"force_plot": force_plot},
)

with open("report.html", "w") as f:
    f.write(html)
```

### Using httpx Client

```python
import httpx
import base64

# Read binary
with open("sample.exe", "rb") as f:
    binary_data = f.read()

binary_b64 = base64.b64encode(binary_data).decode()

# Call API
client = httpx.Client(base_url="http://localhost:8000")

response = client.post(
    "/api/v1/ml/explain",
    json={
        "sha256": hashlib.sha256(binary_data).hexdigest(),
        "binary_content": binary_b64,
        "methods": ["shap", "lime"],
        "generate_visualizations": True,
        "generate_html_report": True,
    },
    headers={"X-API-Key": "your-api-key"},
    timeout=120.0,  # Explainability can take time
)

result = response.json()

# Save HTML report
if result.get("html_report"):
    with open("explainability_report.html", "w") as f:
        f.write(result["html_report"])

# Access SHAP values
shap_values = result["shap_explanation"]["shap_values"]
top_features = result["shap_explanation"]["top_features"]

print(f"Top 5 contributing features:")
for feat in top_features[:5]:
    print(f"  Feature {feat['feature_index']}: {feat['shap_value']:+.4f}")
```

## Configuration

### Explainer Configuration

```python
# SHAP Explainer
shap_explainer = SHAPExplainer(
    model=model,
    model_type="smell",           # "smell", "transformer", "ensemble"
    background_samples=50,         # Number of background samples
    cache_size=100,                # Cache size (LRU)
    cache_ttl=3600,                # Cache TTL in seconds
)

# LIME Explainer
lime_explainer = LIMEExplainer(
    model=model,
    model_type="smell",
    num_samples=1000,              # Perturbation samples
    num_features=10,               # Top features to explain
    cache_size=50,
    cache_ttl=1800,
)
```

### Performance Tuning

**For faster explanations:**
- Reduce `background_samples` (SHAP)
- Reduce `num_samples` (LIME)
- Reduce `num_superpixels` (LIME)
- Use caching for repeated explanations
- Use method-specific endpoints instead of full explanation

**For more accurate explanations:**
- Increase `background_samples` (better SHAP estimates)
- Increase `num_samples` (better LIME approximation)
- Increase `num_superpixels` (finer granularity)

## Interpretation Guide

### SHAP Values

**Positive SHAP value**: Pushes prediction toward malicious
**Negative SHAP value**: Pushes prediction toward benign

Example:
```
Feature 42: +0.15  → This feature contributes to malicious classification
Feature 17: -0.08  → This feature suggests benign
```

### LIME Weights

**Positive weight**: Region contributes to malicious
**Negative weight**: Region contributes to benign

LIME segments the binary image into superpixels and assigns importance to each region.

### Byte Importance Scores

**High score (>0.7)**: Critical bytes for classification
**Medium score (0.4-0.7)**: Moderately important
**Low score (<0.4)**: Less important

High-scoring regions often correspond to:
- PE headers (MZ, PE signature)
- Import tables (suspicious APIs)
- Encrypted/packed sections (high entropy)
- Embedded URLs or commands

## Troubleshooting

### ImportError: SHAP not installed

```bash
pip install shap>=0.44.0
```

### ImportError: scikit-image not installed

```bash
pip install scikit-image>=0.22.0
```

### Explanation timeout

Increase timeout parameter:

```python
result = explainer.explain(binary_data, timeout=120.0)
```

Or reduce computational requirements:

```python
# SHAP
shap_explainer = SHAPExplainer(
    model=model,
    background_samples=20,  # Reduced from 50
)

# LIME
lime_explainer = LIMEExplainer(
    model=model,
    num_samples=500,  # Reduced from 1000
)
```

### High memory usage

Clear caches periodically:

```python
shap_explainer.clear_cache()
lime_explainer.clear_cache()
```

Or reduce cache size:

```python
explainer = SHAPExplainer(model, cache_size=50)  # Reduced from 100
```

## Performance Benchmarks

Typical performance on modern hardware:

| Method | Time (small binary <100KB) | Time (large binary >1MB) |
|--------|---------------------------|--------------------------|
| SHAP (DeepSHAP) | 200-500ms | 1-2s |
| SHAP (KernelSHAP) | 2-5s | 10-20s |
| LIME | 1-3s | 5-10s |
| Byte Analysis | 100-300ms | 500-1000ms |
| Full Explanation | 3-8s | 15-30s |

*Note: Times vary based on model complexity, hardware, and configuration.*

## Best Practices

1. **Cache results**: Explanations are deterministic and can be cached
2. **Use method-specific endpoints**: Faster than full explanation
3. **Adjust parameters**: Balance speed vs accuracy
4. **Batch processing**: For many samples, process in parallel
5. **Save HTML reports**: Useful for sharing with analysts
6. **Focus on top features**: Top 10-20 features usually sufficient
7. **Combine methods**: SHAP + LIME + byte analysis gives best insights

## Examples

### Example 1: Analyze Suspicious PE File

```python
import hashlib
from src.explainability import SHAPExplainer, ByteImportanceAnalyzer

# Load binary
with open("suspicious.exe", "rb") as f:
    binary_data = f.read()

# Analyze bytes
analyzer = ByteImportanceAnalyzer(model)
result = analyzer.analyze(binary_data)

# Check suspicious strings
for s in result['suspicious_strings'][:5]:
    print(f"{s['offset']:08x}: {s['string']}")
    print(f"  Reason: {s['suspicious_reason']}")
    print(f"  Importance: {s['mean_importance']:.3f}")
    print()

# Check entropy
for e in result['entropy_map']:
    if e['entropy'] > 7.5:
        print(f"High entropy region: {e['byte_range']} (entropy={e['entropy']:.2f})")
```

### Example 2: Compare Two Similar Samples

```python
# Explain both samples
result1 = shap_explainer.explain(binary1)
result2 = shap_explainer.explain(binary2)

# Compare top features
top1 = set(f['feature_index'] for f in result1['top_features'][:10])
top2 = set(f['feature_index'] for f in result2['top_features'][:10])

common = top1 & top2
print(f"Common important features: {common}")
```

### Example 3: Global Feature Importance

```python
# Analyze multiple samples
samples = [binary1, binary2, binary3, ...]

global_importance = shap_explainer.global_feature_importance(samples)

print("Most important features across all samples:")
for feat in global_importance['top_features'][:10]:
    print(f"Feature {feat['feature_index']}: {feat['importance']:.4f}")
```

## References

- SHAP Paper: [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- LIME Paper: [Why Should I Trust You?](https://arxiv.org/abs/1602.04938)
- Malware-SMELL: [Zero-shot Learning for Malware Classification](https://ieeexplore.ieee.org/)

## Support

For issues or questions:
- GitHub Issues: https://github.com/treant-lab/tamandua-ml
- Documentation: https://docs.treantlab.org
- Email: contato@treantlab.org
