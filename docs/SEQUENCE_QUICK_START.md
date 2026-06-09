# Sequence Learning - Quick Start Guide

## 5-Minute Setup

### 1. Install Dependencies

```bash
cd apps/tamandua_ml
pip install torch numpy fastapi
```

### 2. Train a Model (Synthetic Data)

```bash
python scripts/train_sequence_models.py \
  --model transformer \
  --epochs 10 \
  --batch-size 32
```

This generates synthetic data and trains a Transformer model in ~10 minutes (CPU).

### 3. Start ML Service

```bash
uvicorn src.api.server:app --port 8000
```

### 4. Test Prediction

```bash
curl -X POST http://localhost:8000/sequence/predict \
  -H "Content-Type: application/json" \
  -d '{
    "events": [
      {
        "event_type": "process",
        "timestamp": 1000,
        "severity": "high",
        "payload": {
          "name": "powershell.exe",
          "is_elevated": true,
          "entropy": 7.5
        }
      },
      {
        "event_type": "network",
        "timestamp": 2000,
        "payload": {
          "remote_ip": "8.8.8.8",
          "remote_port": 443,
          "direction": "outbound"
        }
      }
    ],
    "model": "transformer"
  }'
```

**Expected Response**:
```json
{
  "prediction": "malicious",
  "confidence": 0.85,
  "probabilities": {"benign": 0.15, "malicious": 0.85},
  "processing_time_ms": 15.2
}
```

---

## Python API Usage

### Encode Events

```python
from src.models.sequence import SequenceEncoder

encoder = SequenceEncoder(max_sequence_length=50)

events = [
    {
        "event_type": "process",
        "timestamp": 1000,
        "payload": {"name": "cmd.exe", "is_elevated": True}
    }
]

features, mask, _ = encoder.encode_sequence(events)
print(f"Features: {features.shape}")  # (50, 60)
print(f"Mask: {mask.shape}")          # (50,)
```

### Predict with LSTM

```python
from src.models.sequence import LSTMSequenceClassifier

model = LSTMSequenceClassifier(input_dim=60, hidden_dim=128)
prediction, confidence, probs = model.predict(features, mask)

print(f"Prediction: {'malicious' if prediction == 1 else 'benign'}")
print(f"Confidence: {confidence:.2f}")
```

### Predict with Transformer

```python
from src.models.sequence import TransformerSequenceClassifier

model = TransformerSequenceClassifier(
    input_dim=60,
    d_model=256,
    nhead=8,
    num_layers=4
)

prediction, confidence, probs = model.predict(features, mask)
print(f"Prediction: {'malicious' if prediction == 1 else 'benign'}")
```

### Get Attention Weights

```python
attention = model.get_attention_weights(
    features.unsqueeze(0),
    mask.unsqueeze(0)
)

# Show which events matter most
for i, weight in enumerate(attention[:len(events)]):
    event_type = events[i]["event_type"]
    print(f"Event {i} ({event_type}): {weight:.3f}")
```

---

## Training with Real Data

### 1. Prepare Dataset

Create JSON files:

```json
// data/sequences/sequences_train.json
{
  "sequences": [
    [
      {"event_type": "process", "timestamp": 1000, "payload": {...}},
      {"event_type": "network", "timestamp": 2000, "payload": {...}}
    ],
    ...
  ],
  "labels": [0, 1, 0, 1, ...]  // 0=benign, 1=malicious
}
```

### 2. Train Model

```bash
python scripts/train_sequence_models.py \
  --model transformer \
  --data-dir data/sequences \
  --epochs 30 \
  --batch-size 16 \
  --lr 1e-4 \
  --device cuda \
  --output-dir models/sequence
```

### 3. Evaluate

```bash
# Models are saved to models/sequence/
ls models/sequence/
# transformer_best.pt
# transformer_results.json
```

---

## Common Patterns

### Pattern 1: Process Injection
```python
events = [
    {"event_type": "process", "payload": {"name": "explorer.exe"}},
    {"event_type": "process", "payload": {
        "name": "svchost.exe",
        "parent_name": "explorer.exe",  # Unusual parent
        "is_elevated": True
    }}
]
```

### Pattern 2: Credential Theft
```python
events = [
    {"event_type": "process", "payload": {
        "name": "mimikatz.exe",
        "cmdline": "sekurlsa::logonpasswords"
    }},
    {"event_type": "file", "payload": {
        "operation": "write",
        "file_path": "C:\\Temp\\creds.txt"
    }}
]
```

### Pattern 3: Lateral Movement
```python
events = [
    {"event_type": "process", "payload": {"name": "wmic.exe"}},
    {"event_type": "network", "payload": {
        "remote_ip": "192.168.1.50",
        "remote_port": 445,  # SMB
        "direction": "outbound"
    }}
]
```

---

## Troubleshooting

### Models not loading
```python
# Check if models exist
from pathlib import Path
models_dir = Path("models/sequence")
print("LSTM:", (models_dir / "lstm_best.pt").exists())
print("Transformer:", (models_dir / "transformer_best.pt").exists())

# If False, train models first
```

### Encoder errors
```python
# Ensure all required fields
event = {
    "event_type": "process",  # Required
    "timestamp": 1000,         # Required (ms)
    "severity": "high",        # Optional, defaults to "info"
    "payload": {               # Required
        "name": "test.exe"     # At minimum
    }
}
```

### Import errors
```bash
# Ensure you're in the right directory
cd apps/tamandua_ml

# Check Python path
python -c "import sys; print('\n'.join(sys.path))"

# Should include current directory
```

### GPU not detected
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
```

---

## Performance Tips

### 1. Batch Processing
```python
# Instead of:
for events in sequences:
    result = predict(events)  # Slow

# Do:
results = predict_batch(sequences)  # Fast
```

### 2. GPU Inference
```python
model = TransformerSequenceClassifier(...).cuda()
features = features.cuda()
mask = mask.cuda()
```

### 3. Model Optimization
```python
# Export to ONNX for faster inference
torch.onnx.export(
    model,
    (features, mask),
    "model.onnx",
    input_names=['features', 'mask'],
    output_names=['logits'],
    dynamic_axes={'features': {0: 'batch'}, 'mask': {0: 'batch'}}
)
```

---

## Integration Examples

### FastAPI Route
```python
from fastapi import APIRouter
from src.models.sequence import SequenceEncoder, TransformerSequenceClassifier

router = APIRouter()
encoder = SequenceEncoder()
model = TransformerSequenceClassifier(...)
model.load_state_dict(torch.load("models/sequence/transformer_best.pt"))

@router.post("/detect")
async def detect_sequence(events: List[dict]):
    features, mask, _ = encoder.encode_sequence(events)
    prediction, confidence, _ = model.predict(features, mask)

    return {
        "malicious": prediction == 1,
        "confidence": confidence
    }
```

### Background Worker
```python
import redis
import json

r = redis.Redis()

def process_events(agent_id):
    # Get buffered events
    events_json = r.lrange(f"seq:{agent_id}", 0, 49)
    events = [json.loads(e) for e in events_json]

    # Analyze
    features, mask, _ = encoder.encode_sequence(events)
    prediction, confidence, _ = model.predict(features, mask)

    # Alert if malicious
    if prediction == 1 and confidence > 0.8:
        send_alert(agent_id, events, confidence)
```

---

## Metrics & Monitoring

### Log Predictions
```python
import logging

logger = logging.getLogger(__name__)

prediction, confidence, probs = model.predict(features, mask)

logger.info(
    "Sequence prediction",
    extra={
        "agent_id": agent_id,
        "prediction": "malicious" if prediction == 1 else "benign",
        "confidence": confidence,
        "sequence_length": len(events),
        "model": "transformer"
    }
)
```

### Track Performance
```python
import time

start = time.time()
prediction, confidence, _ = model.predict(features, mask)
latency = (time.time() - start) * 1000

print(f"Inference latency: {latency:.1f}ms")

# Monitor metrics
if latency > 50:
    logger.warning(f"Slow inference: {latency:.1f}ms")
```

---

## Next Steps

1. **Read Full Docs**: `SEQUENCE_LEARNING_README.md`
2. **Run Tests**: `pytest tests/test_sequence_*.py`
3. **Train on Real Data**: Collect labeled sequences
4. **Deploy**: Integrate with detection engine
5. **Monitor**: Track accuracy and latency

---

## Resources

- **Code**: `apps/tamandua_ml/src/models/sequence/`
- **Training**: `apps/tamandua_ml/scripts/train_sequence_models.py`
- **API**: `apps/tamandua_ml/src/api/routes/sequence.py`
- **Tests**: `apps/tamandua_ml/tests/test_sequence_*.py`
- **Full Docs**: `apps/tamandua_ml/SEQUENCE_LEARNING_README.md`

---

**Questions?** Check the full README or create an issue.
