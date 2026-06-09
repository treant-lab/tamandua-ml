# Federated Learning Module

## Overview

Privacy-preserving federated learning implementation for Tamandua EDR. Enables multi-tenant collaborative ML training without data leaving client premises.

## Architecture

```
Client 1 (Local Data) ──┐
Client 2 (Local Data) ──┤
Client 3 (Local Data) ──┼──► Secure Aggregator ──► Global Model
        ...             ─┤         ↓
Client N (Local Data) ──┘    (+ Privacy)
                              (+ Attack Detection)
```

## Components

### `server.py` - Federated Server
Orchestrates training across clients.

**Key Features**:
- Round-based training coordination
- Multiple client selection strategies
- Convergence monitoring
- Straggler handling

**Example**:
```python
from federated import FederatedServer, FederatedConfig

config = FederatedConfig(
    num_rounds=100,
    clients_per_round=10,
    min_clients=5,
    privacy_epsilon=1.0,
)

server = FederatedServer(model, config)
await server.train()
```

### `client.py` - Federated Client
On-device training and update computation.

**Key Features**:
- Local model training
- Adaptive local epochs
- Privacy-preserving updates
- Bandwidth optimization

**Example**:
```python
from federated import FederatedClient, ClientConfig

config = ClientConfig(
    client_id="client-123",
    local_epochs=3,
    learning_rate=0.001,
)

client = FederatedClient(model, dataset, config)
parameters, metrics = client.train()
```

### `aggregator.py` - Secure Aggregation
Byzantine-robust aggregation methods.

**Supported Methods**:
- **FedAvg**: Standard weighted averaging
- **Krum**: Select single most representative update
- **Multi-Krum**: Select top-k updates
- **Trimmed Mean**: Remove outliers before averaging
- **Median**: Coordinate-wise median
- **Geometric Median**: L2-based robust aggregation

**Example**:
```python
from federated import SecureAggregator, AggregationMethod

aggregator = SecureAggregator(
    config=AggregationConfig(
        method=AggregationMethod.KRUM,
        byzantine_tolerance=2,
    )
)

aggregated, metrics = aggregator.aggregate(client_updates)
```

### `privacy.py` - Differential Privacy
Client-level differential privacy with ε-δ guarantees.

**Mechanism**:
1. **Gradient Clipping**: Bound L2 norm to threshold C
2. **Noise Addition**: Add Gaussian noise N(0, σ²)
3. **Privacy Accounting**: Track budget consumption

**Example**:
```python
from federated import DifferentialPrivacy

dp = DifferentialPrivacy(
    epsilon=1.0,        # Privacy budget
    delta=1e-5,         # Failure probability
    clipping_threshold=1.0,
    noise_multiplier=47.3,
)

private_grads, metrics = dp.privatize_gradients(gradients)
```

**Privacy Guarantee**:
```
(ε, δ)-differential privacy:
P[M(D₁) ∈ S] ≤ exp(ε) × P[M(D₂) ∈ S] + δ
```

### `security.py` - Attack Detection
Detect and defend against malicious clients.

**Detection Methods**:
- Gradient norm analysis
- Statistical outlier detection
- Cosine similarity (backdoor detection)
- Weight divergence monitoring
- Free-rider detection

**Example**:
```python
from federated import AttackDetector

detector = AttackDetector()

is_malicious, attacks = detector.detect_attacks(
    client_id="client-123",
    parameters=parameters,
    loss=loss,
    accuracy=accuracy,
    global_parameters=global_model,
    round_number=10,
)

if is_malicious:
    print(f"Attacks detected: {attacks}")
```

### `api.py` - REST API
FastAPI endpoints for federated coordination.

**Endpoints**:
- `POST /federated/start` - Start training
- `POST /federated/register` - Register client
- `POST /federated/submit_update` - Submit update
- `GET /federated/status` - Get status
- `GET /federated/privacy_stats` - Get privacy stats
- `GET /federated/security_stats` - Get security stats

## Usage

### Starting Training (Server)

```python
import asyncio
from federated import FederatedServer, FederatedConfig

# Create config
config = FederatedConfig(
    num_rounds=100,
    clients_per_round=10,
    min_clients=5,
    local_epochs=1,
    learning_rate=0.001,

    # Privacy
    enable_privacy=True,
    privacy_epsilon=1.0,
    privacy_delta=1e-5,

    # Security
    enable_attack_detection=True,
    byzantine_tolerance=2,

    # Aggregation
    aggregation_method="krum",
)

# Initialize model
model = YourModel()

# Create server
server = FederatedServer(model, config)

# Register callback
def on_round_complete(round_num, metrics):
    print(f"Round {round_num} completed: {metrics}")

# Start training
results = await server.train(on_round_complete=on_round_complete)
print(f"Training completed: {results}")
```

### Client Training

```python
from federated import FederatedClient, ClientConfig

# Create config
config = ClientConfig(
    client_id="client-123",
    learning_rate=0.001,
    local_epochs=3,
    batch_size=32,

    # Adaptive training
    adaptive_epochs=True,
    min_epochs=1,
    max_epochs=10,

    # Privacy
    enable_privacy=True,
    clipping_threshold=1.0,
    noise_multiplier=1.0,
)

# Initialize client
client = FederatedClient(model, train_dataset, config)

# Training loop
for round in range(num_rounds):
    # Receive global model
    global_params = await fetch_global_model()
    client.set_global_model(global_params)

    # Train locally
    parameters, metrics = client.train()

    # Submit to server
    await submit_update(client_id, parameters, metrics)
```

## Privacy Configuration

### Selecting Privacy Parameters

**High Privacy** (ε = 0.1):
```python
privacy_epsilon=0.1,
privacy_delta=1e-7,
clipping_threshold=0.5,
noise_multiplier=100.0,
```
- **Use Case**: Highly sensitive data (healthcare, finance)
- **Tradeoff**: Lower model accuracy (~20% loss)

**Balanced Privacy** (ε = 1.0):
```python
privacy_epsilon=1.0,
privacy_delta=1e-5,
clipping_threshold=1.0,
noise_multiplier=47.3,
```
- **Use Case**: Default for most applications
- **Tradeoff**: Moderate accuracy loss (~5-10%)

**Weak Privacy** (ε = 10.0):
```python
privacy_epsilon=10.0,
privacy_delta=1e-5,
clipping_threshold=2.0,
noise_multiplier=5.0,
```
- **Use Case**: Public or low-sensitivity data
- **Tradeoff**: Minimal accuracy loss (~1-2%)

### Computing Noise Multiplier

Given target ε, δ, and number of rounds:

```python
def compute_noise_multiplier(
    target_epsilon: float,
    delta: float,
    num_rounds: int,
    num_clients: int,
    clients_per_round: int,
) -> float:
    sampling_rate = clients_per_round / num_clients
    sigma = (
        num_rounds * sampling_rate *
        (2 * math.log(1.25 / delta)) ** 0.5 /
        target_epsilon
    )
    return sigma

# Example: ε=1.0, 100 rounds, 10% sampling
sigma = compute_noise_multiplier(1.0, 1e-5, 100, 100, 10)
# sigma ≈ 47.3
```

## Security Configuration

### Aggregation Method Selection

**Threat Model → Method**:

| Threat | Byzantine Clients | Method | Tolerance |
|--------|------------------|--------|-----------|
| None | 0 | FedAvg | - |
| Low | < 10% | Trimmed Mean | f < n/4 |
| Medium | 10-30% | Krum | f < (n-2)/4 |
| High | 30-50% | Median | f < n/2 |

**Example**:
```python
# Medium threat: 20% Byzantine clients
config = AggregationConfig(
    method=AggregationMethod.KRUM,
    byzantine_tolerance=2,  # Expected Byzantine clients
)
```

### Attack Detection Thresholds

```python
config = AttackDetectionConfig(
    # Gradient norms
    max_gradient_norm=10.0,
    gradient_norm_stddev_threshold=3.0,

    # Loss-based
    max_loss_increase=2.0,
    loss_stddev_threshold=3.0,

    # Similarity
    min_cosine_similarity=-0.5,

    # Divergence
    max_weight_divergence=5.0,

    # Reputation
    min_reputation=0.3,
)
```

## Performance Optimization

### Bandwidth Reduction

**Top-k Gradient Compression**:
```python
config = ClientConfig(
    compress_updates=True,
    compression_ratio=0.1,  # Send top 10% gradients
)
```

### Adaptive Training

**Adaptive Local Epochs**:
```python
config = ClientConfig(
    adaptive_epochs=True,
    min_epochs=1,
    max_epochs=10,
    samples_per_epoch=1000,
)
```

Small dataset (100 samples) → 10 epochs
Large dataset (10,000 samples) → 1 epoch

### GPU Acceleration

```python
client = FederatedClient(
    model,
    dataset,
    config,
    device="cuda",  # Use GPU if available
)
```

## Testing

Run tests:
```bash
cd apps/tamandua_ml
pytest tests/test_federated.py -v
```

Test coverage:
```bash
pytest tests/test_federated.py --cov=src/federated --cov-report=html
```

## Monitoring

### Privacy Metrics

```python
from federated import PrivacyAccountant

accountant = PrivacyAccountant()

# Get statistics
stats = accountant.get_statistics()
print(f"Active clients: {stats['active_clients']}")
print(f"Exhausted clients: {stats['exhausted_clients']}")
print(f"Avg ε consumed: {stats['average_consumed_epsilon']}")
```

### Security Metrics

```python
from federated import AttackDetector

detector = AttackDetector()

# Get statistics
stats = detector.get_statistics()
print(f"Malicious clients: {stats['malicious_clients']}")
print(f"Avg reputation: {stats['average_reputation']}")
print(f"Total anomalies: {stats['total_anomalies']}")
```

## Troubleshooting

### Issue: Training Not Converging

**Symptoms**: Loss not decreasing

**Solutions**:
1. Reduce privacy noise:
   ```python
   privacy_epsilon=2.0  # Increase
   noise_multiplier=20.0  # Decrease
   ```
2. Increase local epochs:
   ```python
   local_epochs=5
   ```
3. Check data heterogeneity (non-IID)

### Issue: Privacy Budget Exhausted

**Symptoms**: Clients excluded from training

**Solutions**:
1. Increase privacy budget:
   ```python
   privacy_epsilon=2.0
   ```
2. Reduce number of rounds:
   ```python
   num_rounds=50
   ```
3. Reduce sampling rate:
   ```python
   clients_per_round=5  # Decrease
   ```

### Issue: Suspected Attacks

**Symptoms**: Sudden loss increase, anomaly alerts

**Response**:
1. Check security stats:
   ```python
   stats = detector.get_statistics()
   ```
2. Get malicious clients:
   ```python
   trusted, malicious = detector.filter_malicious_clients(client_ids)
   ```
3. Switch to robust aggregation:
   ```python
   config.aggregation_method = AggregationMethod.KRUM
   ```

## References

- McMahan et al. (2017): Communication-Efficient Learning of Deep Networks from Decentralized Data
- Dwork & Roth (2014): The Algorithmic Foundations of Differential Privacy
- Abadi et al. (2016): Deep Learning with Differential Privacy
- Blanchard et al. (2017): Machine Learning with Adversaries

## License

Proprietary - Tamandua EDR
