"""
Tests for Federated Learning System

Tests privacy guarantees, aggregation methods, attack detection, and client training.
"""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
import numpy as np

from src.federated import (
    FederatedServer,
    FederatedClient,
    FederatedConfig,
    ClientConfig,
    SecureAggregator,
    AggregationConfig,
    AggregationMethod,
    ClientUpdate,
    DifferentialPrivacy,
    PrivacyAccountant,
    AttackDetector,
    AttackDetectionConfig,
)


# Test Fixtures


@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    return nn.Sequential(
        nn.Linear(10, 5),
        nn.ReLU(),
        nn.Linear(5, 2),
    )


@pytest.fixture
def train_dataset():
    """Create a simple training dataset."""
    X = torch.randn(100, 10)
    y = torch.randint(0, 2, (100,))
    return TensorDataset(X, y)


@pytest.fixture
def test_dataset():
    """Create a simple test dataset."""
    X = torch.randn(50, 10)
    y = torch.randint(0, 2, (50,))
    return TensorDataset(X, y)


# Privacy Tests


def test_differential_privacy_gradient_clipping():
    """Test gradient clipping mechanism."""
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5, clipping_threshold=1.0)

    # Create gradients with large norm
    gradients = {
        "layer1": torch.randn(10, 5) * 10,
        "layer2": torch.randn(5, 2) * 10,
    }

    clipped, original_norm = dp.clip_gradients(gradients)

    # Check clipping occurred
    assert original_norm > 1.0

    # Check clipped norm is approximately 1.0
    clipped_norm = sum(g.norm(2).item() ** 2 for g in clipped.values()) ** 0.5
    assert abs(clipped_norm - 1.0) < 0.1


def test_differential_privacy_noise_addition():
    """Test Gaussian noise addition."""
    dp = DifferentialPrivacy(
        epsilon=1.0, delta=1e-5, clipping_threshold=1.0, noise_multiplier=1.0
    )

    gradients = {
        "layer1": torch.zeros(10, 5),
        "layer2": torch.zeros(5, 2),
    }

    noisy = dp.add_noise(gradients)

    # Check noise was added
    assert not torch.allclose(noisy["layer1"], gradients["layer1"])
    assert not torch.allclose(noisy["layer2"], gradients["layer2"])

    # Check noise has correct scale (approximately)
    noise_layer1 = noisy["layer1"] - gradients["layer1"]
    assert abs(noise_layer1.std().item() - 1.0) < 0.3  # sigma = 1.0 * C = 1.0


def test_privacy_accountant():
    """Test privacy budget tracking."""
    accountant = PrivacyAccountant(default_epsilon=1.0, default_delta=1e-5)

    # Register clients
    accountant.register_client("client1")
    accountant.register_client("client2")

    assert accountant.total_clients == 2
    assert accountant.active_clients == 2

    # Spend budget
    accountant.spend_budget("client1", 0.5)
    budget1 = accountant.get_budget("client1")
    assert budget1.consumed_epsilon == 0.5
    assert budget1.remaining() == 0.5

    # Exhaust budget
    accountant.spend_budget("client1", 0.5)
    assert accountant.active_clients == 1
    assert accountant.exhausted_clients == 1
    assert not accountant.can_participate("client1")


# Aggregation Tests


def test_fedavg_aggregation():
    """Test FedAvg aggregation."""
    aggregator = SecureAggregator(AggregationConfig(method=AggregationMethod.FEDAVG))

    # Create client updates
    updates = [
        ClientUpdate(
            client_id=f"client{i}",
            parameters={
                "weight": torch.ones(5, 5) * i,
            },
            num_samples=100,
            loss=1.0,
        )
        for i in range(1, 4)
    ]

    # Aggregate
    aggregated, metrics = aggregator.aggregate(updates)

    # Check weighted average
    # (1*100 + 2*100 + 3*100) / (100+100+100) = 2.0
    expected = torch.ones(5, 5) * 2.0
    assert torch.allclose(aggregated["weight"], expected)


def test_krum_aggregation():
    """Test Krum aggregation."""
    aggregator = SecureAggregator(AggregationConfig(method=AggregationMethod.KRUM))

    # Create client updates (one outlier)
    updates = [
        ClientUpdate(
            client_id="client1",
            parameters={"weight": torch.ones(5, 5)},
            num_samples=100,
            loss=1.0,
        ),
        ClientUpdate(
            client_id="client2",
            parameters={"weight": torch.ones(5, 5) * 1.1},
            num_samples=100,
            loss=1.0,
        ),
        ClientUpdate(
            client_id="malicious",
            parameters={"weight": torch.ones(5, 5) * 100},  # Outlier
            num_samples=100,
            loss=1.0,
        ),
    ]

    # Aggregate
    aggregated, metrics = aggregator.aggregate(updates)

    # Krum should select one of the first two (not the outlier)
    assert torch.allclose(aggregated["weight"], torch.ones(5, 5), atol=0.5)


def test_trimmed_mean_aggregation():
    """Test Trimmed Mean aggregation."""
    aggregator = SecureAggregator(
        AggregationConfig(method=AggregationMethod.TRIMMED_MEAN, trim_ratio=0.2)
    )

    # Create client updates with outliers
    updates = [
        ClientUpdate(
            client_id=f"client{i}",
            parameters={"weight": torch.ones(5, 5) * i},
            num_samples=100,
            loss=1.0,
        )
        for i in range(1, 11)
    ]

    # Aggregate (should trim top and bottom 20% = 2 clients each)
    aggregated, metrics = aggregator.aggregate(updates)

    # Mean of middle 60%: (3+4+5+6+7+8) / 6 = 5.5
    expected = torch.ones(5, 5) * 5.5
    assert torch.allclose(aggregated["weight"], expected)


def test_update_validation():
    """Test update validation."""
    aggregator = SecureAggregator()

    # Valid updates
    valid = [
        ClientUpdate(
            client_id="client1",
            parameters={"weight": torch.ones(5, 5)},
            num_samples=100,
            loss=1.0,
        ),
        ClientUpdate(
            client_id="client2",
            parameters={"weight": torch.ones(5, 5)},
            num_samples=100,
            loss=1.0,
        ),
    ]

    # Invalid updates
    invalid = [
        # NaN
        ClientUpdate(
            client_id="client3",
            parameters={"weight": torch.ones(5, 5) * float("nan")},
            num_samples=100,
            loss=1.0,
        ),
        # Wrong shape
        ClientUpdate(
            client_id="client4",
            parameters={"weight": torch.ones(10, 10)},
            num_samples=100,
            loss=1.0,
        ),
        # Zero samples
        ClientUpdate(
            client_id="client5",
            parameters={"weight": torch.ones(5, 5)},
            num_samples=0,
            loss=1.0,
        ),
    ]

    validated, rejections = aggregator.validate_updates(valid + invalid)

    assert len(validated) == 2
    assert len(rejections) == 3


# Attack Detection Tests


def test_excessive_gradient_norm_detection():
    """Test detection of excessive gradient norms."""
    detector = AttackDetector(AttackDetectionConfig(max_gradient_norm=10.0))

    # Normal update
    normal_params = {"weight": torch.randn(5, 5)}
    global_params = {"weight": torch.zeros(5, 5)}

    is_malicious, attacks = detector.detect_attacks(
        client_id="client1",
        parameters=normal_params,
        loss=1.0,
        accuracy=0.9,
        global_parameters=global_params,
        round_number=1,
    )

    assert not is_malicious

    # Malicious update (large norm)
    malicious_params = {"weight": torch.randn(5, 5) * 100}

    is_malicious, attacks = detector.detect_attacks(
        client_id="client2",
        parameters=malicious_params,
        loss=1.0,
        accuracy=0.9,
        global_parameters=global_params,
        round_number=1,
    )

    assert is_malicious
    assert "excessive_gradient_norm" in attacks


def test_free_rider_detection():
    """Test detection of free-riders (zero updates)."""
    detector = AttackDetector(AttackDetectionConfig(min_gradient_norm=1e-6))

    global_params = {"weight": torch.zeros(5, 5)}

    # Free-rider: zero update
    freeride_params = {"weight": torch.zeros(5, 5)}

    is_malicious, attacks = detector.detect_attacks(
        client_id="freerider",
        parameters=freeride_params,
        loss=1.0,
        accuracy=0.9,
        global_parameters=global_params,
        round_number=1,
    )

    assert is_malicious
    assert "free_rider" in attacks


def test_client_reputation():
    """Test client reputation scoring."""
    detector = AttackDetector()

    global_params = {"weight": torch.zeros(5, 5)}

    # Successful rounds increase reputation
    for _ in range(5):
        detector.detect_attacks(
            client_id="good_client",
            parameters={"weight": torch.randn(5, 5) * 0.1},
            loss=1.0,
            accuracy=0.9,
            global_parameters=global_params,
            round_number=1,
        )

    reputation = detector.get_reputation("good_client")
    assert reputation.reputation_score > 0.9

    # Malicious rounds decrease reputation
    for _ in range(5):
        detector.detect_attacks(
            client_id="bad_client",
            parameters={"weight": torch.randn(5, 5) * 100},
            loss=1.0,
            accuracy=0.9,
            global_parameters=global_params,
            round_number=1,
        )

    reputation = detector.get_reputation("bad_client")
    assert reputation.reputation_score < 0.5


def test_backdoor_detection():
    """Test backdoor attack detection via cosine similarity."""
    detector = AttackDetector(AttackDetectionConfig(min_cosine_similarity=-0.5))

    global_params = {"weight": torch.zeros(5, 5)}

    # Benign updates (similar direction)
    benign_updates = [
        {"weight": torch.ones(5, 5) * i} for i in range(1, 4)
    ]

    # Backdoor update (opposite direction)
    backdoor_params = {"weight": torch.ones(5, 5) * -10}

    is_backdoor, cosine_sim = detector.detect_backdoor(
        parameters=backdoor_params,
        global_parameters=global_params,
        other_client_parameters=benign_updates,
    )

    assert is_backdoor or cosine_sim < 0  # Low cosine similarity


# Client Training Tests


def test_client_local_training(simple_model, train_dataset):
    """Test client local training."""
    config = ClientConfig(
        client_id="test_client",
        learning_rate=0.01,
        local_epochs=2,
        batch_size=10,
    )

    client = FederatedClient(simple_model, train_dataset, config)

    # Set global model
    global_params = client.get_model_parameters()
    client.set_global_model(global_params)

    # Train
    parameters, metrics = client.train()

    # Check metrics
    assert "loss" in metrics
    assert "accuracy" in metrics
    assert "num_samples" in metrics
    assert metrics["num_epochs"] == 2


def test_client_update_computation(simple_model, train_dataset):
    """Test client update computation."""
    config = ClientConfig(client_id="test_client")
    client = FederatedClient(simple_model, train_dataset, config)

    # Set global model
    global_params = client.get_model_parameters()
    client.set_global_model(global_params)

    # Train
    client.train()

    # Compute update
    update = client.compute_update()

    # Update should be difference from global
    for name in update.keys():
        assert name in global_params
        # Update should not be zero (model changed during training)
        assert update[name].abs().sum() > 0


def test_adaptive_local_epochs(simple_model):
    """Test adaptive local epochs."""
    # Small dataset
    small_dataset = TensorDataset(torch.randn(50, 10), torch.randint(0, 2, (50,)))
    config = ClientConfig(
        client_id="small",
        adaptive_epochs=True,
        min_epochs=1,
        max_epochs=10,
        samples_per_epoch=1000,
    )
    client = FederatedClient(simple_model, small_dataset, config)

    # Should compute more epochs for smaller dataset
    epochs = client._compute_local_epochs()
    assert epochs >= 10  # 1000 / 50 = 20, clamped to max_epochs

    # Large dataset
    large_dataset = TensorDataset(torch.randn(2000, 10), torch.randint(0, 2, (2000,)))
    client2 = FederatedClient(simple_model, large_dataset, config)

    epochs = client2._compute_local_epochs()
    assert epochs == 1  # 1000 / 2000 = 0.5, clamped to min_epochs


# Integration Tests


@pytest.mark.asyncio
async def test_federated_server_client_registration(simple_model):
    """Test client registration."""
    config = FederatedConfig(num_rounds=5, clients_per_round=2, min_clients=2)
    server = FederatedServer(simple_model, config)

    # Register clients
    response1 = server.register_client("client1", {"data_size": 1000})
    response2 = server.register_client("client2", {"data_size": 2000})

    assert response1["status"] == "registered"
    assert response2["status"] == "registered"
    assert len(server.registered_clients) == 2


@pytest.mark.asyncio
async def test_federated_server_client_selection(simple_model):
    """Test client selection strategies."""
    config = FederatedConfig(
        num_rounds=5,
        clients_per_round=3,
        min_clients=2,
        selection_strategy="random",
    )
    server = FederatedServer(simple_model, config)

    # Register clients
    for i in range(10):
        server.register_client(f"client{i}")

    # Select clients
    selected = server.select_clients()

    assert len(selected) == 3
    assert all(c in server.registered_clients for c in selected)


@pytest.mark.asyncio
async def test_federated_server_update_submission(simple_model):
    """Test client update submission."""
    config = FederatedConfig(num_rounds=5, clients_per_round=2, min_clients=2)
    server = FederatedServer(simple_model, config)

    # Register and select clients
    server.register_client("client1")
    server.register_client("client2")

    server.current_round = 1
    server.is_training = True
    server.current_round_state = type("RoundState", (), {
        "selected_clients": ["client1", "client2"],
        "submitted_updates": {},
    })()

    # Submit update
    parameters = server.get_global_model()
    response = await server.submit_update(
        client_id="client1",
        parameters=parameters,
        num_samples=100,
        loss=1.0,
        accuracy=0.9,
    )

    assert response["status"] == "accepted"


def test_privacy_budget_calculation():
    """Test privacy budget calculation."""
    dp = DifferentialPrivacy(
        epsilon=1.0,
        delta=1e-5,
        clipping_threshold=1.0,
        noise_multiplier=47.3,
        target_rounds=100,
    )

    # Calculate privacy spent
    epsilon_spent = dp.compute_privacy_spent(
        num_rounds=100,
        num_clients=100,
        sampling_rate=0.1,
    )

    # Should be approximately 1.0
    assert 0.9 <= epsilon_spent <= 1.1


def test_noise_multiplier_computation():
    """Test noise multiplier computation."""
    params = DifferentialPrivacy(
        epsilon=1.0,
        delta=1e-5,
        target_rounds=100,
    ).params

    sigma = params.compute_noise_multiplier(
        num_clients=100,
        sampling_rate=0.1,
        target_epsilon=1.0,
        target_rounds=100,
    )

    # Should be approximately 47.3
    assert 45 <= sigma <= 50


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
