"""
Example: Using shadow mode, caching, and gradual rollout together.

This example demonstrates how to:
1. Set up prediction caching with Redis
2. Deploy a shadow model for comparison
3. Perform gradual rollout based on metrics
4. Track and analyze model performance
"""

import redis
import numpy as np
from src.caching.prediction_cache import PredictionCache
from src.shadow.shadow_mode import ShadowPredictor
from src.shadow.comparison import ModelComparison
from src.deployment.gradual_rollout import GradualRollout, RolloutConfig
from src.deployment.model_selector import ABTestSelector


# Mock models for demonstration
class MockMalwareSMELLModel:
    """Mock SMELL model for demonstration."""

    def __init__(self, version="1.0.0", accuracy=0.95):
        self.version = version
        self.accuracy = accuracy

    def predict_bytes(self, binary_bytes):
        """Mock prediction."""
        # Simulate prediction based on accuracy
        is_correct = np.random.random() < self.accuracy
        return {
            "prediction": "malicious" if is_correct else "benign",
            "confidence": 0.90 + np.random.random() * 0.1,
            "model_version": self.version,
        }


def example_prediction_cache():
    """Example: Using prediction cache."""
    print("=== Prediction Cache Example ===\n")

    # Connect to Redis
    redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=False)

    # Create cache
    cache = PredictionCache(
        redis_client=redis_client,
        ttl_seconds=86400,  # 24 hours
        key_prefix="tamandua:prediction",
        enabled=True,
    )

    # Simulate predictions
    file_hash = "abc123def456" * 4  # 64 chars

    # Check cache (miss)
    cached = cache.get(file_hash, model_name="smell")
    if cached is None:
        print(f"Cache miss for {file_hash[:16]}...")

        # Run prediction
        print("Running model prediction...")
        prediction = "malicious"
        confidence = 0.95

        # Cache result
        cache.set(
            file_hash=file_hash,
            prediction=prediction,
            confidence=confidence,
            model_version="1.0.0",
            model_name="smell",
            metadata={"source": "example"},
        )
        print(f"Cached prediction: {prediction} (confidence: {confidence})")
    else:
        print(f"Cache hit! Prediction: {cached.prediction} (confidence: {cached.confidence})")

    # Get cache metrics
    metrics = cache.get_metrics()
    print(f"\nCache metrics:")
    print(f"  Hit rate: {metrics.hit_rate:.2%}")
    print(f"  Total keys: {metrics.total_keys}")
    print(f"  Memory usage: {metrics.memory_usage_bytes} bytes")

    # Cache warming
    print("\n--- Cache Warming ---")
    predictions_to_warm = [
        {
            "sha256": f"hash{i:064d}",
            "prediction": "malicious" if i % 2 == 0 else "benign",
            "confidence": 0.9 + (i % 10) * 0.01,
            "model_version": "1.0.0",
        }
        for i in range(10)
    ]

    warmed = cache.warm(predictions_to_warm, model_name="smell")
    print(f"Warmed cache with {warmed} predictions")


def example_shadow_mode():
    """Example: Using shadow mode."""
    print("\n\n=== Shadow Mode Example ===\n")

    # Create production and shadow models
    production_model = MockMalwareSMELLModel(version="1.0.0", accuracy=0.95)
    shadow_model = MockMalwareSMELLModel(version="2.0.0", accuracy=0.92)

    # Create comparison tracker
    comparison = ModelComparison(max_records=10000)

    # Create shadow predictor
    shadow_predictor = ShadowPredictor(
        production_model=production_model,
        shadow_model=shadow_model,
        comparison=comparison,
        enabled=True,
        log_differences=True,
        async_shadow=False,
    )

    # Run predictions
    print("Running 100 predictions with shadow mode...")
    for i in range(100):
        binary_bytes = np.random.bytes(1024)
        sample_id = f"sample_{i}"

        prod_result, shadow_result = shadow_predictor.predict(
            binary_bytes, sample_id=sample_id
        )

        if i < 5:  # Print first few
            print(
                f"Sample {sample_id}: "
                f"Prod={prod_result.prediction} ({prod_result.confidence:.2f}), "
                f"Shadow={shadow_result.prediction} ({shadow_result.confidence:.2f})"
            )

    # Get comparison metrics
    metrics = shadow_predictor.get_comparison_metrics()
    print(f"\nShadow Mode Metrics:")
    print(f"  Total comparisons: {metrics['total_comparisons']}")
    print(f"  Agreements: {metrics['agreements']}")
    print(f"  Disagreements: {metrics['disagreements']}")
    print(f"  Agreement rate: {metrics['agreement_rate']:.2%}")
    print(f"  Avg confidence diff: {metrics['avg_confidence_diff']:.4f}")
    print(f"  Production avg latency: {metrics['avg_production_latency']:.2f}ms")
    print(f"  Shadow avg latency: {metrics['avg_shadow_latency']:.2f}ms")

    # Get high-confidence disagreements
    disagreements = comparison.get_high_confidence_disagreements(min_confidence=0.8)
    print(f"\nHigh-confidence disagreements: {len(disagreements)}")

    # Chi-squared test
    chi2_result = comparison.chi_squared_test()
    if "chi2_statistic" in chi2_result:
        print(f"\nChi-squared test:")
        print(f"  Statistic: {chi2_result['chi2_statistic']:.4f}")
        print(f"  P-value: {chi2_result['p_value']:.4f}")
        print(f"  Significant difference: {chi2_result['significant']}")


def example_gradual_rollout():
    """Example: Using gradual rollout."""
    print("\n\n=== Gradual Rollout Example ===\n")

    # Create old and new models
    old_model = MockMalwareSMELLModel(version="1.0.0", accuracy=0.95)
    new_model = MockMalwareSMELLModel(version="2.0.0", accuracy=0.96)

    # Create rollout config
    config = RolloutConfig(
        initial_percentage=10,
        increase_step=20,
        increase_interval_seconds=10,
        rollback_threshold=0.05,
        min_samples_per_step=20,
        max_error_rate=0.1,
        automatic_increase=True,
        target_percentage=100,
    )

    # Create rollout manager
    rollout = GradualRollout(
        old_model=old_model,
        new_model=new_model,
        config=config,
        model_name="smell",
    )

    # Start rollout
    rollout.start_rollout()
    print(f"Rollout started at {rollout.current_percentage}%")

    # Simulate predictions with ground truth
    print("\nSimulating predictions...")
    for i in range(100):
        request_id = f"request_{i}"

        # Select model
        model, version = rollout.select_model(request_id)

        # Run prediction
        binary_bytes = np.random.bytes(1024)
        result = model.predict_bytes(binary_bytes)

        # Simulate ground truth (assume 95% of malicious predictions are correct)
        ground_truth = "malicious"
        correct = result["prediction"] == ground_truth

        # Record result
        rollout.record_prediction(
            model_version=version,
            correct=correct,
            latency_ms=10.0 + np.random.random() * 5.0,
            error=False,
        )

        if i > 0 and i % 25 == 0:
            # Check and update rollout
            updated = rollout.check_and_update_rollout()
            if updated:
                print(f"Rollout updated at iteration {i}")

    # Get final status
    status = rollout.get_status()
    print(f"\nRollout Status:")
    print(f"  Status: {status['status']}")
    print(f"  Current percentage: {status['current_percentage']}%")
    print(f"  New model accuracy: {status['metrics']['new_model_accuracy']:.2%}")
    print(f"  Old model accuracy: {status['metrics']['old_model_accuracy']:.2%}")
    print(f"  New model requests: {status['metrics']['new_model_requests']}")
    print(f"  Old model requests: {status['metrics']['old_model_requests']}")

    # Print rollout history
    print(f"\nRollout History ({len(rollout.history)} events):")
    for entry in rollout.history[-5:]:  # Last 5 events
        print(f"  [{entry.action}] {entry.reason} (percentage: {entry.percentage}%)")


def example_ab_testing():
    """Example: Using A/B testing."""
    print("\n\n=== A/B Testing Example ===\n")

    # Create two model versions
    model_a = MockMalwareSMELLModel(version="1.0.0", accuracy=0.95)
    model_b = MockMalwareSMELLModel(version="2.0.0", accuracy=0.96)

    # Create A/B test selector (10% to A, 90% to B)
    selector = ABTestSelector(
        model_a=model_a,
        model_b=model_b,
        traffic_split_percent=10,
        model_a_name="v1.0.0",
        model_b_name="v2.0.0",
    )

    # Run predictions
    print("Running 100 predictions with A/B testing...")
    selections = {"v1.0.0": 0, "v2.0.0": 0}

    for i in range(100):
        request_id = f"request_{i}"

        # Select model
        model, version = selector.select(request_id)
        selections[version] += 1

        # Run prediction
        binary_bytes = np.random.bytes(1024)
        result = model.predict_bytes(binary_bytes)

    # Print distribution
    print(f"\nTraffic distribution:")
    print(f"  v1.0.0: {selections['v1.0.0']}% (expected ~10%)")
    print(f"  v2.0.0: {selections['v2.0.0']}% (expected ~90%)")

    # Get status
    status = selector.get_status()
    print(f"\nA/B Test Status:")
    print(f"  Model A: {status['model_a_name']} ({status['traffic_split']['model_a_percent']}%)")
    print(f"  Model B: {status['model_b_name']} ({status['traffic_split']['model_b_percent']}%)")


def example_integrated_workflow():
    """Example: Integrated workflow with all components."""
    print("\n\n=== Integrated Workflow Example ===\n")

    # 1. Set up cache
    print("1. Setting up prediction cache...")
    redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=False)
    cache = PredictionCache(redis_client=redis_client, enabled=True)

    # 2. Set up shadow mode
    print("2. Setting up shadow mode...")
    production_model = MockMalwareSMELLModel(version="1.0.0", accuracy=0.95)
    shadow_model = MockMalwareSMELLModel(version="2.0.0", accuracy=0.96)

    shadow_predictor = ShadowPredictor(
        production_model=production_model,
        shadow_model=shadow_model,
        enabled=True,
    )

    # 3. Run predictions with caching and shadow mode
    print("3. Running predictions...")
    for i in range(50):
        file_hash = f"hash{i:064d}"
        binary_bytes = np.random.bytes(1024)

        # Check cache
        cached = cache.get(file_hash, model_name="smell")
        if cached:
            print(f"  Sample {i}: Cache hit!")
            continue

        # Run prediction with shadow mode
        prod_result, shadow_result = shadow_predictor.predict(
            binary_bytes, sample_id=file_hash
        )

        # Cache production result
        cache.set(
            file_hash=file_hash,
            prediction=prod_result.prediction,
            confidence=prod_result.confidence,
            model_version="1.0.0",
            model_name="smell",
        )

        if i < 5:
            print(
                f"  Sample {i}: Prod={prod_result.prediction}, "
                f"Shadow={shadow_result.prediction}"
            )

    # 4. Analyze results
    print("\n4. Analysis:")
    cache_metrics = cache.get_metrics()
    print(f"  Cache hit rate: {cache_metrics.hit_rate:.2%}")

    comparison_metrics = shadow_predictor.get_comparison_metrics()
    print(f"  Shadow agreement rate: {comparison_metrics['agreement_rate']:.2%}")

    print("\n✓ Integrated workflow complete!")


if __name__ == "__main__":
    # Run examples
    try:
        example_prediction_cache()
    except Exception as e:
        print(f"Cache example failed (is Redis running?): {e}")

    example_shadow_mode()
    example_gradual_rollout()
    example_ab_testing()

    try:
        example_integrated_workflow()
    except Exception as e:
        print(f"Integrated workflow failed (is Redis running?): {e}")

    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)
