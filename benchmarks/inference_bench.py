#!/usr/bin/env python3
"""
ML inference benchmarks.

Measures:
- PyTorch inference latency
- ONNX Runtime inference latency
- Batch inference throughput
- Model loading time
- Memory usage

Run with:
    python benchmarks/inference_bench.py
"""

import time
import numpy as np
import torch
import psutil
import os
from statistics import mean, stdev, median
from typing import List, Dict, Any
from pathlib import Path

# Conditional imports
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: ONNX Runtime not available, skipping ONNX benchmarks")


class BenchmarkMetrics:
    """Store and display benchmark metrics."""

    def __init__(self, name: str, times: List[float], memory_mb: float = 0):
        self.name = name
        self.times = times
        self.memory_mb = memory_mb

    def __str__(self):
        return (
            f"{self.name}:\n"
            f"  Mean: {mean(self.times):.2f}ms ± {stdev(self.times):.2f}ms\n"
            f"  Median: {median(self.times):.2f}ms\n"
            f"  Min: {min(self.times):.2f}ms\n"
            f"  Max: {max(self.times):.2f}ms\n"
            f"  Memory: {self.memory_mb:.1f} MB"
        )


def get_memory_usage():
    """Get current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def warmup_model(model, input_shape: tuple, iterations: int = 10):
    """Warmup model to ensure caches are hot."""
    device = next(model.parameters()).device
    for _ in range(iterations):
        data = torch.randn(*input_shape).to(device)
        with torch.no_grad():
            _ = model(data)


def benchmark_pytorch_inference(
    model_path: str = "models/malware_smell.pt",
    input_shape: tuple = (1, 3, 224, 224),
    iterations: int = 100,
    device: str = "cpu"
) -> BenchmarkMetrics:
    """Benchmark PyTorch inference."""
    print(f"\n=== PyTorch Inference ({device.upper()}) ===")

    # Load model
    print("Loading model...")
    mem_before = get_memory_usage()
    device_obj = torch.device(device)

    # Create a simple test model if file doesn't exist
    if not Path(model_path).exists():
        print(f"Model not found at {model_path}, using test model")
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 128, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(128, 8)
        )
    else:
        model = torch.load(model_path, map_location=device_obj)

    model = model.to(device_obj)
    model.eval()

    mem_after = get_memory_usage()
    memory_mb = mem_after - mem_before
    print(f"Model loaded (Memory: {memory_mb:.1f} MB)")

    # Warmup
    print("Warming up...")
    warmup_model(model, input_shape, iterations=10)

    # Benchmark
    print(f"Running {iterations} iterations...")
    times = []

    for i in range(iterations):
        data = torch.randn(*input_shape).to(device_obj)

        start = time.perf_counter()
        with torch.no_grad():
            _ = model(data)
        elapsed = (time.perf_counter() - start) * 1000  # Convert to ms
        times.append(elapsed)

        if (i + 1) % 25 == 0:
            print(f"  Progress: {i + 1}/{iterations}")

    metrics = BenchmarkMetrics("PyTorch Inference", times, memory_mb)
    print(metrics)
    return metrics


def benchmark_onnx_inference(
    model_path: str = "models/malware_smell.onnx",
    input_shape: tuple = (1, 3, 224, 224),
    iterations: int = 100
) -> BenchmarkMetrics:
    """Benchmark ONNX Runtime inference."""
    if not ONNX_AVAILABLE:
        return None

    print(f"\n=== ONNX Runtime Inference ===")

    # Create dummy ONNX model if file doesn't exist
    if not Path(model_path).exists():
        print(f"ONNX model not found at {model_path}, creating test model")
        # Export PyTorch model to ONNX for testing
        test_model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Flatten(),
            torch.nn.Linear(64 * 224 * 224, 8)
        )
        dummy_input = torch.randn(*input_shape)
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(test_model, dummy_input, model_path, opset_version=11)

    # Load model
    print("Loading ONNX model...")
    mem_before = get_memory_usage()

    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(model_path, session_options)

    mem_after = get_memory_usage()
    memory_mb = mem_after - mem_before
    print(f"Model loaded (Memory: {memory_mb:.1f} MB)")

    # Get input name
    input_name = session.get_inputs()[0].name

    # Warmup
    print("Warming up...")
    for _ in range(10):
        data = np.random.randn(*input_shape).astype(np.float32)
        _ = session.run(None, {input_name: data})

    # Benchmark
    print(f"Running {iterations} iterations...")
    times = []

    for i in range(iterations):
        data = np.random.randn(*input_shape).astype(np.float32)

        start = time.perf_counter()
        _ = session.run(None, {input_name: data})
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        if (i + 1) % 25 == 0:
            print(f"  Progress: {i + 1}/{iterations}")

    metrics = BenchmarkMetrics("ONNX Runtime Inference", times, memory_mb)
    print(metrics)
    return metrics


def benchmark_batch_inference(
    batch_sizes: List[int] = [1, 4, 8, 16, 32],
    input_shape: tuple = (3, 224, 224),
    iterations: int = 50,
    device: str = "cpu"
) -> List[BenchmarkMetrics]:
    """Benchmark batch inference throughput."""
    print(f"\n=== Batch Inference Throughput ({device.upper()}) ===")

    device_obj = torch.device(device)

    # Create test model
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Conv2d(64, 128, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Linear(128, 8)
    ).to(device_obj)
    model.eval()

    results = []

    for batch_size in batch_sizes:
        print(f"\nBatch size: {batch_size}")
        batch_shape = (batch_size, *input_shape)

        # Warmup
        warmup_model(model, batch_shape, iterations=5)

        # Benchmark
        times = []
        for _ in range(iterations):
            data = torch.randn(*batch_shape).to(device_obj)

            start = time.perf_counter()
            with torch.no_grad():
                _ = model(data)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)

        throughput = batch_size / (mean(times) / 1000)  # samples/sec
        metrics = BenchmarkMetrics(f"Batch {batch_size}", times)
        print(f"  Latency: {mean(times):.2f}ms ± {stdev(times):.2f}ms")
        print(f"  Throughput: {throughput:.1f} samples/sec")
        results.append(metrics)

    return results


def benchmark_model_loading(
    model_path: str = "models/malware_smell.pt",
    iterations: int = 10
) -> BenchmarkMetrics:
    """Benchmark model loading time."""
    print(f"\n=== Model Loading Time ===")

    times = []

    for i in range(iterations):
        start = time.perf_counter()

        if Path(model_path).exists():
            model = torch.load(model_path, map_location="cpu")
        else:
            # Create test model
            model = torch.nn.Sequential(
                torch.nn.Conv2d(3, 64, 3),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 8)
            )

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        # Clean up
        del model

        print(f"  Iteration {i + 1}/{iterations}: {elapsed:.2f}ms")

    metrics = BenchmarkMetrics("Model Loading", times)
    print(f"\n{metrics}")
    return metrics


def benchmark_feature_extraction(
    iterations: int = 100
) -> BenchmarkMetrics:
    """Benchmark feature extraction from PE files."""
    print(f"\n=== Feature Extraction ===")

    # Simulate PE file feature extraction
    times = []

    for i in range(iterations):
        # Generate random "file" data
        file_data = np.random.bytes(1024 * 100)  # 100KB file

        start = time.perf_counter()

        # Simulate feature extraction operations
        # - Hash calculation
        import hashlib
        _ = hashlib.sha256(file_data).hexdigest()

        # - Entropy calculation
        byte_counts = np.bincount(np.frombuffer(file_data, dtype=np.uint8), minlength=256)
        probabilities = byte_counts / len(file_data)
        probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(probabilities * np.log2(probabilities))

        # - Feature vector creation
        features = np.random.randn(512).astype(np.float32)

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

        if (i + 1) % 25 == 0:
            print(f"  Progress: {i + 1}/{iterations}")

    metrics = BenchmarkMetrics("Feature Extraction", times)
    print(metrics)
    return metrics


def run_all_benchmarks():
    """Run all benchmark suites."""
    print("=" * 60)
    print("ML INFERENCE BENCHMARKS")
    print("=" * 60)

    all_results = {}

    # PyTorch benchmarks
    all_results['pytorch_cpu'] = benchmark_pytorch_inference(device='cpu')

    if torch.cuda.is_available():
        all_results['pytorch_gpu'] = benchmark_pytorch_inference(device='cuda')

    # ONNX benchmarks
    if ONNX_AVAILABLE:
        all_results['onnx'] = benchmark_onnx_inference()

    # Batch inference
    all_results['batch'] = benchmark_batch_inference()

    # Model loading
    all_results['loading'] = benchmark_model_loading()

    # Feature extraction
    all_results['features'] = benchmark_feature_extraction()

    # Summary
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    for name, result in all_results.items():
        if isinstance(result, BenchmarkMetrics):
            print(f"\n{result}")
        elif isinstance(result, list):
            print(f"\n{name}:")
            for r in result:
                print(f"  {r.name}: {mean(r.times):.2f}ms")

    return all_results


if __name__ == "__main__":
    # Ensure output directory exists
    Path("benchmarks/output").mkdir(parents=True, exist_ok=True)

    # Run benchmarks
    results = run_all_benchmarks()

    print("\nBenchmarks complete!")
