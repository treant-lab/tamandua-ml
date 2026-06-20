#!/usr/bin/env python3
"""
Benchmark inference performance: PyTorch vs ONNX Runtime.

Compares:
- PyTorch (CPU)
- PyTorch (CUDA, if available)
- ONNX Runtime (CPU)
- ONNX Runtime (CUDA, if available)
- ONNX Runtime (TensorRT, if available)

Measures:
- Latency (mean, p50, p95, p99)
- Throughput (samples/sec)
- Memory usage
- Accuracy parity

Usage:
    # Benchmark all available backends
    python scripts/benchmark_inference.py --pytorch-model models/ --onnx-model models/malware_smell.onnx

    # Benchmark specific batch sizes
    python scripts/benchmark_inference.py --pytorch-model models/ --onnx-model models/malware_smell.onnx --batch-sizes 1,8,16,32

    # Quick benchmark
    python scripts/benchmark_inference.py --pytorch-model models/ --onnx-model models/malware_smell.onnx --iterations 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

try:
    import structlog

    logger = structlog.get_logger()
except ImportError:
    import logging

    logger = logging.getLogger("benchmark_inference")


class InferenceBenchmark:
    """Comprehensive inference benchmarking framework."""

    def __init__(
        self,
        pytorch_model_path: str,
        onnx_model_path: str,
        image_size: int = 64,
        latent_dim: int = 256,
    ):
        """
        Initialize benchmark.

        Args:
            pytorch_model_path: Path to PyTorch model directory
            onnx_model_path: Path to ONNX model file
            image_size: Input image size
            latent_dim: Latent dimension
        """
        self.pytorch_model_path = pytorch_model_path
        self.onnx_model_path = onnx_model_path
        self.image_size = image_size
        self.latent_dim = latent_dim

        # Models (loaded on demand)
        self.pytorch_model_cpu = None
        self.pytorch_model_cuda = None
        self.onnx_engine_cpu = None
        self.onnx_engine_cuda = None
        self.onnx_engine_tensorrt = None

    def load_pytorch_model(self, device: str = "cpu") -> Any:
        """Load PyTorch model."""
        from src.models.malware_smell import MalwareSMELLModel

        logger.info(f"Loading PyTorch model on {device}")

        model = MalwareSMELLModel(
            model_path=self.pytorch_model_path,
            device=device,
            latent_dim=self.latent_dim,
            image_size=self.image_size,
        )

        try:
            model.load()
        except Exception as e:
            logger.warning(f"Failed to load trained weights: {e}")
            model._initialize_untrained()

        return model

    def load_onnx_engine(self, providers: List[str]) -> Any:
        """Load ONNX Runtime engine with specified providers."""
        from src.inference.onnx_runtime import ONNXRuntimeEngine

        logger.info(f"Loading ONNX Runtime with providers: {providers}")

        engine = ONNXRuntimeEngine(
            model_path=self.onnx_model_path,
            providers=providers,
        )

        return engine

    def benchmark_pytorch(
        self,
        device: str,
        batch_sizes: List[int],
        iterations: int,
    ) -> Dict[str, Any]:
        """
        Benchmark PyTorch model.

        Args:
            device: Device to use ('cpu' or 'cuda')
            batch_sizes: List of batch sizes to test
            iterations: Number of iterations per batch size

        Returns:
            Benchmark results
        """
        logger.info(f"Benchmarking PyTorch ({device})")

        # Load model
        if device == "cpu":
            if self.pytorch_model_cpu is None:
                self.pytorch_model_cpu = self.load_pytorch_model("cpu")
            model = self.pytorch_model_cpu
        else:
            import torch

            if not torch.cuda.is_available():
                logger.warning("CUDA not available, skipping")
                return {"error": "CUDA not available"}

            if self.pytorch_model_cuda is None:
                self.pytorch_model_cuda = self.load_pytorch_model("cuda")
            model = self.pytorch_model_cuda

        # Warmup
        logger.info("Warming up...")
        dummy_data = self._generate_dummy_binary(1024)
        for _ in range(10):
            model.predict(dummy_data)

        # Benchmark
        results = {}
        for batch_size in batch_sizes:
            logger.info(f"Testing batch size: {batch_size}")

            times = []
            for _ in range(iterations):
                # Generate batch
                batch_data = [
                    {"binary_data": self._generate_dummy_binary(1024)}
                    for _ in range(batch_size)
                ]

                # Time inference
                start = time.time()
                if batch_size == 1:
                    model.predict(batch_data[0]["binary_data"])
                else:
                    model.predict_batch(batch_data)
                elapsed = (time.time() - start) * 1000
                times.append(elapsed)

            times_np = np.array(times)
            results[f"batch_{batch_size}"] = {
                "batch_size": batch_size,
                "mean_ms": float(times_np.mean()),
                "std_ms": float(times_np.std()),
                "min_ms": float(times_np.min()),
                "max_ms": float(times_np.max()),
                "p50_ms": float(np.percentile(times_np, 50)),
                "p95_ms": float(np.percentile(times_np, 95)),
                "p99_ms": float(np.percentile(times_np, 99)),
                "throughput": batch_size / (times_np.mean() / 1000),
            }

            logger.info(
                f"PyTorch ({device}) batch {batch_size}: "
                f"{results[f'batch_{batch_size}']['mean_ms']:.2f}ms, "
                f"{results[f'batch_{batch_size}']['throughput']:.1f} samples/s"
            )

        return {
            "backend": f"pytorch_{device}",
            "results": results,
        }

    def benchmark_onnx(
        self,
        providers: List[str],
        batch_sizes: List[int],
        iterations: int,
    ) -> Dict[str, Any]:
        """
        Benchmark ONNX Runtime engine.

        Args:
            providers: ONNX Runtime providers
            batch_sizes: List of batch sizes to test
            iterations: Number of iterations per batch size

        Returns:
            Benchmark results
        """
        provider_name = providers[0].replace("ExecutionProvider", "")
        logger.info(f"Benchmarking ONNX Runtime ({provider_name})")

        try:
            engine = self.load_onnx_engine(providers)
        except Exception as e:
            logger.error(f"Failed to load ONNX engine: {e}")
            return {"error": str(e)}

        # Warmup
        logger.info("Warming up...")
        engine.warmup(num_iterations=10)

        # Benchmark using ONNX Runtime's built-in benchmark
        results = engine.benchmark(
            num_iterations=iterations,
            batch_sizes=batch_sizes,
        )

        return {
            "backend": f"onnx_{provider_name.lower()}",
            "results": results["results"],
            "provider": results["provider"],
        }

    def _generate_dummy_binary(self, size: int) -> bytes:
        """Generate dummy binary data."""
        return np.random.bytes(size)

    def compare_accuracy(
        self,
        num_samples: int = 100,
    ) -> Dict[str, Any]:
        """
        Compare prediction accuracy between PyTorch and ONNX.

        Args:
            num_samples: Number of samples to test

        Returns:
            Accuracy comparison results
        """
        logger.info(f"Comparing accuracy on {num_samples} samples")

        # Load models
        if self.pytorch_model_cpu is None:
            self.pytorch_model_cpu = self.load_pytorch_model("cpu")

        if self.onnx_engine_cpu is None:
            self.onnx_engine_cpu = self.load_onnx_engine(["CPUExecutionProvider"])

        pytorch_model = self.pytorch_model_cpu
        onnx_engine = self.onnx_engine_cpu

        # Generate test samples
        test_samples = [
            self._generate_dummy_binary(np.random.randint(512, 2048))
            for _ in range(num_samples)
        ]

        # Run inference on both
        agreement_count = 0
        confidence_diffs = []

        for sample in test_samples:
            # PyTorch prediction
            from src.preprocessing.binary_to_image import binary_to_image

            image = binary_to_image(sample, size=self.image_size)
            pytorch_result = pytorch_model.predict(sample)

            # ONNX prediction (need to convert to proper input format)
            onnx_input = np.expand_dims(image, axis=0)
            onnx_input = np.repeat(onnx_input[np.newaxis, :, :, :], 3, axis=1)
            onnx_result = onnx_engine.predict(onnx_input.astype(np.float32))

            # Compare predictions
            pytorch_pred = pytorch_result["prediction"]
            onnx_pred = onnx_result["prediction"]

            if pytorch_pred == onnx_pred:
                agreement_count += 1

            confidence_diff = abs(
                pytorch_result["confidence"] - onnx_result["confidence"]
            )
            confidence_diffs.append(confidence_diff)

        agreement = agreement_count / num_samples
        confidence_diffs_np = np.array(confidence_diffs)

        results = {
            "num_samples": num_samples,
            "prediction_agreement": agreement,
            "mean_confidence_diff": float(confidence_diffs_np.mean()),
            "max_confidence_diff": float(confidence_diffs_np.max()),
        }

        logger.info(
            "Accuracy comparison complete",
            agreement=f"{agreement:.2%}",
            mean_diff=f"{results['mean_confidence_diff']:.4f}",
        )

        return results

    def run_full_benchmark(
        self,
        batch_sizes: List[int],
        iterations: int,
        compare_accuracy: bool = True,
    ) -> Dict[str, Any]:
        """
        Run comprehensive benchmark across all available backends.

        Args:
            batch_sizes: List of batch sizes to test
            iterations: Number of iterations per test
            compare_accuracy: Whether to compare accuracy

        Returns:
            Complete benchmark results
        """
        logger.info("Starting full benchmark suite")

        all_results = {}

        # Benchmark PyTorch CPU
        logger.info("\n" + "=" * 80)
        logger.info("Benchmarking PyTorch (CPU)")
        logger.info("=" * 80)
        all_results["pytorch_cpu"] = self.benchmark_pytorch(
            device="cpu",
            batch_sizes=batch_sizes,
            iterations=iterations,
        )

        # Benchmark PyTorch CUDA (if available)
        import torch

        if torch.cuda.is_available():
            logger.info("\n" + "=" * 80)
            logger.info("Benchmarking PyTorch (CUDA)")
            logger.info("=" * 80)
            all_results["pytorch_cuda"] = self.benchmark_pytorch(
                device="cuda",
                batch_sizes=batch_sizes,
                iterations=iterations,
            )

        # Benchmark ONNX Runtime CPU
        logger.info("\n" + "=" * 80)
        logger.info("Benchmarking ONNX Runtime (CPU)")
        logger.info("=" * 80)
        all_results["onnx_cpu"] = self.benchmark_onnx(
            providers=["CPUExecutionProvider"],
            batch_sizes=batch_sizes,
            iterations=iterations,
        )

        # Benchmark ONNX Runtime CUDA (if available)
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" in ort.get_available_providers():
                logger.info("\n" + "=" * 80)
                logger.info("Benchmarking ONNX Runtime (CUDA)")
                logger.info("=" * 80)
                all_results["onnx_cuda"] = self.benchmark_onnx(
                    providers=["CUDAExecutionProvider"],
                    batch_sizes=batch_sizes,
                    iterations=iterations,
                )

            # Benchmark TensorRT (if available)
            if "TensorrtExecutionProvider" in ort.get_available_providers():
                logger.info("\n" + "=" * 80)
                logger.info("Benchmarking ONNX Runtime (TensorRT)")
                logger.info("=" * 80)
                all_results["onnx_tensorrt"] = self.benchmark_onnx(
                    providers=["TensorrtExecutionProvider"],
                    batch_sizes=batch_sizes,
                    iterations=iterations,
                )
        except ImportError:
            logger.warning("onnxruntime not available")

        # Accuracy comparison
        if compare_accuracy:
            logger.info("\n" + "=" * 80)
            logger.info("Comparing Accuracy")
            logger.info("=" * 80)
            all_results["accuracy_comparison"] = self.compare_accuracy()

        return all_results


def parse_batch_sizes(value: str) -> List[int]:
    """Parse and validate comma-separated benchmark batch sizes."""
    try:
        batch_sizes = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--batch-sizes must contain only integers") from exc
    if not batch_sizes:
        raise argparse.ArgumentTypeError("--batch-sizes must include at least one value")
    if any(batch_size <= 0 for batch_size in batch_sizes):
        raise argparse.ArgumentTypeError("--batch-sizes values must be positive")
    return batch_sizes


def synthetic_parity_inputs() -> List[Dict[str, Any]]:
    """Describe deterministic non-malware parity inputs without storing bytes."""
    fixtures = [
        ("empty", b""),
        ("pe_like_header", b"MZ" + bytes(range(64)) + b"PE\0\0"),
        ("high_entropy_seeded", _deterministic_bytes(b"benchmark-inference-high-entropy", 4096)),
        ("alternating_pattern", bytes([0x00, 0xFF]) * 1024),
        ("script_like_text", b"#!/bin/sh\necho tamandua synthetic benchmark fixture\n"),
    ]
    return [
        {
            "sample_id": sample_id,
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "source": "synthetic://tamandua/benchmark-inference-parity",
        }
        for sample_id, data in fixtures
    ]


def _deterministic_bytes(seed: bytes, size: int) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < size:
        output.extend(hashlib.sha256(seed + counter.to_bytes(4, "big")).digest())
        counter += 1
    return bytes(output[:size])


def build_dry_run_contract_report(args: argparse.Namespace, batch_sizes: List[int]) -> Dict[str, Any]:
    """Build a smoke/parity readiness report without loading model runtimes."""
    return {
        "api_version": "tamandua.io/inference-benchmark-contract/v1",
        "kind": "InferenceBenchmarkContract",
        "subject": {
            "pytorch_model": args.pytorch_model,
            "onnx_model": args.onnx_model,
            "image_size": args.image_size,
        },
        "execution": {
            "status": "not_run",
            "reason": "Dry-run contract mode does not import PyTorch, load ONNX Runtime, or read raw samples.",
            "batch_sizes": batch_sizes,
            "iterations": args.iterations,
            "accuracy_check": not args.no_accuracy_check,
        },
        "planned_backends": [
            "pytorch_cpu",
            "pytorch_cuda_if_available",
            "onnx_cpu",
            "onnx_cuda_if_available",
            "onnx_tensorrt_if_available",
        ],
        "parity_fixture_inputs": synthetic_parity_inputs(),
        "claim_boundary": (
            "Contract dry run only. Validates benchmark parameters and synthetic parity fixture metadata; "
            "does not execute inference or support performance, accuracy, or parity claims."
        ),
    }


def print_summary(results: Dict[str, Any]):
    """Print benchmark summary."""
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)

    # Print results for batch size 1 (single sample)
    print("\nSingle Sample Latency (batch_size=1):")
    print("-" * 80)
    print(f"{'Backend':<25} {'Mean (ms)':<12} {'P95 (ms)':<12} {'Throughput (samples/s)':<20}")
    print("-" * 80)

    for backend, data in results.items():
        if backend == "accuracy_comparison":
            continue

        if "error" in data:
            print(f"{backend:<25} ERROR: {data['error']}")
            continue

        batch_1_results = data["results"].get("batch_1", {})
        if batch_1_results:
            mean_ms = batch_1_results["mean_ms"]
            p95_ms = batch_1_results["p95_ms"]
            throughput = batch_1_results["throughput"]
            print(f"{backend:<25} {mean_ms:<12.2f} {p95_ms:<12.2f} {throughput:<20.1f}")

    # Print speedup comparison
    print("\n" + "=" * 80)
    print("SPEEDUP vs PyTorch (CPU)")
    print("=" * 80)

    pytorch_cpu_mean = results.get("pytorch_cpu", {}).get("results", {}).get("batch_1", {}).get("mean_ms")
    if pytorch_cpu_mean:
        print(f"{'Backend':<25} {'Speedup':<12}")
        print("-" * 80)

        for backend, data in results.items():
            if backend == "accuracy_comparison" or backend == "pytorch_cpu":
                continue

            if "error" in data:
                continue

            batch_1_results = data["results"].get("batch_1", {})
            if batch_1_results:
                mean_ms = batch_1_results["mean_ms"]
                speedup = pytorch_cpu_mean / mean_ms
                print(f"{backend:<25} {speedup:<12.2f}x")

    # Print accuracy comparison
    if "accuracy_comparison" in results:
        print("\n" + "=" * 80)
        print("ACCURACY COMPARISON (PyTorch vs ONNX)")
        print("=" * 80)
        acc = results["accuracy_comparison"]
        print(f"Samples tested:           {acc['num_samples']}")
        print(f"Prediction agreement:     {acc['prediction_agreement']:.2%}")
        print(f"Mean confidence diff:     {acc['mean_confidence_diff']:.4f}")
        print(f"Max confidence diff:      {acc['max_confidence_diff']:.4f}")

    print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch vs ONNX Runtime inference"
    )
    parser.add_argument(
        "--pytorch-model",
        type=str,
        required=True,
        help="Path to PyTorch model directory",
    )
    parser.add_argument(
        "--onnx-model",
        type=str,
        required=True,
        help="Path to ONNX model file",
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,2,4,8,16",
        help="Comma-separated list of batch sizes (default: 1,2,4,8,16)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Number of iterations per batch size (default: 100)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=64,
        help="Input image size (default: 64)",
    )
    parser.add_argument(
        "--no-accuracy-check",
        action="store_true",
        help="Skip accuracy comparison",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output JSON file for results",
    )
    parser.add_argument(
        "--dry-run-contract",
        action="store_true",
        help="Emit benchmark/parity contract metadata without loading runtimes or model artifacts",
    )

    args = parser.parse_args()

    # Parse batch sizes
    batch_sizes = parse_batch_sizes(args.batch_sizes)

    if args.dry_run_contract:
        results = build_dry_run_contract_report(args, batch_sizes)
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"Dry-run contract saved to: {output_path}")
        else:
            print(json.dumps(results, indent=2))
        return 0

    # Create benchmark
    benchmark = InferenceBenchmark(
        pytorch_model_path=args.pytorch_model,
        onnx_model_path=args.onnx_model,
        image_size=args.image_size,
    )

    # Run benchmark
    results = benchmark.run_full_benchmark(
        batch_sizes=batch_sizes,
        iterations=args.iterations,
        compare_accuracy=(not args.no_accuracy_check),
    )

    # Print summary
    print_summary(results)

    # Save results to file if requested
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
