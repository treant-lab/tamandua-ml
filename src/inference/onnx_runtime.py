"""
ONNX Runtime inference engine with optimized execution providers.

Supports:
- CPU execution (default)
- CUDA execution (NVIDIA GPUs)
- TensorRT execution (NVIDIA GPUs with TensorRT)
- OpenVINO execution (Intel CPUs)
- Dynamic batching for throughput optimization
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import structlog

logger = structlog.get_logger()


class ONNXRuntimeEngine:
    """
    High-performance inference engine using ONNX Runtime.

    Features:
    - Automatic provider selection (TensorRT > CUDA > CPU)
    - Dynamic batching support
    - Session pooling for concurrent inference
    - Detailed performance metrics
    """

    def __init__(
        self,
        model_path: str,
        providers: Optional[List[str]] = None,
        session_options: Optional[Dict[str, Any]] = None,
        enable_profiling: bool = False,
    ):
        """
        Initialize ONNX Runtime engine.

        Args:
            model_path: Path to ONNX model file
            providers: List of execution providers (e.g., ['TensorRT', 'CUDA', 'CPU'])
                      If None, automatically selects best available
            session_options: Additional session configuration options
            enable_profiling: Enable detailed profiling
        """
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime not installed. Install with: pip install onnxruntime"
            )

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.ort = ort
        self.enable_profiling = enable_profiling

        # Determine execution providers
        if providers is None:
            providers = self._auto_select_providers()
        else:
            providers = self._validate_providers(providers)

        self.providers = providers

        # Create session options
        self.sess_options = ort.SessionOptions()

        if session_options:
            for key, value in session_options.items():
                setattr(self.sess_options, key, value)

        # Enable optimizations
        self.sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        if enable_profiling:
            self.sess_options.enable_profiling = True

        # Create inference session
        logger.info(
            "Creating ONNX Runtime session",
            model_path=str(self.model_path),
            providers=self.providers,
        )

        start_time = time.time()
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=self.sess_options,
            providers=self.providers,
        )
        load_time = time.time() - start_time

        # Get model metadata
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_shape = self.session.get_outputs()[0].shape

        # Load additional metadata if available
        self.metadata = self._load_metadata()

        logger.info(
            "ONNX Runtime session created",
            load_time=f"{load_time:.3f}s",
            input_name=self.input_name,
            input_shape=self.input_shape,
            output_name=self.output_name,
            output_shape=self.output_shape,
            provider=self.session.get_providers()[0],
        )

    def _auto_select_providers(self) -> List[str]:
        """
        Automatically select best available execution providers.

        Priority:
        1. TensorRT (fastest for NVIDIA GPUs)
        2. CUDA (NVIDIA GPUs)
        3. OpenVINO (Intel CPUs)
        4. CPU (fallback)
        """
        available = self.ort.get_available_providers()
        logger.debug("Available ONNX Runtime providers", providers=available)

        # Prefer GPU providers
        preferred_order = [
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]

        selected = []
        for provider in preferred_order:
            if provider in available:
                selected.append(provider)
                break

        if not selected:
            selected = ["CPUExecutionProvider"]

        return selected

    def _validate_providers(self, providers: List[str]) -> List[str]:
        """Validate requested providers are available."""
        available = self.ort.get_available_providers()
        validated = []

        for provider in providers:
            if provider in available:
                validated.append(provider)
            else:
                logger.warning(
                    f"Provider {provider} not available, skipping",
                    available_providers=available,
                )

        if not validated:
            logger.warning("No requested providers available, falling back to CPU")
            validated = ["CPUExecutionProvider"]

        return validated

    def _load_metadata(self) -> Dict[str, Any]:
        """Load model metadata from JSON file."""
        metadata_path = self.model_path.with_suffix(".json")

        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
            logger.debug("Model metadata loaded", metadata=metadata)
            return metadata

        logger.debug("No metadata file found")
        return {}

    def predict(
        self,
        input_data: np.ndarray,
        return_raw: bool = False,
    ) -> Dict[str, Any]:
        """
        Run inference on single sample.

        Args:
            input_data: Input array with shape matching model input
            return_raw: Return raw logits instead of probabilities

        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()

        # Ensure correct dtype
        if input_data.dtype != np.float32:
            input_data = input_data.astype(np.float32)

        # Ensure correct shape
        if len(input_data.shape) == 3:
            # Add batch dimension
            input_data = np.expand_dims(input_data, axis=0)

        # Run inference
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_data},
        )

        output = outputs[0]
        inference_time = (time.time() - start_time) * 1000

        if return_raw:
            return {
                "output": output,
                "inference_time_ms": inference_time,
            }

        # Post-process results
        probabilities = output[0]  # Remove batch dimension
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class])

        # Get class name if available in metadata
        class_name = None
        if "classes" in self.metadata and predicted_class < len(self.metadata["classes"]):
            class_name = self.metadata["classes"][predicted_class]

        return {
            "prediction": class_name or predicted_class,
            "confidence": confidence,
            "probabilities": probabilities.tolist(),
            "inference_time_ms": inference_time,
        }

    def predict_batch(
        self,
        input_batch: np.ndarray,
        return_raw: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Run inference on batch of samples.

        Args:
            input_batch: Batch of inputs [B, C, H, W]
            return_raw: Return raw logits

        Returns:
            List of prediction results
        """
        start_time = time.time()

        # Ensure correct dtype
        if input_batch.dtype != np.float32:
            input_batch = input_batch.astype(np.float32)

        # Run batch inference
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_batch},
        )

        output = outputs[0]
        total_time = (time.time() - start_time) * 1000
        per_sample_time = total_time / len(input_batch)

        if return_raw:
            return [
                {
                    "output": output[i],
                    "inference_time_ms": per_sample_time,
                }
                for i in range(len(output))
            ]

        # Post-process batch results
        results = []
        for i, probabilities in enumerate(output):
            predicted_class = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_class])

            # Get class name if available
            class_name = None
            if "classes" in self.metadata and predicted_class < len(self.metadata["classes"]):
                class_name = self.metadata["classes"][predicted_class]

            results.append({
                "prediction": class_name or predicted_class,
                "confidence": confidence,
                "probabilities": probabilities.tolist(),
                "inference_time_ms": per_sample_time,
            })

        logger.debug(
            "Batch inference completed",
            batch_size=len(input_batch),
            total_time_ms=total_time,
            avg_time_ms=per_sample_time,
        )

        return results

    def warmup(self, num_iterations: int = 10) -> float:
        """
        Warm up the model with dummy inputs.

        Args:
            num_iterations: Number of warmup iterations

        Returns:
            Average warmup time in milliseconds
        """
        logger.info("Warming up ONNX Runtime session", iterations=num_iterations)

        # Create dummy input
        input_shape = [s if isinstance(s, int) else 1 for s in self.input_shape]
        dummy_input = np.random.randn(*input_shape).astype(np.float32)

        times = []
        for _ in range(num_iterations):
            start = time.time()
            self.session.run([self.output_name], {self.input_name: dummy_input})
            times.append((time.time() - start) * 1000)

        avg_time = sum(times) / len(times)
        logger.info(f"Warmup complete: {avg_time:.2f}ms average")

        return avg_time

    def get_profiling_data(self) -> Optional[str]:
        """
        Get profiling data if profiling was enabled.

        Returns:
            Path to profiling data file
        """
        if not self.enable_profiling:
            logger.warning("Profiling not enabled")
            return None

        try:
            profile_file = self.session.end_profiling()
            logger.info(f"Profiling data saved to: {profile_file}")
            return profile_file
        except Exception as e:
            logger.error(f"Failed to get profiling data: {e}")
            return None

    def benchmark(
        self,
        num_iterations: int = 100,
        batch_sizes: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Benchmark inference performance.

        Args:
            num_iterations: Number of iterations per batch size
            batch_sizes: List of batch sizes to test

        Returns:
            Benchmark results
        """
        if batch_sizes is None:
            batch_sizes = [1, 2, 4, 8, 16]

        logger.info(
            "Starting benchmark",
            iterations=num_iterations,
            batch_sizes=batch_sizes,
        )

        results = {}

        for batch_size in batch_sizes:
            # Create dummy batch
            input_shape = [
                batch_size if i == 0 else (s if isinstance(s, int) else 64)
                for i, s in enumerate(self.input_shape)
            ]
            dummy_batch = np.random.randn(*input_shape).astype(np.float32)

            # Benchmark
            times = []
            for _ in range(num_iterations):
                start = time.time()
                self.session.run([self.output_name], {self.input_name: dummy_batch})
                times.append((time.time() - start) * 1000)

            # Calculate statistics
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
                f"Batch size {batch_size}",
                mean_ms=f"{results[f'batch_{batch_size}']['mean_ms']:.2f}",
                throughput=f"{results[f'batch_{batch_size}']['throughput']:.1f} samples/s",
            )

        return {
            "provider": self.session.get_providers()[0],
            "model_path": str(self.model_path),
            "num_iterations": num_iterations,
            "results": results,
        }

    def get_io_info(self) -> Dict[str, Any]:
        """Get input/output tensor information."""
        inputs = []
        for inp in self.session.get_inputs():
            inputs.append({
                "name": inp.name,
                "shape": inp.shape,
                "type": inp.type,
            })

        outputs = []
        for out in self.session.get_outputs():
            outputs.append({
                "name": out.name,
                "shape": out.shape,
                "type": out.type,
            })

        return {
            "inputs": inputs,
            "outputs": outputs,
            "provider": self.session.get_providers()[0],
        }
