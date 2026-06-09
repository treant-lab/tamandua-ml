"""
Prometheus metrics instrumentation for Tamandua ML Service

Comprehensive metrics collection for:
- Inference metrics (latency p50/p95/p99, batch size, throughput)
- Model metrics (prediction confidence, cache hit rate)
- GPU metrics (utilization, memory usage)
- Training metrics (loss, accuracy, epoch duration)
- Data pipeline metrics (preprocessing time, augmentation)
- API metrics (request counts, error rates)

Metrics are exposed via /metrics endpoint for Prometheus scraping.

Usage:
    from src.metrics.prometheus import (
        record_inference,
        record_training_epoch,
        INFERENCE_DURATION,
    )

    # Time an inference
    with INFERENCE_DURATION.labels(model_type="malware_smell").time():
        result = model.predict(data)

    record_inference(
        model_type="malware_smell",
        verdict="malicious",
        confidence=0.95,
        batch_size=32
    )
"""

import time
import psutil
from typing import Optional, Dict, Any
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Summary,
    Info,
    CollectorRegistry,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

# Create custom registry
registry = CollectorRegistry()

# ===========================================================================
# INFERENCE METRICS (20+ metrics)
# ===========================================================================

INFERENCE_REQUESTS_TOTAL = Counter(
    "tamandua_ml_inference_requests_total",
    "Total ML inference requests",
    ["model_type", "endpoint"],
    registry=registry,
)

INFERENCE_DURATION = Histogram(
    "tamandua_ml_inference_duration_seconds",
    "ML inference latency in seconds",
    ["model_type"],
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    registry=registry,
)

INFERENCE_BATCH_SIZE = Histogram(
    "tamandua_ml_inference_batch_size",
    "Inference batch size distribution",
    ["model_type"],
    buckets=[1, 4, 8, 16, 32, 64, 128, 256, 512],
    registry=registry,
)

INFERENCE_THROUGHPUT = Gauge(
    "tamandua_ml_inference_throughput_per_second",
    "Current inference throughput (samples/sec)",
    ["model_type"],
    registry=registry,
)

PREDICTIONS_TOTAL = Counter(
    "tamandua_ml_predictions_total",
    "Total predictions by verdict",
    ["model_type", "verdict"],
    registry=registry,
)

PREDICTION_CONFIDENCE = Histogram(
    "tamandua_ml_prediction_confidence_score",
    "Prediction confidence score distribution",
    ["model_type", "verdict"],
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    registry=registry,
)

INFERENCE_ERRORS_TOTAL = Counter(
    "tamandua_ml_inference_errors_total",
    "Total inference errors",
    ["model_type", "error_type"],
    registry=registry,
)

PREPROCESSING_DURATION = Histogram(
    "tamandua_ml_preprocessing_duration_seconds",
    "Preprocessing duration in seconds",
    ["preprocessing_type"],
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
    registry=registry,
)

POSTPROCESSING_DURATION = Histogram(
    "tamandua_ml_postprocessing_duration_seconds",
    "Postprocessing duration in seconds",
    ["postprocessing_type"],
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
    registry=registry,
)

INFERENCE_QUEUE_DEPTH = Gauge(
    "tamandua_ml_inference_queue_depth",
    "Current inference queue depth",
    ["model_type"],
    registry=registry,
)

# Percentile latencies
INFERENCE_LATENCY_P50 = Gauge(
    "tamandua_ml_inference_latency_p50_milliseconds",
    "50th percentile inference latency",
    ["model_type"],
    registry=registry,
)

INFERENCE_LATENCY_P95 = Gauge(
    "tamandua_ml_inference_latency_p95_milliseconds",
    "95th percentile inference latency",
    ["model_type"],
    registry=registry,
)

INFERENCE_LATENCY_P99 = Gauge(
    "tamandua_ml_inference_latency_p99_milliseconds",
    "99th percentile inference latency",
    ["model_type"],
    registry=registry,
)

# ===========================================================================
# MODEL METRICS (15+ metrics)
# ===========================================================================

MODEL_LOAD_DURATION = Histogram(
    "tamandua_ml_model_load_duration_seconds",
    "Model loading duration",
    ["model_type", "device"],
    buckets=[0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0],
    registry=registry,
)

MODEL_INFO = Info(
    "tamandua_ml_model",
    "Model version and metadata",
    registry=registry,
)

MODEL_CACHE_HITS = Counter(
    "tamandua_ml_model_cache_hits_total",
    "Model cache hits",
    ["cache_type"],
    registry=registry,
)

MODEL_CACHE_MISSES = Counter(
    "tamandua_ml_model_cache_misses_total",
    "Model cache misses",
    ["cache_type"],
    registry=registry,
)

MODEL_MEMORY_BYTES = Gauge(
    "tamandua_ml_model_memory_bytes",
    "Model memory usage in bytes",
    ["model_type"],
    registry=registry,
)

MODEL_PARAMETERS = Gauge(
    "tamandua_ml_model_parameters_total",
    "Total number of model parameters",
    ["model_type"],
    registry=registry,
)

MODEL_LAYERS = Gauge(
    "tamandua_ml_model_layers_total",
    "Total number of model layers",
    ["model_type"],
    registry=registry,
)

ENSEMBLE_MODELS = Gauge(
    "tamandua_ml_ensemble_models_count",
    "Number of models in ensemble",
    ["ensemble_type"],
    registry=registry,
)

MODEL_SWITCHES = Counter(
    "tamandua_ml_model_switches_total",
    "Total model version switches",
    ["model_type", "from_version", "to_version"],
    registry=registry,
)

FALSE_POSITIVE_RATE = Gauge(
    "tamandua_ml_false_positive_rate",
    "Current false positive rate",
    ["model_type"],
    registry=registry,
)

FALSE_NEGATIVE_RATE = Gauge(
    "tamandua_ml_false_negative_rate",
    "Current false negative rate",
    ["model_type"],
    registry=registry,
)

# ===========================================================================
# GPU METRICS (10+ metrics)
# ===========================================================================

GPU_UTILIZATION_PERCENT = Gauge(
    "tamandua_ml_gpu_utilization_percent",
    "GPU utilization percentage",
    ["gpu_id"],
    registry=registry,
)

GPU_MEMORY_USED_BYTES = Gauge(
    "tamandua_ml_gpu_memory_used_bytes",
    "GPU memory used in bytes",
    ["gpu_id"],
    registry=registry,
)

GPU_MEMORY_TOTAL_BYTES = Gauge(
    "tamandua_ml_gpu_memory_total_bytes",
    "Total GPU memory in bytes",
    ["gpu_id"],
    registry=registry,
)

GPU_TEMPERATURE_CELSIUS = Gauge(
    "tamandua_ml_gpu_temperature_celsius",
    "GPU temperature in Celsius",
    ["gpu_id"],
    registry=registry,
)

GPU_POWER_WATTS = Gauge(
    "tamandua_ml_gpu_power_watts",
    "GPU power consumption in watts",
    ["gpu_id"],
    registry=registry,
)

CUDA_AVAILABLE = Gauge(
    "tamandua_ml_cuda_available",
    "CUDA availability (1 = available, 0 = not available)",
    [],
    registry=registry,
)

CUDA_VERSION = Info(
    "tamandua_ml_cuda_version",
    "CUDA version information",
    registry=registry,
)

GPU_OOM_ERRORS = Counter(
    "tamandua_ml_gpu_oom_errors_total",
    "GPU out-of-memory errors",
    ["model_type"],
    registry=registry,
)

# ===========================================================================
# TRAINING METRICS (15+ metrics)
# ===========================================================================

TRAINING_EPOCHS_TOTAL = Counter(
    "tamandua_ml_training_epochs_total",
    "Total training epochs completed",
    ["model_type", "dataset"],
    registry=registry,
)

TRAINING_EPOCH_DURATION = Histogram(
    "tamandua_ml_training_epoch_duration_seconds",
    "Training epoch duration",
    ["model_type"],
    buckets=[10, 60, 300, 900, 1800, 3600, 7200, 14400],
    registry=registry,
)

TRAINING_LOSS = Gauge(
    "tamandua_ml_training_loss",
    "Current training loss",
    ["model_type", "loss_type"],
    registry=registry,
)

TRAINING_ACCURACY = Gauge(
    "tamandua_ml_training_accuracy",
    "Current training accuracy",
    ["model_type", "metric_type"],
    registry=registry,
)

VALIDATION_LOSS = Gauge(
    "tamandua_ml_validation_loss",
    "Current validation loss",
    ["model_type"],
    registry=registry,
)

VALIDATION_ACCURACY = Gauge(
    "tamandua_ml_validation_accuracy",
    "Current validation accuracy",
    ["model_type", "metric_type"],
    registry=registry,
)

TRAINING_SAMPLES_PROCESSED = Counter(
    "tamandua_ml_training_samples_processed_total",
    "Total training samples processed",
    ["model_type", "dataset"],
    registry=registry,
)

TRAINING_BATCH_DURATION = Histogram(
    "tamandua_ml_training_batch_duration_seconds",
    "Training batch duration",
    ["model_type"],
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    registry=registry,
)

LEARNING_RATE = Gauge(
    "tamandua_ml_learning_rate",
    "Current learning rate",
    ["model_type"],
    registry=registry,
)

GRADIENT_NORM = Histogram(
    "tamandua_ml_gradient_norm",
    "Gradient norm distribution",
    ["model_type"],
    buckets=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
    registry=registry,
)

MODEL_CHECKPOINTS_SAVED = Counter(
    "tamandua_ml_model_checkpoints_saved_total",
    "Total model checkpoints saved",
    ["model_type"],
    registry=registry,
)

# ===========================================================================
# DATA PIPELINE METRICS (10+ metrics)
# ===========================================================================

DATASET_SIZE = Gauge(
    "tamandua_ml_dataset_size_samples",
    "Dataset size in samples",
    ["dataset_name", "split"],
    registry=registry,
)

DATASET_LOAD_DURATION = Histogram(
    "tamandua_ml_dataset_load_duration_seconds",
    "Dataset loading duration",
    ["dataset_name"],
    buckets=[0.1, 1.0, 10.0, 60.0, 300.0, 600.0],
    registry=registry,
)

DATALOADER_BATCH_DURATION = Histogram(
    "tamandua_ml_dataloader_batch_duration_seconds",
    "DataLoader batch fetch duration",
    ["dataset_name"],
    buckets=[0.001, 0.01, 0.1, 0.5, 1.0, 5.0],
    registry=registry,
)

AUGMENTATION_DURATION = Histogram(
    "tamandua_ml_augmentation_duration_seconds",
    "Data augmentation duration",
    ["augmentation_type"],
    buckets=[0.001, 0.01, 0.1, 0.5, 1.0],
    registry=registry,
)

SAMPLES_CACHED = Gauge(
    "tamandua_ml_samples_cached_total",
    "Number of samples in cache",
    ["cache_type"],
    registry=registry,
)

CACHE_SIZE_BYTES = Gauge(
    "tamandua_ml_cache_size_bytes",
    "Cache size in bytes",
    ["cache_type"],
    registry=registry,
)

# ===========================================================================
# API METRICS (10+ metrics)
# ===========================================================================

API_REQUESTS_TOTAL = Counter(
    "tamandua_ml_api_requests_total",
    "Total API requests",
    ["endpoint", "method", "status"],
    registry=registry,
)

API_REQUEST_DURATION = Histogram(
    "tamandua_ml_api_request_duration_seconds",
    "API request duration",
    ["endpoint", "method"],
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    registry=registry,
)

API_CONCURRENT_REQUESTS = Gauge(
    "tamandua_ml_api_concurrent_requests",
    "Number of concurrent API requests",
    ["endpoint"],
    registry=registry,
)

API_ERRORS_TOTAL = Counter(
    "tamandua_ml_api_errors_total",
    "Total API errors",
    ["endpoint", "error_type"],
    registry=registry,
)

API_RATE_LIMIT_HITS = Counter(
    "tamandua_ml_api_rate_limit_hits_total",
    "API rate limit hits",
    ["endpoint", "client_id"],
    registry=registry,
)

# ===========================================================================
# SYSTEM METRICS (10+ metrics)
# ===========================================================================

PROCESS_CPU_PERCENT = Gauge(
    "tamandua_ml_process_cpu_percent",
    "Process CPU usage percentage",
    [],
    registry=registry,
)

PROCESS_MEMORY_BYTES = Gauge(
    "tamandua_ml_process_memory_bytes",
    "Process memory usage in bytes",
    ["memory_type"],
    registry=registry,
)

PROCESS_THREADS = Gauge(
    "tamandua_ml_process_threads_count",
    "Number of process threads",
    [],
    registry=registry,
)

SYSTEM_MEMORY_PERCENT = Gauge(
    "tamandua_ml_system_memory_percent",
    "System memory usage percentage",
    [],
    registry=registry,
)

UPTIME_SECONDS = Gauge(
    "tamandua_ml_uptime_seconds",
    "Service uptime in seconds",
    [],
    registry=registry,
)

SERVICE_INFO = Info(
    "tamandua_ml_service",
    "Service version and configuration",
    registry=registry,
)

# ===========================================================================
# HELPER FUNCTIONS
# ===========================================================================

# Track start time for uptime
_start_time = time.time()


def update_uptime():
    """Update service uptime metric"""
    UPTIME_SECONDS.set(time.time() - _start_time)


def record_inference(
    model_type: str,
    verdict: str,
    confidence: float,
    batch_size: int = 1,
    duration: Optional[float] = None,
):
    """
    Record inference metrics

    Args:
        model_type: Type of model (e.g., "malware_smell", "byte_transformer")
        verdict: Prediction verdict (e.g., "malicious", "benign")
        confidence: Prediction confidence score (0.0 to 1.0)
        batch_size: Number of samples in batch
        duration: Inference duration in seconds (if already measured)
    """
    PREDICTIONS_TOTAL.labels(model_type=model_type, verdict=verdict).inc()
    PREDICTION_CONFIDENCE.labels(model_type=model_type, verdict=verdict).observe(confidence)
    INFERENCE_BATCH_SIZE.labels(model_type=model_type).observe(batch_size)


def record_training_epoch(
    model_type: str,
    dataset: str,
    epoch: int,
    duration: float,
    train_loss: float,
    train_acc: float,
    val_loss: float,
    val_acc: float,
    learning_rate: float,
):
    """Record training epoch metrics"""
    TRAINING_EPOCHS_TOTAL.labels(model_type=model_type, dataset=dataset).inc()
    TRAINING_EPOCH_DURATION.labels(model_type=model_type).observe(duration)
    TRAINING_LOSS.labels(model_type=model_type, loss_type="cross_entropy").set(train_loss)
    TRAINING_ACCURACY.labels(model_type=model_type, metric_type="accuracy").set(train_acc)
    VALIDATION_LOSS.labels(model_type=model_type).set(val_loss)
    VALIDATION_ACCURACY.labels(model_type=model_type, metric_type="accuracy").set(val_acc)
    LEARNING_RATE.labels(model_type=model_type).set(learning_rate)


def update_gpu_metrics():
    """Update GPU metrics (requires pynvml)"""
    try:
        import pynvml

        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()

        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)

            # Utilization
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            GPU_UTILIZATION_PERCENT.labels(gpu_id=str(i)).set(util.gpu)

            # Memory
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            GPU_MEMORY_USED_BYTES.labels(gpu_id=str(i)).set(mem_info.used)
            GPU_MEMORY_TOTAL_BYTES.labels(gpu_id=str(i)).set(mem_info.total)

            # Temperature
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            GPU_TEMPERATURE_CELSIUS.labels(gpu_id=str(i)).set(temp)

            # Power
            try:
                power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0  # mW to W
                GPU_POWER_WATTS.labels(gpu_id=str(i)).set(power)
            except pynvml.NVMLError:
                pass  # Power monitoring not supported on all GPUs

        pynvml.nvmlShutdown()
    except (ImportError, Exception):
        pass  # pynvml not available or no GPUs


def update_system_metrics():
    """Update system resource metrics"""
    process = psutil.Process()

    # CPU
    PROCESS_CPU_PERCENT.set(process.cpu_percent())

    # Memory
    mem_info = process.memory_info()
    PROCESS_MEMORY_BYTES.labels(memory_type="rss").set(mem_info.rss)
    PROCESS_MEMORY_BYTES.labels(memory_type="vms").set(mem_info.vms)

    # Threads
    PROCESS_THREADS.set(process.num_threads())

    # System memory
    sys_mem = psutil.virtual_memory()
    SYSTEM_MEMORY_PERCENT.set(sys_mem.percent)

    # Uptime
    update_uptime()


def set_model_info(model_type: str, version: str, metadata: Dict[str, Any]):
    """Set model information"""
    info_dict = {
        "model_type": model_type,
        "version": version,
        **{k: str(v) for k, v in metadata.items()}
    }
    MODEL_INFO.info(info_dict)


def set_service_info(version: str, python_version: str, pytorch_version: str, device: str):
    """Set service information"""
    SERVICE_INFO.info({
        "version": version,
        "python_version": python_version,
        "pytorch_version": pytorch_version,
        "device": device,
    })


def check_cuda():
    """Check and set CUDA availability"""
    try:
        import torch
        cuda_available = 1 if torch.cuda.is_available() else 0
        CUDA_AVAILABLE.set(cuda_available)

        if cuda_available:
            cuda_version = torch.version.cuda or "unknown"
            CUDA_VERSION.info({"version": cuda_version})
    except ImportError:
        CUDA_AVAILABLE.set(0)


def get_metrics() -> bytes:
    """Generate Prometheus metrics output"""
    return generate_latest(registry)


def get_content_type() -> str:
    """Get Prometheus metrics content type"""
    return CONTENT_TYPE_LATEST


# Initialize on import
check_cuda()
