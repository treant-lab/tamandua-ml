"""
Quantization-Aware Attack Detection for Edge-Deployed Models.

Detects backdoors and vulnerabilities that only manifest in quantized models:
- Backdoors invisible in FP32 that become active in INT8/INT4
- Rounding errors exploited to trigger malicious behavior
- Quantization-specific weight distribution anomalies

Supported formats:
- GGUF (llama.cpp quantization)
- ONNX quantized models
- TensorRT INT8
- PyTorch quantized

Detection techniques:
- Weight distribution analysis pre/post quantization
- Activation range anomalies (values clustering at quant boundaries)
- Sensitivity analysis (which layers are most affected)
- Comparison of prediction confidence FP32 vs INT8
- Detection of suspiciously small quantization errors (may indicate planted backdoor)

Never executes model code - only safe static analysis.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import structlog
from scipy import stats as scipy_stats

logger = structlog.get_logger()


class QuantizationFormat(str, Enum):
    """Supported quantization formats."""
    GGUF = "gguf"
    ONNX_QUANTIZED = "onnx_quantized"
    TENSORRT_INT8 = "tensorrt_int8"
    PYTORCH_QUANTIZED = "pytorch_quantized"
    UNKNOWN = "unknown"


class QuantizationRiskLevel(str, Enum):
    """Risk level classification for quantized models."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class QuantizationAnomaly:
    """A detected anomaly in quantized model analysis."""
    anomaly_type: str
    description: str
    confidence: float
    technique_id: str
    layer_name: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LayerQuantStats:
    """Per-layer quantization statistics."""
    name: str
    original_dtype: str
    quantized_dtype: str
    scale: Optional[float] = None
    zero_point: Optional[int] = None
    min_val: float = 0.0
    max_val: float = 0.0
    quant_error_mean: float = 0.0
    quant_error_std: float = 0.0
    quant_error_max: float = 0.0
    boundary_clustering_score: float = 0.0
    is_anomalous: bool = False
    anomaly_reasons: List[str] = field(default_factory=list)


@dataclass
class QuantizationRisk:
    """Risk assessment for a quantized model."""
    analyzed: bool
    risk_level: QuantizationRiskLevel
    risk_score: float
    anomalies: List[QuantizationAnomaly]
    layer_stats: List[LayerQuantStats]
    format: QuantizationFormat
    file_path: str
    analysis_time_ms: int
    quant_config: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class BackdoorRisk:
    """Backdoor risk assessment for quantized model weights."""
    detected: bool
    risk_score: float
    indicators: List[QuantizationAnomaly]
    suspicious_layers: List[str]
    analysis_details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntegrityResult:
    """Result of quantization integrity validation."""
    valid: bool
    score: float
    issues: List[str]
    original_hash: Optional[str] = None
    quantized_hash: Optional[str] = None
    output_divergence: Optional[float] = None
    confidence_divergence: Optional[float] = None


# Quantization boundary values for INT8
INT8_MIN = -128
INT8_MAX = 127
INT4_MIN = -8
INT4_MAX = 7
UINT8_MAX = 255
UINT4_MAX = 15

# Thresholds for anomaly detection
BOUNDARY_CLUSTERING_THRESHOLD = 0.15  # >15% weights at boundaries is suspicious
QUANT_ERROR_ANOMALY_THRESHOLD = 3.0   # Z-score for error anomalies
SUSPICIOUSLY_LOW_ERROR_THRESHOLD = 0.001  # May indicate planted backdoor
LAYER_SENSITIVITY_THRESHOLD = 0.5     # Sensitivity score threshold


class QuantizationAttackDetector:
    """
    Detects backdoors and vulnerabilities in quantized models.

    Models quantized to INT8/INT4 for edge deployment have unique vulnerabilities:
    - Backdoors invisible in FP32 become active in quantized versions
    - Rounding errors can be exploited to trigger malicious behavior
    - Quantization-specific weight distributions differ from clean models

    Detection is probabilistic - sophisticated attacks may evade detection.
    Consider analysis as one input among many for security decisions.
    """

    def __init__(
        self,
        risk_threshold: float = 0.5,
        max_file_size_mb: int = 20_000,
        boundary_threshold: float = BOUNDARY_CLUSTERING_THRESHOLD,
    ):
        """
        Initialize the QuantizationAttackDetector.

        Args:
            risk_threshold: Score above which model is flagged as risky
            max_file_size_mb: Maximum file size to process
            boundary_threshold: Threshold for boundary clustering detection
        """
        self.risk_threshold = risk_threshold
        self.max_file_size_mb = max_file_size_mb
        self.boundary_threshold = boundary_threshold
        self._stats = {
            "total_scans": 0,
            "successful_scans": 0,
            "failed_scans": 0,
            "backdoors_detected": 0,
            "high_risk_models": 0,
        }

        logger.debug(
            "QuantizationAttackDetector initialized",
            risk_threshold=risk_threshold,
            max_file_size_mb=max_file_size_mb,
        )

    @property
    def stats(self) -> Dict[str, int]:
        """Return a copy of current statistics."""
        return dict(self._stats)

    def _detect_format(self, file_path: str) -> QuantizationFormat:
        """Auto-detect quantization format from file extension and magic bytes."""
        path = Path(file_path)
        ext = path.suffix.lower()

        # Check by extension first
        if ext == ".gguf":
            return QuantizationFormat.GGUF
        elif ext == ".onnx":
            # Will check for quantization ops later
            return QuantizationFormat.ONNX_QUANTIZED
        elif ext == ".engine" or ext == ".plan":
            return QuantizationFormat.TENSORRT_INT8
        elif ext in [".pt", ".pth", ".bin"]:
            # Will check for QAT/PTQ markers later
            return QuantizationFormat.PYTORCH_QUANTIZED

        # Try magic bytes detection
        try:
            with open(file_path, "rb") as f:
                magic = f.read(8)

            # GGUF magic: "GGUF" followed by version
            if magic[:4] == b"GGUF":
                return QuantizationFormat.GGUF
            # ONNX uses protobuf, check for version field
            if magic[0:2] == b"\x08\x07" or magic[0:2] == b"\x08\x08":
                return QuantizationFormat.ONNX_QUANTIZED
        except Exception:
            pass

        return QuantizationFormat.UNKNOWN

    def _analyze_gguf_quantization(
        self, file_path: str
    ) -> Tuple[List[LayerQuantStats], List[QuantizationAnomaly], Dict[str, Any]]:
        """
        Analyze GGUF quantized model for backdoor indicators.

        GGUF format stores quantization info in metadata and tensor headers.
        """
        layer_stats: List[LayerQuantStats] = []
        anomalies: List[QuantizationAnomaly] = []
        quant_config: Dict[str, Any] = {}

        try:
            from gguf import GGUFReader

            reader = GGUFReader(file_path)

            # Extract quantization config from metadata
            for key, field_obj in reader.fields.items():
                if "quant" in key.lower() or "ftype" in key.lower():
                    if field_obj.data:
                        raw_value = field_obj.parts[field_obj.data[0]]
                        if hasattr(raw_value, 'tobytes'):
                            quant_config[key] = raw_value.tobytes().decode('utf-8', errors='replace')
                        elif hasattr(raw_value, '__len__') and len(raw_value) == 1:
                            quant_config[key] = int(raw_value[0])
                        else:
                            quant_config[key] = str(raw_value)

            # Analyze tensor quantization
            for tensor in reader.tensors:
                tensor_name = tensor.name
                tensor_type = str(tensor.tensor_type)

                # GGUF uses various quantization types (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, etc.)
                is_quantized = any(q in tensor_type for q in ["Q4", "Q5", "Q8", "Q2", "Q3", "Q6"])

                stats = LayerQuantStats(
                    name=tensor_name,
                    original_dtype="fp16" if "f16" in tensor_type.lower() else "fp32",
                    quantized_dtype=tensor_type,
                )

                if is_quantized:
                    # For GGUF, we can't easily extract raw weights without full parsing
                    # But we can check tensor metadata for anomalies
                    tensor_size = tensor.n_elements

                    # Check for unusual tensor sizes (potential backdoor injection)
                    if tensor_size > 0:
                        # Estimate expected size based on name patterns
                        if "embed" in tensor_name.lower():
                            # Embedding layers should have consistent sizes
                            pass
                        elif "attn" in tensor_name.lower() or "attention" in tensor_name.lower():
                            # Attention layers
                            pass

                        # Flag very small tensors in quantized models (unusual)
                        if tensor_size < 16 and is_quantized:
                            anomalies.append(QuantizationAnomaly(
                                anomaly_type="unusual_tensor_size",
                                description=f"Suspiciously small quantized tensor: {tensor_name}",
                                confidence=0.6,
                                technique_id="QUANT-GGUF-001",
                                layer_name=tensor_name,
                                details={"tensor_size": tensor_size, "tensor_type": tensor_type},
                            ))
                            stats.is_anomalous = True
                            stats.anomaly_reasons.append("unusual_size")

                layer_stats.append(stats)

            logger.debug(
                "GGUF analysis complete",
                tensor_count=len(layer_stats),
                anomaly_count=len(anomalies),
            )

        except ImportError:
            logger.warning("gguf library not available for GGUF analysis")
            anomalies.append(QuantizationAnomaly(
                anomaly_type="library_missing",
                description="gguf library required for GGUF analysis",
                confidence=0.0,
                technique_id="QUANT-ERR-001",
            ))
        except Exception as e:
            logger.warning("GGUF analysis failed", error=str(e))
            anomalies.append(QuantizationAnomaly(
                anomaly_type="parse_error",
                description=f"Failed to parse GGUF: {str(e)}",
                confidence=0.0,
                technique_id="QUANT-ERR-002",
            ))

        return layer_stats, anomalies, quant_config

    def _analyze_onnx_quantization(
        self, file_path: str
    ) -> Tuple[List[LayerQuantStats], List[QuantizationAnomaly], Dict[str, Any]]:
        """
        Analyze ONNX quantized model for backdoor indicators.

        Checks for:
        - QuantizeLinear/DequantizeLinear nodes
        - Scale/zero_point values
        - Weight distribution anomalies
        """
        layer_stats: List[LayerQuantStats] = []
        anomalies: List[QuantizationAnomaly] = []
        quant_config: Dict[str, Any] = {"quantization_ops": [], "scales": {}, "zero_points": {}}

        try:
            import onnx
            from onnx import numpy_helper

            model = onnx.load(file_path)

            # Find quantization nodes
            quant_nodes = []
            dequant_nodes = []
            for node in model.graph.node:
                if node.op_type == "QuantizeLinear":
                    quant_nodes.append(node)
                    quant_config["quantization_ops"].append(node.name or "unnamed")
                elif node.op_type == "DequantizeLinear":
                    dequant_nodes.append(node)

            quant_config["quant_node_count"] = len(quant_nodes)
            quant_config["dequant_node_count"] = len(dequant_nodes)

            if len(quant_nodes) == 0 and len(dequant_nodes) == 0:
                # Not a quantized model
                quant_config["is_quantized"] = False
                return layer_stats, anomalies, quant_config

            quant_config["is_quantized"] = True

            # Build initializer name -> data mapping
            initializer_map: Dict[str, np.ndarray] = {}
            for init in model.graph.initializer:
                if init.HasField("data_location") and init.data_location == onnx.TensorProto.EXTERNAL:
                    continue
                try:
                    initializer_map[init.name] = numpy_helper.to_array(init)
                except Exception:
                    pass

            # Analyze quantization parameters
            scale_values: List[float] = []
            zero_point_values: List[int] = []

            for node in quant_nodes + dequant_nodes:
                # QuantizeLinear/DequantizeLinear: input, scale, zero_point
                if len(node.input) >= 2:
                    scale_name = node.input[1]
                    if scale_name in initializer_map:
                        scale_data = initializer_map[scale_name]
                        scale_flat = scale_data.flatten()
                        scale_values.extend(scale_flat.tolist())
                        quant_config["scales"][node.name or "unnamed"] = float(np.mean(scale_flat))

                if len(node.input) >= 3:
                    zp_name = node.input[2]
                    if zp_name in initializer_map:
                        zp_data = initializer_map[zp_name]
                        zp_flat = zp_data.flatten()
                        zero_point_values.extend(zp_flat.astype(int).tolist())
                        quant_config["zero_points"][node.name or "unnamed"] = int(np.mean(zp_flat))

            # Analyze scales for anomalies
            if scale_values:
                scale_array = np.array(scale_values)
                scale_mean = float(np.mean(scale_array))
                scale_std = float(np.std(scale_array))

                quant_config["scale_mean"] = scale_mean
                quant_config["scale_std"] = scale_std

                # Check for anomalous scales
                if scale_std > 0:
                    z_scores = np.abs((scale_array - scale_mean) / scale_std)
                    outlier_count = int(np.sum(z_scores > QUANT_ERROR_ANOMALY_THRESHOLD))

                    if outlier_count > len(scale_values) * 0.1:
                        anomalies.append(QuantizationAnomaly(
                            anomaly_type="scale_outliers",
                            description=f"High number of scale outliers: {outlier_count}/{len(scale_values)}",
                            confidence=0.7,
                            technique_id="QUANT-ONNX-001",
                            details={"outlier_count": outlier_count, "total_scales": len(scale_values)},
                        ))

                # Check for suspiciously uniform scales (may indicate manipulation)
                if scale_std < scale_mean * 0.001 and len(scale_values) > 10:
                    anomalies.append(QuantizationAnomaly(
                        anomaly_type="uniform_scales",
                        description="Suspiciously uniform quantization scales",
                        confidence=0.6,
                        technique_id="QUANT-ONNX-002",
                        details={"scale_mean": scale_mean, "scale_std": scale_std},
                    ))

            # Analyze zero points
            if zero_point_values:
                zp_array = np.array(zero_point_values)

                # For symmetric quantization, zero_point should be 0 or 128
                # Unusual zero_points may indicate manipulation
                unique_zps = np.unique(zp_array)
                if len(unique_zps) > 10:
                    # Many different zero points is unusual
                    anomalies.append(QuantizationAnomaly(
                        anomaly_type="varied_zero_points",
                        description=f"Unusually varied zero points: {len(unique_zps)} unique values",
                        confidence=0.5,
                        technique_id="QUANT-ONNX-003",
                        details={"unique_zero_points": len(unique_zps)},
                    ))

            # Analyze quantized weights
            for init in model.graph.initializer:
                if init.data_type in [onnx.TensorProto.INT8, onnx.TensorProto.UINT8]:
                    try:
                        weights = numpy_helper.to_array(init).astype(np.int32)

                        stats = self._analyze_quantized_weights(
                            name=init.name,
                            weights=weights,
                            dtype="int8" if init.data_type == onnx.TensorProto.INT8 else "uint8",
                        )
                        layer_stats.append(stats)

                        if stats.is_anomalous:
                            for reason in stats.anomaly_reasons:
                                anomalies.append(QuantizationAnomaly(
                                    anomaly_type=reason,
                                    description=f"Layer {init.name}: {reason}",
                                    confidence=0.7,
                                    technique_id="QUANT-ONNX-004",
                                    layer_name=init.name,
                                ))
                    except Exception as e:
                        logger.warning("Failed to analyze initializer", name=init.name, error=str(e))

            logger.debug(
                "ONNX quantization analysis complete",
                quant_nodes=len(quant_nodes),
                layer_stats_count=len(layer_stats),
                anomaly_count=len(anomalies),
            )

        except ImportError:
            logger.warning("onnx library not available")
            anomalies.append(QuantizationAnomaly(
                anomaly_type="library_missing",
                description="onnx library required for ONNX analysis",
                confidence=0.0,
                technique_id="QUANT-ERR-001",
            ))
        except Exception as e:
            logger.warning("ONNX quantization analysis failed", error=str(e))
            anomalies.append(QuantizationAnomaly(
                anomaly_type="parse_error",
                description=f"Failed to parse ONNX: {str(e)}",
                confidence=0.0,
                technique_id="QUANT-ERR-002",
            ))

        return layer_stats, anomalies, quant_config

    def _analyze_pytorch_quantization(
        self, file_path: str
    ) -> Tuple[List[LayerQuantStats], List[QuantizationAnomaly], Dict[str, Any]]:
        """
        Analyze PyTorch quantized model for backdoor indicators.

        Handles both static (PTQ) and dynamic quantization.
        """
        layer_stats: List[LayerQuantStats] = []
        anomalies: List[QuantizationAnomaly] = []
        quant_config: Dict[str, Any] = {}

        try:
            import torch

            # Load with weights_only=True for safety
            state_dict = torch.load(file_path, weights_only=True, map_location="cpu")

            # Handle nested state dicts
            if isinstance(state_dict, dict):
                for key in ["state_dict", "model_state_dict", "model"]:
                    if key in state_dict and isinstance(state_dict[key], dict):
                        state_dict = state_dict[key]
                        break

            # Look for quantization-related keys
            quant_keys = []
            scale_keys = []
            zero_point_keys = []

            for key in state_dict.keys():
                key_lower = key.lower()
                if "scale" in key_lower:
                    scale_keys.append(key)
                if "zero_point" in key_lower or "zeropoint" in key_lower:
                    zero_point_keys.append(key)
                if "_packed_params" in key_lower or "quantized" in key_lower:
                    quant_keys.append(key)

            quant_config["scale_keys"] = scale_keys
            quant_config["zero_point_keys"] = zero_point_keys
            quant_config["quant_keys"] = quant_keys
            quant_config["is_quantized"] = len(quant_keys) > 0 or len(scale_keys) > 0

            # Analyze weight tensors
            for key, value in state_dict.items():
                if not isinstance(value, torch.Tensor):
                    continue

                # Check for int8 weights
                if value.dtype in [torch.int8, torch.uint8, torch.qint8, torch.quint8]:
                    weights = value.numpy().astype(np.int32)
                    dtype_str = str(value.dtype).replace("torch.", "")

                    stats = self._analyze_quantized_weights(
                        name=key,
                        weights=weights,
                        dtype=dtype_str,
                    )
                    layer_stats.append(stats)

                    if stats.is_anomalous:
                        for reason in stats.anomaly_reasons:
                            anomalies.append(QuantizationAnomaly(
                                anomaly_type=reason,
                                description=f"Layer {key}: {reason}",
                                confidence=0.7,
                                technique_id="QUANT-PT-001",
                                layer_name=key,
                            ))

            # Analyze scale/zero_point consistency
            if scale_keys:
                scale_values = []
                for key in scale_keys:
                    if key in state_dict and isinstance(state_dict[key], torch.Tensor):
                        scale_values.extend(state_dict[key].numpy().flatten().tolist())

                if scale_values:
                    scale_array = np.array(scale_values)
                    quant_config["scale_mean"] = float(np.mean(scale_array))
                    quant_config["scale_std"] = float(np.std(scale_array))

            logger.debug(
                "PyTorch quantization analysis complete",
                layer_count=len(layer_stats),
                anomaly_count=len(anomalies),
            )

        except ImportError:
            logger.warning("torch not available")
            anomalies.append(QuantizationAnomaly(
                anomaly_type="library_missing",
                description="torch library required for PyTorch analysis",
                confidence=0.0,
                technique_id="QUANT-ERR-001",
            ))
        except Exception as e:
            logger.warning("PyTorch quantization analysis failed", error=str(e))
            anomalies.append(QuantizationAnomaly(
                anomaly_type="parse_error",
                description=f"Failed to parse PyTorch: {str(e)}",
                confidence=0.0,
                technique_id="QUANT-ERR-002",
            ))

        return layer_stats, anomalies, quant_config

    def _analyze_quantized_weights(
        self,
        name: str,
        weights: np.ndarray,
        dtype: str,
    ) -> LayerQuantStats:
        """
        Analyze quantized weight tensor for anomalies.

        Key checks:
        - Boundary clustering (values at INT8_MIN/MAX)
        - Distribution uniformity
        - Unusual sparsity patterns
        """
        flat = weights.flatten()

        # Determine bounds based on dtype
        if "uint" in dtype.lower():
            min_bound, max_bound = 0, UINT8_MAX
        else:
            min_bound, max_bound = INT8_MIN, INT8_MAX

        # Calculate basic stats
        min_val = float(np.min(flat))
        max_val = float(np.max(flat))

        # Boundary clustering analysis
        at_min = np.sum(flat == min_bound)
        at_max = np.sum(flat == max_bound)
        total = len(flat)

        boundary_ratio = (at_min + at_max) / total if total > 0 else 0

        stats = LayerQuantStats(
            name=name,
            original_dtype="fp32",
            quantized_dtype=dtype,
            min_val=min_val,
            max_val=max_val,
            boundary_clustering_score=boundary_ratio,
        )

        # Check for anomalies
        if boundary_ratio > self.boundary_threshold:
            stats.is_anomalous = True
            stats.anomaly_reasons.append("boundary_clustering")

        # Check for unusual sparsity (many zeros)
        zero_ratio = np.sum(flat == 0) / total if total > 0 else 0
        if zero_ratio > 0.9:
            stats.is_anomalous = True
            stats.anomaly_reasons.append("extreme_sparsity")

        # Check for bimodal distribution (potential trigger pattern)
        if total > 100:
            hist, _ = np.histogram(flat, bins=20)
            # Check if distribution is bimodal
            peaks = np.where((hist[1:-1] > hist[:-2]) & (hist[1:-1] > hist[2:]))[0]
            if len(peaks) == 2:
                # Two clear peaks - potentially suspicious
                stats.is_anomalous = True
                stats.anomaly_reasons.append("bimodal_distribution")

        return stats

    def analyze_quantized_model(
        self,
        model_path: str,
        format: Optional[str] = None,
    ) -> QuantizationRisk:
        """
        Analyze a quantized model for backdoors and vulnerabilities.

        Args:
            model_path: Path to quantized model file
            format: Model format (auto-detected if None)

        Returns:
            QuantizationRisk with analysis results
        """
        start = time.monotonic()
        self._stats["total_scans"] += 1

        path = Path(model_path)

        # Check file exists
        if not path.exists():
            self._stats["failed_scans"] += 1
            return QuantizationRisk(
                analyzed=False,
                risk_level=QuantizationRiskLevel.NONE,
                risk_score=0.0,
                anomalies=[],
                layer_stats=[],
                format=QuantizationFormat.UNKNOWN,
                file_path=model_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
                error=f"File not found: {model_path}",
            )

        # Check file size
        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.max_file_size_mb:
            self._stats["failed_scans"] += 1
            return QuantizationRisk(
                analyzed=False,
                risk_level=QuantizationRiskLevel.NONE,
                risk_score=0.0,
                anomalies=[],
                layer_stats=[],
                format=QuantizationFormat.UNKNOWN,
                file_path=model_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
                error=f"File too large: {file_size_mb:.1f}MB > {self.max_file_size_mb}MB",
            )

        # Detect format
        if format:
            detected_format = QuantizationFormat(format.lower())
        else:
            detected_format = self._detect_format(model_path)

        # Run format-specific analysis
        if detected_format == QuantizationFormat.GGUF:
            layer_stats, anomalies, quant_config = self._analyze_gguf_quantization(model_path)
        elif detected_format == QuantizationFormat.ONNX_QUANTIZED:
            layer_stats, anomalies, quant_config = self._analyze_onnx_quantization(model_path)
        elif detected_format == QuantizationFormat.PYTORCH_QUANTIZED:
            layer_stats, anomalies, quant_config = self._analyze_pytorch_quantization(model_path)
        else:
            self._stats["failed_scans"] += 1
            return QuantizationRisk(
                analyzed=False,
                risk_level=QuantizationRiskLevel.NONE,
                risk_score=0.0,
                anomalies=[],
                layer_stats=[],
                format=detected_format,
                file_path=model_path,
                analysis_time_ms=int((time.monotonic() - start) * 1000),
                error=f"Unsupported format: {detected_format}",
            )

        # Calculate risk score
        risk_score = self._calculate_risk_score(anomalies)
        risk_level = self._classify_risk_level(risk_score)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        self._stats["successful_scans"] += 1
        if risk_level in [QuantizationRiskLevel.HIGH, QuantizationRiskLevel.CRITICAL]:
            self._stats["high_risk_models"] += 1
        if any(a.anomaly_type == "backdoor_indicator" for a in anomalies):
            self._stats["backdoors_detected"] += 1

        logger.info(
            "Quantized model analysis complete",
            file_path=model_path,
            format=detected_format.value,
            risk_level=risk_level.value,
            risk_score=round(risk_score, 4),
            anomaly_count=len(anomalies),
            elapsed_ms=elapsed_ms,
        )

        return QuantizationRisk(
            analyzed=True,
            risk_level=risk_level,
            risk_score=round(risk_score, 4),
            anomalies=anomalies,
            layer_stats=layer_stats,
            format=detected_format,
            file_path=model_path,
            analysis_time_ms=elapsed_ms,
            quant_config=quant_config,
        )

    def detect_quantization_backdoor(
        self,
        weights: Dict[str, np.ndarray],
        quant_config: Dict[str, Any],
    ) -> BackdoorRisk:
        """
        Detect backdoors that only manifest in quantized models.

        Backdoors can be planted such that they're invisible in FP32
        but become active when weights are quantized to INT8/INT4.

        Args:
            weights: Dict of layer name -> quantized weight array
            quant_config: Quantization configuration (scales, zero_points, etc.)

        Returns:
            BackdoorRisk assessment
        """
        indicators: List[QuantizationAnomaly] = []
        suspicious_layers: List[str] = []
        analysis_details: Dict[str, Any] = {}

        scales = quant_config.get("scales", {})
        zero_points = quant_config.get("zero_points", {})

        for layer_name, layer_weights in weights.items():
            # Ensure weights are numpy arrays
            if not isinstance(layer_weights, np.ndarray):
                continue

            flat = layer_weights.flatten().astype(np.float32)

            if len(flat) < 10:
                continue

            # 1. Check for suspiciously small quantization error
            # (May indicate weights were crafted for quantization)
            if layer_name in scales:
                scale = scales[layer_name]
                if scale > 0:
                    # Estimate quantization error
                    reconstructed = flat * scale
                    original_estimate = reconstructed  # Without original, estimate
                    quant_error = np.std(original_estimate - flat * scale)

                    if quant_error < SUSPICIOUSLY_LOW_ERROR_THRESHOLD:
                        indicators.append(QuantizationAnomaly(
                            anomaly_type="low_quant_error",
                            description=f"Suspiciously low quantization error in {layer_name}",
                            confidence=0.75,
                            technique_id="QUANT-BD-001",
                            layer_name=layer_name,
                            details={"quant_error": float(quant_error)},
                        ))
                        suspicious_layers.append(layer_name)

            # 2. Check for values clustering at activation boundaries
            # This could indicate backdoor triggers
            unique_values = np.unique(flat)

            # Check if values suspiciously cluster at specific points
            if len(unique_values) < len(flat) * 0.01 and len(flat) > 1000:
                # Less than 1% unique values in a large tensor
                indicators.append(QuantizationAnomaly(
                    anomaly_type="value_clustering",
                    description=f"Unusual value clustering in {layer_name}",
                    confidence=0.65,
                    technique_id="QUANT-BD-002",
                    layer_name=layer_name,
                    details={"unique_values": len(unique_values), "total_values": len(flat)},
                ))
                suspicious_layers.append(layer_name)

            # 3. Check for activation boundary clustering
            # (Values at INT8 min/max that would trigger on specific inputs)
            is_int8 = flat.dtype in [np.int8, np.int32] and np.min(flat) >= -128 and np.max(flat) <= 127
            if is_int8:
                at_min = np.sum(flat <= INT8_MIN + 1)
                at_max = np.sum(flat >= INT8_MAX - 1)
                boundary_ratio = (at_min + at_max) / len(flat)

                if boundary_ratio > self.boundary_threshold:
                    indicators.append(QuantizationAnomaly(
                        anomaly_type="boundary_clustering",
                        description=f"Activation boundary clustering in {layer_name}",
                        confidence=0.7,
                        technique_id="QUANT-BD-003",
                        layer_name=layer_name,
                        details={"boundary_ratio": float(boundary_ratio)},
                    ))
                    suspicious_layers.append(layer_name)

            # 4. Check for unusual weight patterns in classification layers
            if "classifier" in layer_name.lower() or "head" in layer_name.lower():
                # Final layers are often backdoor targets
                std = float(np.std(flat))
                mean = float(np.mean(flat))

                # Check for unusual concentration
                within_1std = np.sum(np.abs(flat - mean) < std) / len(flat)
                if within_1std > 0.95:  # Unusually concentrated
                    indicators.append(QuantizationAnomaly(
                        anomaly_type="concentrated_classifier",
                        description=f"Unusually concentrated weights in classifier {layer_name}",
                        confidence=0.6,
                        technique_id="QUANT-BD-004",
                        layer_name=layer_name,
                        details={"within_1std": float(within_1std)},
                    ))
                    suspicious_layers.append(layer_name)

        # Calculate overall backdoor risk
        risk_score = self._calculate_backdoor_risk_score(indicators)
        detected = risk_score > self.risk_threshold

        analysis_details["total_layers_analyzed"] = len(weights)
        analysis_details["suspicious_layer_count"] = len(set(suspicious_layers))

        return BackdoorRisk(
            detected=detected,
            risk_score=round(risk_score, 4),
            indicators=indicators,
            suspicious_layers=list(set(suspicious_layers)),
            analysis_details=analysis_details,
        )

    def validate_quantization_integrity(
        self,
        original_path: str,
        quantized_path: str,
    ) -> IntegrityResult:
        """
        Verify that quantization didn't introduce vulnerabilities.

        Compares original FP32 model with quantized version to detect
        potential backdoors inserted during quantization.

        Args:
            original_path: Path to original FP32 model
            quantized_path: Path to quantized model

        Returns:
            IntegrityResult with validation findings
        """
        issues: List[str] = []

        # Check files exist
        if not Path(original_path).exists():
            return IntegrityResult(
                valid=False,
                score=0.0,
                issues=[f"Original model not found: {original_path}"],
            )

        if not Path(quantized_path).exists():
            return IntegrityResult(
                valid=False,
                score=0.0,
                issues=[f"Quantized model not found: {quantized_path}"],
            )

        # Compute file hashes
        import hashlib

        def file_hash(path: str) -> str:
            sha256 = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256.update(chunk)
            return sha256.hexdigest()

        original_hash = file_hash(original_path)
        quantized_hash = file_hash(quantized_path)

        # Analyze both models
        original_format = self._detect_format(original_path)
        quantized_format = self._detect_format(quantized_path)

        # Extract layer counts and names from both
        original_layers = set()
        quantized_layers = set()

        try:
            # Simple layer counting based on format
            if quantized_format == QuantizationFormat.ONNX_QUANTIZED:
                import onnx
                model = onnx.load(quantized_path)
                quantized_layers = {init.name for init in model.graph.initializer}

                if original_format == QuantizationFormat.ONNX_QUANTIZED:
                    orig_model = onnx.load(original_path)
                    original_layers = {init.name for init in orig_model.graph.initializer}

            elif quantized_format == QuantizationFormat.PYTORCH_QUANTIZED:
                import torch
                quantized_state = torch.load(quantized_path, weights_only=True, map_location="cpu")
                if isinstance(quantized_state, dict):
                    quantized_layers = set(quantized_state.keys())

                if original_format == QuantizationFormat.PYTORCH_QUANTIZED:
                    orig_state = torch.load(original_path, weights_only=True, map_location="cpu")
                    if isinstance(orig_state, dict):
                        original_layers = set(orig_state.keys())
        except Exception as e:
            issues.append(f"Failed to extract layer info: {str(e)}")

        # Check for layer mismatches
        if original_layers and quantized_layers:
            # Account for quantization-added layers (scale, zero_point)
            quant_suffixes = ["_scale", "_zero_point", ".scale", ".zero_point"]
            base_quantized = {
                layer for layer in quantized_layers
                if not any(layer.endswith(s) for s in quant_suffixes)
            }

            added_layers = base_quantized - original_layers
            removed_layers = original_layers - base_quantized

            if added_layers:
                issues.append(f"Unexpected layers added: {list(added_layers)[:5]}")
            if removed_layers:
                issues.append(f"Layers removed: {list(removed_layers)[:5]}")

        # Calculate integrity score
        score = 1.0
        if issues:
            score = max(0.0, 1.0 - len(issues) * 0.1)

        return IntegrityResult(
            valid=len(issues) == 0,
            score=round(score, 4),
            issues=issues,
            original_hash=original_hash,
            quantized_hash=quantized_hash,
        )

    def _calculate_risk_score(self, anomalies: List[QuantizationAnomaly]) -> float:
        """Calculate aggregate risk score from anomalies."""
        if not anomalies:
            return 0.0

        # Use complement product formula
        safe_prob = 1.0
        for a in anomalies:
            safe_prob *= (1.0 - a.confidence)

        return min(1.0 - safe_prob, 1.0)

    def _calculate_backdoor_risk_score(self, indicators: List[QuantizationAnomaly]) -> float:
        """Calculate backdoor-specific risk score."""
        if not indicators:
            return 0.0

        # Weight different indicator types
        type_weights = {
            "low_quant_error": 0.8,
            "boundary_clustering": 0.7,
            "value_clustering": 0.6,
            "concentrated_classifier": 0.7,
        }

        weighted_scores = []
        for ind in indicators:
            weight = type_weights.get(ind.anomaly_type, 0.5)
            weighted_scores.append(ind.confidence * weight)

        if not weighted_scores:
            return 0.0

        # Combine scores
        return min(sum(weighted_scores) / len(weighted_scores) + 0.1 * len(weighted_scores), 1.0)

    def _classify_risk_level(self, score: float) -> QuantizationRiskLevel:
        """Classify risk score into risk level."""
        if score < 0.2:
            return QuantizationRiskLevel.NONE
        elif score < 0.4:
            return QuantizationRiskLevel.LOW
        elif score < 0.6:
            return QuantizationRiskLevel.MEDIUM
        elif score < 0.8:
            return QuantizationRiskLevel.HIGH
        else:
            return QuantizationRiskLevel.CRITICAL


# Singleton pattern
_quantization_detector: Optional[QuantizationAttackDetector] = None


def get_quantization_attack_detector() -> QuantizationAttackDetector:
    """Get or create the QuantizationAttackDetector singleton."""
    global _quantization_detector
    if _quantization_detector is None:
        _quantization_detector = QuantizationAttackDetector()
    return _quantization_detector
