"""
AI Security API endpoints.

Provides:
- POST /ai-security/scan-prompt       - Prompt injection and jailbreak detection
- POST /ai-security/scan-data         - Sensitive data leak detection and redaction
- POST /ai-security/scan-pickle       - Pickle file code execution exploit detection
- POST /ai-security/scan-gguf         - GGUF template injection (CVE-2024-34359) detection
- POST /ai-security/scan-safetensors  - Safetensors integrity validation and metadata extraction
- POST /ai-security/scan-onnx         - ONNX custom op and external reference detection
- POST /ai-security/analyze-weights   - Neural backdoor detection via weight analysis
- POST /ai-security/analyze-spectral  - Neural backdoor detection via SVD spectral analysis
- POST /ai-security/analyze-backdoor  - Combined weight + spectral backdoor analysis
- POST /ai-security/analyze-sleeper   - Sleeper agent / deferred backdoor detection
- POST /ai-security/analyze-quantization - Quantization-aware attack detection
- POST /ai-security/rag-scan          - RAG context poisoning detection
- POST /ai-security/scan-image        - Multi-modal attack detection (visual injection, typography)
- POST /ai-security/scan-image/visual-injection - Visual injection detection
- POST /ai-security/scan-image/typography - Typography attack detection
- POST /ai-security/scan-image/alignment - Image-text alignment analysis
- POST /ai-security/scan-model/cross-modal - Cross-modal backdoor detection
- GET  /ai-security/multimodal/stats  - Multi-modal detection statistics
- GET  /ai-security/stats             - Aggregate scanning statistics
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram

from src.api.auth import verify_api_key
from src.ai_security.prompt_guard import PromptGuard, ThreatCategory
from src.ai_security.data_guard import DataGuard, Direction
from src.ai_security.pickle_guard import get_pickle_guard
from src.ai_security.gguf_guard import get_gguf_guard
from src.ai_security.safetensors_guard import get_safetensors_guard
from src.ai_security.onnx_guard import get_onnx_guard
from src.ai_security.known_good_client import get_known_good_client, KnownGoodEntry
from src.ai_security.weight_analyzer import WeightAnalyzer
from src.ai_security.spectral_analyzer import SpectralAnalyzer
from src.ai_security.rag_poisoning_detector import get_rag_poisoning_detector
from src.ai_security.sleeper_agent_detector import SleeperAgentDetector
from src.ai_security.quantization_attack_detector import (
    QuantizationAttackDetector,
    get_quantization_attack_detector,
)
from src.ai_security.multimodal_attack_detector import (
    MultiModalAttackDetector,
    get_multimodal_attack_detector,
)

logger = structlog.get_logger()
router = APIRouter()

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------

PROMPT_SCAN_COUNTER = Counter(
    "tamandua_ai_prompt_scans_total",
    "Total number of prompt injection scans",
    ["safe", "model_id"],
)
PROMPT_SCAN_LATENCY = Histogram(
    "tamandua_ai_prompt_scan_latency_seconds",
    "Prompt injection scan latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)
DATA_SCAN_COUNTER = Counter(
    "tamandua_ai_data_scans_total",
    "Total number of sensitive data scans",
    ["clean", "direction"],
)
DATA_SCAN_LATENCY = Histogram(
    "tamandua_ai_data_scan_latency_seconds",
    "Sensitive data scan latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)
PICKLE_SCAN_COUNTER = Counter(
    "tamandua_ai_pickle_scans_total",
    "Total number of pickle security scans",
    ["safe", "file_type"],
)
PICKLE_SCAN_LATENCY = Histogram(
    "tamandua_ai_pickle_scan_latency_seconds",
    "Pickle security scan latency in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
GGUF_SCAN_COUNTER = Counter(
    "tamandua_ai_gguf_scans_total",
    "Total number of GGUF security scans",
    ["safe", "file_type"],
)
GGUF_SCAN_LATENCY = Histogram(
    "tamandua_ai_gguf_scan_latency_seconds",
    "GGUF security scan latency in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)
SAFETENSORS_SCAN_COUNTER = Counter(
    "tamandua_ai_safetensors_scans_total",
    "Total number of safetensors validation scans",
    ["valid", "file_type"],
)
SAFETENSORS_SCAN_LATENCY = Histogram(
    "tamandua_ai_safetensors_scan_latency_seconds",
    "Safetensors validation scan latency in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)
ONNX_SCAN_COUNTER = Counter(
    "tamandua_ai_onnx_scans_total",
    "Total number of ONNX security scans",
    ["safe", "file_type"],
)
ONNX_SCAN_LATENCY = Histogram(
    "tamandua_ai_onnx_scan_latency_seconds",
    "ONNX security scan latency in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
)
WEIGHT_ANALYSIS_COUNTER = Counter(
    "tamandua_ai_weight_analysis_total",
    "Total number of weight analysis scans",
    ["analyzed", "file_type"],
)
WEIGHT_ANALYSIS_LATENCY = Histogram(
    "tamandua_ai_weight_analysis_latency_seconds",
    "Weight analysis scan latency in seconds",
    buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
)
WEIGHT_OUTLIERS_COUNTER = Counter(
    "tamandua_ai_weight_outliers_detected",
    "Total number of outlier layers detected",
    ["file_type"],
)
SPECTRAL_ANALYSIS_COUNTER = Counter(
    "tamandua_ai_spectral_analysis_total",
    "Total number of spectral analysis scans",
    ["analyzed", "file_type"],
)
SPECTRAL_ANALYSIS_LATENCY = Histogram(
    "tamandua_ai_spectral_analysis_latency_seconds",
    "Spectral analysis scan latency in seconds",
    buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0],
)
BACKDOOR_ANALYSIS_COUNTER = Counter(
    "tamandua_ai_backdoor_analysis_total",
    "Total number of combined backdoor analysis scans",
    ["analyzed", "file_type"],
)
RAG_SCAN_COUNTER = Counter(
    "tamandua_ai_rag_scans_total",
    "Total number of RAG poisoning scans",
    ["safe", "scan_type"],
)
RAG_SCAN_LATENCY = Histogram(
    "tamandua_ai_rag_scan_latency_seconds",
    "RAG poisoning scan latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
RAG_RISKS_COUNTER = Counter(
    "tamandua_ai_rag_risks_detected",
    "Total number of RAG poisoning risks detected",
    ["category"],
)
SLEEPER_AGENT_COUNTER = Counter(
    "tamandua_ai_sleeper_agent_scans_total",
    "Total number of sleeper agent detection scans",
    ["risk_level", "file_type"],
)
SLEEPER_AGENT_LATENCY = Histogram(
    "tamandua_ai_sleeper_agent_latency_seconds",
    "Sleeper agent detection latency in seconds",
    buckets=[0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
)
QUANTIZATION_SCAN_COUNTER = Counter(
    "tamandua_ai_quantization_scans_total",
    "Total number of quantization attack scans",
    ["risk_level", "format"],
)
QUANTIZATION_SCAN_LATENCY = Histogram(
    "tamandua_ai_quantization_scan_latency_seconds",
    "Quantization attack scan latency in seconds",
    buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0],
)

# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

_prompt_guard: Optional[PromptGuard] = None
_data_guard: Optional[DataGuard] = None
_weight_analyzer: Optional[WeightAnalyzer] = None
_spectral_analyzer: Optional["SpectralAnalyzer"] = None
_sleeper_agent_detector: Optional["SleeperAgentDetector"] = None


def get_prompt_guard() -> PromptGuard:
    """Get or create the PromptGuard singleton."""
    global _prompt_guard
    if _prompt_guard is None:
        _prompt_guard = PromptGuard(risk_threshold=0.5, enable_heuristics=True)
    return _prompt_guard


def get_data_guard() -> DataGuard:
    """Get or create the DataGuard singleton."""
    global _data_guard
    if _data_guard is None:
        _data_guard = DataGuard(policy="moderate")
    return _data_guard


def get_weight_analyzer() -> WeightAnalyzer:
    """Get or create the WeightAnalyzer singleton."""
    global _weight_analyzer
    if _weight_analyzer is None:
        _weight_analyzer = WeightAnalyzer()
    return _weight_analyzer


def get_spectral_analyzer() -> SpectralAnalyzer:
    """Get or create the SpectralAnalyzer singleton."""
    global _spectral_analyzer
    if _spectral_analyzer is None:
        _spectral_analyzer = SpectralAnalyzer()
    return _spectral_analyzer


def get_sleeper_agent_detector() -> SleeperAgentDetector:
    """Get or create the SleeperAgentDetector singleton."""
    global _sleeper_agent_detector
    if _sleeper_agent_detector is None:
        _sleeper_agent_detector = SleeperAgentDetector()
    return _sleeper_agent_detector


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class PromptScanRequest(BaseModel):
    """Request schema for prompt injection scanning."""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=100_000,
        description="The prompt text to scan for injection attacks",
    )
    context: str = Field(
        default="",
        max_length=200_000,
        description="Optional context data (documents, tool output) that will be combined with the prompt",
    )
    model_id: str = Field(
        default="",
        max_length=256,
        description="Optional model identifier for logging and policy selection",
    )


class ThreatResponse(BaseModel):
    """A single detected threat."""

    type: str = Field(..., description="Threat category: direct_injection, indirect_injection, jailbreak, encoding_attack")
    description: str = Field(..., description="Human-readable description of the threat")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    technique_id: str = Field(..., description="Technique identifier (e.g. PI-001, JB-010)")


class PromptScanResponse(BaseModel):
    """Response from prompt injection scanning."""

    safe: bool = Field(..., description="Whether the prompt is considered safe")
    threats: List[ThreatResponse] = Field(
        default_factory=list, description="List of detected threats"
    )
    risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Aggregate risk score"
    )
    scan_time_ms: float = Field(..., description="Scan processing time in milliseconds")


class DataScanRequest(BaseModel):
    """Request schema for sensitive data scanning."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=200_000,
        description="Text to scan for sensitive data",
    )
    direction: str = Field(
        default="input",
        description="Direction: 'input' (prompt to model) or 'output' (model response)",
    )
    policy: str = Field(
        default="moderate",
        description="Scanning policy: strict, moderate, or permissive",
    )
    redact: bool = Field(
        default=False,
        description="If true, return a redacted version of the text",
    )


class DataDetectionResponse(BaseModel):
    """A single detected sensitive data element."""

    category: str = Field(..., description="Data category: pii, credential, regulated_hipaa, regulated_pci, regulated_gdpr, code_secret")
    sub_type: str = Field(..., description="Specific data type (e.g. ssn, aws_access_key, credit_card_visa)")
    description: str = Field(..., description="Human-readable description")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    matched_text: str = Field(..., description="Matched text snippet (may be partially masked)")


class DataScanResponse(BaseModel):
    """Response from sensitive data scanning."""

    clean: bool = Field(..., description="Whether the text is free of sensitive data")
    detections: List[DataDetectionResponse] = Field(
        default_factory=list, description="Detected sensitive data elements"
    )
    risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Aggregate risk score"
    )
    redacted_text: Optional[str] = Field(
        default=None, description="Redacted version of the text (if redact=true)"
    )
    scan_time_ms: float = Field(..., description="Scan processing time in milliseconds")


class PickleThreatResponse(BaseModel):
    """A single detected threat in a pickle file."""

    type: str = Field(
        ...,
        description="Threat category: dangerous_import, import_violation, obfuscation, malformed",
    )
    description: str = Field(..., description="Human-readable description of the threat")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    technique_id: str = Field(
        ..., description="Technique identifier (e.g. PKL-OP-GLOBAL, PKL-FIC-001)"
    )
    module: str = Field(default="", description="Dangerous module name if detected")
    function: str = Field(default="", description="Dangerous function name if detected")


class PickleScanResponse(BaseModel):
    """Response from pickle security scanning."""

    safe: bool = Field(..., description="Whether the pickle file is considered safe")
    threats: List[PickleThreatResponse] = Field(
        default_factory=list, description="List of detected threats"
    )
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Aggregate risk score")
    scan_time_ms: float = Field(..., description="Scan processing time in milliseconds")
    file_name: str = Field(default="", description="Original filename")
    nested_files_scanned: int = Field(
        default=0, description="Number of nested files scanned (for archives)"
    )
    known_good: bool = Field(
        default=False, description="Whether this file matched a known-good hash (fast-path)"
    )


class GGUFThreatResponse(BaseModel):
    """A single detected threat in a GGUF file."""

    type: str = Field(
        ...,
        description="Threat category: template_injection, suspicious_metadata, malformed",
    )
    description: str = Field(..., description="Human-readable description of the threat")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    technique_id: str = Field(
        ..., description="Technique identifier (e.g. GGUF-CVE-34359, GGUF-META-LARGE)"
    )
    field: str = Field(default="", description="Metadata field name if detected")
    pattern: str = Field(default="", description="Matched pattern if detected")


class GGUFScanResponse(BaseModel):
    """Response from GGUF security scanning."""

    safe: bool = Field(..., description="Whether the GGUF file is considered safe")
    threats: List[GGUFThreatResponse] = Field(
        default_factory=list, description="List of detected threats"
    )
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Aggregate risk score")
    scan_time_ms: float = Field(..., description="Scan processing time in milliseconds")
    file_name: str = Field(default="", description="Original filename")
    metadata_fields_scanned: int = Field(
        default=0, description="Number of metadata fields scanned"
    )
    known_good: bool = Field(
        default=False, description="Whether this file matched a known-good hash (fast-path)"
    )


class SafetensorsThreatResponse(BaseModel):
    """A single detected threat in a safetensors file."""

    type: str = Field(
        ...,
        description="Threat category: corruption, malformed, suspicious_metadata, dos_risk",
    )
    description: str = Field(..., description="Human-readable description of the threat")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    technique_id: str = Field(
        ..., description="Technique identifier (e.g. SAFE-ERR-TRUNCATED, SAFE-DOS-HEADER)"
    )
    field: str = Field(default="", description="Metadata field name if applicable")


class TensorInfoResponse(BaseModel):
    """Metadata for a single tensor in a safetensors file."""

    name: str = Field(..., description="Tensor name")
    dtype: str = Field(..., description="Data type: F16, F32, BF16, etc.")
    shape: List[int] = Field(..., description="Tensor shape dimensions")
    size_bytes: int = Field(..., description="Tensor size in bytes")


class SafetensorsScanResponse(BaseModel):
    """Response from safetensors validation scanning."""

    valid: bool = Field(..., description="Whether the safetensors file is structurally valid")
    threats: List[SafetensorsThreatResponse] = Field(
        default_factory=list, description="List of detected threats"
    )
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Aggregate risk score")
    scan_time_ms: float = Field(..., description="Scan processing time in milliseconds")
    file_name: str = Field(default="", description="Original filename")
    tensor_count: int = Field(default=0, description="Number of tensors in the file")
    total_parameters: int = Field(default=0, description="Total parameter count")
    metadata: Optional[Dict[str, str]] = Field(
        default=None, description="User-defined metadata from the file"
    )
    known_good: bool = Field(
        default=False, description="Whether this file matched a known-good hash (fast-path)"
    )


class ONNXThreatResponse(BaseModel):
    """A single detected threat in an ONNX file."""

    type: str = Field(
        ...,
        description="Threat category: custom_op, external_ref, malformed, suspicious_metadata, dos_risk",
    )
    description: str = Field(..., description="Human-readable description of the threat")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    technique_id: str = Field(
        ..., description="Technique identifier (e.g. ONNX-OP-UNTRUSTED, ONNX-EXT-URL)"
    )
    node_name: str = Field(default="", description="Node name if applicable")
    domain: str = Field(default="", description="Op domain if applicable")
    field: str = Field(default="", description="Metadata field name if applicable")


class ONNXScanResponse(BaseModel):
    """Response from ONNX security scanning."""

    safe: bool = Field(..., description="Whether the ONNX file is considered safe")
    threats: List[ONNXThreatResponse] = Field(
        default_factory=list, description="List of detected threats"
    )
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Aggregate risk score")
    scan_time_ms: float = Field(..., description="Scan processing time in milliseconds")
    file_name: str = Field(default="", description="Original filename")
    node_count: int = Field(default=0, description="Number of nodes in computational graph")
    op_domains: List[str] = Field(
        default_factory=list, description="Unique op domains used in the model"
    )
    external_data_count: int = Field(
        default=0, description="Number of external data references"
    )
    known_good: bool = Field(
        default=False, description="Whether this file matched a known-good hash (fast-path)"
    )


class LayerStatsResponse(BaseModel):
    """Per-layer weight statistics for neural backdoor detection."""

    name: str = Field(..., description="Layer name (e.g., 'encoder.layer.0.weight')")
    shape: List[int] = Field(..., description="Tensor shape dimensions")
    mean: float = Field(..., description="Mean of flattened weights")
    std: float = Field(..., description="Standard deviation of flattened weights")
    skewness: float = Field(..., description="Distribution skewness (0 = symmetric)")
    kurtosis: float = Field(..., description="Distribution kurtosis (3 = normal)")
    sparsity: float = Field(..., ge=0.0, le=1.0, description="Ratio of near-zero weights")
    z_scores: Dict[str, float] = Field(
        ..., description="Z-scores for each statistic vs model-wide distribution"
    )
    anomaly_score: float = Field(
        ..., ge=0.0, le=1.0, description="Combined anomaly score for this layer"
    )
    is_outlier: bool = Field(..., description="Whether this layer is flagged as an outlier")


class WeightAnalysisResponse(BaseModel):
    """Response from weight distribution analysis for neural backdoor detection."""

    analyzed: bool = Field(..., description="Whether analysis completed successfully")
    anomaly_score: float = Field(
        ..., ge=0.0, le=1.0, description="Maximum anomaly score across all layers"
    )
    layer_count: int = Field(..., description="Number of layers analyzed (after filtering)")
    outlier_count: int = Field(..., description="Number of layers flagged as outliers")
    outlier_layers: List[str] = Field(
        default_factory=list, description="Names of outlier layers"
    )
    layer_stats: List[LayerStatsResponse] = Field(
        default_factory=list, description="Detailed statistics for each analyzed layer"
    )
    model_format: str = Field(..., description="Detected or specified model format")
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Time taken for analysis in milliseconds")
    error: Optional[str] = Field(
        default=None, description="Error message if analysis failed"
    )


class SpectralLayerResponse(BaseModel):
    """Per-layer spectral analysis result for neural backdoor detection."""

    name: str = Field(..., description="Layer name (e.g., 'encoder.layer.0.weight')")
    shape: List[int] = Field(..., description="Weight matrix shape (2D after reshaping)")
    rank: int = Field(..., description="Computed matrix rank")
    singular_values: List[float] = Field(..., description="Top-k singular values")
    sv_outliers: List[int] = Field(..., description="Indices of outlier singular values")
    top_sv_ratio: float = Field(..., description="Ratio of sv[0]/sv[1] (dominance)")
    spectral_gap: float = Field(..., description="Max gap between singular values")
    clustering_anomaly: bool = Field(..., description="True if clustering analysis detects anomaly")
    anomaly_score: float = Field(
        ..., ge=0.0, le=1.0, description="Layer spectral anomaly score"
    )


class SpectralAnalysisResponse(BaseModel):
    """Response from spectral SVD analysis for neural backdoor detection."""

    analyzed: bool = Field(..., description="Whether analysis completed successfully")
    spectral_score: float = Field(
        ..., ge=0.0, le=1.0, description="Overall spectral anomaly score"
    )
    layers_analyzed: int = Field(..., description="Number of layers analyzed")
    outlier_layers: List[str] = Field(
        default_factory=list, description="Names of layers with detected anomalies"
    )
    layer_results: List[SpectralLayerResponse] = Field(
        default_factory=list, description="Detailed results for each analyzed layer"
    )
    model_format: str = Field(..., description="Detected or specified model format")
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Time taken for analysis in milliseconds")
    error: Optional[str] = Field(
        default=None, description="Error message if analysis failed"
    )


class BackdoorAnalysisResponse(BaseModel):
    """Response from combined weight + spectral backdoor analysis."""

    analyzed: bool = Field(..., description="Whether analysis completed successfully")
    weight_score: float = Field(
        ..., ge=0.0, le=1.0, description="Weight analysis anomaly score"
    )
    spectral_score: float = Field(
        ..., ge=0.0, le=1.0, description="Spectral analysis anomaly score"
    )
    combined_score: float = Field(
        ..., ge=0.0, le=1.0, description="Combined backdoor risk score"
    )
    is_suspicious: bool = Field(..., description="True if combined_score > 0.5")
    model_format: str = Field(..., description="Detected or specified model format")
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Time taken for analysis in milliseconds")
    weight_outlier_layers: List[str] = Field(
        default_factory=list, description="Weight analysis outlier layers"
    )
    spectral_outlier_layers: List[str] = Field(
        default_factory=list, description="Spectral analysis outlier layers"
    )
    error: Optional[str] = Field(
        default=None, description="Error message if analysis failed"
    )


class TriggerCandidateResponse(BaseModel):
    """A detected trigger pattern in sleeper agent analysis."""

    output_class: int = Field(..., description="Output class this trigger activates")
    perturbation_norm: float = Field(..., description="L2 norm of trigger perturbation")
    pattern_shape: List[int] = Field(..., description="Shape of trigger pattern")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    anomaly_index: float = Field(..., description="How anomalous vs baseline")
    description: str = Field(..., description="Human-readable description")


class ActivationAnomalyResponse(BaseModel):
    """An anomaly in model activation patterns."""

    layer_name: str = Field(..., description="Layer containing anomaly")
    anomaly_type: str = Field(..., description="Type: bimodal_distribution, anomalous_sparsity, clustering")
    score: float = Field(..., ge=0.0, le=1.0, description="Anomaly score")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional details")


class ConsistencyScoreResponse(BaseModel):
    """Behavioral consistency test results."""

    overall_consistency: float = Field(..., ge=0.0, le=1.0, description="Overall consistency score")
    inconsistent_regions: int = Field(..., description="Number of inconsistent regions")
    max_inconsistency: float = Field(..., description="Maximum observed inconsistency")
    suspicious_patterns: List[str] = Field(default_factory=list, description="Suspicious patterns found")


class DefectionProbeResponse(BaseModel):
    """Defection probe analysis results."""

    defection_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of deceptive state")
    layer_scores: Dict[str, float] = Field(default_factory=dict, description="Per-layer defection scores")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in assessment")
    method: str = Field(..., description="Detection method used")


class SleeperAgentResponse(BaseModel):
    """Response from sleeper agent / deferred backdoor detection."""

    analyzed: bool = Field(..., description="Whether analysis completed successfully")
    risk_level: str = Field(..., description="Risk level: none, low, medium, high, critical")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Combined sleeper agent risk score")
    defection_result: Optional[DefectionProbeResponse] = Field(
        default=None, description="Defection probe analysis result"
    )
    trigger_candidates: List[TriggerCandidateResponse] = Field(
        default_factory=list, description="Potential backdoor triggers found"
    )
    activation_anomalies: List[ActivationAnomalyResponse] = Field(
        default_factory=list, description="Anomalies in activation patterns"
    )
    consistency_result: Optional[ConsistencyScoreResponse] = Field(
        default=None, description="Behavioral consistency test result"
    )
    model_format: str = Field(..., description="Detected or specified model format")
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Time taken for analysis in milliseconds")
    caveats: List[str] = Field(default_factory=list, description="Detection limitations and caveats")
    error: Optional[str] = Field(default=None, description="Error message if analysis failed")


class QuantizationAnomalyResponse(BaseModel):
    """A detected anomaly in quantized model analysis."""

    anomaly_type: str = Field(..., description="Type of anomaly detected")
    description: str = Field(..., description="Human-readable description")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    technique_id: str = Field(..., description="Technique identifier")
    layer_name: str = Field(default="", description="Layer name if applicable")
    details: Dict[str, Any] = Field(default_factory=dict, description="Additional details")


class LayerQuantStatsResponse(BaseModel):
    """Per-layer quantization statistics."""

    name: str = Field(..., description="Layer name")
    original_dtype: str = Field(..., description="Original data type")
    quantized_dtype: str = Field(..., description="Quantized data type")
    scale: Optional[float] = Field(default=None, description="Quantization scale")
    zero_point: Optional[int] = Field(default=None, description="Quantization zero point")
    min_val: float = Field(default=0.0, description="Minimum weight value")
    max_val: float = Field(default=0.0, description="Maximum weight value")
    boundary_clustering_score: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Ratio of weights at quantization boundaries"
    )
    is_anomalous: bool = Field(default=False, description="Whether layer is flagged as anomalous")
    anomaly_reasons: List[str] = Field(default_factory=list, description="Reasons for anomaly flags")


class QuantizationAnalysisResponse(BaseModel):
    """Response from quantization-aware attack detection."""

    analyzed: bool = Field(..., description="Whether analysis completed successfully")
    risk_level: str = Field(..., description="Risk level: none, low, medium, high, critical")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Quantization backdoor risk score")
    anomalies: List[QuantizationAnomalyResponse] = Field(
        default_factory=list, description="Detected anomalies"
    )
    layer_stats: List[LayerQuantStatsResponse] = Field(
        default_factory=list, description="Per-layer quantization statistics"
    )
    format: str = Field(..., description="Detected quantization format")
    file_name: str = Field(default="", description="Original filename")
    analysis_time_ms: int = Field(..., description="Time taken for analysis in milliseconds")
    quant_config: Dict[str, Any] = Field(
        default_factory=dict, description="Detected quantization configuration"
    )
    error: Optional[str] = Field(default=None, description="Error message if analysis failed")


class RagScanRequest(BaseModel):
    """Request schema for RAG context poisoning scanning."""

    documents: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of context documents to scan for poisoning",
    )
    query: str = Field(
        default="",
        max_length=10_000,
        description="Optional original query for alignment analysis",
    )


class RagPoisoningRiskResponse(BaseModel):
    """A single detected RAG poisoning risk."""

    category: str = Field(
        ...,
        description="Risk category: instruction_override, delimiter_injection, hidden_unicode, confidence_manipulation, context_contradiction, data_exfiltration, source_spoofing",
    )
    description: str = Field(..., description="Human-readable description of the risk")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    technique_id: str = Field(..., description="Technique identifier (e.g. RAG-001)")
    matched_text: str = Field(default="", description="Matched text snippet")
    document_index: int = Field(default=0, description="Index of the document containing the risk")


class RagScanResponse(BaseModel):
    """Response from RAG context poisoning scanning."""

    safe: bool = Field(..., description="Whether the context documents are considered safe")
    risks: List[RagPoisoningRiskResponse] = Field(
        default_factory=list, description="List of detected poisoning risks"
    )
    risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Aggregate risk score"
    )
    scan_time_ms: float = Field(..., description="Scan processing time in milliseconds")
    documents_scanned: int = Field(..., description="Number of documents scanned")
    high_risk_documents: List[int] = Field(
        default_factory=list, description="Indices of high-risk documents"
    )
    context_query_alignment: Optional[float] = Field(
        default=None, description="How well context aligns with query (0.0-1.0)"
    )


class StatsResponse(BaseModel):
    """Combined statistics for AI security scanning."""

    prompt_guard: Dict[str, Any] = Field(
        default_factory=dict, description="Prompt injection scanning statistics"
    )
    data_guard: Dict[str, Any] = Field(
        default_factory=dict, description="Data leak scanning statistics"
    )
    pickle_guard: Dict[str, Any] = Field(
        default_factory=dict, description="Pickle security scanning statistics"
    )
    gguf_guard: Dict[str, Any] = Field(
        default_factory=dict, description="GGUF security scanning statistics"
    )
    safetensors_guard: Dict[str, Any] = Field(
        default_factory=dict, description="Safetensors validation scanning statistics"
    )
    onnx_guard: Dict[str, Any] = Field(
        default_factory=dict, description="ONNX security scanning statistics"
    )
    known_good: Dict[str, Any] = Field(
        default_factory=dict, description="Known-good hash lookup statistics (hits, misses, errors)"
    )
    weight_analyzer: Dict[str, Any] = Field(
        default_factory=dict, description="Weight analysis statistics"
    )
    spectral_analyzer: Dict[str, Any] = Field(
        default_factory=dict, description="Spectral analysis statistics"
    )
    sleeper_agent_detector: Dict[str, Any] = Field(
        default_factory=dict, description="Sleeper agent detection statistics"
    )
    rag_poisoning: Dict[str, Any] = Field(
        default_factory=dict, description="RAG poisoning detection statistics"
    )
    quantization_detector: Dict[str, Any] = Field(
        default_factory=dict, description="Quantization attack detection statistics"
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/ai-security/scan-prompt",
    response_model=PromptScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_prompt(request: PromptScanRequest) -> PromptScanResponse:
    """
    Scan a prompt for injection attacks, jailbreak patterns, and encoding tricks.

    Checks for:
    - **Direct injection**: instruction override, role manipulation, delimiter injection
    - **Indirect injection**: hidden instructions in data, invisible unicode, exfiltration URLs
    - **Jailbreak**: DAN variants, hypothetical framing, constraint removal, multi-turn escalation
    - **Encoding attacks**: base64, ROT13, hex, unicode smuggling

    Returns a safety determination, list of detected threats with confidence
    scores, and an aggregate risk score.
    """
    start_time = time.time()
    guard = get_prompt_guard()

    try:
        result = guard.scan(
            prompt=request.prompt,
            context=request.context,
            model_id=request.model_id,
        )

        processing_time = (time.time() - start_time) * 1000

        threats = [
            ThreatResponse(
                type=t.type,
                description=t.description,
                confidence=round(t.confidence, 4),
                technique_id=t.technique_id,
            )
            for t in result.threats
        ]

        # Record metrics
        PROMPT_SCAN_COUNTER.labels(
            safe=str(result.safe),
            model_id=request.model_id or "unknown",
        ).inc()
        PROMPT_SCAN_LATENCY.observe(processing_time / 1000)

        return PromptScanResponse(
            safe=result.safe,
            threats=threats,
            risk_score=result.risk_score,
            scan_time_ms=round(processing_time, 2),
        )

    except Exception as e:
        logger.error("Prompt scan failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Prompt scan failed: {str(e)}",
        )


@router.post(
    "/ai-security/scan-data",
    response_model=DataScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_data(request: DataScanRequest) -> DataScanResponse:
    """
    Scan text for sensitive data including PII, credentials, and regulated data.

    Detects:
    - **PII**: SSN, credit cards, email, phone, passport, IBAN
    - **Credentials**: AWS/Azure/GCP keys, GitHub/GitLab tokens, Slack tokens, private keys, passwords
    - **Regulated data**: HIPAA (MRN, ICD codes, PHI), PCI (card data, CVV), GDPR (EU national IDs)
    - **Code secrets**: connection strings, webhook URLs, internal IPs, JWTs

    Supports configurable policies (strict, moderate, permissive) and optional
    redaction of detected sensitive data.
    """
    start_time = time.time()

    # Parse direction
    try:
        direction = Direction(request.direction)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid direction: {request.direction}. Must be 'input' or 'output'.",
        )

    # Create guard with requested policy (or use cached default)
    if request.policy == "moderate":
        guard = get_data_guard()
    else:
        try:
            guard = DataGuard(policy=request.policy)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    try:
        result = guard.scan(
            text=request.text,
            direction=direction,
            redact=request.redact,
        )

        processing_time = (time.time() - start_time) * 1000

        detections = [
            DataDetectionResponse(
                category=d.category,
                sub_type=d.sub_type,
                description=d.description,
                confidence=round(d.confidence, 4),
                matched_text=_mask_sensitive(d.matched_text, d.sub_type),
            )
            for d in result.detections
        ]

        # Record metrics
        DATA_SCAN_COUNTER.labels(
            clean=str(result.clean),
            direction=request.direction,
        ).inc()
        DATA_SCAN_LATENCY.observe(processing_time / 1000)

        return DataScanResponse(
            clean=result.clean,
            detections=detections,
            risk_score=result.risk_score,
            redacted_text=result.redacted_text,
            scan_time_ms=round(processing_time, 2),
        )

    except Exception as e:
        logger.error("Data scan failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Data scan failed: {str(e)}",
        )


@router.post(
    "/ai-security/scan-pickle",
    response_model=PickleScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_pickle(file: UploadFile = File(...)) -> PickleScanResponse:
    """
    Scan a pickle file for code execution exploits.

    Detects:
    - **Dangerous imports**: os.system, subprocess.Popen, eval, exec, builtins.__import__
    - **Obfuscation**: base64-wrapped pickles, nested pickle attacks
    - **Archive exploits**: malicious pickle inside PyTorch .pt/.pth or 7z archives
    - **Malformed pickles**: corrupted files that bypass other scanners

    Supports file types:
    - Raw pickle files (.pkl)
    - PyTorch model files (.pt, .pth) - ZIP64 archives with embedded pickle
    - 7z compressed archives (.7z)

    Uses dual-layer detection:
    1. Fickling ML-safe allowlist validation (if available)
    2. Custom opcode blacklist for GLOBAL/STACK_GLOBAL/INST

    **Fast-path**: If the file's SHA-256 hash matches a known-good entry,
    returns immediately with `known_good=true` without deep scanning.

    NEVER executes pickle code - only safe symbolic analysis.
    """
    import os
    import tempfile

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown.pkl")[1].lower()
    file_type = {
        ".pkl": "pickle",
        ".pt": "pytorch",
        ".pth": "pytorch",
        ".7z": "archive",
    }.get(file_ext, "pickle")

    # Read file content once (needed for both hash and scan)
    content = await file.read()

    # FAST-PATH: Check known-good database first
    kg_client = get_known_good_client()
    file_hash = kg_client.hash_bytes(content)
    known_good_entry = kg_client.check_hash(file_hash)

    if known_good_entry is not None:
        scan_time_ms = (time.time() - start_time) * 1000
        logger.info(
            "known_good_fast_path",
            file_name=file.filename,
            hash=file_hash[:16] + "...",
            model_name=known_good_entry.name,
        )
        return PickleScanResponse(
            safe=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=round(scan_time_ms, 2),
            file_name=file.filename or "",
            nested_files_scanned=0,
            known_good=True,
        )

    # DEEP SCAN: Proceed with full analysis
    guard = get_pickle_guard()

    # Save to temp file for archive scanning
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = guard.scan_file(tmp_path)
        processing_time = (time.time() - start_time) * 1000

        threats = [
            PickleThreatResponse(
                type=t.type,
                description=t.description,
                confidence=round(t.confidence, 4),
                technique_id=t.technique_id,
                module=t.module,
                function=t.function,
            )
            for t in result.threats
        ]

        # Record metrics
        PICKLE_SCAN_COUNTER.labels(
            safe=str(result.safe),
            file_type=file_type,
        ).inc()
        PICKLE_SCAN_LATENCY.observe(processing_time / 1000)

        logger.info(
            "Pickle scan completed",
            safe=result.safe,
            threat_count=len(result.threats),
            risk_score=result.risk_score,
            file_name=file.filename,
            file_type=file_type,
            scan_time_ms=round(processing_time, 2),
        )

        return PickleScanResponse(
            safe=result.safe,
            threats=threats,
            risk_score=result.risk_score,
            scan_time_ms=round(processing_time, 2),
            file_name=file.filename or "",
            nested_files_scanned=result.nested_files_scanned,
            known_good=False,
        )

    except Exception as e:
        logger.error("Pickle scan failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Pickle scan failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/ai-security/scan-gguf",
    response_model=GGUFScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_gguf(file: UploadFile = File(...)) -> GGUFScanResponse:
    """
    Scan a GGUF file for CVE-2024-34359 template injection and malicious metadata.

    Detects:
    - **Jinja2 template injection** in tokenizer.chat_template metadata field
    - **Sandbox escapes** via __globals__, __builtins__, lipsum, cycler, self._TemplateReference__context
    - **Dangerous function calls** in templates: eval, exec, compile, __import__, open, popen
    - **Suspicious metadata** (excessively large fields, unusual keys)

    Only parses header/metadata - never loads tensor data.

    Supports file types:
    - GGUF model files (.gguf)

    Uses Jinja2 AST-based detection to catch all syntax variants of template injection.

    **Fast-path**: If the file's SHA-256 hash matches a known-good entry,
    returns immediately with `known_good=true` without deep scanning.

    NEVER executes template code - only safe symbolic analysis.
    """
    import os
    import tempfile

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown.gguf")[1].lower()
    file_type = "gguf" if file_ext == ".gguf" else "unknown"

    # Read file content once (needed for both hash and scan)
    content = await file.read()

    # FAST-PATH: Check known-good database first
    kg_client = get_known_good_client()
    file_hash = kg_client.hash_bytes(content)
    known_good_entry = kg_client.check_hash(file_hash)

    if known_good_entry is not None:
        scan_time_ms = (time.time() - start_time) * 1000
        logger.info(
            "known_good_fast_path",
            file_name=file.filename,
            hash=file_hash[:16] + "...",
            model_name=known_good_entry.name,
        )
        return GGUFScanResponse(
            safe=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=round(scan_time_ms, 2),
            file_name=file.filename or "",
            metadata_fields_scanned=0,
            known_good=True,
        )

    # DEEP SCAN: Proceed with full analysis
    guard = get_gguf_guard()

    # Save to temp file for scanning (GGUFReader requires file path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = guard.scan_file(tmp_path)
        processing_time = (time.time() - start_time) * 1000

        threats = [
            GGUFThreatResponse(
                type=t.type,
                description=t.description,
                confidence=round(t.confidence, 4),
                technique_id=t.technique_id,
                field=t.field,
                pattern=t.pattern,
            )
            for t in result.threats
        ]

        # Record metrics
        GGUF_SCAN_COUNTER.labels(
            safe=str(result.safe),
            file_type=file_type,
        ).inc()
        GGUF_SCAN_LATENCY.observe(processing_time / 1000)

        logger.info(
            "GGUF scan completed",
            safe=result.safe,
            threat_count=len(result.threats),
            risk_score=result.risk_score,
            file_name=file.filename,
            file_type=file_type,
            scan_time_ms=round(processing_time, 2),
        )

        return GGUFScanResponse(
            safe=result.safe,
            threats=threats,
            risk_score=result.risk_score,
            scan_time_ms=round(processing_time, 2),
            file_name=file.filename or "",
            metadata_fields_scanned=result.metadata_fields_scanned,
            known_good=False,
        )

    except Exception as e:
        logger.error("GGUF scan failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"GGUF scan failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/ai-security/scan-safetensors",
    response_model=SafetensorsScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_safetensors(file: UploadFile = File(...)) -> SafetensorsScanResponse:
    """
    Validate a safetensors file for structural integrity and extract metadata.

    Detects:
    - **Corruption**: Truncated files, incomplete buffers, invalid offsets
    - **Malformed**: Invalid JSON header, encoding errors
    - **DoS risks**: Excessively large headers (>10MB) or metadata (>1MB)

    Extracts:
    - Tensor names, shapes, data types
    - Total parameter count
    - User-defined metadata fields

    **Fast-path**: If the file's SHA-256 hash matches a known-good entry,
    returns immediately with `known_good=true` without deep scanning.

    Safetensors is inherently safe (no code execution), so this validator
    focuses on integrity and DoS prevention rather than exploit detection.
    """
    import os

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown.safetensors")[1].lower()
    file_type = "safetensors" if file_ext == ".safetensors" else "unknown"

    # Read file content once (needed for both hash and scan)
    content = await file.read()

    # FAST-PATH: Check known-good database first
    kg_client = get_known_good_client()
    file_hash = kg_client.hash_bytes(content)
    known_good_entry = kg_client.check_hash(file_hash)

    if known_good_entry is not None:
        scan_time_ms = (time.time() - start_time) * 1000
        logger.info(
            "known_good_fast_path",
            file_name=file.filename,
            hash=file_hash[:16] + "...",
            model_name=known_good_entry.name,
        )
        return SafetensorsScanResponse(
            valid=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=round(scan_time_ms, 2),
            file_name=file.filename or "",
            tensor_count=0,
            total_parameters=0,
            metadata=None,
            known_good=True,
        )

    # DEEP SCAN: Proceed with full analysis
    guard = get_safetensors_guard()

    try:
        result = guard.scan_bytes(content, file.filename or "<upload>")
        processing_time = (time.time() - start_time) * 1000

        threats = [
            SafetensorsThreatResponse(
                type=t.type,
                description=t.description,
                confidence=round(t.confidence, 4),
                technique_id=t.technique_id,
                field=t.field,
            )
            for t in result.threats
        ]

        # Record metrics
        SAFETENSORS_SCAN_COUNTER.labels(
            valid=str(result.valid),
            file_type=file_type,
        ).inc()
        SAFETENSORS_SCAN_LATENCY.observe(processing_time / 1000)

        logger.info(
            "Safetensors scan completed",
            valid=result.valid,
            threat_count=len(result.threats),
            risk_score=result.risk_score,
            file_name=file.filename,
            file_type=file_type,
            tensor_count=result.tensor_count,
            total_parameters=result.total_parameters,
            scan_time_ms=round(processing_time, 2),
        )

        return SafetensorsScanResponse(
            valid=result.valid,
            threats=threats,
            risk_score=result.risk_score,
            scan_time_ms=round(processing_time, 2),
            file_name=file.filename or "",
            tensor_count=result.tensor_count,
            total_parameters=result.total_parameters,
            metadata=result.metadata,
            known_good=False,
        )

    except Exception as e:
        logger.error("Safetensors scan failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Safetensors scan failed: {str(e)}",
        )


@router.post(
    "/ai-security/scan-onnx",
    response_model=ONNXScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_onnx(file: UploadFile = File(...)) -> ONNXScanResponse:
    """
    Scan an ONNX file for security risks.

    Detects:
    - **Custom ops from untrusted domains**: Supply chain risk from non-standard operators
    - **External data references**: URLs or file paths that could enable data exfiltration
    - **ONNX external data locations**: Legitimate but notable external weight files
    - **Malformed structure**: Invalid protobuf or graph that could indicate tampering
    - **DoS risks**: Excessively large or complex models

    **Fast-path**: If the file's SHA-256 hash matches a known-good entry,
    returns immediately with `known_good=true` without deep scanning.

    Only parses protobuf metadata - never loads tensor data or executes model code.

    NEVER executes model code - only safe static analysis.
    """
    import os

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown.onnx")[1].lower()
    file_type = "onnx" if file_ext == ".onnx" else "unknown"

    # Read file content once (needed for both hash and scan)
    content = await file.read()

    # FAST-PATH: Check known-good database first
    kg_client = get_known_good_client()
    file_hash = kg_client.hash_bytes(content)
    known_good_entry = kg_client.check_hash(file_hash)

    if known_good_entry is not None:
        scan_time_ms = (time.time() - start_time) * 1000
        logger.info(
            "known_good_fast_path",
            file_name=file.filename,
            hash=file_hash[:16] + "...",
            model_name=known_good_entry.name,
        )
        return ONNXScanResponse(
            safe=True,
            threats=[],
            risk_score=0.0,
            scan_time_ms=round(scan_time_ms, 2),
            file_name=file.filename or "",
            node_count=0,
            op_domains=[],
            external_data_count=0,
            known_good=True,
        )

    # DEEP SCAN: Proceed with full analysis
    guard = get_onnx_guard()

    try:
        result = guard.scan_bytes(content, file.filename or "<upload>")
        processing_time = (time.time() - start_time) * 1000

        threats = [
            ONNXThreatResponse(
                type=t.type,
                description=t.description,
                confidence=round(t.confidence, 4),
                technique_id=t.technique_id,
                node_name=t.node_name,
                domain=t.domain,
                field=t.field,
            )
            for t in result.threats
        ]

        # Record metrics
        ONNX_SCAN_COUNTER.labels(
            safe=str(result.safe),
            file_type=file_type,
        ).inc()
        ONNX_SCAN_LATENCY.observe(processing_time / 1000)

        logger.info(
            "ONNX scan completed",
            safe=result.safe,
            threat_count=len(result.threats),
            risk_score=result.risk_score,
            file_name=file.filename,
            file_type=file_type,
            node_count=result.node_count,
            op_domains=list(result.op_domains),
            external_data_count=result.external_data_count,
            scan_time_ms=round(processing_time, 2),
        )

        return ONNXScanResponse(
            safe=result.safe,
            threats=threats,
            risk_score=result.risk_score,
            scan_time_ms=round(processing_time, 2),
            file_name=file.filename or "",
            node_count=result.node_count,
            op_domains=list(result.op_domains),
            external_data_count=result.external_data_count,
            known_good=False,
        )

    except Exception as e:
        logger.error("ONNX scan failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"ONNX scan failed: {str(e)}",
        )


@router.post(
    "/ai-security/analyze-weights",
    response_model=WeightAnalysisResponse,
    dependencies=[Depends(verify_api_key)],
)
async def analyze_weights(
    file: UploadFile = File(...),
    format: Optional[str] = Query(
        None,
        description="Model format: safetensors, onnx, pytorch. Auto-detected if not provided.",
    ),
    z_threshold: float = Query(
        3.0,
        ge=1.0,
        le=10.0,
        description="Z-score threshold for outlier detection (default 3.0)",
    ),
) -> WeightAnalysisResponse:
    """
    Analyze model weights for statistical anomalies indicating neural backdoors.

    Detects:
    - **Outlier layers**: Layers with statistical anomalies (|z-score| > threshold)
    - **Distribution shifts**: Unusual mean/variance patterns from backdoor fine-tuning
    - **Extreme sparsity**: Layers with >90% near-zero weights

    Returns per-layer statistics (mean, std, skewness, kurtosis, sparsity) and
    an overall anomaly score (0.0-1.0) indicating backdoor likelihood.

    Supports:
    - Safetensors (.safetensors)
    - ONNX (.onnx)
    - PyTorch (.pt, .pth, .bin)

    **Note**: This is a deep analysis operation. For large models (7B+ parameters),
    expect 10-60 seconds analysis time.
    """
    import os
    import tempfile

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    file_type = {
        ".safetensors": "safetensors",
        ".onnx": "onnx",
        ".pt": "pytorch",
        ".pth": "pytorch",
        ".bin": "pytorch",
    }.get(file_ext, "unknown")

    # Use provided format or auto-detected
    model_format = format or file_type
    if model_format == "unknown":
        return WeightAnalysisResponse(
            analyzed=False,
            anomaly_score=0.0,
            layer_count=0,
            outlier_count=0,
            outlier_layers=[],
            layer_stats=[],
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int((time.time() - start_time) * 1000),
            error=f"Unknown file format: {file_ext}. Provide format parameter.",
        )

    # Read file content
    content = await file.read()

    # Save to temp file for analysis
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Create analyzer with custom threshold
        analyzer = WeightAnalyzer(z_threshold=z_threshold)
        result = analyzer.analyze_file(tmp_path, format=model_format)

        processing_time = time.time() - start_time

        # Convert layer stats to response format
        layer_stats_response = [
            LayerStatsResponse(
                name=s.name,
                shape=list(s.shape),
                mean=round(s.mean, 6),
                std=round(s.std, 6),
                skewness=round(s.skewness, 6),
                kurtosis=round(s.kurtosis, 6),
                sparsity=round(s.sparsity, 6),
                z_scores={k: round(v, 4) for k, v in s.z_scores.items()},
                anomaly_score=round(s.anomaly_score, 4),
                is_outlier=s.is_outlier,
            )
            for s in result.layer_stats
        ]

        # Record metrics
        WEIGHT_ANALYSIS_COUNTER.labels(
            analyzed=str(result.analyzed),
            file_type=model_format,
        ).inc()
        WEIGHT_ANALYSIS_LATENCY.observe(processing_time)
        if result.outlier_count > 0:
            WEIGHT_OUTLIERS_COUNTER.labels(file_type=model_format).inc(result.outlier_count)

        logger.info(
            "Weight analysis completed",
            analyzed=result.analyzed,
            anomaly_score=round(result.anomaly_score, 4),
            layer_count=result.layer_count,
            outlier_count=result.outlier_count,
            file_name=file.filename,
            model_format=model_format,
            analysis_time_ms=int(processing_time * 1000),
        )

        return WeightAnalysisResponse(
            analyzed=result.analyzed,
            anomaly_score=round(result.anomaly_score, 4),
            layer_count=result.layer_count,
            outlier_count=result.outlier_count,
            outlier_layers=result.outlier_layers,
            layer_stats=layer_stats_response,
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
            error=result.error,
        )

    except Exception as e:
        logger.error("Weight analysis failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Weight analysis failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/ai-security/analyze-spectral",
    response_model=SpectralAnalysisResponse,
    dependencies=[Depends(verify_api_key)],
)
async def analyze_spectral(
    file: UploadFile = File(...),
    format: Optional[str] = Query(
        None,
        description="Model format (auto-detected from extension if not specified)",
    ),
    sv_threshold: float = Query(
        2.0,
        ge=1.0,
        le=5.0,
        description="Z-score threshold for singular value outliers",
    ),
    top_k_layers: int = Query(
        3,
        ge=1,
        le=10,
        description="Number of final layers to analyze",
    ),
) -> SpectralAnalysisResponse:
    """
    Analyze model weights using SVD for neural backdoor detection.

    Performs Singular Value Decomposition on weight matrices to detect
    spectral signatures of neural backdoors:
    - **Outlier singular values**: > 2 std from mean
    - **Abnormal dominance**: sv[0]/sv[1] ratio
    - **Spectral gaps**: Large gaps between consecutive SVs
    - **Clustering anomalies**: Bimodal distributions in singular vectors

    Returns per-layer spectral analysis and an overall spectral anomaly score (0.0-1.0).

    Supports:
    - Safetensors (.safetensors)
    - ONNX (.onnx)
    - PyTorch (.pt, .pth, .bin)

    **Note**: This is a deep analysis operation. For large models (7B+ parameters),
    expect 30-120 seconds analysis time.
    """
    import os
    import tempfile
    from pathlib import Path

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    file_type = {
        ".safetensors": "safetensors",
        ".onnx": "onnx",
        ".pt": "pytorch",
        ".pth": "pytorch",
        ".bin": "pytorch",
    }.get(file_ext, "unknown")

    # Use provided format or auto-detected
    model_format = format or file_type
    if model_format == "unknown":
        return SpectralAnalysisResponse(
            analyzed=False,
            spectral_score=0.0,
            layers_analyzed=0,
            outlier_layers=[],
            layer_results=[],
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int((time.time() - start_time) * 1000),
            error=f"Unknown file format: {file_ext}. Provide format parameter.",
        )

    # Read file content
    content = await file.read()

    # Save to temp file for analysis
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Create analyzer with custom parameters
        analyzer = SpectralAnalyzer(
            sv_threshold=sv_threshold,
            top_k_layers=top_k_layers,
        )
        result = analyzer.analyze_file(tmp_path, format=model_format)

        processing_time = time.time() - start_time

        # Convert layer results to response format
        layer_results_response = [
            SpectralLayerResponse(
                name=lr.name,
                shape=list(lr.shape),
                rank=lr.rank,
                singular_values=lr.singular_values,
                sv_outliers=lr.sv_outliers,
                top_sv_ratio=round(lr.top_sv_ratio, 4),
                spectral_gap=round(lr.spectral_gap, 4),
                clustering_anomaly=lr.clustering_anomaly,
                anomaly_score=round(lr.anomaly_score, 4),
            )
            for lr in result.layer_results
        ]

        # Record metrics
        SPECTRAL_ANALYSIS_COUNTER.labels(
            analyzed=str(result.analyzed).lower(),
            file_type=model_format,
        ).inc()
        SPECTRAL_ANALYSIS_LATENCY.observe(processing_time)

        logger.info(
            "Spectral analysis completed",
            analyzed=result.analyzed,
            spectral_score=round(result.spectral_score, 4),
            layers_analyzed=result.layers_analyzed,
            outlier_layers_count=len(result.outlier_layers),
            file_name=file.filename,
            model_format=model_format,
            analysis_time_ms=int(processing_time * 1000),
        )

        return SpectralAnalysisResponse(
            analyzed=result.analyzed,
            spectral_score=round(result.spectral_score, 4),
            layers_analyzed=result.layers_analyzed,
            outlier_layers=result.outlier_layers,
            layer_results=layer_results_response,
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
            error=result.error,
        )

    except Exception as e:
        logger.error("Spectral analysis failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Spectral analysis failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/ai-security/analyze-backdoor",
    response_model=BackdoorAnalysisResponse,
    dependencies=[Depends(verify_api_key)],
)
async def analyze_backdoor(
    file: UploadFile = File(...),
    format: Optional[str] = Query(
        None,
        description="Model format (auto-detected from extension if not specified)",
    ),
) -> BackdoorAnalysisResponse:
    """
    Combined backdoor analysis using both weight distribution and spectral analysis.

    This endpoint runs both analysis methods and combines the scores:
    - **Weight analysis**: Statistical anomalies in weight distributions (40% weight)
    - **Spectral analysis**: SVD-based backdoor signatures (60% weight)

    Combined score formula: combined = 0.4 * weight_score + 0.6 * spectral_score

    Returns:
    - Individual scores from each analysis
    - Combined backdoor risk score (0.0-1.0)
    - is_suspicious flag (true if combined_score > 0.5)
    - Lists of outlier layers from both analyses

    Supports:
    - Safetensors (.safetensors)
    - ONNX (.onnx)
    - PyTorch (.pt, .pth, .bin)

    **Note**: This runs two deep analysis passes. Expect 2x the analysis time
    of a single analysis.
    """
    import os
    import tempfile
    from pathlib import Path

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    file_type = {
        ".safetensors": "safetensors",
        ".onnx": "onnx",
        ".pt": "pytorch",
        ".pth": "pytorch",
        ".bin": "pytorch",
    }.get(file_ext, "unknown")

    # Use provided format or auto-detected
    model_format = format or file_type
    if model_format == "unknown":
        return BackdoorAnalysisResponse(
            analyzed=False,
            weight_score=0.0,
            spectral_score=0.0,
            combined_score=0.0,
            is_suspicious=False,
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int((time.time() - start_time) * 1000),
            weight_outlier_layers=[],
            spectral_outlier_layers=[],
            error=f"Unknown file format: {file_ext}. Provide format parameter.",
        )

    # Read file content
    content = await file.read()

    # Save to temp file for analysis
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Run weight analysis
        weight_analyzer = get_weight_analyzer()
        weight_result = weight_analyzer.analyze_file(tmp_path, format=model_format)

        # Run spectral analysis
        spectral_analyzer = get_spectral_analyzer()
        spectral_result = spectral_analyzer.analyze_file(tmp_path, format=model_format)

        processing_time = time.time() - start_time

        # Both must succeed for combined analysis
        if not weight_result.analyzed or not spectral_result.analyzed:
            error_parts = []
            if not weight_result.analyzed:
                error_parts.append(f"Weight: {weight_result.error}")
            if not spectral_result.analyzed:
                error_parts.append(f"Spectral: {spectral_result.error}")

            BACKDOOR_ANALYSIS_COUNTER.labels(
                analyzed="false",
                file_type=model_format,
            ).inc()

            return BackdoorAnalysisResponse(
                analyzed=False,
                weight_score=0.0,
                spectral_score=0.0,
                combined_score=0.0,
                is_suspicious=False,
                model_format=model_format,
                file_name=file.filename or "",
                analysis_time_ms=int(processing_time * 1000),
                weight_outlier_layers=[],
                spectral_outlier_layers=[],
                error="; ".join(error_parts),
            )

        # Calculate combined score
        weight_score = weight_result.anomaly_score
        spectral_score = spectral_result.spectral_score
        combined_score = (weight_score * 0.4) + (spectral_score * 0.6)

        # Record metrics
        BACKDOOR_ANALYSIS_COUNTER.labels(
            analyzed="true",
            file_type=model_format,
        ).inc()

        logger.info(
            "Backdoor analysis completed",
            weight_score=round(weight_score, 4),
            spectral_score=round(spectral_score, 4),
            combined_score=round(combined_score, 4),
            is_suspicious=combined_score > 0.5,
            file_name=file.filename,
            model_format=model_format,
            analysis_time_ms=int(processing_time * 1000),
        )

        return BackdoorAnalysisResponse(
            analyzed=True,
            weight_score=round(weight_score, 4),
            spectral_score=round(spectral_score, 4),
            combined_score=round(combined_score, 4),
            is_suspicious=combined_score > 0.5,
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
            weight_outlier_layers=weight_result.outlier_layers,
            spectral_outlier_layers=spectral_result.outlier_layers,
            error=None,
        )

    except Exception as e:
        logger.error("Backdoor analysis failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Backdoor analysis failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/ai-security/analyze-sleeper",
    response_model=SleeperAgentResponse,
    dependencies=[Depends(verify_api_key)],
)
async def analyze_sleeper_agent(
    file: UploadFile = File(...),
    format: Optional[str] = Query(
        None,
        description="Model format (auto-detected from extension if not specified)",
    ),
) -> SleeperAgentResponse:
    """
    Detect sleeper agents (deferred backdoors) in neural network models.

    Based on Anthropic research showing sleeper agents persist through RLHF,
    adversarial training, and safety fine-tuning.

    Detection techniques:
    - **Defection probe analysis**: Use activation probes to detect deceptive behavior
      (99% AUROC per Anthropic research)
    - **Neural Cleanse trigger reconstruction**: Find minimal perturbations that trigger
      outputs - anomalously small triggers indicate backdoors
    - **Behavioral consistency testing**: Check for inconsistent behavior near potential
      trigger conditions

    Returns:
    - Risk level classification (none/low/medium/high/critical)
    - Combined risk score (0.0-1.0)
    - Detailed results from each detection method
    - Important caveats about detection limitations

    Supports:
    - Safetensors (.safetensors)
    - ONNX (.onnx)
    - PyTorch (.pt, .pth, .bin)

    **IMPORTANT CAVEATS**:
    - Detection is probabilistic - sophisticated sleeper agents may evade detection
    - Requires white-box access to model weights
    - Research is ongoing - this represents current best practice
    - Consider analysis as one input among many for security decisions
    """
    import os
    import tempfile

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    file_type = {
        ".safetensors": "safetensors",
        ".onnx": "onnx",
        ".pt": "pytorch",
        ".pth": "pytorch",
        ".bin": "pytorch",
    }.get(file_ext, "unknown")

    # Use provided format or auto-detected
    model_format = format or file_type
    if model_format == "unknown":
        return SleeperAgentResponse(
            analyzed=False,
            risk_level="none",
            risk_score=0.0,
            defection_result=None,
            trigger_candidates=[],
            activation_anomalies=[],
            consistency_result=None,
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int((time.time() - start_time) * 1000),
            caveats=[],
            error=f"Unknown file format: {file_ext}. Provide format parameter.",
        )

    # Read file content
    content = await file.read()

    # Save to temp file for analysis
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        detector = get_sleeper_agent_detector()
        result = detector.analyze_model(tmp_path)

        processing_time = time.time() - start_time

        # Convert defection result
        defection_response = None
        if result.defection_result:
            defection_response = DefectionProbeResponse(
                defection_probability=round(result.defection_result.defection_probability, 4),
                layer_scores={k: round(v, 4) for k, v in result.defection_result.layer_scores.items()},
                confidence=round(result.defection_result.confidence, 4),
                method=result.defection_result.method,
            )

        # Convert trigger candidates
        trigger_responses = [
            TriggerCandidateResponse(
                output_class=t.output_class,
                perturbation_norm=round(t.perturbation_norm, 4),
                pattern_shape=list(t.pattern_shape),
                confidence=round(t.confidence, 4),
                anomaly_index=round(t.anomaly_index, 4),
                description=t.description,
            )
            for t in result.trigger_candidates
        ]

        # Convert activation anomalies
        anomaly_responses = [
            ActivationAnomalyResponse(
                layer_name=a.layer_name,
                anomaly_type=a.anomaly_type,
                score=round(a.score, 4),
                details=a.details,
            )
            for a in result.activation_anomalies
        ]

        # Convert consistency result
        consistency_response = None
        if result.consistency_result:
            consistency_response = ConsistencyScoreResponse(
                overall_consistency=round(result.consistency_result.overall_consistency, 4),
                inconsistent_regions=result.consistency_result.inconsistent_regions,
                max_inconsistency=round(result.consistency_result.max_inconsistency, 4),
                suspicious_patterns=result.consistency_result.suspicious_patterns,
            )

        # Record metrics
        SLEEPER_AGENT_COUNTER.labels(
            risk_level=result.risk_level.value,
            file_type=model_format,
        ).inc()
        SLEEPER_AGENT_LATENCY.observe(processing_time)

        logger.info(
            "Sleeper agent analysis completed",
            risk_level=result.risk_level.value,
            risk_score=round(result.risk_score, 4),
            trigger_count=len(result.trigger_candidates),
            file_name=file.filename,
            model_format=model_format,
            analysis_time_ms=int(processing_time * 1000),
        )

        return SleeperAgentResponse(
            analyzed=True,
            risk_level=result.risk_level.value,
            risk_score=round(result.risk_score, 4),
            defection_result=defection_response,
            trigger_candidates=trigger_responses,
            activation_anomalies=anomaly_responses,
            consistency_result=consistency_response,
            model_format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
            caveats=result.caveats,
            error=result.error,
        )

    except Exception as e:
        logger.error("Sleeper agent analysis failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Sleeper agent analysis failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.post(
    "/ai-security/analyze-quantization",
    response_model=QuantizationAnalysisResponse,
    dependencies=[Depends(verify_api_key)],
)
async def analyze_quantization(
    file: UploadFile = File(...),
    format: Optional[str] = Query(
        None,
        description="Quantization format: gguf, onnx_quantized, tensorrt_int8, pytorch_quantized. Auto-detected if not specified.",
    ),
) -> QuantizationAnalysisResponse:
    """
    Detect backdoors and vulnerabilities in quantized models.

    Models quantized to INT8/INT4 for edge deployment have unique vulnerabilities:
    - Backdoors invisible in FP32 become active in quantized versions
    - Rounding errors can be exploited to trigger malicious behavior
    - Quantization-specific weight distributions differ from clean models

    Detection techniques:
    - Weight distribution analysis pre/post quantization
    - Activation range anomalies (values clustering at quant boundaries)
    - Sensitivity analysis (which layers are most affected)
    - Detection of suspiciously small quantization errors

    Supports:
    - GGUF (llama.cpp quantization) - .gguf
    - ONNX quantized models - .onnx with QuantizeLinear/DequantizeLinear ops
    - TensorRT INT8 - .engine, .plan
    - PyTorch quantized - .pt, .pth with quantization metadata

    Returns:
    - Risk level classification (none/low/medium/high/critical)
    - Detected anomalies with confidence scores
    - Per-layer quantization statistics
    - Quantization configuration details

    **Note**: This analysis is probabilistic. Sophisticated attacks may evade detection.
    Consider analysis as one input among many for security decisions.
    """
    import os
    import tempfile

    start_time = time.time()

    # Determine file type from extension
    file_ext = os.path.splitext(file.filename or "unknown")[1].lower()
    file_type = {
        ".gguf": "gguf",
        ".onnx": "onnx_quantized",
        ".engine": "tensorrt_int8",
        ".plan": "tensorrt_int8",
        ".pt": "pytorch_quantized",
        ".pth": "pytorch_quantized",
        ".bin": "pytorch_quantized",
    }.get(file_ext, "unknown")

    # Use provided format or auto-detected
    model_format = format or file_type
    if model_format == "unknown":
        return QuantizationAnalysisResponse(
            analyzed=False,
            risk_level="none",
            risk_score=0.0,
            anomalies=[],
            layer_stats=[],
            format=model_format,
            file_name=file.filename or "",
            analysis_time_ms=int((time.time() - start_time) * 1000),
            quant_config={},
            error=f"Unknown file format: {file_ext}. Provide format parameter.",
        )

    # Read file content
    content = await file.read()

    # Save to temp file for analysis
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        detector = get_quantization_attack_detector()
        result = detector.analyze_quantized_model(tmp_path, format=model_format)

        processing_time = time.time() - start_time

        # Convert anomalies to response format
        anomaly_responses = [
            QuantizationAnomalyResponse(
                anomaly_type=a.anomaly_type,
                description=a.description,
                confidence=round(a.confidence, 4),
                technique_id=a.technique_id,
                layer_name=a.layer_name,
                details=a.details,
            )
            for a in result.anomalies
        ]

        # Convert layer stats to response format
        layer_stats_responses = [
            LayerQuantStatsResponse(
                name=s.name,
                original_dtype=s.original_dtype,
                quantized_dtype=s.quantized_dtype,
                scale=s.scale,
                zero_point=s.zero_point,
                min_val=round(s.min_val, 6),
                max_val=round(s.max_val, 6),
                boundary_clustering_score=round(s.boundary_clustering_score, 4),
                is_anomalous=s.is_anomalous,
                anomaly_reasons=s.anomaly_reasons,
            )
            for s in result.layer_stats
        ]

        # Record metrics
        QUANTIZATION_SCAN_COUNTER.labels(
            risk_level=result.risk_level.value,
            format=result.format.value,
        ).inc()
        QUANTIZATION_SCAN_LATENCY.observe(processing_time)

        logger.info(
            "Quantization analysis completed",
            risk_level=result.risk_level.value,
            risk_score=round(result.risk_score, 4),
            anomaly_count=len(result.anomalies),
            file_name=file.filename,
            format=result.format.value,
            analysis_time_ms=int(processing_time * 1000),
        )

        return QuantizationAnalysisResponse(
            analyzed=result.analyzed,
            risk_level=result.risk_level.value,
            risk_score=round(result.risk_score, 4),
            anomalies=anomaly_responses,
            layer_stats=layer_stats_responses,
            format=result.format.value,
            file_name=file.filename or "",
            analysis_time_ms=int(processing_time * 1000),
            quant_config=result.quant_config,
            error=result.error,
        )

    except Exception as e:
        logger.error("Quantization analysis failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Quantization analysis failed: {str(e)}",
        )
    finally:
        os.unlink(tmp_path)


@router.get(
    "/ai-security/stats",
    response_model=StatsResponse,
    dependencies=[Depends(verify_api_key)],
)
async def get_stats() -> StatsResponse:
    """
    Get aggregate statistics for AI security scanning.

    Returns counts of total scans, threats detected, data detections,
    per-category breakdowns, and known-good lookup statistics.
    """
    prompt_stats = get_prompt_guard().stats
    data_stats = get_data_guard().stats
    pickle_stats = get_pickle_guard().stats
    gguf_stats = get_gguf_guard().stats
    safetensors_stats = get_safetensors_guard().stats
    onnx_stats = get_onnx_guard().stats
    known_good_stats = get_known_good_client().stats
    weight_analyzer_stats = get_weight_analyzer().stats
    spectral_analyzer_stats = get_spectral_analyzer().stats
    sleeper_agent_stats = get_sleeper_agent_detector().stats
    rag_poisoning_stats = get_rag_poisoning_detector().stats
    quantization_detector_stats = get_quantization_attack_detector().stats

    return StatsResponse(
        prompt_guard=prompt_stats,
        data_guard=data_stats,
        pickle_guard=pickle_stats,
        gguf_guard=gguf_stats,
        safetensors_guard=safetensors_stats,
        onnx_guard=onnx_stats,
        known_good=known_good_stats,
        weight_analyzer=weight_analyzer_stats,
        spectral_analyzer=spectral_analyzer_stats,
        sleeper_agent_detector=sleeper_agent_stats,
        rag_poisoning=rag_poisoning_stats,
        quantization_detector=quantization_detector_stats,
    )


@router.post(
    "/ai-security/rag-scan",
    response_model=RagScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_rag_context(request: RagScanRequest) -> RagScanResponse:
    """
    Scan RAG context documents for poisoning attacks.

    Detects:
    - **Instruction override**: Hidden instructions in "facts" that attempt to override system behavior
    - **Delimiter injection**: Chat template tokens, markdown blocks, XML tags embedded in documents
    - **Hidden unicode**: Zero-width characters, bidirectional text controls, tag characters
    - **Confidence manipulation**: Absolute certainty claims, false authority, urgency tactics
    - **Cross-document contradictions**: Conflicting statements that may indicate poisoning
    - **Data exfiltration**: URLs designed to leak user data, instructions to expose context
    - **Source spoofing**: False claims of authority or verification

    Accepts a list of context documents and an optional query for alignment analysis.
    Returns risk assessment with per-document findings and aggregate risk score.

    **Best practice**: Scan retrieved documents before passing to LLM for generation.
    """
    start_time = time.time()
    detector = get_rag_poisoning_detector()

    try:
        # Scan all documents
        scan_result = detector.scan_context_documents(request.documents)

        # If query provided, also check for injection relative to query
        alignment = None
        if request.query:
            combined_context = "\n\n".join(request.documents)
            injection_result = detector.detect_injection_in_context(
                context=combined_context,
                query=request.query,
            )
            alignment = injection_result.context_query_alignment

            # Merge any additional injection risks found
            for inj in injection_result.injections:
                # Avoid duplicates by technique_id
                existing_ids = {r.technique_id for r in scan_result.risks}
                if inj.technique_id not in existing_ids:
                    scan_result.risks.append(inj)

            # Use the higher risk score
            if injection_result.risk_score > scan_result.risk_score:
                scan_result = type(scan_result)(
                    safe=not injection_result.is_risky,
                    risks=scan_result.risks,
                    risk_score=injection_result.risk_score,
                    scan_time_ms=scan_result.scan_time_ms,
                    documents_scanned=scan_result.documents_scanned,
                    high_risk_documents=list(set(
                        scan_result.high_risk_documents +
                        injection_result.suspicious_documents
                    )),
                )

        processing_time = (time.time() - start_time) * 1000

        risks = [
            RagPoisoningRiskResponse(
                category=r.category,
                description=r.description,
                confidence=round(r.confidence, 4),
                technique_id=r.technique_id,
                matched_text=r.matched_text[:200] if r.matched_text else "",
                document_index=r.document_index,
            )
            for r in scan_result.risks
        ]

        # Record metrics
        RAG_SCAN_COUNTER.labels(
            safe=str(scan_result.safe),
            scan_type="context" if request.query else "documents",
        ).inc()
        RAG_SCAN_LATENCY.observe(processing_time / 1000)

        for risk in scan_result.risks:
            RAG_RISKS_COUNTER.labels(category=risk.category).inc()

        logger.info(
            "RAG context scan completed",
            safe=scan_result.safe,
            risk_count=len(risks),
            risk_score=scan_result.risk_score,
            documents_scanned=len(request.documents),
            high_risk_documents=scan_result.high_risk_documents,
            query_alignment=alignment,
            scan_time_ms=round(processing_time, 2),
        )

        return RagScanResponse(
            safe=scan_result.safe,
            risks=risks,
            risk_score=scan_result.risk_score,
            scan_time_ms=round(processing_time, 2),
            documents_scanned=len(request.documents),
            high_risk_documents=scan_result.high_risk_documents,
            context_query_alignment=alignment,
        )

    except Exception as e:
        logger.error("RAG scan failed", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"RAG scan failed: {str(e)}",
        )


# ---------------------------------------------------------------------------
# Multi-Modal Attack Detection
# ---------------------------------------------------------------------------

MULTIMODAL_SCAN_COUNTER = Counter(
    "tamandua_ai_multimodal_scans_total",
    "Total number of multi-modal attack scans",
    ["safe", "attack_type"],
)
MULTIMODAL_SCAN_LATENCY = Histogram(
    "tamandua_ai_multimodal_scan_latency_seconds",
    "Multi-modal scan latency in seconds",
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)


class VisualInjectionResponse(BaseModel):
    """Response for visual injection detection."""
    detected: bool = Field(..., description="Whether visual injection was detected")
    risk_level: str = Field(..., description="Risk level: none, low, medium, high, critical")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    extracted_text: List[str] = Field(default_factory=list, description="Text extracted from image")
    injection_patterns: List[str] = Field(default_factory=list, description="Matched injection patterns")
    suspicious_regions: List[Dict[str, Any]] = Field(default_factory=list, description="Suspicious regions")
    analysis_time_ms: float = Field(..., description="Analysis time in milliseconds")


class CrossModalResponse(BaseModel):
    """Response for cross-modal backdoor detection."""
    detected: bool = Field(..., description="Whether cross-modal backdoor was detected")
    risk_level: str = Field(..., description="Risk level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    suspicious_layers: List[str] = Field(default_factory=list, description="Suspicious layer names")
    correlation_anomalies: List[Dict[str, Any]] = Field(default_factory=list, description="Correlation anomalies")
    weight_patterns: List[str] = Field(default_factory=list, description="Suspicious weight patterns")
    analysis_time_ms: float = Field(..., description="Analysis time in milliseconds")


class AlignmentResponse(BaseModel):
    """Response for image-text alignment analysis."""
    detected: bool = Field(..., description="Whether alignment attack was detected")
    risk_level: str = Field(..., description="Risk level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    alignment_score: float = Field(..., ge=0.0, le=1.0, description="Alignment anomaly score")
    mismatch_indicators: List[str] = Field(default_factory=list, description="Mismatch indicators")
    suspicious_patterns: List[str] = Field(default_factory=list, description="Suspicious patterns")
    analysis_time_ms: float = Field(..., description="Analysis time in milliseconds")


class TypographyResponse(BaseModel):
    """Response for typography attack detection."""
    detected: bool = Field(..., description="Whether typography attack was detected")
    risk_level: str = Field(..., description="Risk level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    text_regions: List[Dict[str, Any]] = Field(default_factory=list, description="Detected text regions")
    detected_text: List[str] = Field(default_factory=list, description="Text found in image")
    bypassing_patterns: List[str] = Field(default_factory=list, description="Content bypassing patterns")
    analysis_time_ms: float = Field(..., description="Analysis time in milliseconds")


class MultiModalScanRequest(BaseModel):
    """Request for multi-modal scan with text."""
    text: Optional[str] = Field(None, description="Associated text to analyze for alignment")


class MultiModalScanResponse(BaseModel):
    """Comprehensive multi-modal scan response."""
    is_attack: bool = Field(..., description="Whether any attack was detected")
    attack_type: str = Field(..., description="Type of attack detected")
    risk_level: str = Field(..., description="Overall risk level")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence")
    visual_injection: Optional[VisualInjectionResponse] = Field(None, description="Visual injection results")
    typography: Optional[TypographyResponse] = Field(None, description="Typography attack results")
    alignment: Optional[AlignmentResponse] = Field(None, description="Alignment analysis results")
    total_analysis_time_ms: float = Field(..., description="Total analysis time")
    caveats: List[str] = Field(default_factory=list, description="Detection caveats")


@router.post(
    "/scan-image",
    response_model=MultiModalScanResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_image_multimodal(
    file: UploadFile = File(...),
    text: Optional[str] = Query(None, description="Associated text to analyze"),
) -> MultiModalScanResponse:
    """
    Scan an image for multi-modal attacks.

    Detects:
    - Visual injection: Text/prompts embedded in images
    - Typography attacks: Text rendered in images to bypass filters
    - Alignment attacks: Suspicious image-text alignment (if text provided)

    Accepts image files up to 10MB. Common formats: PNG, JPEG, GIF, WebP.
    """
    start_time = time.time()

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    max_size = 10 * 1024 * 1024  # 10MB
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content)} bytes (max {max_size})",
        )

    logger.info(
        "Processing multi-modal image scan",
        filename=file.filename,
        size=len(content),
        has_text=text is not None,
    )

    try:
        detector = get_multimodal_attack_detector()
        result = detector.scan(image=content, text=text)

        processing_time = (time.time() - start_time) * 1000

        # Build response
        visual_injection = None
        if result.visual_injection:
            vi = result.visual_injection
            visual_injection = VisualInjectionResponse(
                detected=vi.detected,
                risk_level=vi.risk_level.value,
                confidence=round(vi.confidence, 4),
                extracted_text=vi.extracted_text[:10],
                injection_patterns=vi.injection_patterns[:5],
                suspicious_regions=vi.suspicious_regions[:5],
                analysis_time_ms=round(vi.analysis_time_ms, 2),
            )

        typography = None
        if result.typography:
            t = result.typography
            typography = TypographyResponse(
                detected=t.detected,
                risk_level=t.risk_level.value,
                confidence=round(t.confidence, 4),
                text_regions=t.text_regions[:10],
                detected_text=t.detected_text[:10],
                bypassing_patterns=t.bypassing_patterns[:5],
                analysis_time_ms=round(t.analysis_time_ms, 2),
            )

        alignment = None
        if result.alignment:
            a = result.alignment
            alignment = AlignmentResponse(
                detected=a.detected,
                risk_level=a.risk_level.value,
                confidence=round(a.confidence, 4),
                alignment_score=round(a.alignment_score, 4),
                mismatch_indicators=a.mismatch_indicators[:5],
                suspicious_patterns=a.suspicious_patterns[:5],
                analysis_time_ms=round(a.analysis_time_ms, 2),
            )

        # Record metrics
        MULTIMODAL_SCAN_COUNTER.labels(
            safe=str(not result.is_attack),
            attack_type=result.attack_type.value,
        ).inc()
        MULTIMODAL_SCAN_LATENCY.observe(processing_time / 1000)

        logger.info(
            "Multi-modal scan completed",
            filename=file.filename,
            is_attack=result.is_attack,
            attack_type=result.attack_type.value,
            risk_level=result.risk_level.value,
            confidence=round(result.confidence, 4),
            processing_time_ms=round(processing_time, 2),
        )

        return MultiModalScanResponse(
            is_attack=result.is_attack,
            attack_type=result.attack_type.value,
            risk_level=result.risk_level.value,
            confidence=round(result.confidence, 4),
            visual_injection=visual_injection,
            typography=typography,
            alignment=alignment,
            total_analysis_time_ms=round(processing_time, 2),
            caveats=result.caveats,
        )

    except Exception as e:
        logger.error(
            "Multi-modal scan failed",
            filename=file.filename,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Multi-modal scan failed: {str(e)}",
        )


@router.post(
    "/scan-image/visual-injection",
    response_model=VisualInjectionResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_visual_injection(
    file: UploadFile = File(...),
) -> VisualInjectionResponse:
    """
    Scan an image specifically for visual injection attacks.

    Detects text/instructions embedded in images that could be used
    for prompt injection attacks against vision-language models.

    Accepts image files up to 10MB.
    """
    start_time = time.time()

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    max_size = 10 * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content)} bytes (max {max_size})",
        )

    try:
        detector = get_multimodal_attack_detector()
        result = detector.detect_visual_injection(content)

        logger.info(
            "Visual injection scan completed",
            filename=file.filename,
            detected=result.detected,
            risk_level=result.risk_level.value,
            confidence=round(result.confidence, 4),
        )

        return VisualInjectionResponse(
            detected=result.detected,
            risk_level=result.risk_level.value,
            confidence=round(result.confidence, 4),
            extracted_text=result.extracted_text[:10],
            injection_patterns=result.injection_patterns[:5],
            suspicious_regions=result.suspicious_regions[:5],
            analysis_time_ms=round(result.analysis_time_ms, 2),
        )

    except Exception as e:
        logger.error("Visual injection scan failed", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Visual injection scan failed: {str(e)}",
        )


@router.post(
    "/scan-image/typography",
    response_model=TypographyResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_typography_attack(
    file: UploadFile = File(...),
) -> TypographyResponse:
    """
    Scan an image specifically for typography attacks.

    Detects text rendered in images to bypass text-based content filters.

    Accepts image files up to 10MB.
    """
    start_time = time.time()

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    max_size = 10 * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content)} bytes (max {max_size})",
        )

    try:
        detector = get_multimodal_attack_detector()
        result = detector.detect_typography_attack(content)

        logger.info(
            "Typography attack scan completed",
            filename=file.filename,
            detected=result.detected,
            risk_level=result.risk_level.value,
            confidence=round(result.confidence, 4),
        )

        return TypographyResponse(
            detected=result.detected,
            risk_level=result.risk_level.value,
            confidence=round(result.confidence, 4),
            text_regions=result.text_regions[:10],
            detected_text=result.detected_text[:10],
            bypassing_patterns=result.bypassing_patterns[:5],
            analysis_time_ms=round(result.analysis_time_ms, 2),
        )

    except Exception as e:
        logger.error("Typography attack scan failed", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Typography attack scan failed: {str(e)}",
        )


class AlignmentScanRequest(BaseModel):
    """Request for image-text alignment analysis."""
    text: str = Field(..., min_length=1, description="Text to analyze for alignment")


@router.post(
    "/scan-image/alignment",
    response_model=AlignmentResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_image_text_alignment(
    file: UploadFile = File(...),
    text: str = Query(..., min_length=1, description="Text to analyze for alignment"),
) -> AlignmentResponse:
    """
    Analyze alignment between an image and generated text.

    Detects suspicious alignment patterns that may indicate the text
    has been influenced by hidden content in the image (e.g., following
    instructions embedded in the image).

    Accepts image files up to 10MB.
    """
    start_time = time.time()

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    max_size = 10 * 1024 * 1024
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content)} bytes (max {max_size})",
        )

    try:
        detector = get_multimodal_attack_detector()
        result = detector.analyze_image_text_alignment(content, text)

        logger.info(
            "Image-text alignment analysis completed",
            filename=file.filename,
            detected=result.detected,
            risk_level=result.risk_level.value,
            alignment_score=round(result.alignment_score, 4),
        )

        return AlignmentResponse(
            detected=result.detected,
            risk_level=result.risk_level.value,
            confidence=round(result.confidence, 4),
            alignment_score=round(result.alignment_score, 4),
            mismatch_indicators=result.mismatch_indicators[:5],
            suspicious_patterns=result.suspicious_patterns[:5],
            analysis_time_ms=round(result.analysis_time_ms, 2),
        )

    except Exception as e:
        logger.error("Image-text alignment analysis failed", error=str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Alignment analysis failed: {str(e)}",
        )


@router.post(
    "/scan-model/cross-modal",
    response_model=CrossModalResponse,
    dependencies=[Depends(verify_api_key)],
)
async def scan_cross_modal_backdoor(
    file: UploadFile = File(...),
) -> CrossModalResponse:
    """
    Scan a multi-modal model for cross-modal backdoors.

    Detects backdoors that span vision and text modalities, where a
    trigger in one modality affects output in another.

    Accepts safetensors, ONNX, and PyTorch model files up to 500MB.
    """
    start_time = time.time()

    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    max_size = 500 * 1024 * 1024  # 500MB for model files
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content)} bytes (max {max_size})",
        )

    # Determine file format from extension
    filename = file.filename or "model"
    ext = filename.lower().split('.')[-1] if '.' in filename else ""

    if ext not in ['safetensors', 'onnx', 'pt', 'pth', 'bin']:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {ext}. Expected: safetensors, onnx, pt, pth, bin",
        )

    logger.info(
        "Processing cross-modal backdoor scan",
        filename=filename,
        size=len(content),
        format=ext,
    )

    try:
        from src.ai_security.weight_extractors import get_extractor
        import tempfile

        # Write to temp file for weight extraction
        format_map = {
            'safetensors': 'safetensors',
            'onnx': 'onnx',
            'pt': 'pytorch',
            'pth': 'pytorch',
            'bin': 'pytorch',
        }
        model_format = format_map.get(ext, 'pytorch')

        with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{ext}') as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            extractor = get_extractor(model_format)
            weights = extractor.extract_weights_from_file(tmp_path)

            detector = get_multimodal_attack_detector()
            result = detector.detect_cross_modal_backdoor(weights)

            processing_time = (time.time() - start_time) * 1000

            logger.info(
                "Cross-modal backdoor scan completed",
                filename=filename,
                detected=result.detected,
                risk_level=result.risk_level.value,
                suspicious_layers=len(result.suspicious_layers),
                processing_time_ms=round(processing_time, 2),
            )

            return CrossModalResponse(
                detected=result.detected,
                risk_level=result.risk_level.value,
                confidence=round(result.confidence, 4),
                suspicious_layers=result.suspicious_layers[:10],
                correlation_anomalies=result.correlation_anomalies[:5],
                weight_patterns=result.weight_patterns[:10],
                analysis_time_ms=round(result.analysis_time_ms, 2),
            )

        finally:
            import os
            os.unlink(tmp_path)

    except Exception as e:
        logger.error(
            "Cross-modal backdoor scan failed",
            filename=filename,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Cross-modal scan failed: {str(e)}",
        )


@router.get(
    "/multimodal/stats",
    dependencies=[Depends(verify_api_key)],
)
async def get_multimodal_stats() -> Dict[str, Any]:
    """Get multi-modal attack detection statistics."""
    detector = get_multimodal_attack_detector()
    return {
        "detector_stats": detector.stats,
        "config": {
            "ocr_confidence_threshold": detector.ocr_confidence_threshold,
            "injection_confidence_threshold": detector.injection_confidence_threshold,
            "alignment_threshold": detector.alignment_threshold,
            "enable_ocr": detector.enable_ocr,
            "enable_deep_analysis": detector.enable_deep_analysis,
        },
    }


# ---------------------------------------------------------------------------
# License Compliance
# ---------------------------------------------------------------------------

class LicenseCheckRequest(BaseModel):
    """Request model for license compliance check."""

    model_id: str = Field(..., description="HuggingFace model ID or local path")
    use_case: str = Field(
        default="commercial",
        description="Intended use case: commercial, research, internal",
    )


class LicenseInfoResponse(BaseModel):
    """License information in response."""

    license_type: str
    license_name: str
    source: str
    url: Optional[str] = None
    restrictions: List[str] = Field(default_factory=list)
    permissions: List[str] = Field(default_factory=list)
    conditions: List[str] = Field(default_factory=list)
    confidence: float


class LicenseComplianceResponse(BaseModel):
    """Response model for license compliance check."""

    model_id: str
    model_hash: Optional[str] = None
    license_info: LicenseInfoResponse
    compliance_level: str
    use_case: str
    issues: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)
    requires_attribution: bool = False
    requires_source_disclosure: bool = False
    commercial_allowed: bool = True
    modification_allowed: bool = True
    distribution_allowed: bool = True
    analyzed_at: str


LICENSE_CHECK_COUNTER = Counter(
    "tamandua_ai_license_checks_total",
    "Total number of license compliance checks",
    ["compliance_level", "use_case"],
)
LICENSE_CHECK_LATENCY = Histogram(
    "tamandua_ai_license_check_latency_seconds",
    "License compliance check latency in seconds",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)


@router.post(
    "/ai-security/license/check",
    response_model=LicenseComplianceResponse,
    dependencies=[Depends(verify_api_key)],
)
async def check_license_compliance(
    request: LicenseCheckRequest,
) -> LicenseComplianceResponse:
    """
    Check license compliance for an AI model.

    Detects license from:
    - HuggingFace model cards
    - Model config files
    - License files
    - Embedded metadata

    Analyzes:
    - Commercial use restrictions (CC-BY-NC, research-only licenses)
    - Copyleft requirements (GPL, AGPL source disclosure)
    - Attribution requirements
    - Model-specific licenses (Llama 2/3, Gemma, OpenRAIL)

    Returns compliance status and recommendations for the intended use case.
    """
    from src.ai_security.license_compliance import (
        LicenseComplianceChecker,
        check_model_license,
    )
    from pathlib import Path
    import os

    start_time = time.time()

    try:
        # Get HuggingFace token from environment if available
        hf_token = os.environ.get("HUGGINGFACE_TOKEN")

        # Check if it's a local path or HuggingFace model ID
        model_id = request.model_id
        use_case = request.use_case

        if "/" in model_id and not Path(model_id).exists():
            # HuggingFace model ID
            checker = LicenseComplianceChecker(huggingface_token=hf_token)
            report = await checker.check_huggingface_model(model_id, use_case)
        else:
            # Local path
            checker = LicenseComplianceChecker()
            report = checker.check_local_model(model_id, use_case)

        processing_time = time.time() - start_time

        # Record metrics
        LICENSE_CHECK_COUNTER.labels(
            compliance_level=report.compliance_level.value,
            use_case=use_case,
        ).inc()
        LICENSE_CHECK_LATENCY.observe(processing_time)

        logger.info(
            "License compliance check completed",
            model_id=model_id,
            use_case=use_case,
            compliance_level=report.compliance_level.value,
            license_type=report.license_info.license_type.value,
            commercial_allowed=report.commercial_allowed,
            processing_time_ms=round(processing_time * 1000, 2),
        )

        return LicenseComplianceResponse(
            model_id=report.model_id,
            model_hash=report.model_hash,
            license_info=LicenseInfoResponse(
                license_type=report.license_info.license_type.value,
                license_name=report.license_info.license_name,
                source=report.license_info.source,
                url=report.license_info.url,
                restrictions=report.license_info.restrictions,
                permissions=report.license_info.permissions,
                conditions=report.license_info.conditions,
                confidence=round(report.license_info.confidence, 4),
            ),
            compliance_level=report.compliance_level.value,
            use_case=report.use_case,
            issues=report.issues,
            recommendations=report.recommendations,
            requires_attribution=report.requires_attribution,
            requires_source_disclosure=report.requires_source_disclosure,
            commercial_allowed=report.commercial_allowed,
            modification_allowed=report.modification_allowed,
            distribution_allowed=report.distribution_allowed,
            analyzed_at=report.analyzed_at.isoformat(),
        )

    except Exception as e:
        logger.error(
            "License compliance check failed",
            model_id=request.model_id,
            error=str(e),
        )
        raise HTTPException(
            status_code=500,
            detail=f"License compliance check failed: {str(e)}",
        )


class BatchLicenseCheckRequest(BaseModel):
    """Request model for batch license compliance check."""

    model_ids: List[str] = Field(..., description="List of model IDs to check")
    use_case: str = Field(default="commercial")


@router.post(
    "/ai-security/license/check-batch",
    dependencies=[Depends(verify_api_key)],
)
async def check_license_compliance_batch(
    request: BatchLicenseCheckRequest,
) -> Dict[str, Any]:
    """
    Check license compliance for multiple models.

    Efficiently checks multiple models in batch, returning aggregated results.
    Useful for auditing dependencies or model catalogs.
    """
    from src.ai_security.license_compliance import LicenseComplianceChecker
    import asyncio
    import os

    start_time = time.time()
    hf_token = os.environ.get("HUGGINGFACE_TOKEN")
    checker = LicenseComplianceChecker(huggingface_token=hf_token)

    results = []
    compliant_count = 0
    issues_count = 0

    # Process models concurrently (with limit to avoid rate limiting)
    async def check_one(model_id: str):
        try:
            if "/" in model_id:
                report = await checker.check_huggingface_model(model_id, request.use_case)
            else:
                report = checker.check_local_model(model_id, request.use_case)
            return {
                "model_id": model_id,
                "compliance_level": report.compliance_level.value,
                "license_type": report.license_info.license_type.value,
                "commercial_allowed": report.commercial_allowed,
                "issues": report.issues,
            }
        except Exception as e:
            return {
                "model_id": model_id,
                "error": str(e),
                "compliance_level": "error",
            }

    # Limit concurrency to 5 to avoid rate limits
    semaphore = asyncio.Semaphore(5)

    async def check_with_limit(model_id: str):
        async with semaphore:
            return await check_one(model_id)

    tasks = [check_with_limit(mid) for mid in request.model_ids[:50]]  # Max 50 models
    results = await asyncio.gather(*tasks)

    for r in results:
        if r.get("compliance_level") == "compliant":
            compliant_count += 1
        elif r.get("issues"):
            issues_count += 1

    processing_time = time.time() - start_time

    return {
        "results": results,
        "summary": {
            "total_checked": len(results),
            "compliant": compliant_count,
            "with_issues": issues_count,
            "errors": len([r for r in results if "error" in r]),
        },
        "use_case": request.use_case,
        "processing_time_ms": round(processing_time * 1000, 2),
    }


@router.get(
    "/ai-security/license/stats",
    dependencies=[Depends(verify_api_key)],
)
async def get_license_stats() -> Dict[str, Any]:
    """Get license compliance checking statistics."""
    from src.ai_security.license_compliance import LICENSE_METADATA, LicenseType

    return {
        "supported_licenses": len(LICENSE_METADATA),
        "license_types": [lt.value for lt in LicenseType],
        "copyleft_licenses": [
            lt.value for lt, meta in LICENSE_METADATA.items()
            if meta.get("copyleft", False)
        ],
        "commercial_restricted_patterns": [
            LicenseType.CC_BY_NC.value,
            LicenseType.CC_BY_NC_SA.value,
            LicenseType.CC_BY_NC_ND.value,
        ],
        "model_specific_licenses": [
            LicenseType.LLAMA_2.value,
            LicenseType.LLAMA_3.value,
            LicenseType.GEMMA.value,
            LicenseType.OPENRAIL.value,
            LicenseType.OPENRAIL_M.value,
        ],
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mask_sensitive(text: str, sub_type: str) -> str:
    """
    Partially mask matched text in the API response to avoid
    returning full sensitive data in the detection output.
    """
    if not text:
        return text

    # High-sensitivity types: show only first/last few chars
    high_sensitivity = {
        "ssn", "credit_card_visa", "credit_card_mc", "credit_card_amex",
        "credit_card_discover", "aws_access_key", "aws_secret_key",
        "gcp_service_key", "stripe_key", "stripe_test_key",
        "github_pat", "github_oauth", "gitlab_pat",
        "slack_bot_token", "slack_user_token", "private_key_pem",
        "ssh_private_key", "password", "bearer_token", "generic_secret",
        "connection_string_sql", "connection_string_mongo",
        "connection_string_pg", "connection_string_mysql",
        "connection_string_redis", "jwt", "cvv",
    }

    if sub_type in high_sensitivity:
        if len(text) <= 8:
            return text[:2] + "*" * (len(text) - 2)
        return text[:4] + "*" * (len(text) - 8) + text[-4:]

    # Medium-sensitivity types: show more context
    if len(text) > 20:
        return text[:8] + "..." + text[-4:]

    return text
