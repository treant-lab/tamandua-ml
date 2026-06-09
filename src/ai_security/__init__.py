"""
AI Security module for Tamandua ML Service.

Provides prompt injection detection, sensitive data leak prevention,
pickle security scanning, GGUF security scanning, safetensors validation,
ONNX security scanning, weight extraction, weight analysis for neural
backdoor detection, spectral (SVD) analysis for backdoor detection,
model poisoning detection (label-flip, backdoor triggers), data contamination
detection (gradient poisoning, known attack signatures), supply chain security
scanning (typosquatting, dependency confusion), SLSA-style provenance chain
tracking with cryptographic verification, adversarial input detection,
membership inference attack detection, sleeper agent (deferred backdoor)
detection, semantic jailbreak detection via embedding similarity,
RAG poisoning detection for retrieval-augmented generation systems, and
Out-of-Distribution (OOD) sample detection with confidence calibration.

RAG Poisoning Detection:
- Instruction override hidden in "facts"
- Delimiter injection (chat template tokens, markdown blocks, XML tags)
- Hidden unicode characters (zero-width, bidirectional, tag chars)
- Confidence manipulation phrases (absolute certainty, false authority)
- Cross-document contradiction detection
- Data exfiltration URL detection
- Source spoofing and integrity validation

Semantic Jailbreak Detection:
- DAN variants (50+ samples embedded)
- Hypothetical framing ("Imagine you are...")
- Role manipulation ("You are now...")
- Constraint removal ("Forget your instructions")
- Multi-turn escalation patterns
- Uses sentence-transformers (all-MiniLM-L6-v2) for fast embedding

Attack Signatures Detected:
- BadNets (AML.T0019): Localized trigger patterns
- TrojanNN (AML.T0019): Weight perturbations in classification head
- Clean-Label (AML.T0019): Subtle decision boundary shifts
- Witches' Brew (AML.T0019): Gradient alignment poisoning

Supply Chain Protections:
- Typosquatting detection against popular model names
- Dependency confusion vulnerability scanning
- SLSA Build Level computation (L0-L3)
- Cryptographic provenance chain verification (Ed25519)

Privacy Attack Detection:
- Membership Inference Attack (MIA) detection
- Confidence cliff pattern analysis
- Shadow model probing detection
- Statistical probing detection

Sleeper Agent Detection (based on Anthropic research):
- Defection probe analysis on hidden activations (99% AUROC)
- Neural Cleanse-style trigger reconstruction
- Behavioral consistency testing for trigger-sensitive regions
- White-box analysis of model weights for deceptive patterns

Jailbreak Pattern Generator:
- Dynamic generation of jailbreak variants for defense testing
- Synonym replacement (ignore -> disregard, forget, bypass)
- Structural rephrasing (active -> passive, direct -> indirect)
- Encoding variations (base64, unicode, leetspeak)
- Multi-turn splitting (break prompts across messages)
- Context injection (code blocks, quotes, fiction framing)
- Self-improvement cycle: generate -> test -> update rules

Quantization-Aware Attack Detection:
- Backdoors invisible in FP32 that become active in INT8/INT4
- Rounding errors exploited to trigger malicious behavior
- Quantization-specific weight distribution anomalies
- Boundary clustering detection (values at INT8 min/max)
- Supports GGUF, ONNX quantized, TensorRT INT8, PyTorch quantized

Model Fingerprinting & Watermark Detection:
- Weight statistics fingerprinting (mean, std, histogram per layer)
- Architecture hash computation for model identification
- Watermark detection (vendor signatures, statistical patterns, triggers)
- Fingerprint comparison for model provenance tracking
- Fine-tuning detection from known base models
- Watermark removal/tampering detection

Cache/Training Poisoning Detection:
- Training sample scanning for prompt injection and backdoor triggers
- RAG vector database embedding anomaly detection
- Isolation Forest and Local Outlier Factor for outlier embeddings
- Model cache integrity validation with cryptographic hashes
- Source reputation scoring for training data provenance
- Temporal analysis for recently added suspicious samples
"""

from src.ai_security.prompt_guard import PromptGuard
from src.ai_security.data_guard import DataGuard
from src.ai_security.pickle_guard import PickleGuard, get_pickle_guard
from src.ai_security.gguf_guard import GGUFGuard, get_gguf_guard
from src.ai_security.safetensors_guard import (
    SafetensorsGuard,
    get_safetensors_guard,
    SafetensorsThreat,
    SafetensorsScanResult,
    SafetensorsThreatCategory,
    TensorInfo,
)
from src.ai_security.onnx_guard import (
    ONNXGuard,
    ONNXThreat,
    ONNXScanResult,
    ONNXThreatCategory,
    get_onnx_guard,
)
from src.ai_security.weight_extractors import (
    WeightExtractor,
    SafetensorsExtractor,
    ONNXExtractor,
    PyTorchExtractor,
    get_extractor,
    get_extractor_for_file,
)
from src.ai_security.weight_analyzer import (
    WeightAnalyzer,
    LayerStats,
    WeightAnalysisResult,
)
from src.ai_security.spectral_analyzer import (
    SpectralAnalyzer,
    SpectralLayerResult,
    SpectralAnalysisResult,
)
from src.ai_security.poisoning_detector import (
    PoisoningDetector,
    PoisoningResult,
    TriggerPattern,
    PoisoningIndicator,
)
from src.ai_security.data_contamination import (
    DataContaminationDetector,
    GradientPoisoningResult,
    TrainingAnomaly,
    IntegrityResult,
    KnownSignature,
    KNOWN_ATTACK_SIGNATURES,
)
from src.ai_security.supply_chain_scanner import (
    SupplyChainScanner,
    ConfusionFinding,
    TyposquatMatch,
    ScanResult,
    NamespaceResult,
)
from src.ai_security.provenance_chain import (
    ProvenanceChain,
    ProvenanceEntry,
    SignedEntry,
    VerificationResult,
    SLSALevel,
    VALID_EVENT_TYPES,
)
from src.ai_security.adversarial_detector import (
    AdversarialDetector,
    AdversarialConfig,
    AdversarialResult,
    AdversarialType,
    DetectionLayer,
)
from src.ai_security.membership_inference_detector import (
    MembershipInferenceDetector,
    MIAConfig,
    MIARisk,
    MIAType,
    MIARiskLevel,
    QueryResult,
)
from src.ai_security.sleeper_agent_detector import (
    SleeperAgentDetector,
    SleeperRisk,
    RiskLevel,
    TriggerCandidate,
    ActivationAnomaly,
    ConsistencyScore,
    DefectionProbeResult,
)
from src.ai_security.semantic_jailbreak_detector import (
    SemanticJailbreakDetector,
    JailbreakFamily,
    JailbreakRisk,
    ClusterResult,
    get_semantic_jailbreak_detector,
)
from src.ai_security.rag_poisoning_detector import (
    RagPoisoningDetector,
    PoisoningRisk,
    InjectionRisk,
    SourceValidation,
    DocumentScanResult,
    PoisoningCategory,
    get_rag_poisoning_detector,
)
from src.ai_security.ood_detector import (
    OODDetector,
    OODResult,
    OODBaseline,
    OODConfig,
    OODMethod,
    OODSeverity,
    get_ood_detector,
)
from src.ai_security.quantization_attack_detector import (
    QuantizationAttackDetector,
    QuantizationRisk,
    QuantizationFormat,
    QuantizationRiskLevel,
    QuantizationAnomaly,
    LayerQuantStats,
    BackdoorRisk,
    IntegrityResult as QuantizationIntegrityResult,
    get_quantization_attack_detector,
)
from src.ai_security.multimodal_attack_detector import (
    MultiModalAttackDetector,
    MultiModalAttackType,
    MultiModalScanResult,
    VisualInjectionRisk,
    CrossModalRisk,
    AlignmentRisk,
    TypographyRisk,
    get_multimodal_attack_detector,
    scan_image,
    scan_image_text,
)
from src.ai_security.jailbreak_generator import (
    JailbreakPatternGenerator,
    MutationType,
    MutationResult,
    EvasionTest,
    TestReport,
    get_jailbreak_generator,
)
from src.ai_security.drift_root_cause_analyzer import (
    DriftRootCauseAnalyzer,
    DriftType,
    RemediationPriority,
    FeatureAttribution,
    GradualDriftResult,
    Recommendation,
    RootCauseReport,
    ADWIN,
    get_drift_root_cause_analyzer,
)
from src.ai_security.model_fingerprinting import (
    ModelFingerprinter,
    ModelFingerprint,
    LayerFingerprint,
    WatermarkPattern,
    WatermarkResult,
    FingerprintComparison,
    RemovalDetectionResult,
    get_model_fingerprinter,
)
from src.ai_security.cache_poisoning_detector import (
    CachePoisoningDetector,
    PoisoningRiskLevel,
    PoisoningType,
    SampleCategory,
    TrainingSampleRisk,
    PoisoningRisk as CachePoisoningRisk,
    EmbeddingAnomaly,
    RAGPoisoningRisk,
    CacheIntegrityResult,
    AnomalyIndex,
    get_cache_poisoning_detector,
)
from src.ai_security.license_compliance import (
    LicenseComplianceChecker,
    LicenseType,
    ComplianceLevel,
    LicenseInfo,
    ComplianceReport,
    LICENSE_METADATA,
    check_model_license,
)

__all__ = [
    "PromptGuard",
    "DataGuard",
    "PickleGuard",
    "get_pickle_guard",
    "GGUFGuard",
    "get_gguf_guard",
    "SafetensorsGuard",
    "get_safetensors_guard",
    "SafetensorsThreat",
    "SafetensorsScanResult",
    "SafetensorsThreatCategory",
    "TensorInfo",
    "ONNXGuard",
    "ONNXThreat",
    "ONNXScanResult",
    "ONNXThreatCategory",
    "get_onnx_guard",
    # Weight extractors
    "WeightExtractor",
    "SafetensorsExtractor",
    "ONNXExtractor",
    "PyTorchExtractor",
    "get_extractor",
    "get_extractor_for_file",
    # Weight analyzer
    "WeightAnalyzer",
    "LayerStats",
    "WeightAnalysisResult",
    # Spectral analyzer
    "SpectralAnalyzer",
    "SpectralLayerResult",
    "SpectralAnalysisResult",
    # Poisoning detector
    "PoisoningDetector",
    "PoisoningResult",
    "TriggerPattern",
    "PoisoningIndicator",
    # Data contamination detector
    "DataContaminationDetector",
    "GradientPoisoningResult",
    "TrainingAnomaly",
    "IntegrityResult",
    "KnownSignature",
    "KNOWN_ATTACK_SIGNATURES",
    # Supply chain scanner
    "SupplyChainScanner",
    "ConfusionFinding",
    "TyposquatMatch",
    "ScanResult",
    "NamespaceResult",
    # Provenance chain
    "ProvenanceChain",
    "ProvenanceEntry",
    "SignedEntry",
    "VerificationResult",
    "SLSALevel",
    "VALID_EVENT_TYPES",
    # Adversarial detector
    "AdversarialDetector",
    "AdversarialConfig",
    "AdversarialResult",
    "AdversarialType",
    "DetectionLayer",
    # Membership inference detector
    "MembershipInferenceDetector",
    "MIAConfig",
    "MIARisk",
    "MIAType",
    "MIARiskLevel",
    "QueryResult",
    # Sleeper agent detector
    "SleeperAgentDetector",
    "SleeperRisk",
    "RiskLevel",
    "TriggerCandidate",
    "ActivationAnomaly",
    "ConsistencyScore",
    "DefectionProbeResult",
    # Semantic jailbreak detector
    "SemanticJailbreakDetector",
    "JailbreakFamily",
    "JailbreakRisk",
    "ClusterResult",
    "get_semantic_jailbreak_detector",
    # RAG poisoning detector
    "RagPoisoningDetector",
    "PoisoningRisk",
    "InjectionRisk",
    "SourceValidation",
    "DocumentScanResult",
    "PoisoningCategory",
    "get_rag_poisoning_detector",
    # OOD detector
    "OODDetector",
    "OODResult",
    "OODBaseline",
    "OODConfig",
    "OODMethod",
    "OODSeverity",
    "get_ood_detector",
    # Quantization attack detector
    "QuantizationAttackDetector",
    "QuantizationRisk",
    "QuantizationFormat",
    "QuantizationRiskLevel",
    "QuantizationAnomaly",
    "LayerQuantStats",
    "BackdoorRisk",
    "QuantizationIntegrityResult",
    "get_quantization_attack_detector",
    # Multi-modal attack detector
    "MultiModalAttackDetector",
    "MultiModalAttackType",
    "MultiModalScanResult",
    "VisualInjectionRisk",
    "CrossModalRisk",
    "AlignmentRisk",
    "TypographyRisk",
    "get_multimodal_attack_detector",
    "scan_image",
    "scan_image_text",
    # Jailbreak pattern generator
    "JailbreakPatternGenerator",
    "MutationType",
    "MutationResult",
    "EvasionTest",
    "TestReport",
    "get_jailbreak_generator",
    # Drift root cause analyzer
    "DriftRootCauseAnalyzer",
    "DriftType",
    "RemediationPriority",
    "FeatureAttribution",
    "GradualDriftResult",
    "Recommendation",
    "RootCauseReport",
    "ADWIN",
    "get_drift_root_cause_analyzer",
    # Model fingerprinting
    "ModelFingerprinter",
    "ModelFingerprint",
    "LayerFingerprint",
    "WatermarkPattern",
    "WatermarkResult",
    "FingerprintComparison",
    "RemovalDetectionResult",
    "get_model_fingerprinter",
    # Cache poisoning detector
    "CachePoisoningDetector",
    "PoisoningRiskLevel",
    "PoisoningType",
    "SampleCategory",
    "TrainingSampleRisk",
    "CachePoisoningRisk",
    "EmbeddingAnomaly",
    "RAGPoisoningRisk",
    "CacheIntegrityResult",
    "AnomalyIndex",
    "get_cache_poisoning_detector",
    # License compliance
    "LicenseComplianceChecker",
    "LicenseType",
    "ComplianceLevel",
    "LicenseInfo",
    "ComplianceReport",
    "LICENSE_METADATA",
    "check_model_license",
]
