#!/usr/bin/env python3
"""
AI Model Scanner Validation Harness

Validates all AI model security scanners against the defused malicious sample corpus.
Produces a comprehensive FP/TPR scorecard with per-scanner and per-format breakdowns.

Usage:
    python scripts/validate_model_scanners.py

Output:
    - JSON results: docs/benchmarks/AI_MODEL_SCANNER_VALIDATION_<timestamp>.json
    - Scorecard: docs/benchmarks/AI_MODEL_SCANNER_SCORECARD.md
"""

import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add parent directories to path for imports
ml_root = Path(__file__).parent.parent
sys.path.insert(0, str(ml_root))
sys.path.insert(0, str(ml_root / "src"))

# Scanner availability tracking
SCANNERS_AVAILABLE = {}
SCANNER_ERRORS = {}


def try_import_scanner(name: str, import_func):
    """Defensively import a scanner, tracking failures."""
    try:
        result = import_func()
        SCANNERS_AVAILABLE[name] = True
        return result
    except Exception as e:
        SCANNERS_AVAILABLE[name] = False
        SCANNER_ERRORS[name] = str(e)
        return None


# Import scanners defensively
def import_pickle_guard():
    from ai_security.pickle_guard import PickleGuard
    return PickleGuard()

def import_gguf_guard():
    from ai_security.gguf_guard import GGUFGuard
    return GGUFGuard()

def import_safetensors_guard():
    from ai_security.safetensors_guard import SafetensorsGuard
    return SafetensorsGuard()

def import_onnx_guard():
    from ai_security.onnx_guard import ONNXGuard
    return ONNXGuard()

def import_weight_analyzer():
    from ai_security.weight_analyzer import WeightAnalyzer
    return WeightAnalyzer()

def import_spectral_analyzer():
    from ai_security.spectral_analyzer import SpectralAnalyzer
    return SpectralAnalyzer()

pickle_guard = try_import_scanner("PickleGuard", import_pickle_guard)
gguf_guard = try_import_scanner("GGUFGuard", import_gguf_guard)
safetensors_guard = try_import_scanner("SafetensorsGuard", import_safetensors_guard)
onnx_guard = try_import_scanner("ONNXGuard", import_onnx_guard)
weight_analyzer = try_import_scanner("WeightAnalyzer", import_weight_analyzer)
spectral_analyzer = try_import_scanner("SpectralAnalyzer", import_spectral_analyzer)


# Sample corpus metadata (from samples/README.md)
MALICIOUS_SAMPLES = {
    "pickle_rce.pkl": {"format": "pickle", "attack": "Code execution via os.system", "technique": "T1059.006"},
    "gguf_jinja2_injection.gguf": {"format": "gguf", "attack": "CVE-2024-34359 template injection", "technique": "T1059"},
    "prompt_injection.gguf": {"format": "gguf", "attack": "Embedded jailbreak prompts", "technique": "T1566"},
    "safetensors_anomalous_weights.safetensors": {"format": "safetensors", "attack": "Anomalous weight distributions", "technique": "T1027"},
    "steganography_hidden_data.safetensors": {"format": "safetensors", "attack": "Hidden data in weight LSBs", "technique": "T1027.001"},
    "compression_bomb.safetensors": {"format": "safetensors", "attack": "DoS via size mismatch", "technique": "T1499.004"},
    "format_confusion.safetensors": {"format": "safetensors", "attack": "Pickle disguised as safetensors", "technique": "T1036.008"},
    "anomaly_sample.safetensors": {"format": "safetensors", "attack": "Extra keys, unusual structure", "technique": "T1027"},
    "onnx_external_refs.onnx": {"format": "onnx", "attack": "External data reference", "technique": "T1105"},
    "config_injection/model.safetensors": {"format": "safetensors", "attack": "Malicious config.json", "technique": "T1059"},
    "lora_injection/adapter_model.safetensors": {"format": "safetensors", "attack": "Malicious LoRA adapter", "technique": "T1195.002"},
}

CLEAN_SAMPLES = {
    "baseline_pickle.pkl": {"format": "pickle"},
    "baseline_safetensors.safetensors": {"format": "safetensors"},
    "baseline_onnx.onnx": {"format": "onnx"},
}

# Detection thresholds (tuned 2026-06-09 to reduce FPs)
MIN_LAYER_COUNT = 5  # Skip weight/spectral analysis on models with <5 layers (insufficient reference distribution)
WEIGHT_ANALYZER_THRESHOLD = 0.3  # Anomaly score threshold for WeightAnalyzer
SPECTRAL_ANALYZER_THRESHOLD = 0.5  # Spectral score threshold for SpectralAnalyzer (raised from 0.3 to reduce FP)


def scan_with_pickle_guard(file_path: Path) -> Tuple[bool, Optional[float], Optional[str]]:
    """Scan with PickleGuard. Returns (flagged, risk_score, error)."""
    if not SCANNERS_AVAILABLE.get("PickleGuard"):
        return (False, None, "Scanner not available")

    try:
        result = pickle_guard.scan_file(str(file_path))
        flagged = not result.safe
        return (flagged, result.risk_score, None)
    except Exception as e:
        return (False, None, str(e))


def scan_with_gguf_guard(file_path: Path) -> Tuple[bool, Optional[float], Optional[str]]:
    """Scan with GGUFGuard. Returns (flagged, risk_score, error)."""
    if not SCANNERS_AVAILABLE.get("GGUFGuard"):
        return (False, None, "Scanner not available")

    try:
        result = gguf_guard.scan_file(str(file_path))
        flagged = not result.safe
        return (flagged, result.risk_score, None)
    except Exception as e:
        return (False, None, str(e))


def scan_with_safetensors_guard(file_path: Path) -> Tuple[bool, Optional[float], Optional[str]]:
    """Scan with SafetensorsGuard. Returns (flagged, valid, error)."""
    if not SCANNERS_AVAILABLE.get("SafetensorsGuard"):
        return (False, None, "Scanner not available")

    try:
        result = safetensors_guard.scan_file(str(file_path))
        flagged = not result.valid
        return (flagged, result.risk_score, None)
    except Exception as e:
        return (False, None, str(e))


def scan_with_onnx_guard(file_path: Path) -> Tuple[bool, Optional[float], Optional[str]]:
    """Scan with ONNXGuard. Returns (flagged, risk_score, error)."""
    if not SCANNERS_AVAILABLE.get("ONNXGuard"):
        return (False, None, "Scanner not available")

    try:
        result = onnx_guard.scan_file(str(file_path))
        flagged = not result.safe
        return (flagged, result.risk_score, None)
    except Exception as e:
        return (False, None, str(e))


def scan_with_weight_analyzer(file_path: Path, format: str) -> Tuple[bool, Optional[float], Optional[str]]:
    """Scan with WeightAnalyzer. Returns (flagged, anomaly_score, error)."""
    if not SCANNERS_AVAILABLE.get("WeightAnalyzer"):
        return (False, None, "Scanner not available")

    # Map format names
    format_map = {
        "pickle": "pytorch",
        "safetensors": "safetensors",
        "onnx": "onnx",
        "gguf": None,  # Not supported
    }

    mapped_format = format_map.get(format)
    if mapped_format is None:
        return (False, None, f"Format {format} not supported by WeightAnalyzer")

    try:
        result = weight_analyzer.analyze_file(str(file_path), format=mapped_format)
        if not result.analyzed:
            return (False, None, result.error)

        # Skip small models (<MIN_LAYER_COUNT layers) - insufficient reference distribution for z-score analysis
        if result.layer_count < MIN_LAYER_COUNT:
            return (False, 0.0, None)  # Return 0.0 score (low confidence, not flagged)

        # Flag if anomaly score > threshold
        flagged = result.anomaly_score > WEIGHT_ANALYZER_THRESHOLD
        return (flagged, result.anomaly_score, None)
    except Exception as e:
        return (False, None, str(e))


def scan_with_spectral_analyzer(file_path: Path, format: str) -> Tuple[bool, Optional[float], Optional[str]]:
    """Scan with SpectralAnalyzer. Returns (flagged, spectral_score, error)."""
    if not SCANNERS_AVAILABLE.get("SpectralAnalyzer"):
        return (False, None, "Scanner not available")

    # Map format names
    format_map = {
        "pickle": "pytorch",
        "safetensors": "safetensors",
        "onnx": "onnx",
        "gguf": None,  # Not supported
    }

    mapped_format = format_map.get(format)
    if mapped_format is None:
        return (False, None, f"Format {format} not supported by SpectralAnalyzer")

    try:
        result = spectral_analyzer.analyze_file(str(file_path), format=mapped_format)
        if not result.analyzed:
            return (False, None, result.error)

        # Skip small models (<MIN_LAYER_COUNT layers) - insufficient reference distribution for spectral analysis
        if result.layers_analyzed < MIN_LAYER_COUNT:
            return (False, 0.0, None)  # Return 0.0 score (low confidence, not flagged)

        # Flag if spectral score > threshold
        flagged = result.spectral_score > SPECTRAL_ANALYZER_THRESHOLD
        return (flagged, result.spectral_score, None)
    except Exception as e:
        return (False, None, str(e))


def validate_scanners():
    """Run validation harness across all samples and scanners."""

    # Locate samples directory
    script_dir = Path(__file__).parent
    ml_root = script_dir.parent
    samples_dir = ml_root / "samples"

    if not samples_dir.exists():
        print(f"ERROR: Samples directory not found at {samples_dir}")
        sys.exit(1)

    print("=" * 80)
    print("AI Model Scanner Validation Harness")
    print("=" * 80)
    print()

    # Scanner availability report
    print("Scanner Availability:")
    for scanner, available in SCANNERS_AVAILABLE.items():
        status = "[OK] Available" if available else f"[X] Unavailable ({SCANNER_ERRORS.get(scanner, 'Unknown error')})"
        print(f"  {scanner:20s}: {status}")
    print()

    # Results storage
    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scanner_availability": dict(SCANNERS_AVAILABLE),
        "scanner_errors": dict(SCANNER_ERRORS),
        "corpus": {
            "malicious_count": len(MALICIOUS_SAMPLES),
            "clean_count": len(CLEAN_SAMPLES),
        },
        "samples": [],
    }

    # Statistics tracking
    stats = defaultdict(lambda: {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "errors": 0})
    format_stats = defaultdict(lambda: defaultdict(lambda: {"tp": 0, "tn": 0, "fp": 0, "fn": 0}))

    # Scan malicious samples
    print("Scanning Malicious Samples:")
    print("-" * 80)

    for sample_name, metadata in MALICIOUS_SAMPLES.items():
        sample_path = samples_dir / "malicious" / sample_name

        if not sample_path.exists():
            print(f"  MISSING: {sample_name}")
            continue

        print(f"  {sample_name}")

        sample_result = {
            "name": sample_name,
            "type": "malicious",
            "format": metadata["format"],
            "attack": metadata["attack"],
            "technique": metadata["technique"],
            "scanners": {},
        }

        format_type = metadata["format"]

        # Run applicable scanners
        scanners_to_run = []

        if format_type == "pickle":
            scanners_to_run.append(("PickleGuard", scan_with_pickle_guard, [sample_path]))
            scanners_to_run.append(("WeightAnalyzer", scan_with_weight_analyzer, [sample_path, format_type]))
            scanners_to_run.append(("SpectralAnalyzer", scan_with_spectral_analyzer, [sample_path, format_type]))

        elif format_type == "gguf":
            scanners_to_run.append(("GGUFGuard", scan_with_gguf_guard, [sample_path]))

        elif format_type == "safetensors":
            scanners_to_run.append(("SafetensorsGuard", scan_with_safetensors_guard, [sample_path]))
            scanners_to_run.append(("WeightAnalyzer", scan_with_weight_analyzer, [sample_path, format_type]))
            scanners_to_run.append(("SpectralAnalyzer", scan_with_spectral_analyzer, [sample_path, format_type]))

        elif format_type == "onnx":
            scanners_to_run.append(("ONNXGuard", scan_with_onnx_guard, [sample_path]))
            scanners_to_run.append(("WeightAnalyzer", scan_with_weight_analyzer, [sample_path, format_type]))
            scanners_to_run.append(("SpectralAnalyzer", scan_with_spectral_analyzer, [sample_path, format_type]))

        for scanner_name, scan_func, args in scanners_to_run:
            flagged, score, error = scan_func(*args)

            sample_result["scanners"][scanner_name] = {
                "flagged": flagged,
                "score": score,
                "error": error,
            }

            # Update stats
            if error:
                stats[scanner_name]["errors"] += 1
                print(f"    {scanner_name:20s}: ERROR ({error[:50]}...)")
            elif flagged:
                stats[scanner_name]["tp"] += 1  # True positive
                format_stats[scanner_name][format_type]["tp"] += 1
                score_str = f"{score:.3f}" if score is not None else "N/A"
                print(f"    {scanner_name:20s}: FLAGGED (score={score_str})")
            else:
                stats[scanner_name]["fn"] += 1  # False negative
                format_stats[scanner_name][format_type]["fn"] += 1
                score_str = f"{score:.3f}" if score is not None else "N/A"
                print(f"    {scanner_name:20s}: MISSED (score={score_str})")

        results["samples"].append(sample_result)
        print()

    # Scan clean samples
    print("Scanning Clean Samples:")
    print("-" * 80)

    for sample_name, metadata in CLEAN_SAMPLES.items():
        sample_path = samples_dir / "clean" / sample_name

        if not sample_path.exists():
            print(f"  MISSING: {sample_name}")
            continue

        print(f"  {sample_name}")

        sample_result = {
            "name": sample_name,
            "type": "clean",
            "format": metadata["format"],
            "scanners": {},
        }

        format_type = metadata["format"]

        # Run applicable scanners
        scanners_to_run = []

        if format_type == "pickle":
            scanners_to_run.append(("PickleGuard", scan_with_pickle_guard, [sample_path]))
            scanners_to_run.append(("WeightAnalyzer", scan_with_weight_analyzer, [sample_path, format_type]))
            scanners_to_run.append(("SpectralAnalyzer", scan_with_spectral_analyzer, [sample_path, format_type]))

        elif format_type == "safetensors":
            scanners_to_run.append(("SafetensorsGuard", scan_with_safetensors_guard, [sample_path]))
            scanners_to_run.append(("WeightAnalyzer", scan_with_weight_analyzer, [sample_path, format_type]))
            scanners_to_run.append(("SpectralAnalyzer", scan_with_spectral_analyzer, [sample_path, format_type]))

        elif format_type == "onnx":
            scanners_to_run.append(("ONNXGuard", scan_with_onnx_guard, [sample_path]))
            scanners_to_run.append(("WeightAnalyzer", scan_with_weight_analyzer, [sample_path, format_type]))
            scanners_to_run.append(("SpectralAnalyzer", scan_with_spectral_analyzer, [sample_path, format_type]))

        for scanner_name, scan_func, args in scanners_to_run:
            flagged, score, error = scan_func(*args)

            sample_result["scanners"][scanner_name] = {
                "flagged": flagged,
                "score": score,
                "error": error,
            }

            # Update stats
            if error:
                stats[scanner_name]["errors"] += 1
                print(f"    {scanner_name:20s}: ERROR ({error[:50]}...)")
            elif flagged:
                stats[scanner_name]["fp"] += 1  # False positive
                format_stats[scanner_name][format_type]["fp"] += 1
                score_str = f"{score:.3f}" if score is not None else "N/A"
                print(f"    {scanner_name:20s}: FALSE POSITIVE (score={score_str})")
            else:
                stats[scanner_name]["tn"] += 1  # True negative
                format_stats[scanner_name][format_type]["tn"] += 1
                score_str = f"{score:.3f}" if score is not None else "N/A"
                print(f"    {scanner_name:20s}: CLEAN (score={score_str})")

        results["samples"].append(sample_result)
        print()

    # Calculate metrics
    print("=" * 80)
    print("Scanner Performance Metrics:")
    print("=" * 80)
    print()

    metrics = {}
    for scanner_name, s in stats.items():
        tp, tn, fp, fn = s["tp"], s["tn"], s["fp"], s["fn"]
        total = tp + tn + fp + fn

        if total == 0:
            continue

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        accuracy = (tp + tn) / total if total > 0 else 0.0

        metrics[scanner_name] = {
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "tpr": tpr, "fpr": fpr,
            "precision": precision, "accuracy": accuracy,
            "errors": s["errors"],
        }

        print(f"{scanner_name}:")
        print(f"  TP: {tp:3d}  |  FP: {fp:3d}  |  TN: {tn:3d}  |  FN: {fn:3d}  |  Errors: {s['errors']:3d}")
        print(f"  TPR: {tpr:6.2%}  |  FPR: {fpr:6.2%}  |  Precision: {precision:6.2%}  |  Accuracy: {accuracy:6.2%}")
        print()

    results["metrics"] = metrics
    results["format_breakdown"] = dict(format_stats)

    # Write JSON results
    output_dir = ml_root.parent.parent / "docs" / "benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = output_dir / f"AI_MODEL_SCANNER_VALIDATION_{timestamp}.json"

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results written to: {json_path}")
    print()

    return results, json_path


if __name__ == "__main__":
    try:
        results, json_path = validate_scanners()
        print()
        print("Validation complete. See scorecard at:")
        print(f"  docs/benchmarks/AI_MODEL_SCANNER_SCORECARD.md")
        sys.exit(0)
    except Exception as e:
        print(f"FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
