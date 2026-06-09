#!/usr/bin/env python3
"""
Verify quantization module setup without running full tests.

Checks:
1. Module structure is correct
2. All required files exist
3. Imports are properly structured
4. Documentation is complete
"""

import sys
from pathlib import Path

# Simple checkmarks (no Unicode)
CHECK = "[OK]"
FAIL = "[FAIL]"
WARN = "[WARN]"


def check_file_exists(path: Path, description: str) -> bool:
    """Check if file exists."""
    if path.exists():
        print(f"{CHECK} {description}: {path.name}")
        return True
    else:
        print(f"{FAIL} {description}: {path.name} (MISSING)")
        return False


def check_directory_structure():
    """Verify quantization module directory structure."""
    print("\n" + "=" * 70)
    print("QUANTIZATION MODULE SETUP VERIFICATION")
    print("=" * 70)

    project_root = Path(__file__).resolve().parent.parent
    results = []

    print("\n[1] Core Module Files:")
    quantization_dir = project_root / "src" / "quantization"
    results.append(check_file_exists(quantization_dir / "__init__.py", "Init module"))
    results.append(check_file_exists(quantization_dir / "quantizer.py", "Quantizer"))
    results.append(check_file_exists(quantization_dir / "calibrator.py", "Calibrator"))
    results.append(check_file_exists(quantization_dir / "validator.py", "Validator"))
    results.append(check_file_exists(quantization_dir / "qat_trainer.py", "QAT Trainer"))
    results.append(check_file_exists(quantization_dir / "README.md", "Module README"))

    print("\n[2] Scripts:")
    scripts_dir = project_root / "scripts"
    results.append(check_file_exists(scripts_dir / "quantize_model.py", "CLI tool"))
    results.append(check_file_exists(scripts_dir / "verify_quantization_setup.py", "Verification script"))

    print("\n[3] Tests:")
    tests_dir = project_root / "tests"
    results.append(check_file_exists(tests_dir / "test_quantization.py", "Unit tests"))

    print("\n[4] Documentation:")
    docs_dir = project_root / "docs"
    results.append(check_file_exists(docs_dir / "quantization_guide.md", "User guide"))

    print("\n[5] Examples:")
    examples_dir = project_root / "examples"
    results.append(check_file_exists(examples_dir / "quantization_examples.py", "Example scripts"))

    # Summary
    print("\n" + "=" * 70)
    passed = sum(results)
    total = len(results)
    print(f"RESULTS: {passed}/{total} files present")

    if passed == total:
        print("[SUCCESS] All quantization module files are in place!")
        return True
    else:
        print("[ERROR] Some files are missing. Please check above.")
        return False


def check_module_structure():
    """Check Python module structure."""
    print("\n[6] Module Structure:")

    project_root = Path(__file__).resolve().parent.parent
    init_file = project_root / "src" / "quantization" / "__init__.py"

    if not init_file.exists():
        print(f"{RED}✗{RESET} __init__.py not found")
        return False

    content = init_file.read_text()

    required_exports = [
        "ModelQuantizer",
        "QuantizationType",
        "QuantizationConfig",
        "CalibrationDataset",
        "Calibrator",
        "QuantizationValidator",
        "ValidationMetrics",
        "QATTrainer",
    ]

    all_present = True
    for export in required_exports:
        if export in content:
            print(f"{CHECK} Exports: {export}")
        else:
            print(f"{FAIL} Missing export: {export}")
            all_present = False

    return all_present


def check_file_sizes():
    """Check that files have reasonable content."""
    print("\n[7] File Content Check:")

    project_root = Path(__file__).resolve().parent.parent

    files_to_check = [
        ("src/quantization/quantizer.py", 10000),
        ("src/quantization/calibrator.py", 5000),
        ("src/quantization/validator.py", 5000),
        ("src/quantization/qat_trainer.py", 5000),
        ("scripts/quantize_model.py", 10000),
        ("tests/test_quantization.py", 5000),
        ("docs/quantization_guide.md", 10000),
    ]

    all_good = True
    for filepath, min_size in files_to_check:
        full_path = project_root / filepath
        if full_path.exists():
            size = len(full_path.read_text())
            if size >= min_size:
                print(f"{CHECK} {filepath}: {size:,} chars")
            else:
                print(f"{WARN} {filepath}: {size:,} chars (expected >{min_size:,})")
                all_good = False
        else:
            print(f"{FAIL} {filepath}: NOT FOUND")
            all_good = False

    return all_good


def print_next_steps():
    """Print next steps for using quantization."""
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)

    print("\n1. Install dependencies (if not already installed):")
    print("   pip install torch onnx onnxruntime structlog scikit-learn")

    print("\n2. Prepare calibration data (for static quantization):")
    print("   mkdir -p data/calibration/{malicious,benign}")
    print("   # Copy representative samples to those directories")

    print("\n3. Run quantization:")
    print("   # Dynamic quantization (simplest)")
    print("   python scripts/quantize_model.py \\")
    print("       --model-path models/byte_transformer/ \\")
    print("       --model-type transformer \\")
    print("       --qtype dynamic \\")
    print("       --output models/quantized/")

    print("\n4. Validate quantized model:")
    print("   python scripts/quantize_model.py \\")
    print("       --model-path models/malware_smell/ \\")
    print("       --model-type smell \\")
    print("       --qtype dynamic \\")
    print("       --output models/quantized/ \\")
    print("       --validate \\")
    print("       --test-data data/test/")

    print("\n5. See examples:")
    print("   python examples/quantization_examples.py --example 1")

    print("\n6. Read documentation:")
    print("   docs/quantization_guide.md")
    print("   src/quantization/README.md")

    print("\n" + "=" * 70)


def main():
    """Run all verification checks."""
    checks = [
        check_directory_structure(),
        check_module_structure(),
        check_file_sizes(),
    ]

    print("\n" + "=" * 70)
    if all(checks):
        print("[SUCCESS] VERIFICATION PASSED")
        print("All quantization module components are properly set up!")
    else:
        print("[ERROR] VERIFICATION FAILED")
        print("Some components are missing or incomplete.")
        sys.exit(1)

    print_next_steps()


if __name__ == "__main__":
    main()
