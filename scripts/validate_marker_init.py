#!/usr/bin/env python3
"""
Simple validation script for marker initialization implementation.

This script performs basic checks without requiring full dependencies.
"""

import sys
from pathlib import Path

def check_file_exists(filepath: Path) -> bool:
    """Check if a file exists."""
    exists = filepath.exists()
    status = "[OK]" if exists else "[FAIL]"
    print(f"{status} {filepath}")
    return exists

def check_imports() -> bool:
    """Check if key modules can be imported."""
    print("\nChecking imports:")

    try:
        # Check marker_init can be parsed (not imported due to deps)
        marker_init_path = Path(__file__).parent.parent / "src/models/malware_smell/marker_init.py"
        with open(marker_init_path) as f:
            code = f.read()

        # Check for key components
        checks = {
            "MarkerInitializer class": "class MarkerInitializer:" in code,
            "collect_embeddings method": "def collect_embeddings(" in code,
            "find_optimal_k method": "def find_optimal_k(" in code,
            "initialize_markers method": "def initialize_markers(" in code,
            "visualize_markers method": "def visualize_markers(" in code,
            "save_markers method": "def save_markers(" in code,
            "load_markers method": "def load_markers(" in code,
            "initialize_markers_from_dataloader function": "def initialize_markers_from_dataloader(" in code,
        }

        all_passed = True
        for name, check in checks.items():
            status = "[OK]" if check else "[FAIL]"
            print(f"  {status} {name}")
            if not check:
                all_passed = False

        return all_passed
    except Exception as e:
        print(f"  [FAIL] Error checking imports: {e}")
        return False

def check_code_structure() -> bool:
    """Check code structure and key patterns."""
    print("\nChecking code structure:")

    try:
        marker_init_path = Path(__file__).parent.parent / "src/models/malware_smell/marker_init.py"
        with open(marker_init_path) as f:
            code = f.read()

        checks = {
            "KMeans import": "from sklearn.cluster import KMeans" in code,
            "Silhouette score import": "from sklearn.metrics import silhouette_score" in code,
            "TSNE import": "from sklearn.manifold import TSNE" in code,
            "Matplotlib import": "import matplotlib.pyplot as plt" in code,
            "Docstrings present": '"""' in code,
            "Type hints present": "-> " in code and ": " in code,
            "Metadata tracking": "metadata" in code,
            "Versioning": "version" in code,
        }

        all_passed = True
        for name, check in checks.items():
            status = "[OK]" if check else "[FAIL]"
            print(f"  {status} {name}")
            if not check:
                all_passed = False

        return all_passed
    except Exception as e:
        print(f"  [FAIL] Error checking code structure: {e}")
        return False

def check_train_integration() -> bool:
    """Check train.py integration."""
    print("\nChecking train.py integration:")

    try:
        train_path = Path(__file__).parent.parent / "train.py"
        with open(train_path) as f:
            code = f.read()

        checks = {
            "marker_init import": "from src.models.malware_smell.marker_init import" in code,
            "--marker_init_method arg": "--marker_init_method" in code,
            "--optimize_k arg": "--optimize_k" in code,
            "--max_init_samples arg": "--max_init_samples" in code,
            "--visualize_markers arg": "--visualize_markers" in code,
            "kmeans method check": 'if args.marker_init_method == "kmeans"' in code,
            "initialize_markers_from_dataloader call": "initialize_markers_from_dataloader(" in code,
        }

        all_passed = True
        for name, check in checks.items():
            status = "[OK]" if check else "[FAIL]"
            print(f"  {status} {name}")
            if not check:
                all_passed = False

        return all_passed
    except Exception as e:
        print(f"  [FAIL] Error checking train.py: {e}")
        return False

def check_test_coverage() -> bool:
    """Check test coverage."""
    print("\nChecking test coverage:")

    try:
        test_path = Path(__file__).parent.parent / "tests/test_marker_init.py"
        with open(test_path) as f:
            code = f.read()

        # Count test classes and methods
        test_classes = code.count("class Test")
        test_methods = code.count("def test_")

        checks = {
            f"Test classes ({test_classes})": test_classes >= 4,
            f"Test methods ({test_methods})": test_methods >= 10,
            "Sample embeddings fixture": "@pytest.fixture" in code and "sample_embeddings" in code,
            "MarkerInitializer tests": "TestMarkerInitializer" in code,
            "Marker quality tests": "TestMarkerQuality" in code,
            "Integration tests": "TestEndToEndIntegration" in code,
            "Edge case tests": "TestEdgeCases" in code,
        }

        all_passed = True
        for name, check in checks.items():
            status = "[OK]" if check else "[FAIL]"
            print(f"  {status} {name}")
            if not check:
                all_passed = False

        return all_passed
    except Exception as e:
        print(f"  [FAIL] Error checking tests: {e}")
        return False

def check_documentation() -> bool:
    """Check documentation completeness."""
    print("\nChecking documentation:")

    docs_dir = Path(__file__).parent.parent / "docs"

    checks = {
        "marker_initialization.md": docs_dir / "marker_initialization.md",
        "MARKER_QUICKSTART.md": docs_dir / "MARKER_QUICKSTART.md",
    }

    all_passed = True
    for name, path in checks.items():
        exists = path.exists()
        status = "[OK]" if exists else "[FAIL]"

        if exists:
            size = path.stat().st_size
            print(f"  {status} {name} ({size} bytes)")
        else:
            print(f"  {status} {name}")
            all_passed = False

    return all_passed

def main():
    """Run all validation checks."""
    print("=" * 60)
    print("Marker Initialization Implementation Validation")
    print("=" * 60)

    # Check files
    print("\nChecking implementation files:")
    base_dir = Path(__file__).parent.parent

    files_to_check = [
        base_dir / "src/models/malware_smell/marker_init.py",
        base_dir / "scripts/analyze_markers.py",
        base_dir / "scripts/ablation_study.py",
        base_dir / "tests/test_marker_init.py",
        base_dir / "docs/marker_initialization.md",
        base_dir / "docs/MARKER_QUICKSTART.md",
        base_dir / "README_MARKER_INIT.md",
    ]

    files_passed = all(check_file_exists(f) for f in files_to_check)

    # Run checks
    imports_passed = check_imports()
    structure_passed = check_code_structure()
    train_passed = check_train_integration()
    tests_passed = check_test_coverage()
    docs_passed = check_documentation()

    # Summary
    print("\n" + "=" * 60)
    print("Validation Summary")
    print("=" * 60)

    all_checks = [
        ("Files exist", files_passed),
        ("Imports and classes", imports_passed),
        ("Code structure", structure_passed),
        ("train.py integration", train_passed),
        ("Test coverage", tests_passed),
        ("Documentation", docs_passed),
    ]

    for name, passed in all_checks:
        status = "[OK] PASS" if passed else "[FAIL] FAIL"
        print(f"{status}: {name}")

    all_passed = all(p for _, p in all_checks)

    print("\n" + "=" * 60)
    if all_passed:
        print("[OK] All validation checks PASSED")
        print("=" * 60)
        return 0
    else:
        print("[FAIL] Some validation checks FAILED")
        print("=" * 60)
        return 1

if __name__ == "__main__":
    sys.exit(main())
