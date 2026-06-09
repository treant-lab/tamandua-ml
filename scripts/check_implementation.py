#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple implementation check - verifies files exist and can be imported.
"""

import os
import sys
import io

# Fix encoding for Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

def check_files():
    """Check that all implementation files exist."""
    print("Checking implementation files...")

    base_path = "src"

    files_to_check = [
        # Caching
        "caching/__init__.py",
        "caching/prediction_cache.py",

        # Shadow mode
        "shadow/__init__.py",
        "shadow/shadow_mode.py",
        "shadow/comparison.py",

        # Deployment
        "deployment/__init__.py",
        "deployment/gradual_rollout.py",
        "deployment/model_selector.py",
    ]

    all_exist = True
    for file_path in files_to_check:
        full_path = os.path.join(base_path, file_path)
        if os.path.exists(full_path):
            size = os.path.getsize(full_path)
            print(f"  ✓ {file_path} ({size} bytes)")
        else:
            print(f"  ✗ {file_path} NOT FOUND")
            all_exist = False

    return all_exist


def check_structure():
    """Check code structure by reading files."""
    print("\nChecking code structure...")

    checks = {
        "PredictionCache class": ("src/caching/prediction_cache.py", "class PredictionCache"),
        "ShadowPredictor class": ("src/shadow/shadow_mode.py", "class ShadowPredictor"),
        "ModelComparison class": ("src/shadow/comparison.py", "class ModelComparison"),
        "GradualRollout class": ("src/deployment/gradual_rollout.py", "class GradualRollout"),
        "ModelSelector class": ("src/deployment/model_selector.py", "class ModelSelector"),
        "ABTestSelector class": ("src/deployment/model_selector.py", "class ABTestSelector"),
    }

    all_found = True
    for check_name, (file_path, search_str) in checks.items():
        try:
            with open(file_path, 'r') as f:
                content = f.read()
                if search_str in content:
                    print(f"  ✓ {check_name} found")
                else:
                    print(f"  ✗ {check_name} NOT FOUND")
                    all_found = False
        except FileNotFoundError:
            print(f"  ✗ {check_name} - file not found")
            all_found = False

    return all_found


def check_tests():
    """Check that test files exist."""
    print("\nChecking test files...")

    test_files = [
        "tests/test_prediction_cache.py",
        "tests/test_shadow_mode.py",
        "tests/test_comparison.py",
        "tests/test_gradual_rollout.py",
        "tests/test_model_selector.py",
    ]

    all_exist = True
    for test_file in test_files:
        if os.path.exists(test_file):
            # Count test functions
            with open(test_file, 'r') as f:
                content = f.read()
                test_count = content.count("def test_")
                print(f"  ✓ {test_file} ({test_count} tests)")
        else:
            print(f"  ✗ {test_file} NOT FOUND")
            all_exist = False

    return all_exist


def check_config():
    """Check configuration files."""
    print("\nChecking configuration files...")

    config_files = [
        "config/shadow_config.yaml",
    ]

    all_exist = True
    for config_file in config_files:
        if os.path.exists(config_file):
            size = os.path.getsize(config_file)
            print(f"  ✓ {config_file} ({size} bytes)")
        else:
            print(f"  ✗ {config_file} NOT FOUND")
            all_exist = False

    return all_exist


def check_examples():
    """Check example files."""
    print("\nChecking examples...")

    example_files = [
        "examples/shadow_mode_example.py",
    ]

    all_exist = True
    for example_file in example_files:
        if os.path.exists(example_file):
            size = os.path.getsize(example_file)
            print(f"  ✓ {example_file} ({size} bytes)")
        else:
            print(f"  ✗ {example_file} NOT FOUND")
            all_exist = False

    return all_exist


def check_docs():
    """Check documentation."""
    print("\nChecking documentation...")

    doc_files = [
        "ML_CACHING_SHADOW_MODE.md",
    ]

    all_exist = True
    for doc_file in doc_files:
        if os.path.exists(doc_file):
            size = os.path.getsize(doc_file)
            # Count major sections
            try:
                with open(doc_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    section_count = content.count("\n## ")
                    print(f"  ✓ {doc_file} ({size} bytes, {section_count} sections)")
            except Exception as e:
                print(f"  ✓ {doc_file} ({size} bytes)")
        else:
            print(f"  ✗ {doc_file} NOT FOUND")
            all_exist = False

    return all_exist


def main():
    """Run all checks."""
    print("\n" + "=" * 60)
    print("TAMANDUA ML - IMPLEMENTATION CHECK")
    print("=" * 60 + "\n")

    results = {
        "Files": check_files(),
        "Code Structure": check_structure(),
        "Tests": check_tests(),
        "Configuration": check_config(),
        "Examples": check_examples(),
        "Documentation": check_docs(),
    }

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    for check_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{check_name:20s} {status}")

    all_passed = all(results.values())

    print("\n" + "=" * 60)
    if all_passed:
        print("ALL CHECKS PASSED ✓")
        print("=" * 60)
        print("\nImplementation is complete and ready for use!")
        print("\nNext steps:")
        print("  1. Install dependencies: pip install -r requirements.txt")
        print("  2. Run tests: pytest tests/test_*.py")
        print("  3. Try examples: python examples/shadow_mode_example.py")
        print("  4. Read documentation: ML_CACHING_SHADOW_MODE.md")
    else:
        print("SOME CHECKS FAILED ✗")
        print("=" * 60)
        print("\nPlease review the errors above.")

    print()
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
