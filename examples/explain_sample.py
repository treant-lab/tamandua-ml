#!/usr/bin/env python3
"""
Example script demonstrating model explainability.

Shows how to use SHAP, LIME, and byte-level importance analysis
to understand malware classification decisions.
"""

import sys
import hashlib
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.malware_smell import MalwareSMELLModel
from src.explainability import (
    SHAPExplainer,
    LIMEExplainer,
    ByteImportanceAnalyzer,
    ExplainabilityVisualizer,
)


def main():
    parser = argparse.ArgumentParser(
        description="Explain malware classification prediction"
    )
    parser.add_argument(
        "binary_path",
        type=str,
        help="Path to binary file to analyze",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="models",
        help="Path to model directory (default: models)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="explainability_report.html",
        help="Output HTML report path (default: explainability_report.html)",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["shap", "lime", "bytes"],
        choices=["shap", "lime", "bytes"],
        help="Explanation methods to use (default: all)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device for model (auto, cpu, cuda)",
    )
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Skip visualization generation",
    )

    args = parser.parse_args()

    # Read binary file
    print(f"[*] Reading binary: {args.binary_path}")
    try:
        with open(args.binary_path, "rb") as f:
            binary_data = f.read()
    except Exception as e:
        print(f"[!] Error reading file: {e}")
        return 1

    binary_hash = hashlib.sha256(binary_data).hexdigest()
    print(f"[*] SHA256: {binary_hash}")
    print(f"[*] File size: {len(binary_data):,} bytes")

    # Load model
    print(f"\n[*] Loading model from: {args.model_path}")
    try:
        model = MalwareSMELLModel(
            model_path=args.model_path,
            device=args.device,
        )
        model.load()
        print(f"[+] Model loaded successfully")
        print(f"    Device: {model.device}")
        print(f"    Training samples: {model.training_samples}")
    except Exception as e:
        print(f"[!] Error loading model: {e}")
        print("[*] Initializing with untrained model for demo...")
        model = MalwareSMELLModel(
            model_path=args.model_path,
            device=args.device,
        )
        model._initialize_untrained()

    # Get base prediction
    print(f"\n[*] Running base prediction...")
    try:
        prediction = model.predict(binary_data)
        print(f"[+] Prediction: {prediction['prediction'].upper()}")
        print(f"    Confidence: {prediction['confidence']:.1%}")
        print(f"    S-space distance: {prediction.get('s_space_distance', 0):.4f}")
    except Exception as e:
        print(f"[!] Prediction failed: {e}")
        return 1

    # Initialize explainers
    print(f"\n[*] Initializing explainability modules...")
    results = {
        "shap": None,
        "lime": None,
        "bytes": None,
    }

    # SHAP explanation
    if "shap" in args.methods:
        print(f"\n[*] Generating SHAP explanation...")
        try:
            shap_explainer = SHAPExplainer(
                model=model,
                model_type="smell",
                background_samples=20,  # Reduced for speed
            )
            shap_result = shap_explainer.explain(
                binary_data,
                method="auto",
                timeout=60.0,
            )
            results["shap"] = shap_result

            print(f"[+] SHAP analysis complete")
            print(f"    Method: {shap_result['method']}")
            print(f"    Computation time: {shap_result['computation_time_ms']:.1f}ms")
            print(f"    Top 5 features:")

            for feat in shap_result['top_features'][:5]:
                direction = "→ malicious" if feat['direction'] == "positive" else "→ benign"
                print(f"      Feature {feat['feature_index']}: {feat['shap_value']:+.4f} {direction}")

        except ImportError:
            print(f"[!] SHAP library not installed (pip install shap)")
        except Exception as e:
            print(f"[!] SHAP explanation failed: {e}")

    # LIME explanation
    if "lime" in args.methods:
        print(f"\n[*] Generating LIME explanation...")
        try:
            lime_explainer = LIMEExplainer(
                model=model,
                model_type="smell",
                num_samples=500,  # Reduced for speed
            )
            lime_result = lime_explainer.explain(
                binary_data,
                num_superpixels=32,  # Reduced for speed
                timeout=60.0,
            )
            results["lime"] = lime_result

            print(f"[+] LIME analysis complete")
            print(f"    Computation time: {lime_result['computation_time_ms']:.1f}ms")
            print(f"    Top 5 regions:")

            for feat in lime_result['top_features'][:5]:
                print(f"      Region {feat['feature_id']}: {feat['weight']:+.4f} ({feat['contribution']})")

        except Exception as e:
            print(f"[!] LIME explanation failed: {e}")

    # Byte-level analysis
    if "bytes" in args.methods:
        print(f"\n[*] Analyzing byte-level importance...")
        try:
            byte_analyzer = ByteImportanceAnalyzer(model=model)

            # Get SHAP values if available
            import numpy as np
            shap_vals = None
            if results["shap"] and "shap_values" in results["shap"]:
                shap_vals = np.array(results["shap"]["shap_values"])

            lime_weights = None
            if results["lime"] and "feature_weights" in results["lime"]:
                lime_weights = results["lime"]["feature_weights"]

            byte_result = byte_analyzer.analyze(
                binary_data,
                shap_values=shap_vals,
                lime_weights=lime_weights,
            )
            results["bytes"] = byte_result

            print(f"[+] Byte analysis complete")
            print(f"    File type: {byte_result['structure'].get('file_type', 'unknown')}")
            print(f"    Entropy: {byte_result['structure'].get('entropy', 0):.3f}")
            print(f"    Suspicious regions: {len(byte_result['suspicious_regions'])}")
            print(f"    Suspicious strings: {len(byte_result['suspicious_strings'])}")

            # Show top suspicious regions
            if byte_result['suspicious_regions']:
                print(f"\n    Top 3 suspicious regions:")
                for region in byte_result['suspicious_regions'][:3]:
                    rng = region['byte_range']
                    print(f"      {rng[0]:08x}-{rng[1]:08x}: importance={region['mean_importance']:.3f}")

            # Show top suspicious strings
            if byte_result['suspicious_strings']:
                print(f"\n    Top 3 suspicious strings:")
                for s in byte_result['suspicious_strings'][:3]:
                    print(f"      {s['offset']:08x}: \"{s['string'][:40]}\"")
                    print(f"        Reason: {s['suspicious_reason']}")

        except Exception as e:
            print(f"[!] Byte analysis failed: {e}")

    # Generate visualizations and HTML report
    if not args.no_visualizations:
        print(f"\n[*] Generating visualizations and HTML report...")
        try:
            visualizer = ExplainabilityVisualizer()

            visualizations = {}

            # SHAP visualizations
            if results["shap"] and "shap_values" in results["shap"]:
                import numpy as np

                shap_vals = np.array(results["shap"]["shap_values"])
                base_val = results["shap"].get("base_value", 0.5)

                print(f"    Creating force plot...")
                visualizations["force_plot"] = visualizer.create_force_plot(
                    shap_vals,
                    base_val,
                    prediction=prediction["prediction"],
                )

                print(f"    Creating waterfall plot...")
                visualizations["waterfall_plot"] = visualizer.create_waterfall_plot(
                    shap_vals,
                    base_val,
                )

            # LIME visualizations
            if results["lime"] and "explanation_mask" in results["lime"]:
                from src.preprocessing.binary_to_image import binary_to_image
                import numpy as np

                print(f"    Creating LIME heatmap...")
                image = binary_to_image(binary_data, size=64)
                mask = np.array(results["lime"]["explanation_mask"])

                visualizations["lime_heatmap"] = visualizer.create_lime_heatmap(
                    image,
                    mask,
                )

            # Entropy visualization
            if results["bytes"] and "entropy_map" in results["bytes"]:
                print(f"    Creating entropy plot...")
                visualizations["entropy_plot"] = visualizer.create_entropy_visualization(
                    results["bytes"]["entropy_map"],
                )

            # Hex dump
            if results["bytes"] and "byte_scores" in results["bytes"]:
                import numpy as np

                byte_scores = np.array(results["bytes"]["byte_scores"])
                # Pad to full length if needed
                if len(byte_scores) < len(binary_data):
                    byte_scores = np.pad(
                        byte_scores,
                        (0, len(binary_data) - len(byte_scores)),
                        constant_values=0,
                    )

                print(f"    Creating annotated hex dump...")
                visualizations["hex_dump"] = visualizer.create_byte_importance_hexdump(
                    binary_data,
                    byte_scores,
                    max_bytes=512,
                )

            # Create HTML report
            print(f"    Creating HTML report...")
            sample_info = {
                "sha256": binary_hash,
                "prediction": prediction["prediction"],
                "confidence": prediction["confidence"],
                "file_size": len(binary_data),
            }

            html_report = visualizer.create_html_report(
                sample_info,
                results.get("shap", {}),
                results.get("lime", {}),
                results.get("bytes", {}),
                visualizations,
            )

            # Save report
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(html_report)

            print(f"[+] HTML report saved to: {args.output}")

        except ImportError as e:
            print(f"[!] Visualization library not installed: {e}")
        except Exception as e:
            print(f"[!] Visualization generation failed: {e}")

    print(f"\n[+] Explainability analysis complete!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
