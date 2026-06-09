"""
Visualization module for model explainability.

Generates interactive and static visualizations:
- SHAP force plots (single prediction)
- SHAP waterfall plots (feature contributions)
- SHAP summary plots (global importance)
- SHAP dependence plots (feature interactions)
- LIME heatmaps (image-based explanations)
- Byte importance hex dumps
- HTML reports with embedded plots
"""

import base64
from io import BytesIO
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
import structlog

logger = structlog.get_logger()


class ExplainabilityVisualizer:
    """
    Creates visualizations for model explanations.

    Generates both static images (PNG) and interactive HTML.
    """

    def __init__(self):
        """Initialize visualizer."""
        self.logger = logger

    def create_force_plot(
        self,
        shap_values: np.ndarray,
        base_value: float,
        feature_names: Optional[List[str]] = None,
        prediction: Optional[str] = None,
    ) -> str:
        """
        Create SHAP force plot for single prediction.

        Args:
            shap_values: SHAP values for features
            base_value: Base prediction value
            feature_names: Optional feature names
            prediction: Prediction label

        Returns:
            Base64 encoded PNG image
        """
        try:
            import shap
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # Create figure
            fig, ax = plt.subplots(figsize=(12, 3))

            # Sort features by absolute SHAP value
            indices = np.argsort(np.abs(shap_values))[-20:][::-1]  # Top 20
            sorted_values = shap_values[indices]

            if feature_names is not None:
                sorted_names = [feature_names[i] for i in indices]
            else:
                sorted_names = [f"Feature {i}" for i in indices]

            # Create horizontal bar plot
            colors = ['red' if v > 0 else 'blue' for v in sorted_values]
            y_pos = np.arange(len(sorted_values))

            ax.barh(y_pos, sorted_values, color=colors, alpha=0.6)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sorted_names, fontsize=8)
            ax.set_xlabel('SHAP Value (impact on model output)', fontsize=10)
            ax.set_title(
                f'Feature Contributions{" - " + prediction if prediction else ""}',
                fontsize=12,
                fontweight='bold',
            )
            ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
            ax.grid(axis='x', alpha=0.3)

            # Add base value annotation
            ax.text(
                0.02, 0.98,
                f'Base value: {base_value:.3f}',
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            )

            plt.tight_layout()

            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)

            return image_base64

        except ImportError:
            logger.warning("matplotlib or shap not installed for force plot")
            return ""
        except Exception as e:
            logger.error(f"Force plot creation failed: {e}")
            return ""

    def create_waterfall_plot(
        self,
        shap_values: np.ndarray,
        base_value: float,
        feature_names: Optional[List[str]] = None,
        max_display: int = 20,
    ) -> str:
        """
        Create SHAP waterfall plot showing cumulative feature contributions.

        Args:
            shap_values: SHAP values
            base_value: Base prediction
            feature_names: Feature names
            max_display: Maximum features to display

        Returns:
            Base64 encoded PNG
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # Sort by absolute value
            indices = np.argsort(np.abs(shap_values))[-max_display:][::-1]
            sorted_values = shap_values[indices]

            if feature_names is not None:
                sorted_names = [feature_names[i] for i in indices]
            else:
                sorted_names = [f"Feature {i}" for i in indices]

            # Calculate cumulative sum
            cumsum = np.cumsum(sorted_values)

            # Create figure
            fig, ax = plt.subplots(figsize=(10, 8))

            # Plot waterfall
            y_pos = np.arange(len(sorted_values))
            colors = ['#FF6B6B' if v > 0 else '#4ECDC4' for v in sorted_values]

            # Starting point
            prev = base_value
            for i, (val, name) in enumerate(zip(sorted_values, sorted_names)):
                ax.barh(
                    i,
                    abs(val),
                    left=prev if val > 0 else prev - abs(val),
                    color=colors[i],
                    alpha=0.7,
                    edgecolor='black',
                    linewidth=0.5,
                )
                # Add value label
                ax.text(
                    prev + val / 2,
                    i,
                    f'{val:+.3f}',
                    ha='center',
                    va='center',
                    fontsize=8,
                    fontweight='bold',
                )
                prev = prev + val

            ax.set_yticks(y_pos)
            ax.set_yticklabels(sorted_names, fontsize=9)
            ax.set_xlabel('Model Output Value', fontsize=11)
            ax.set_title('Waterfall Plot - Feature Contributions', fontsize=13, fontweight='bold')

            # Add vertical lines for base and final
            ax.axvline(x=base_value, color='green', linestyle='--', linewidth=1.5, label=f'Base: {base_value:.3f}')
            ax.axvline(x=prev, color='red', linestyle='--', linewidth=1.5, label=f'Final: {prev:.3f}')
            ax.legend()
            ax.grid(axis='x', alpha=0.3)

            plt.tight_layout()

            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)

            return image_base64

        except Exception as e:
            logger.error(f"Waterfall plot creation failed: {e}")
            return ""

    def create_summary_plot(
        self,
        shap_values_matrix: np.ndarray,
        feature_names: Optional[List[str]] = None,
        max_display: int = 20,
    ) -> str:
        """
        Create SHAP summary plot (global feature importance).

        Args:
            shap_values_matrix: SHAP values for multiple samples [n_samples, n_features]
            feature_names: Feature names
            max_display: Maximum features to display

        Returns:
            Base64 encoded PNG
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # Calculate mean absolute SHAP value per feature
            mean_abs_shap = np.abs(shap_values_matrix).mean(axis=0)

            # Get top features
            indices = np.argsort(mean_abs_shap)[-max_display:][::-1]
            top_values = mean_abs_shap[indices]

            if feature_names is not None:
                top_names = [feature_names[i] for i in indices]
            else:
                top_names = [f"Feature {i}" for i in indices]

            # Create figure
            fig, ax = plt.subplots(figsize=(10, 8))

            y_pos = np.arange(len(top_values))
            ax.barh(y_pos, top_values, color='steelblue', alpha=0.7)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(top_names, fontsize=9)
            ax.set_xlabel('Mean |SHAP Value|', fontsize=11)
            ax.set_title('Global Feature Importance', fontsize=13, fontweight='bold')
            ax.grid(axis='x', alpha=0.3)

            plt.tight_layout()

            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)

            return image_base64

        except Exception as e:
            logger.error(f"Summary plot creation failed: {e}")
            return ""

    def create_lime_heatmap(
        self,
        image: np.ndarray,
        explanation_mask: np.ndarray,
        segments: Optional[np.ndarray] = None,
    ) -> str:
        """
        Create LIME explanation heatmap overlaid on binary image.

        Args:
            image: Original binary image
            explanation_mask: LIME explanation mask (same shape as image)
            segments: Superpixel segments

        Returns:
            Base64 encoded PNG
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # Original image
            axes[0].imshow(image, cmap='gray')
            axes[0].set_title('Original Binary Image', fontsize=12)
            axes[0].axis('off')

            # Explanation heatmap
            im = axes[1].imshow(explanation_mask, cmap='RdYlGn_r', alpha=0.8)
            axes[1].set_title('LIME Explanation Heatmap', fontsize=12)
            axes[1].axis('off')
            plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

            # Overlay
            axes[2].imshow(image, cmap='gray', alpha=0.5)
            axes[2].imshow(explanation_mask, cmap='RdYlGn_r', alpha=0.5)
            axes[2].set_title('Overlay (Red=Malicious, Green=Benign)', fontsize=12)
            axes[2].axis('off')

            plt.tight_layout()

            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)

            return image_base64

        except Exception as e:
            logger.error(f"LIME heatmap creation failed: {e}")
            return ""

    def create_byte_importance_hexdump(
        self,
        binary_data: bytes,
        byte_scores: np.ndarray,
        max_bytes: int = 512,
    ) -> str:
        """
        Create annotated hex dump with importance highlighting.

        Args:
            binary_data: Binary content
            byte_scores: Importance score per byte
            max_bytes: Maximum bytes to display

        Returns:
            HTML string with colored hex dump
        """
        try:
            html_lines = ['<div style="font-family: monospace; font-size: 12px;">']

            bytes_to_show = min(len(binary_data), max_bytes)

            for offset in range(0, bytes_to_show, 16):
                # Offset
                line = f'<div style="margin: 2px 0;">'
                line += f'<span style="color: #888;">{offset:08x}:</span> '

                # Hex bytes with color coding
                hex_parts = []
                ascii_parts = []

                for i in range(16):
                    idx = offset + i
                    if idx >= bytes_to_show:
                        hex_parts.append('  ')
                        ascii_parts.append(' ')
                        continue

                    byte_val = binary_data[idx]
                    score = byte_scores[idx] if idx < len(byte_scores) else 0.0

                    # Color based on importance
                    color = self._importance_to_color(score)

                    hex_parts.append(
                        f'<span style="background-color: {color}; padding: 1px;">'
                        f'{byte_val:02x}</span>'
                    )

                    # ASCII representation
                    if 32 <= byte_val <= 126:
                        ascii_char = chr(byte_val)
                    else:
                        ascii_char = '.'

                    ascii_parts.append(
                        f'<span style="background-color: {color};">{ascii_char}</span>'
                    )

                line += ' '.join(hex_parts[:8]) + '  ' + ' '.join(hex_parts[8:])
                line += '  |' + ''.join(ascii_parts) + '|'
                line += '</div>'

                html_lines.append(line)

            # Legend
            html_lines.append('<div style="margin-top: 10px; font-size: 11px;">')
            html_lines.append('<b>Legend:</b> ')
            html_lines.append('<span style="background-color: #ff6b6b; padding: 2px 6px;">High</span> ')
            html_lines.append('<span style="background-color: #ffd93d; padding: 2px 6px;">Medium</span> ')
            html_lines.append('<span style="background-color: #a8e6cf; padding: 2px 6px;">Low</span>')
            html_lines.append('</div>')

            html_lines.append('</div>')

            return '\n'.join(html_lines)

        except Exception as e:
            logger.error(f"Hex dump creation failed: {e}")
            return ""

    def _importance_to_color(self, score: float) -> str:
        """Convert importance score to background color."""
        if score > 0.7:
            return '#ff6b6b'  # Red (high importance)
        elif score > 0.4:
            return '#ffd93d'  # Yellow (medium)
        elif score > 0.1:
            return '#a8e6cf'  # Light green (low)
        else:
            return 'transparent'  # No highlighting

    def create_entropy_visualization(
        self,
        entropy_map: List[Dict[str, Any]],
    ) -> str:
        """
        Create visualization of entropy across byte ranges.

        Args:
            entropy_map: List of entropy values per byte range

        Returns:
            Base64 encoded PNG
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(12, 4))

            # Extract data
            ranges = [e["byte_range"] for e in entropy_map]
            entropies = [e["entropy"] for e in entropy_map]
            midpoints = [(r[0] + r[1]) / 2 for r in ranges]

            # Create bar plot
            colors = [self._entropy_to_color(e) for e in entropies]
            widths = [r[1] - r[0] for r in ranges]

            ax.bar(midpoints, entropies, width=widths, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)

            ax.set_xlabel('Byte Offset', fontsize=11)
            ax.set_ylabel('Entropy', fontsize=11)
            ax.set_title('Entropy Map Across Binary', fontsize=13, fontweight='bold')
            ax.set_ylim([0, 8])

            # Add horizontal lines for thresholds
            ax.axhline(y=7.5, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Very High (Packed/Encrypted)')
            ax.axhline(y=6.5, color='orange', linestyle='--', linewidth=1, alpha=0.5, label='High')
            ax.axhline(y=5.0, color='green', linestyle='--', linewidth=1, alpha=0.5, label='Normal')

            ax.legend(fontsize=9)
            ax.grid(axis='y', alpha=0.3)

            plt.tight_layout()

            # Convert to base64
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            plt.close(fig)

            return image_base64

        except Exception as e:
            logger.error(f"Entropy visualization failed: {e}")
            return ""

    def _entropy_to_color(self, entropy: float) -> str:
        """Convert entropy value to color."""
        if entropy > 7.5:
            return '#e74c3c'  # Red
        elif entropy > 6.5:
            return '#f39c12'  # Orange
        elif entropy > 5.0:
            return '#f1c40f'  # Yellow
        else:
            return '#2ecc71'  # Green

    def create_html_report(
        self,
        sample_info: Dict[str, Any],
        shap_explanation: Dict[str, Any],
        lime_explanation: Dict[str, Any],
        byte_analysis: Dict[str, Any],
        visualizations: Dict[str, str],
    ) -> str:
        """
        Create comprehensive HTML report with all explanations.

        Args:
            sample_info: Sample metadata
            shap_explanation: SHAP explanation results
            lime_explanation: LIME explanation results
            byte_analysis: Byte importance analysis
            visualizations: Dictionary of base64 encoded images

        Returns:
            HTML string
        """
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Explainability Report - {sample_info.get('sha256', 'Unknown')[:16]}</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{ margin: 0 0 10px 0; font-size: 28px; }}
        h2 {{ color: #667eea; border-bottom: 2px solid #667eea; padding-bottom: 10px; }}
        h3 {{ color: #764ba2; }}
        .stat {{
            display: inline-block;
            background: rgba(255,255,255,0.2);
            padding: 8px 15px;
            border-radius: 5px;
            margin-right: 15px;
            margin-top: 10px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #f8f9fa;
            font-weight: 600;
        }}
        .positive {{ color: #e74c3c; font-weight: bold; }}
        .negative {{ color: #27ae60; font-weight: bold; }}
        .visualization {{
            text-align: center;
            margin: 20px 0;
        }}
        .visualization img {{
            max-width: 100%;
            height: auto;
            border-radius: 5px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        }}
        code {{
            background: #f4f4f4;
            padding: 2px 6px;
            border-radius: 3px;
            font-family: 'Courier New', monospace;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Model Explainability Report</h1>
        <div class="stat">SHA256: {sample_info.get('sha256', 'Unknown')[:16]}...</div>
        <div class="stat">Prediction: {sample_info.get('prediction', 'Unknown').upper()}</div>
        <div class="stat">Confidence: {sample_info.get('confidence', 0):.1%}</div>
        <div class="stat">File Size: {sample_info.get('file_size', 0):,} bytes</div>
    </div>

    <div class="section">
        <h2>SHAP Analysis</h2>
        <p>
            SHAP (SHapley Additive exPlanations) values show how each feature contributes to the model's prediction.
            Positive values push the prediction towards malicious, negative towards benign.
        </p>

        <h3>Feature Contributions (Force Plot)</h3>
        <div class="visualization">
            <img src="data:image/png;base64,{visualizations.get('force_plot', '')}" alt="SHAP Force Plot">
        </div>

        <h3>Waterfall Plot</h3>
        <div class="visualization">
            <img src="data:image/png;base64,{visualizations.get('waterfall_plot', '')}" alt="SHAP Waterfall Plot">
        </div>

        <h3>Top Contributing Features</h3>
        <table>
            <thead>
                <tr>
                    <th>Feature</th>
                    <th>SHAP Value</th>
                    <th>Impact</th>
                </tr>
            </thead>
            <tbody>
                {self._format_top_features_table(shap_explanation.get('top_features', []))}
            </tbody>
        </table>
    </div>

    <div class="section">
        <h2>LIME Analysis</h2>
        <p>
            LIME (Local Interpretable Model-agnostic Explanations) highlights which regions of the binary
            contribute most to the malicious classification.
        </p>

        <div class="visualization">
            <img src="data:image/png;base64,{visualizations.get('lime_heatmap', '')}" alt="LIME Heatmap">
        </div>

        <h3>Top Superpixel Regions</h3>
        <table>
            <thead>
                <tr>
                    <th>Region ID</th>
                    <th>Weight</th>
                    <th>Contribution</th>
                </tr>
            </thead>
            <tbody>
                {self._format_lime_features_table(lime_explanation.get('top_features', []))}
            </tbody>
        </table>
    </div>

    <div class="section">
        <h2>Byte-Level Importance</h2>

        <h3>Suspicious Regions</h3>
        <table>
            <thead>
                <tr>
                    <th>Byte Range</th>
                    <th>Size</th>
                    <th>Importance</th>
                    <th>Preview</th>
                </tr>
            </thead>
            <tbody>
                {self._format_suspicious_regions_table(byte_analysis.get('suspicious_regions', []))}
            </tbody>
        </table>

        <h3>Entropy Map</h3>
        <div class="visualization">
            <img src="data:image/png;base64,{visualizations.get('entropy_plot', '')}" alt="Entropy Map">
        </div>

        <h3>Annotated Hex Dump (First 512 bytes)</h3>
        {visualizations.get('hex_dump', '<p>Not available</p>')}
    </div>

    <div class="section">
        <h2>Suspicious Strings</h2>
        <table>
            <thead>
                <tr>
                    <th>String</th>
                    <th>Offset</th>
                    <th>Importance</th>
                    <th>Reason</th>
                </tr>
            </thead>
            <tbody>
                {self._format_strings_table(byte_analysis.get('suspicious_strings', []))}
            </tbody>
        </table>
    </div>

    <div class="section">
        <h2>Summary Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>SHAP Computation Time</td>
                <td>{shap_explanation.get('computation_time_ms', 0):.2f} ms</td>
            </tr>
            <tr>
                <td>LIME Computation Time</td>
                <td>{lime_explanation.get('computation_time_ms', 0):.2f} ms</td>
            </tr>
            <tr>
                <td>Overall Entropy</td>
                <td>{byte_analysis.get('structure', {}).get('entropy', 0):.3f}</td>
            </tr>
            <tr>
                <td>Mean Byte Importance</td>
                <td>{byte_analysis.get('overall_stats', {}).get('mean_importance', 0):.4f}</td>
            </tr>
        </table>
    </div>

    <div style="text-align: center; margin-top: 40px; color: #888; font-size: 12px;">
        <p>Generated by Tamandua ML Service - Explainability Module</p>
    </div>
</body>
</html>
"""
        return html

    def _format_top_features_table(self, features: List[Dict[str, Any]]) -> str:
        """Format top SHAP features as HTML table rows."""
        if not features:
            return '<tr><td colspan="3">No features available</td></tr>'

        rows = []
        for f in features[:10]:
            direction_class = 'positive' if f.get('direction') == 'positive' else 'negative'
            impact = 'Malicious' if f.get('direction') == 'positive' else 'Benign'
            rows.append(
                f'<tr>'
                f'<td>Feature {f.get("feature_index", "?")}</td>'
                f'<td class="{direction_class}">{f.get("shap_value", 0):+.4f}</td>'
                f'<td>{impact}</td>'
                f'</tr>'
            )
        return '\n'.join(rows)

    def _format_lime_features_table(self, features: List[Dict[str, Any]]) -> str:
        """Format LIME features as HTML table rows."""
        if not features:
            return '<tr><td colspan="3">No features available</td></tr>'

        rows = []
        for f in features[:10]:
            direction_class = 'positive' if f.get('weight', 0) > 0 else 'negative'
            rows.append(
                f'<tr>'
                f'<td>Region {f.get("feature_id", "?")}</td>'
                f'<td class="{direction_class}">{f.get("weight", 0):+.4f}</td>'
                f'<td>{f.get("contribution", "Unknown")}</td>'
                f'</tr>'
            )
        return '\n'.join(rows)

    def _format_suspicious_regions_table(self, regions: List[Dict[str, Any]]) -> str:
        """Format suspicious regions as HTML table rows."""
        if not regions:
            return '<tr><td colspan="4">No suspicious regions found</td></tr>'

        rows = []
        for r in regions[:10]:
            byte_range = r.get('byte_range', [0, 0])
            rows.append(
                f'<tr>'
                f'<td>{byte_range[0]:08x} - {byte_range[1]:08x}</td>'
                f'<td>{r.get("size", 0)} bytes</td>'
                f'<td class="positive">{r.get("mean_importance", 0):.4f}</td>'
                f'<td><code>{r.get("bytes_preview", "")[:40]}</code></td>'
                f'</tr>'
            )
        return '\n'.join(rows)

    def _format_strings_table(self, strings: List[Dict[str, Any]]) -> str:
        """Format suspicious strings as HTML table rows."""
        if not strings:
            return '<tr><td colspan="4">No suspicious strings found</td></tr>'

        rows = []
        for s in strings[:15]:
            rows.append(
                f'<tr>'
                f'<td><code>{s.get("string", "")[:60]}</code></td>'
                f'<td>{s.get("offset", 0):08x}</td>'
                f'<td class="positive">{s.get("mean_importance", 0):.4f}</td>'
                f'<td>{s.get("suspicious_reason", "Unknown")}</td>'
                f'</tr>'
            )
        return '\n'.join(rows)
