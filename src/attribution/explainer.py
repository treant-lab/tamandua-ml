"""
Attribution Explainer

SHAP-based explainability for attribution decisions.
Provides feature importance, natural language explanations, and visualizations.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier

try:
    import seaborn as sns
    sns.set_style("whitegrid")
except ImportError:
    pass


class AttributionExplainer:
    """
    Explainability system for attribution predictions

    Uses SHAP (SHapley Additive exPlanations) to explain why a particular
    threat actor was attributed to an alert/campaign.
    """

    def __init__(
        self,
        classifier: Any,
        feature_names: List[str],
        technique_descriptions: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize explainer

        Args:
            classifier: Trained attribution classifier
            feature_names: Names of all features
            technique_descriptions: Descriptions of MITRE techniques
        """
        self.classifier = classifier
        self.feature_names = feature_names
        self.technique_descriptions = technique_descriptions or {}

        # Initialize SHAP explainer (use Random Forest from ensemble)
        self.shap_explainer = None
        if hasattr(classifier, 'rf_classifier'):
            self.shap_explainer = shap.TreeExplainer(classifier.rf_classifier)

    def explain_prediction(
        self,
        features: np.ndarray,
        prediction: Tuple[str, float],
        top_k_features: int = 10,
    ) -> Dict[str, Any]:
        """
        Explain a single attribution prediction

        Args:
            features: Feature vector (flattened)
            prediction: (threat_actor, confidence) tuple
            top_k_features: Number of top contributing features

        Returns:
            Explanation dictionary with SHAP values and natural language
        """
        threat_actor, confidence = prediction

        # Compute SHAP values
        if self.shap_explainer is None:
            return self._fallback_explanation(features, prediction, top_k_features)

        shap_values = self.shap_explainer.shap_values(features.reshape(1, -1))

        # Get class index for threat actor
        if hasattr(self.classifier, 'label_encoder'):
            actor_idx = self.classifier.label_encoder.transform([threat_actor])[0]
        else:
            actor_idx = 0

        # Extract SHAP values for this class
        if isinstance(shap_values, list):
            class_shap_values = shap_values[actor_idx][0]
        else:
            class_shap_values = shap_values[0]

        # Get top contributing features
        abs_shap = np.abs(class_shap_values)
        top_indices = np.argsort(abs_shap)[::-1][:top_k_features]

        feature_contributions = []
        for idx in top_indices:
            feature_contributions.append({
                "feature": self.feature_names[idx],
                "value": float(features[idx]),
                "shap_value": float(class_shap_values[idx]),
                "contribution": float(abs_shap[idx]),
            })

        # Generate natural language explanation
        explanation_text = self._generate_explanation_text(
            threat_actor,
            confidence,
            feature_contributions,
            features,
        )

        return {
            "threat_actor": threat_actor,
            "confidence": confidence,
            "feature_contributions": feature_contributions,
            "explanation": explanation_text,
            "shap_values": class_shap_values.tolist(),
            "base_value": float(self.shap_explainer.expected_value[actor_idx])
                if isinstance(self.shap_explainer.expected_value, (list, np.ndarray))
                else float(self.shap_explainer.expected_value),
        }

    def _fallback_explanation(
        self,
        features: np.ndarray,
        prediction: Tuple[str, float],
        top_k_features: int,
    ) -> Dict[str, Any]:
        """Fallback explanation when SHAP is not available"""
        threat_actor, confidence = prediction

        # Use feature importance from classifier
        if hasattr(self.classifier, 'rf_classifier'):
            importances = self.classifier.rf_classifier.feature_importances_
        else:
            importances = np.ones(len(features)) / len(features)

        # Weight by feature values
        contributions = importances * np.abs(features)
        top_indices = np.argsort(contributions)[::-1][:top_k_features]

        feature_contributions = []
        for idx in top_indices:
            feature_contributions.append({
                "feature": self.feature_names[idx],
                "value": float(features[idx]),
                "importance": float(importances[idx]),
                "contribution": float(contributions[idx]),
            })

        explanation_text = self._generate_explanation_text(
            threat_actor,
            confidence,
            feature_contributions,
            features,
        )

        return {
            "threat_actor": threat_actor,
            "confidence": confidence,
            "feature_contributions": feature_contributions,
            "explanation": explanation_text,
        }

    def _generate_explanation_text(
        self,
        threat_actor: str,
        confidence: float,
        feature_contributions: List[Dict[str, Any]],
        features: np.ndarray,
    ) -> str:
        """
        Generate natural language explanation

        Example:
        "Attributed to APT29 (87% confidence) based on:
        - Use of WMI lateral movement (weight: 0.32)
        - Targeting of government entities (weight: 0.28)
        - Specific TTPs: T1047, T1021.002 (weight: 0.25)
        - DNS tunneling for C2 (weight: 0.18)"
        """
        lines = [
            f"Attributed to {threat_actor} ({confidence * 100:.1f}% confidence) based on:"
        ]

        # Analyze top features
        for contrib in feature_contributions[:5]:
            feature = contrib["feature"]
            value = contrib["value"]
            weight = contrib.get("shap_value", contrib.get("contribution", 0))

            # Generate human-readable description
            description = self._describe_feature(feature, value)
            lines.append(f"- {description} (weight: {abs(weight):.3f})")

        # Add TTP summary if available
        ttp_features = [c for c in feature_contributions if c["feature"].startswith("ttp_T")]
        if ttp_features:
            ttps = [c["feature"].replace("ttp_", "") for c in ttp_features[:3]]
            lines.append(f"- Key TTPs detected: {', '.join(ttps)}")

        return "\n".join(lines)

    def _describe_feature(self, feature: str, value: float) -> str:
        """Convert feature name to human-readable description"""
        # TTP features
        if feature.startswith("ttp_T"):
            technique = feature.replace("ttp_", "")
            if technique in self.technique_descriptions:
                return f"Use of {technique}: {self.technique_descriptions[technique][:50]}..."
            return f"Use of MITRE technique {technique}"

        # Tool features
        if feature.startswith("tool_"):
            tool = feature.replace("tool_", "").replace("_", " ").title()
            return f"Use of {tool} tool"

        # Malware features
        if feature.startswith("malware_"):
            malware = feature.replace("malware_", "").replace("_", " ").title()
            return f"{malware} malware family detected"

        # Industry features
        if feature.startswith("industry_"):
            industry = feature.replace("industry_", "").replace("_", " ").title()
            return f"Targeting of {industry} sector"

        # Region features
        if feature.startswith("region_"):
            region = feature.replace("region_", "").replace("_", " ").title()
            return f"Geographic focus on {region}"

        # Infrastructure features
        if "domain_dga" in feature:
            return "Use of DGA (Domain Generation Algorithm) domains"
        if "infra_bulletproof" in feature:
            return "Use of bulletproof hosting infrastructure"
        if "infra_vpn" in feature:
            return "VPN/proxy infrastructure"

        # Behavior features
        if "lateral_" in feature:
            method = feature.replace("lateral_", "").replace("_", " ")
            return f"Lateral movement via {method}"
        if "privesc_" in feature:
            method = feature.replace("privesc_", "").replace("_", " ")
            return f"Privilege escalation using {method}"
        if "evasion_" in feature:
            method = feature.replace("evasion_", "").replace("_", " ")
            return f"Evasion technique: {method}"

        # Communication features
        if feature.startswith("c2_protocol_"):
            protocol = feature.replace("c2_protocol_", "").upper()
            return f"C2 communication via {protocol}"
        if "beaconing" in feature:
            return "Beaconing behavior detected"

        # Timing features
        if feature.startswith("hour_"):
            hour = feature.replace("hour_", "")
            return f"Activity at hour {hour}"
        if "is_weekend" in feature and value > 0:
            return "Weekend activity"
        if "is_night" in feature and value > 0:
            return "Nighttime activity"

        # Generic
        return feature.replace("_", " ").title()

    def explain_campaign(
        self,
        campaign_features: np.ndarray,
        alert_features_list: List[np.ndarray],
        prediction: Tuple[str, float],
    ) -> Dict[str, Any]:
        """
        Explain campaign-level attribution

        Args:
            campaign_features: Aggregated campaign features
            alert_features_list: Features from individual alerts
            prediction: Campaign attribution prediction

        Returns:
            Campaign-level explanation
        """
        # Get campaign explanation
        campaign_explanation = self.explain_prediction(
            campaign_features,
            prediction,
            top_k_features=15,
        )

        # Analyze consistency across alerts
        if alert_features_list:
            alert_predictions = []
            for alert_features in alert_features_list:
                # Get prediction for each alert
                alert_pred = self.classifier.predict_single(
                    self._unflatten_features(alert_features),
                    top_k=1,
                )
                if alert_pred:
                    alert_predictions.append(alert_pred[0])

            # Count predictions
            from collections import Counter
            pred_counts = Counter([p[0] for p in alert_predictions])

            campaign_explanation["alert_consistency"] = {
                "total_alerts": len(alert_features_list),
                "consistent_attributions": pred_counts.get(prediction[0], 0),
                "consistency_rate": pred_counts.get(prediction[0], 0) / len(alert_features_list)
                    if alert_features_list else 0,
                "alternative_attributions": [
                    {"actor": actor, "count": count}
                    for actor, count in pred_counts.most_common(5)
                    if actor != prediction[0]
                ],
            }

        return campaign_explanation

    def _unflatten_features(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """Unflatten features to dictionary (mock implementation)"""
        # This is a simplified version - in production, track feature boundaries
        return {"flattened": features}

    def generate_comparison_explanation(
        self,
        features: np.ndarray,
        predictions: List[Tuple[str, float]],
    ) -> str:
        """
        Generate explanation comparing top predictions

        Args:
            features: Feature vector
            predictions: List of (threat_actor, confidence) predictions

        Returns:
            Natural language comparison
        """
        if len(predictions) < 2:
            return "Only one prediction available."

        primary = predictions[0]
        secondary = predictions[1]

        # Get explanations for both
        primary_exp = self.explain_prediction(features, primary, top_k_features=5)
        secondary_exp = self.explain_prediction(features, secondary, top_k_features=5)

        # Compare
        lines = [
            f"Primary attribution: {primary[0]} ({primary[1] * 100:.1f}% confidence)",
            f"Alternative attribution: {secondary[0]} ({secondary[1] * 100:.1f}% confidence)",
            "",
            f"Evidence for {primary[0]}:",
        ]

        for contrib in primary_exp["feature_contributions"][:3]:
            desc = self._describe_feature(contrib["feature"], contrib["value"])
            lines.append(f"  - {desc}")

        lines.extend([
            "",
            f"Evidence for {secondary[0]}:",
        ])

        for contrib in secondary_exp["feature_contributions"][:3]:
            desc = self._describe_feature(contrib["feature"], contrib["value"])
            lines.append(f"  - {desc}")

        confidence_diff = (primary[1] - secondary[1]) * 100
        lines.extend([
            "",
            f"Confidence difference: {confidence_diff:.1f}%",
        ])

        return "\n".join(lines)

    def visualize_explanation(
        self,
        features: np.ndarray,
        prediction: Tuple[str, float],
        output_path: Optional[str] = None,
    ):
        """
        Generate SHAP visualization

        Args:
            features: Feature vector
            prediction: Prediction to explain
            output_path: Path to save visualization
        """
        if self.shap_explainer is None:
            print("SHAP explainer not available")
            return

        threat_actor, confidence = prediction

        # Compute SHAP values
        shap_values = self.shap_explainer.shap_values(features.reshape(1, -1))

        # Get class index
        if hasattr(self.classifier, 'label_encoder'):
            actor_idx = self.classifier.label_encoder.transform([threat_actor])[0]
        else:
            actor_idx = 0

        # Extract SHAP values
        if isinstance(shap_values, list):
            class_shap_values = shap_values[actor_idx]
        else:
            class_shap_values = shap_values

        # Create waterfall plot
        plt.figure(figsize=(10, 8))

        try:
            shap.waterfall_plot(
                shap.Explanation(
                    values=class_shap_values[0],
                    base_values=self.shap_explainer.expected_value[actor_idx]
                        if isinstance(self.shap_explainer.expected_value, (list, np.ndarray))
                        else self.shap_explainer.expected_value,
                    data=features,
                    feature_names=self.feature_names,
                ),
                max_display=15,
            )

            plt.title(f"Attribution Explanation: {threat_actor} ({confidence * 100:.1f}%)")

            if output_path:
                plt.savefig(output_path, bbox_inches="tight", dpi=150)
                print(f"Visualization saved to {output_path}")
            else:
                plt.show()

        except Exception as e:
            print(f"Error creating visualization: {e}")

        plt.close()

    def generate_report(
        self,
        features: np.ndarray,
        predictions: List[Tuple[str, float]],
        output_path: str,
    ):
        """
        Generate comprehensive attribution report

        Args:
            features: Feature vector
            predictions: List of predictions
            output_path: Path to save JSON report
        """
        report = {
            "primary_attribution": {
                "threat_actor": predictions[0][0],
                "confidence": float(predictions[0][1]),
                "explanation": self.explain_prediction(features, predictions[0]),
            },
            "alternative_attributions": [
                {
                    "threat_actor": actor,
                    "confidence": float(conf),
                }
                for actor, conf in predictions[1:5]
            ],
            "comparison": self.generate_comparison_explanation(features, predictions[:2])
                if len(predictions) >= 2 else None,
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        print(f"Report saved to {output_path}")

    def get_global_feature_importance(self) -> List[Tuple[str, float]]:
        """
        Get global feature importance across all classes

        Returns:
            List of (feature_name, importance) tuples
        """
        if hasattr(self.classifier, 'rf_classifier'):
            importances = self.classifier.rf_classifier.feature_importances_
            top_indices = np.argsort(importances)[::-1][:20]

            return [
                (self.feature_names[idx], float(importances[idx]))
                for idx in top_indices
            ]

        return []
