"""
Rule optimization using Optuna for hyperparameter tuning.

Optimizes detection rules to maximize true positives while minimizing
false positives, targeting precision > 95% and recall > 80%.
"""

import optuna
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional, Callable
import numpy as np
import structlog
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from .rule_generator import GeneratedRule

logger = structlog.get_logger()


@dataclass
class OptimizationResult:
    """Result of rule optimization."""

    optimized_rule: GeneratedRule
    metrics: Dict[str, float]  # precision, recall, f1, etc.
    best_params: Dict[str, Any]
    confusion_matrix: List[List[int]]
    historical_performance: List[Dict[str, float]]  # Performance over optimization trials
    validation_passed: bool


class RuleOptimizer:
    """
    Optimizes detection rules using historical data and Optuna.

    Tunes rule parameters to achieve:
    - Precision > 95% (minimize false positives)
    - Recall > 80% (maximize true positives)
    """

    def __init__(
        self,
        target_precision: float = 0.95,
        target_recall: float = 0.80,
        n_trials: int = 100,
        timeout: Optional[int] = 300  # 5 minutes
    ):
        """
        Initialize the optimizer.

        Args:
            target_precision: Minimum acceptable precision (0-1)
            target_recall: Minimum acceptable recall (0-1)
            n_trials: Number of optimization trials
            timeout: Timeout in seconds for optimization
        """
        self.target_precision = target_precision
        self.target_recall = target_recall
        self.n_trials = n_trials
        self.timeout = timeout

    def optimize(
        self,
        rule: GeneratedRule,
        historical_data: List[Dict[str, Any]],
        evaluator: Callable[[GeneratedRule, Dict[str, Any], Dict[str, Any]], bool]
    ) -> OptimizationResult:
        """
        Optimize a rule using historical data.

        Args:
            rule: The rule to optimize
            historical_data: List of historical events with labels
                            Each item: {"event": {...}, "is_malicious": bool}
            evaluator: Function that evaluates if a rule matches an event
                      Takes (rule, event, params) and returns True/False

        Returns:
            OptimizationResult with optimized rule and metrics
        """
        logger.info(
            "Starting rule optimization",
            rule_id=rule.rule_id,
            rule_type=rule.rule_type,
            historical_samples=len(historical_data)
        )

        if not historical_data:
            logger.warning("No historical data provided, returning unoptimized rule")
            return self._unoptimized_result(rule)

        # Define optimization objective
        def objective(trial: optuna.Trial) -> float:
            params = self._suggest_parameters(trial, rule)

            # Evaluate rule on historical data
            y_true = []
            y_pred = []

            for sample in historical_data:
                y_true.append(1 if sample.get("is_malicious", False) else 0)
                matches = evaluator(rule, sample.get("event", {}), params)
                y_pred.append(1 if matches else 0)

            # Calculate metrics
            if sum(y_pred) == 0:  # No predictions
                return 0.0

            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)

            # Penalize if precision or recall is below target
            precision_penalty = max(0, self.target_precision - precision) * 10
            recall_penalty = max(0, self.target_recall - recall) * 5

            # Optimize F1 score while respecting constraints
            f1 = f1_score(y_true, y_pred, zero_division=0)
            score = f1 - precision_penalty - recall_penalty

            # Store metrics for this trial
            trial.set_user_attr("precision", precision)
            trial.set_user_attr("recall", recall)
            trial.set_user_attr("f1", f1)

            return score

        # Run optimization
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        try:
            study.optimize(
                objective,
                n_trials=self.n_trials,
                timeout=self.timeout,
                show_progress_bar=False
            )
        except Exception as e:
            logger.error("Optimization failed", error=str(e))
            return self._unoptimized_result(rule)

        # Get best parameters
        best_params = study.best_trial.params
        best_precision = study.best_trial.user_attrs.get("precision", 0)
        best_recall = study.best_trial.user_attrs.get("recall", 0)
        best_f1 = study.best_trial.user_attrs.get("f1", 0)

        logger.info(
            "Optimization completed",
            rule_id=rule.rule_id,
            trials=len(study.trials),
            best_precision=round(best_precision, 4),
            best_recall=round(best_recall, 4),
            best_f1=round(best_f1, 4)
        )

        # Apply best parameters to rule
        optimized_rule = self._apply_parameters(rule, best_params)

        # Calculate final metrics on full dataset
        y_true = []
        y_pred = []

        for sample in historical_data:
            y_true.append(1 if sample.get("is_malicious", False) else 0)
            matches = evaluator(optimized_rule, sample.get("event", {}), best_params)
            y_pred.append(1 if matches else 0)

        # Compute confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        metrics = {
            "precision": best_precision,
            "recall": best_recall,
            "f1_score": best_f1,
            "true_positives": int(cm[1][1]) if cm.shape == (2, 2) else 0,
            "false_positives": int(cm[0][1]) if cm.shape == (2, 2) else 0,
            "true_negatives": int(cm[0][0]) if cm.shape == (2, 2) else 0,
            "false_negatives": int(cm[1][0]) if cm.shape == (2, 2) else 0,
        }

        # Check if validation passed
        validation_passed = (
            best_precision >= self.target_precision and
            best_recall >= self.target_recall
        )

        # Extract historical performance
        historical_performance = []
        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.COMPLETE:
                historical_performance.append({
                    "trial": trial.number,
                    "precision": trial.user_attrs.get("precision", 0),
                    "recall": trial.user_attrs.get("recall", 0),
                    "f1": trial.user_attrs.get("f1", 0),
                    "score": trial.value
                })

        return OptimizationResult(
            optimized_rule=optimized_rule,
            metrics=metrics,
            best_params=best_params,
            confusion_matrix=cm.tolist(),
            historical_performance=historical_performance,
            validation_passed=validation_passed
        )

    def _suggest_parameters(self, trial: optuna.Trial, rule: GeneratedRule) -> Dict[str, Any]:
        """Suggest hyperparameters for optimization based on rule type."""
        params = {}

        if rule.rule_type == "yara":
            # For YARA rules, optimize string matching parameters
            params["min_string_matches"] = trial.suggest_int("min_string_matches", 1, 5)
            params["case_sensitive"] = trial.suggest_categorical("case_sensitive", [True, False])

        elif rule.rule_type == "sigma":
            # For Sigma rules, optimize detection logic
            params["match_all"] = trial.suggest_categorical("match_all", [True, False])
            params["confidence_threshold"] = trial.suggest_float("confidence_threshold", 0.5, 0.95)

        elif rule.rule_type == "ml_custom":
            # For ML rules, optimize model parameters
            params["sequence_threshold"] = trial.suggest_float("sequence_threshold", 0.5, 0.95)
            params["window_seconds"] = trial.suggest_int("window_seconds", 10, 120)
            params["min_sequence_matches"] = trial.suggest_int("min_sequence_matches", 1, 5)

        return params

    def _apply_parameters(self, rule: GeneratedRule, params: Dict[str, Any]) -> GeneratedRule:
        """Apply optimized parameters to a rule."""
        # Create a copy of the rule
        optimized_rule = GeneratedRule(
            rule_id=rule.rule_id,
            rule_type=rule.rule_type,
            name=rule.name,
            description=rule.description,
            content=rule.content,
            severity=rule.severity,
            mitre_techniques=rule.mitre_techniques,
            tags=rule.tags + ["optimized"],
            metadata={**rule.metadata, "optimized_params": params},
            confidence_score=rule.confidence_score,
            created_at=rule.created_at
        )

        # Modify rule content based on parameters
        if rule.rule_type == "yara":
            # Update YARA rule condition
            content = rule.content
            if "min_string_matches" in params:
                min_matches = params["min_string_matches"]
                # Replace condition with optimized threshold
                content = content.replace(
                    "any of them",
                    f"{min_matches} of them"
                )
            optimized_rule.content = content

        elif rule.rule_type == "sigma":
            # Update Sigma rule detection logic
            import yaml
            try:
                sigma_dict = yaml.safe_load(rule.content)
                if "match_all" in params and params["match_all"]:
                    # Change condition to require all matches
                    if "detection" in sigma_dict:
                        sigma_dict["detection"]["condition"] = "all of selection"
                optimized_rule.content = yaml.dump(sigma_dict, default_flow_style=False)
            except:
                pass  # Keep original if parsing fails

        elif rule.rule_type == "ml_custom":
            # Update ML rule parameters
            import json
            try:
                ml_dict = json.loads(rule.content)
                if "sequence_threshold" in params:
                    ml_dict["threshold"] = params["sequence_threshold"]
                if "window_seconds" in params:
                    for pattern in ml_dict.get("patterns", []):
                        pattern["window_seconds"] = params["window_seconds"]
                optimized_rule.content = json.dumps(ml_dict, indent=2)
            except:
                pass

        return optimized_rule

    def _unoptimized_result(self, rule: GeneratedRule) -> OptimizationResult:
        """Return unoptimized result when optimization cannot be performed."""
        return OptimizationResult(
            optimized_rule=rule,
            metrics={
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "true_positives": 0,
                "false_positives": 0,
                "true_negatives": 0,
                "false_negatives": 0,
            },
            best_params={},
            confusion_matrix=[[0, 0], [0, 0]],
            historical_performance=[],
            validation_passed=False
        )

    def validate_rule(
        self,
        rule: GeneratedRule,
        validation_data: List[Dict[str, Any]],
        evaluator: Callable[[GeneratedRule, Dict[str, Any], Dict[str, Any]], bool]
    ) -> Dict[str, float]:
        """
        Validate a rule on a held-out validation set.

        Args:
            rule: The rule to validate
            validation_data: Validation events with labels
            evaluator: Evaluation function

        Returns:
            Dictionary of validation metrics
        """
        if not validation_data:
            return {
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0
            }

        y_true = []
        y_pred = []

        params = rule.metadata.get("optimized_params", {})

        for sample in validation_data:
            y_true.append(1 if sample.get("is_malicious", False) else 0)
            matches = evaluator(rule, sample.get("event", {}), params)
            y_pred.append(1 if matches else 0)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        logger.info(
            "Validation completed",
            rule_id=rule.rule_id,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            samples=len(validation_data)
        )

        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        }


def default_evaluator(
    rule: GeneratedRule,
    event: Dict[str, Any],
    params: Dict[str, Any]
) -> bool:
    """
    Default rule evaluator for testing.

    This is a simplified evaluator. In production, you would call the actual
    detection engine (YARA compiler, Sigma parser, etc.)
    """
    # Simple keyword matching for demonstration
    event_str = str(event).lower()

    if rule.rule_type == "yara":
        # Check if event contains strings from YARA rule
        strings_in_rule = []
        for line in rule.content.split('\n'):
            if '$' in line and '=' in line:
                # Extract string value
                parts = line.split('"')
                if len(parts) >= 2:
                    strings_in_rule.append(parts[1].lower())

        min_matches = params.get("min_string_matches", 1)
        matches = sum(1 for s in strings_in_rule if s in event_str)
        return matches >= min_matches

    elif rule.rule_type == "sigma":
        # Check if event contains Sigma detection patterns
        # This is oversimplified - real implementation would use Sigma parser
        match_all = params.get("match_all", False)

        # Extract process names, IPs, etc. from rule
        import yaml
        try:
            sigma_dict = yaml.safe_load(rule.content)
            selection = sigma_dict.get("detection", {}).get("selection", {})

            matches = 0
            total_conditions = 0

            for key, value in selection.items():
                total_conditions += 1
                if isinstance(value, str) and value.lower() in event_str:
                    matches += 1
                elif isinstance(value, list):
                    if any(v.lower() in event_str for v in value):
                        matches += 1

            if match_all:
                return matches == total_conditions
            else:
                return matches > 0
        except:
            return False

    elif rule.rule_type == "ml_custom":
        # Check behavioral sequences
        import json
        try:
            ml_dict = json.loads(rule.content)
            threshold = params.get("sequence_threshold", ml_dict.get("threshold", 0.7))

            # Check if event contains API call sequences
            api_calls = event.get("api_calls", [])
            if not api_calls:
                return False

            for pattern in ml_dict.get("patterns", []):
                sequence = pattern.get("sequence", [])
                confidence = pattern.get("confidence", 0)

                # Check if sequence appears in API calls
                if len(api_calls) >= len(sequence):
                    for i in range(len(api_calls) - len(sequence) + 1):
                        if api_calls[i:i+len(sequence)] == sequence:
                            if confidence >= threshold:
                                return True

            return False
        except:
            return False

    return False
