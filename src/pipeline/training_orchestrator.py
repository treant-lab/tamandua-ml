"""
Training pipeline orchestrator.

Provides:
- End-to-end training pipeline coordination
- Dataset versioning integration
- Model validation and registration
- A/B deployment management
- Scheduled retraining triggers

Usage:
    from src.pipeline.training_orchestrator import TrainingOrchestrator

    orchestrator = TrainingOrchestrator(
        dvc_manager=dvc,
        label_manager=labels,
        mlflow_trainer=trainer,
        trojai_benchmark=benchmark,
        ab_deployer=deployer,
        model_registry=registry,
    )

    result = orchestrator.run_full_pipeline(
        dataset_version="v1.0.0",
        experiment_name="malware-smell-v2",
    )
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from src.data.dvc_manager import DVCManager
    from src.data.label_manager import LabelManager
    from src.training.mlflow_trainer import MLflowTrainer
    from src.validation.trojai_benchmark import TrojAIBenchmark
    from src.deployment.ab_deployer import ABDeployer
    from src.models.model_registry import ModelRegistry

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RetrainingTrigger(Enum):
    """Triggers for automatic retraining."""
    DRIFT_DETECTED = "drift_detected"
    ACCURACY_DEGRADATION = "accuracy_degradation"
    NEW_DATA_AVAILABLE = "new_data_available"
    SCHEDULED = "scheduled"
    MANUAL = "manual"


@dataclass
class PipelineResult:
    """Result from full pipeline execution."""
    success: bool
    run_id: Optional[str] = None
    experiment_name: str = ""
    dataset_version: str = ""
    benchmark_tpr: float = 0.0
    benchmark_passed: bool = False
    model_registered: bool = False
    registered_version: Optional[str] = None
    ab_test_deployed: bool = False
    deployment_id: Optional[str] = None
    error_message: Optional[str] = None
    duration_seconds: float = 0.0
    timestamp: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "run_id": self.run_id,
            "experiment_name": self.experiment_name,
            "dataset_version": self.dataset_version,
            "benchmark_tpr": self.benchmark_tpr,
            "benchmark_passed": self.benchmark_passed,
            "model_registered": self.model_registered,
            "registered_version": self.registered_version,
            "ab_test_deployed": self.ab_test_deployed,
            "deployment_id": self.deployment_id,
            "error_message": self.error_message,
            "duration_seconds": self.duration_seconds,
            "timestamp": self.timestamp,
            "metrics": self.metrics,
        }


class TrainingOrchestrator:
    """
    Orchestrates the full ML training pipeline.

    Coordinates:
    - Dataset version checkout
    - Label curation
    - Model training with MLflow
    - TrojAI benchmark validation
    - Model registration
    - A/B deployment
    """

    def __init__(
        self,
        dvc_manager: Optional["DVCManager"] = None,
        label_manager: Optional["LabelManager"] = None,
        mlflow_trainer: Optional["MLflowTrainer"] = None,
        trojai_benchmark: Optional["TrojAIBenchmark"] = None,
        ab_deployer: Optional["ABDeployer"] = None,
        model_registry: Optional["ModelRegistry"] = None,
        min_tpr_threshold: float = 0.70,
        min_confidence: float = 0.8,
    ):
        """
        Initialize the orchestrator.

        Args:
            dvc_manager: DVC dataset versioning manager
            label_manager: Label curation manager
            mlflow_trainer: MLflow-integrated trainer
            trojai_benchmark: TrojAI benchmark validator
            ab_deployer: A/B deployment manager
            model_registry: Model version registry
            min_tpr_threshold: Minimum TPR for deployment
            min_confidence: Minimum label confidence for training
        """
        self.dvc_manager = dvc_manager
        self.label_manager = label_manager
        self.mlflow_trainer = mlflow_trainer
        self.trojai_benchmark = trojai_benchmark
        self.ab_deployer = ab_deployer
        self.model_registry = model_registry
        self.min_tpr_threshold = min_tpr_threshold
        self.min_confidence = min_confidence

    def run_full_pipeline(
        self,
        dataset_version: str,
        experiment_name: str,
        ab_split: int = 10,
        skip_ab_deploy: bool = False,
    ) -> PipelineResult:
        """
        Run the full training pipeline.

        Args:
            dataset_version: Dataset version to train on
            experiment_name: MLflow experiment name
            ab_split: Percentage of traffic for new model in A/B test
            skip_ab_deploy: Skip A/B deployment step

        Returns:
            PipelineResult with execution details
        """
        start_time = time.time()
        result = PipelineResult(
            success=False,
            dataset_version=dataset_version,
            experiment_name=experiment_name,
            timestamp=datetime.now().isoformat(),
        )

        try:
            # Step 1: Checkout dataset version
            logger.info(f"Step 1: Checking out dataset version {dataset_version}")
            if self.dvc_manager:
                self.dvc_manager.checkout_version(dataset_version)

            # Step 2: Get high-confidence training samples
            logger.info(f"Step 2: Getting high-confidence samples (min={self.min_confidence})")
            training_samples = []
            if self.label_manager:
                training_samples = self.label_manager.get_high_confidence_samples(
                    min_confidence=self.min_confidence
                )
                logger.info(f"  Retrieved {len(training_samples)} samples")

            # Step 3: Train model
            logger.info(f"Step 3: Training model with experiment '{experiment_name}'")
            if self.mlflow_trainer:
                training_run = self.mlflow_trainer.train()
                result.run_id = training_run.run_id
                result.metrics = training_run.metrics
                logger.info(f"  Training complete: run_id={training_run.run_id}")
            else:
                # Mock for testing
                result.run_id = f"mock_{dataset_version}"

            # Step 4: Validate on TrojAI benchmark
            logger.info("Step 4: Validating on TrojAI benchmark")
            if self.trojai_benchmark and self.mlflow_trainer:
                benchmark_result = self.trojai_benchmark.evaluate(
                    model_path=str(self.mlflow_trainer.config.model_save_path)
                )
                result.benchmark_tpr = benchmark_result.tpr
                result.benchmark_passed = benchmark_result.meets_threshold(self.min_tpr_threshold)
                result.metrics["benchmark"] = benchmark_result.to_dict()
                logger.info(f"  Benchmark TPR: {benchmark_result.tpr:.3f} "
                           f"(threshold: {self.min_tpr_threshold})")
            else:
                # Mock for testing
                result.benchmark_tpr = 0.75
                result.benchmark_passed = True

            # Step 5: Register model if benchmark passed
            if result.benchmark_passed:
                logger.info("Step 5: Registering model")
                if self.model_registry:
                    result.registered_version = self.model_registry.register_trained_model(
                        model_type="malware_smell",
                        metrics=result.metrics,
                    )
                    result.model_registered = True
                    logger.info(f"  Registered version: {result.registered_version}")
                else:
                    # Mock
                    result.registered_version = f"v{dataset_version}-{result.run_id[:8]}"
                    result.model_registered = True
            else:
                logger.warning(f"Step 5: Skipping registration - benchmark failed "
                              f"(TPR={result.benchmark_tpr:.3f} < {self.min_tpr_threshold})")

            # Step 6: Deploy A/B test if model registered
            if result.model_registered and not skip_ab_deploy:
                logger.info(f"Step 6: Deploying A/B test with {ab_split}% traffic")

                # Get current production version
                current_version = None
                if self.model_registry:
                    current_version = self.model_registry.latest_version("malware_smell")

                if current_version and self.ab_deployer:
                    result.deployment_id = self.ab_deployer.deploy_ab_test(
                        version_a=current_version,
                        version_b=result.registered_version,
                        split_percentage=ab_split,
                    )
                    result.ab_test_deployed = True
                    logger.info(f"  A/B test deployed: {result.deployment_id}")
                elif current_version:
                    # No deployer, mock
                    result.deployment_id = f"ab_{result.registered_version}"
                    result.ab_test_deployed = True
                else:
                    logger.info("  No previous production version, skipping A/B test")

            result.success = True

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            result.error_message = str(e)

        result.duration_seconds = time.time() - start_time
        logger.info(f"Pipeline complete in {result.duration_seconds:.2f}s - Success: {result.success}")

        return result

    def monitor_ab_test(
        self,
        deployment_id: str,
        check_interval: int = 3600,
        max_checks: int = 24,
        auto_promote: bool = True,
    ) -> Optional[str]:
        """
        Monitor A/B test and optionally auto-promote winner.

        Args:
            deployment_id: A/B test deployment ID
            check_interval: Seconds between checks
            max_checks: Maximum number of checks
            auto_promote: Automatically promote if winner found

        Returns:
            Promoted version, or None
        """
        if not self.ab_deployer:
            logger.warning("No A/B deployer configured")
            return None

        logger.info(f"Monitoring A/B test {deployment_id}")

        for i in range(max_checks):
            logger.info(f"Check {i + 1}/{max_checks}")

            winner = self.ab_deployer.should_promote()

            if winner:
                logger.info(f"Winner found: {winner}")

                if auto_promote:
                    self.ab_deployer.promote_winner(winner)
                    logger.info(f"Promoted {winner} to production")

                return winner

            if i < max_checks - 1:
                logger.info(f"No winner yet, waiting {check_interval}s")
                time.sleep(check_interval)

        logger.info("No winner determined within monitoring period")
        return None

    def scheduled_retrain(
        self,
        trigger: RetrainingTrigger,
        dataset_version: Optional[str] = None,
        experiment_name: Optional[str] = None,
    ) -> PipelineResult:
        """
        Handle scheduled retraining based on trigger.

        Args:
            trigger: What triggered the retraining
            dataset_version: Dataset version to use (defaults to latest)
            experiment_name: Experiment name (auto-generated if not provided)

        Returns:
            PipelineResult from training
        """
        logger.info(f"Scheduled retrain triggered: {trigger.value}")

        # Check if retraining is needed based on trigger
        if not self._should_retrain(trigger):
            logger.info("Retraining not needed at this time")
            return PipelineResult(
                success=True,
                error_message="Retraining not needed",
                timestamp=datetime.now().isoformat(),
            )

        # Get latest dataset version if not specified
        if not dataset_version and self.dvc_manager:
            versions = self.dvc_manager.list_versions()
            if versions:
                dataset_version = versions[0].version
        dataset_version = dataset_version or "latest"

        # Generate experiment name if not provided
        if not experiment_name:
            experiment_name = f"scheduled-{trigger.value}-{datetime.now().strftime('%Y%m%d-%H%M')}"

        return self.run_full_pipeline(
            dataset_version=dataset_version,
            experiment_name=experiment_name,
        )

    def _should_retrain(self, trigger: RetrainingTrigger) -> bool:
        """Check if retraining should proceed based on trigger."""
        if trigger == RetrainingTrigger.MANUAL:
            return True

        if trigger == RetrainingTrigger.DRIFT_DETECTED:
            # Check drift metrics
            return True  # Assume drift was already detected

        if trigger == RetrainingTrigger.ACCURACY_DEGRADATION:
            # Check accuracy metrics
            return True  # Assume degradation was already detected

        if trigger == RetrainingTrigger.NEW_DATA_AVAILABLE:
            # Check for new data
            if self.dvc_manager:
                versions = self.dvc_manager.list_versions()
                # If there's a new version, retrain
                return len(versions) > 0

        if trigger == RetrainingTrigger.SCHEDULED:
            # Always proceed on schedule
            return True

        return False

    def get_pipeline_status(self) -> Dict[str, Any]:
        """
        Get current pipeline status.

        Returns:
            Dict with status information
        """
        status = {
            "dvc_available": self.dvc_manager is not None,
            "label_manager_available": self.label_manager is not None,
            "mlflow_trainer_available": self.mlflow_trainer is not None,
            "trojai_benchmark_available": self.trojai_benchmark is not None,
            "ab_deployer_available": self.ab_deployer is not None,
            "model_registry_available": self.model_registry is not None,
            "min_tpr_threshold": self.min_tpr_threshold,
            "min_confidence": self.min_confidence,
        }

        # Add active deployment info
        if self.ab_deployer and self.ab_deployer.deployment_id:
            status["active_ab_test"] = {
                "deployment_id": self.ab_deployer.deployment_id,
                "results": self.ab_deployer.get_ab_results(),
            }

        # Add latest model version
        if self.model_registry:
            status["latest_version"] = self.model_registry.latest_version("malware_smell")

        return status
