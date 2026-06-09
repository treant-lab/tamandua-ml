#!/usr/bin/env python3
"""
CLI script for running the ML training pipeline.

Usage:
    python scripts/run_training_pipeline.py \
        --dataset-version v1.0.0 \
        --experiment malware-smell-v2 \
        --min-tpr 0.70 \
        --ab-split 10

Options:
    --dataset-version   Dataset version to train on (required)
    --experiment        MLflow experiment name (required)
    --min-tpr           Minimum TPR threshold for deployment (default: 0.70)
    --ab-split          A/B test traffic split percentage (default: 10)
    --skip-ab           Skip A/B deployment
    --dry-run           Show what would be done without executing
    --verbose           Enable verbose output
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def setup_logging(verbose: bool) -> None:
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
    )


def run_pipeline(args: argparse.Namespace) -> int:
    """Run the training pipeline."""
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("ML Training Pipeline")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("[DRY RUN] Would execute with:")
        logger.info(f"  Dataset version: {args.dataset_version}")
        logger.info(f"  Experiment name: {args.experiment}")
        logger.info(f"  Min TPR: {args.min_tpr}")
        logger.info(f"  A/B split: {args.ab_split}%")
        logger.info(f"  Skip A/B: {args.skip_ab}")
        return 0

    try:
        # Try to import pipeline components
        from pipeline.training_orchestrator import (
            TrainingOrchestrator,
            PipelineResult,
        )

        # Initialize components (they handle missing dependencies gracefully)
        dvc_manager = None
        label_manager = None
        mlflow_trainer = None
        trojai_benchmark = None
        ab_deployer = None
        model_registry = None

        try:
            from data.dvc_manager import DVCManager
            dvc_manager = DVCManager()
            logger.info("DVC manager initialized")
        except ImportError:
            logger.warning("DVC manager not available")

        try:
            from data.label_manager import LabelManager
            label_manager = LabelManager(db_path=":memory:")
            logger.info("Label manager initialized")
        except ImportError:
            logger.warning("Label manager not available")

        try:
            from training.mlflow_trainer import MLflowTrainer, TrainingConfig
            config = TrainingConfig(
                epochs=100,
                experiment_name=args.experiment,
            )
            # Note: In real usage, would provide encoder and data_path
            mlflow_trainer = None  # Cannot create without encoder
            logger.info("MLflow trainer config ready (needs encoder)")
        except ImportError:
            logger.warning("MLflow trainer not available")

        try:
            from validation.trojai_benchmark import TrojAIBenchmark
            trojai_benchmark = TrojAIBenchmark(
                benchmark_data_path="data/trojai/round1",
            )
            logger.info("TrojAI benchmark initialized")
        except ImportError:
            logger.warning("TrojAI benchmark not available")

        try:
            from deployment.ab_deployer import ABDeployer
            from unittest.mock import MagicMock
            mock_registry = MagicMock()
            ab_deployer = ABDeployer(
                model_registry=mock_registry,
                metrics_db_path="ab_metrics.db",
            )
            logger.info("A/B deployer initialized")
        except ImportError:
            logger.warning("A/B deployer not available")

        try:
            from models.model_registry import ModelRegistry
            model_registry = ModelRegistry(base_path="models/")
            logger.info("Model registry initialized")
        except ImportError:
            logger.warning("Model registry not available")

        # Create orchestrator
        orchestrator = TrainingOrchestrator(
            dvc_manager=dvc_manager,
            label_manager=label_manager,
            mlflow_trainer=mlflow_trainer,
            trojai_benchmark=trojai_benchmark,
            ab_deployer=ab_deployer,
            model_registry=model_registry,
            min_tpr_threshold=args.min_tpr,
        )

        logger.info("")
        logger.info("Running pipeline...")
        logger.info("")

        # Run the pipeline
        result = orchestrator.run_full_pipeline(
            dataset_version=args.dataset_version,
            experiment_name=args.experiment,
            ab_split=args.ab_split,
            skip_ab_deploy=args.skip_ab,
        )

        # Print results
        logger.info("")
        logger.info("=" * 60)
        logger.info("Pipeline Results")
        logger.info("=" * 60)
        logger.info(f"Success:           {result.success}")
        logger.info(f"Run ID:            {result.run_id}")
        logger.info(f"Dataset version:   {result.dataset_version}")
        logger.info(f"Experiment:        {result.experiment_name}")
        logger.info(f"Benchmark TPR:     {result.benchmark_tpr:.3f}")
        logger.info(f"Benchmark passed:  {result.benchmark_passed}")
        logger.info(f"Model registered:  {result.model_registered}")
        if result.registered_version:
            logger.info(f"Registered ver:    {result.registered_version}")
        logger.info(f"A/B deployed:      {result.ab_test_deployed}")
        if result.deployment_id:
            logger.info(f"Deployment ID:     {result.deployment_id}")
        logger.info(f"Duration:          {result.duration_seconds:.2f}s")

        if result.error_message:
            logger.error(f"Error:             {result.error_message}")

        return 0 if result.success else 1

    except ImportError as e:
        logger.error(f"Import error: {e}")
        logger.error("Make sure all dependencies are installed")
        return 1

    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run the ML training pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--dataset-version",
        type=str,
        required=True,
        help="Dataset version to train on (e.g., v1.0.0)",
    )

    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        help="MLflow experiment name",
    )

    parser.add_argument(
        "--min-tpr",
        type=float,
        default=0.70,
        help="Minimum TPR threshold for deployment (default: 0.70)",
    )

    parser.add_argument(
        "--ab-split",
        type=int,
        default=10,
        help="A/B test traffic split percentage (default: 10)",
    )

    parser.add_argument(
        "--skip-ab",
        action="store_true",
        help="Skip A/B deployment",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without executing",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    setup_logging(args.verbose)

    return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
