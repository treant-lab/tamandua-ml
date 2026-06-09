"""
Scheduled drift detection job.

Runs periodic drift checks and generates reports.
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.monitoring import (
    DriftDetector,
    BaselineManager,
    AlertManager,
    DriftAlert,
)
from src.continuous_learning import ContinuousLearningPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)


def email_notification_callback(alert: DriftAlert) -> None:
    """
    Send email notification for drift alerts.

    In production, this would integrate with an email service.
    For now, it just logs the alert.
    """
    logger.warning(
        f"DRIFT ALERT: [{alert.level.value.upper()}] {alert.title}\n"
        f"  Type: {alert.alert_type.value}\n"
        f"  Feature: {alert.feature_name or 'N/A'}\n"
        f"  Metric: {alert.metric_name or 'N/A'}\n"
        f"  Value: {alert.metric_value}\n"
        f"  Threshold: {alert.threshold}\n"
        f"  Message: {alert.message}\n"
    )


def slack_notification_callback(alert: DriftAlert) -> None:
    """
    Send Slack notification for drift alerts.

    In production, this would post to Slack webhook.
    """
    logger.info(f"[SLACK] Would send alert to Slack: {alert.title}")


def trigger_retraining_callback(alert: DriftAlert) -> None:
    """
    Trigger model retraining on critical drift alerts.

    Args:
        alert: Drift alert that may trigger retraining
    """
    if alert.level in ["high", "critical"] and not alert.resolved:
        logger.warning(
            f"RETRAINING TRIGGER: Critical drift detected - {alert.title}"
        )
        # In production, this would trigger the continuous learning pipeline
        # pipeline = ContinuousLearningPipeline()
        # should_retrain, reason = pipeline.should_retrain()
        # if should_retrain:
        #     pipeline.retrain()


def run_drift_check(
    baseline_dir: str,
    report_dir: str,
    model_version: str,
    enable_alerts: bool = True,
    run_all_tests: bool = False,
) -> None:
    """
    Run drift detection check.

    Args:
        baseline_dir: Directory with baseline statistics
        report_dir: Directory to save drift reports
        model_version: Current model version
        enable_alerts: Enable alert notifications
        run_all_tests: Run all statistical tests
    """
    logger.info("Starting drift detection job")

    # Initialize components
    baseline_manager = BaselineManager(baseline_dir=baseline_dir)
    alert_manager = AlertManager(db_path=f"{report_dir}/drift_alerts.db")

    # Add notification callbacks
    if enable_alerts:
        alert_manager.add_notification_callback(email_notification_callback)
        alert_manager.add_notification_callback(slack_notification_callback)
        alert_manager.add_notification_callback(trigger_retraining_callback)

    # Load baselines
    try:
        baseline_manager.load_all()
        logger.info(
            f"Loaded baselines: "
            f"{len(baseline_manager.feature_baselines)} features, "
            f"{len(baseline_manager.model_baselines)} models"
        )
    except Exception as e:
        logger.error(f"Failed to load baselines: {e}")
        return

    # Create drift detector
    drift_detector = DriftDetector(
        baseline_manager=baseline_manager,
        alert_manager=alert_manager,
        model_version=model_version,
        window_size=1000,
        check_interval_seconds=3600,
    )

    # Load recent production samples (in production, this would come from a database)
    # For now, we'll just demonstrate with empty check
    logger.info(
        f"Production samples in buffer: {len(drift_detector.production_samples)}"
    )

    if len(drift_detector.production_samples) < 100:
        logger.warning(
            "Not enough production samples for drift detection "
            f"({len(drift_detector.production_samples)}/100)"
        )
        # In production, we'd load from database here
        logger.info("Skipping drift check - insufficient data")
        return

    # Run drift check
    report = drift_detector.check_drift(run_all_tests=run_all_tests)

    # Save report
    report_path = Path(report_dir) / f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w") as f:
        json.dump(report.to_dict(), f, indent=2)

    logger.info(f"Drift report saved to: {report_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("DRIFT DETECTION REPORT")
    print("=" * 80)
    print(f"Timestamp:       {report.timestamp}")
    print(f"Model Version:   {report.model_version}")
    print(f"Samples:         {report.samples_analyzed}")
    print(f"Period:          {report.period_start} to {report.period_end}")
    print()
    print(f"Drift Detected:  {report.overall_drift_detected}")
    print(f"Features Drifting: {report.features_drifting}")
    print(f"Alerts Generated: {len(report.alerts)}")
    print()

    if report.prediction_drift:
        print(f"Prediction Drift: {report.prediction_drift.severity} "
              f"({report.prediction_drift.metric_type}={report.prediction_drift.value:.4f})")

    if report.confidence_drift:
        print(f"Confidence Drift: {report.confidence_drift.severity} "
              f"({report.confidence_drift.metric_type}={report.confidence_drift.value:.4f})")

    if report.current_accuracy is not None:
        print()
        print("Performance Metrics:")
        print(f"  Accuracy: {report.current_accuracy:.4f} (baseline: {report.baseline_accuracy or 'N/A'})")
        print(f"  FPR:      {report.current_fpr:.4f} (baseline: {report.baseline_fpr or 'N/A'})")
        print(f"  FNR:      {report.current_fnr:.4f} (baseline: {report.baseline_fnr or 'N/A'})")

    print()
    print(f"Recommendation: {report.recommendation}")
    print("=" * 80)

    # Print alerts
    if report.alerts:
        print("\nALERTS:")
        for alert in report.alerts:
            print(f"  [{alert.level.value.upper()}] {alert.title}")
            print(f"    {alert.message}")
        print()

    # Print statistics
    stats = drift_detector.get_statistics()
    print("\nDrift Detector Statistics:")
    print(f"  Total samples processed: {stats['total_samples']}")
    print(f"  Total checks run:        {stats['total_checks']}")
    print(f"  Total drift detected:    {stats['total_drift_detected']}")
    print(f"  Total alerts:            {stats['total_alerts']}")
    print()


def generate_weekly_report(
    alert_manager: AlertManager,
    report_dir: str,
) -> None:
    """
    Generate weekly drift summary report.

    Args:
        alert_manager: Alert manager instance
        report_dir: Directory to save report
    """
    logger.info("Generating weekly drift report")

    # Get alert statistics
    stats = alert_manager.get_alert_statistics(days=7)
    history = alert_manager.get_alert_history(days=7)

    report = {
        "report_type": "weekly_drift_summary",
        "generated_at": datetime.now().isoformat(),
        "period_days": 7,
        "statistics": stats,
        "alerts": [alert.to_dict() for alert in history],
    }

    # Save report
    report_path = Path(report_dir) / f"weekly_report_{datetime.now().strftime('%Y%m%d')}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Weekly report saved to: {report_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("WEEKLY DRIFT SUMMARY")
    print("=" * 80)
    print(f"Period: Last 7 days")
    print(f"Total Alerts: {stats['total_alerts']}")
    print(f"Active Alerts: {stats['active_alerts']}")
    print()
    print("By Level:")
    for level, count in stats['by_level'].items():
        print(f"  {level}: {count}")
    print()
    print("By Type:")
    for alert_type, count in stats['by_type'].items():
        print(f"  {alert_type}: {count}")
    print()
    if stats['top_affected_features']:
        print("Most Affected Features:")
        for feature, count in stats['top_affected_features'].items():
            print(f"  {feature}: {count} alerts")
    print("=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run drift detection check on production model"
    )
    parser.add_argument(
        "--baseline-dir",
        type=str,
        default="baselines",
        help="Directory containing baseline statistics",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="drift_reports",
        help="Directory to save drift reports",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="current",
        help="Model version to check",
    )
    parser.add_argument(
        "--no-alerts",
        action="store_true",
        help="Disable alert notifications",
    )
    parser.add_argument(
        "--all-tests",
        action="store_true",
        help="Run all statistical tests (slower)",
    )
    parser.add_argument(
        "--weekly-report",
        action="store_true",
        help="Generate weekly summary report",
    )
    parser.add_argument(
        "--daemon",
        action="store_true",
        help="Run as daemon (continuous monitoring)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=3600,
        help="Check interval in seconds (daemon mode)",
    )

    args = parser.parse_args()

    if args.weekly_report:
        alert_manager = AlertManager(db_path=f"{args.report_dir}/drift_alerts.db")
        generate_weekly_report(alert_manager, args.report_dir)
        return

    if args.daemon:
        logger.info(f"Starting drift detection daemon (interval: {args.interval}s)")
        while True:
            try:
                run_drift_check(
                    baseline_dir=args.baseline_dir,
                    report_dir=args.report_dir,
                    model_version=args.model_version,
                    enable_alerts=not args.no_alerts,
                    run_all_tests=args.all_tests,
                )
            except Exception as e:
                logger.error(f"Drift check failed: {e}", exc_info=True)

            logger.info(f"Sleeping for {args.interval} seconds...")
            time.sleep(args.interval)
    else:
        run_drift_check(
            baseline_dir=args.baseline_dir,
            report_dir=args.report_dir,
            model_version=args.model_version,
            enable_alerts=not args.no_alerts,
            run_all_tests=args.all_tests,
        )


if __name__ == "__main__":
    main()
