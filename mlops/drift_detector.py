"""
Statistical drift detection for readmission risk features.

Compares the current Silver-layer feature distribution against the baseline
training profile using two-sample Kolmogorov-Smirnov tests. Emits structured
warnings and an Airflow retraining trigger payload when drift is detected.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import pandas as pd
from scipy.stats import ks_2samp

from cdp.common.config import Settings, get_settings, resolve_project_path
from cdp.common.exceptions import ProcessingError
from cdp.common.features import DRIFT_MONITOR_COLUMNS
from cdp.common.logging import configure_logging
from processing.feature_store import PandasFeatureStoreClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DriftTestResult:
    """Outcome of a KS drift test for a single feature column."""

    column: str
    statistic: float
    p_value: float
    drift_detected: bool


@dataclass(frozen=True)
class DriftReport:
    """Aggregate drift analysis report."""

    evaluated_at: str
    alpha: float
    drift_detected: bool
    tests: list[DriftTestResult]
    retrain_trigger_payload: dict[str, str | bool | list[str]]


class DriftDetector:
    """Executes KS-test drift analysis against the training baseline profile."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._feature_store = PandasFeatureStoreClient(self._settings)
        self._alpha = self._settings.mlops.drift.ks_alpha
        self._baseline_path = resolve_project_path(self._settings.serving.model_path) / (
            self._settings.mlops.drift.baseline_filename
        )

    def _load_baseline(self) -> pd.DataFrame:
        if not self._baseline_path.exists():
            raise ProcessingError(
                f"Baseline profile not found at {self._baseline_path}. "
                "Run `python -m mlops.train` first."
            )
        baseline = pd.read_parquet(self._baseline_path)
        missing = [col for col in DRIFT_MONITOR_COLUMNS if col not in baseline.columns]
        if missing:
            raise ProcessingError(f"Baseline profile missing columns: {missing}")
        return baseline

    def _load_current_snapshot(self) -> pd.DataFrame:
        raw = self._feature_store.load_training_dataset()
        if raw.empty:
            raise ProcessingError("No current Silver features available for drift analysis")

        current = raw.sort_values(
            by=["processing_date", "feature_as_of"],
            ascending=[False, False],
        ).drop_duplicates(subset=["subject_id", "hadm_id", "stay_id"], keep="first")

        missing = [col for col in DRIFT_MONITOR_COLUMNS if col not in current.columns]
        if missing:
            raise ProcessingError(f"Current feature snapshot missing columns: {missing}")
        return current

    def _run_ks_tests(
        self,
        baseline: pd.DataFrame,
        current: pd.DataFrame,
    ) -> list[DriftTestResult]:
        results: list[DriftTestResult] = []

        print("\n=== Kolmogorov-Smirnov Drift Analysis ===")
        print(f"Significance level (alpha): {self._alpha}")
        print(f"Baseline rows: {len(baseline)} | Current rows: {len(current)}\n")

        for column in DRIFT_MONITOR_COLUMNS:
            baseline_values = baseline[column].dropna().astype(float)
            current_values = current[column].dropna().astype(float)

            if len(baseline_values) < 2 or len(current_values) < 2:
                print(f"[SKIP] {column}: insufficient samples for KS test")
                continue

            statistic, p_value = ks_2samp(baseline_values, current_values)
            drift_detected = p_value < self._alpha

            print(
                f"[{'DRIFT' if drift_detected else 'OK   '}] {column}: "
                f"KS statistic={statistic:.4f}, p-value={p_value:.6f}"
            )

            results.append(
                DriftTestResult(
                    column=column,
                    statistic=round(float(statistic), 6),
                    p_value=round(float(p_value), 6),
                    drift_detected=drift_detected,
                )
            )

        return results

    def _build_retrain_payload(
        self, drifted_columns: list[str]
    ) -> dict[str, str | bool | list[str]]:
        return {
            "event": "drift_detected",
            "dag_id": self._settings.airflow.dag_id,
            "action": "trigger_manual_retrain",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "drifted_columns": drifted_columns,
            "recommended_command": "python -m mlops.train",
            "airflow_ui_hint": (
                f"Trigger DAG '{self._settings.airflow.dag_id}' manually in Airflow UI "
                "after reviewing drift report"
            ),
        }

    def _emit_retrain_trigger(self, payload: dict[str, str | bool | list[str]]) -> None:
        webhook_url = self._settings.mlops.drift.retrain_webhook_url.strip()
        serialized = json.dumps(payload, indent=2)

        print("\n=== Retrain Trigger Payload ===")
        print(serialized)

        if not webhook_url:
            logger.warning(
                "Drift detected; no webhook configured. Printed retrain payload to stdout.",
                extra={"drifted_columns": payload.get("drifted_columns")},
            )
            return

        request = urllib.request.Request(
            webhook_url,
            data=serialized.encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                logger.info(
                    "Retrain webhook delivered",
                    extra={"status_code": response.status, "webhook_url": webhook_url},
                )
        except urllib.error.URLError as exc:
            logger.error(
                "Retrain webhook delivery failed",
                extra={"error": str(exc), "webhook_url": webhook_url},
            )

    def run(self) -> DriftReport:
        """Execute drift detection and optionally trigger retraining."""
        baseline = self._load_baseline()
        current = self._load_current_snapshot()
        tests = self._run_ks_tests(baseline, current)

        drifted_columns = [result.column for result in tests if result.drift_detected]
        drift_detected = len(drifted_columns) > 0

        payload = self._build_retrain_payload(drifted_columns)
        report = DriftReport(
            evaluated_at=datetime.now(timezone.utc).isoformat(),
            alpha=self._alpha,
            drift_detected=drift_detected,
            tests=tests,
            retrain_trigger_payload=payload if drift_detected else {},
        )

        if drift_detected:
            logger.warning(
                "Statistically significant feature drift detected",
                extra={"drifted_columns": drifted_columns, "alpha": self._alpha},
            )
            self._emit_retrain_trigger(payload)
        else:
            print("\nNo statistically significant drift detected.")
            logger.info("Drift analysis complete — no significant shift detected")

        return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KS-test feature drift analysis")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.app.log_level)
    parse_args(argv)

    try:
        report = DriftDetector(settings).run()
        print("\n=== Drift Report Summary ===")
        print(json.dumps(asdict(report), indent=2))
        return 1 if report.drift_detected else 0
    except ProcessingError as exc:
        logger.error("Drift detection failed", extra={"error": str(exc)})
        print(f"DRIFT ANALYSIS FAILED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
