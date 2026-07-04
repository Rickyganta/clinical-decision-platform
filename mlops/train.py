"""
Automated readmission risk model training pipeline.

Pulls historical features from the Silver layer, trains a Logistic Regression
classifier, validates against configurable metric thresholds, and persists the
active model artifact for the serving API.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cdp.common.config import Settings, get_settings, resolve_project_path
from cdp.common.exceptions import ProcessingError
from cdp.common.features import DEFAULT_FEATURE_FALLBACKS, FEATURE_COLUMNS
from cdp.common.logging import configure_logging
from processing.feature_store import PandasFeatureStoreClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Structured output from a successful training run."""

    model_path: str
    metadata_path: str
    baseline_path: str
    row_count: int
    auroc: float
    f1: float
    model_version: str


class ReadmissionModelTrainer:
    """End-to-end training workflow for the readmission risk classifier."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._feature_store = PandasFeatureStoreClient(self._settings)
        self._target_column = self._settings.mlops.training.target_column
        self._model_dir = resolve_project_path(self._settings.serving.model_path)

    def _prepare_training_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        if raw.empty:
            raise ProcessingError("Feature store returned an empty training dataset")

        latest = raw.sort_values(
            by=["processing_date", "feature_as_of"],
            ascending=[False, False],
        ).drop_duplicates(subset=["subject_id", "hadm_id", "stay_id"], keep="first")

        missing_features = [col for col in FEATURE_COLUMNS if col not in latest.columns]
        if missing_features:
            raise ProcessingError(f"Training dataset missing feature columns: {missing_features}")

        if self._target_column not in latest.columns:
            raise ProcessingError(f"Training dataset missing target column: {self._target_column}")

        frame = latest.dropna(subset=[self._target_column]).copy()
        if frame.empty:
            raise ProcessingError("No labeled rows available for training")

        for column in FEATURE_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = frame[column].fillna(DEFAULT_FEATURE_FALLBACKS[column])

        frame[self._target_column] = frame[self._target_column].astype(int)
        return frame

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=self._settings.mlops.training.random_state,
                    ),
                ),
            ]
        )

    def _evaluate_model(
        self,
        model: Pipeline,
        x_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> tuple[float, float]:
        probabilities = model.predict_proba(x_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        auroc = float(roc_auc_score(y_test, probabilities))
        f1 = float(f1_score(y_test, predictions, zero_division=0))
        return auroc, f1

    def _persist_artifacts(
        self,
        model: Pipeline,
        train_frame: pd.DataFrame,
        auroc: float,
        f1: float,
    ) -> TrainingResult:
        self._model_dir.mkdir(parents=True, exist_ok=True)

        model_path = self._model_dir / self._settings.serving.model_filename
        metadata_path = self._model_dir / self._settings.serving.metadata_filename
        baseline_path = self._model_dir / self._settings.mlops.training.baseline_filename

        version = self._settings.serving.model_version
        default_values = {column: float(train_frame[column].mean()) for column in FEATURE_COLUMNS}

        metadata = {
            "version": version,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "feature_columns": FEATURE_COLUMNS,
            "default_feature_values": default_values,
            "metrics": {"auroc": auroc, "f1": f1},
            "target_column": self._target_column,
            "training_rows": len(train_frame),
        }

        with model_path.open("wb") as handle:
            pickle.dump(model, handle)

        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        baseline_sample = train_frame[FEATURE_COLUMNS].sample(
            n=min(len(train_frame), 500),
            random_state=self._settings.mlops.training.random_state,
        )
        baseline_sample.to_parquet(baseline_path, index=False)

        logger.info(
            "Training artifacts persisted",
            extra={
                "model_path": str(model_path),
                "metadata_path": str(metadata_path),
                "baseline_path": str(baseline_path),
                "auroc": auroc,
                "f1": f1,
            },
        )

        return TrainingResult(
            model_path=str(model_path),
            metadata_path=str(metadata_path),
            baseline_path=str(baseline_path),
            row_count=len(train_frame),
            auroc=auroc,
            f1=f1,
            model_version=version,
        )

    def run(self) -> TrainingResult:
        """Execute the full training pipeline."""
        logger.info("Starting readmission model training")

        raw = self._feature_store.load_training_dataset()
        train_frame = self._prepare_training_frame(raw)

        if train_frame[self._target_column].nunique() < 2:
            raise ProcessingError(
                "Training dataset must contain both positive and negative readmission labels"
            )

        x_matrix = train_frame[FEATURE_COLUMNS]
        y_vector = train_frame[self._target_column]

        x_train, x_test, y_train, y_test = train_test_split(
            x_matrix,
            y_vector,
            test_size=self._settings.mlops.training.test_size,
            random_state=self._settings.mlops.training.random_state,
            stratify=y_vector,
        )

        model = self._build_pipeline()
        model.fit(x_train, y_train)

        auroc, f1 = self._evaluate_model(model, x_test, y_test)
        print(f"Validation AUROC: {auroc:.4f}")
        print(f"Validation F1:    {f1:.4f}")

        min_auroc = self._settings.mlops.training.min_auroc
        min_f1 = self._settings.mlops.training.min_f1
        if auroc < min_auroc or f1 < min_f1:
            raise ProcessingError(
                f"Model failed quality gate: AUROC={auroc:.4f} (min {min_auroc}), "
                f"F1={f1:.4f} (min {min_f1})"
            )

        result = self._persist_artifacts(model, train_frame, auroc, f1)
        print(f"Model saved to {result.model_path}")
        return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train readmission risk model")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.app.log_level)
    parse_args(argv)

    try:
        result = ReadmissionModelTrainer(settings).run()
        print(json.dumps(asdict(result), indent=2))
        return 0
    except ProcessingError as exc:
        logger.error("Training pipeline failed", extra={"error": str(exc)})
        print(f"TRAINING FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
