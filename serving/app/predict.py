"""
Readmission risk inference engine.

Loads a serialized sklearn model, enriches live vitals with Silver-layer
historical features, and returns calibrated readmission probabilities.
"""

from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from cdp.common.config import get_settings, resolve_project_path
from cdp.common.exceptions import FeatureStoreUnavailableError, ModelServingError
from cdp.common.features import (
    DEFAULT_FEATURE_FALLBACKS,
    FEATURE_COLUMNS,
    LIVE_VITAL_TO_FEATURE,
)
from processing.feature_store import PandasFeatureStoreClient
from serving.app.schemas import LiveVitals, ReadmissionPredictResponse

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelMetadata:
    """Metadata persisted alongside the trained model artifact."""

    version: str
    feature_columns: list[str]
    default_feature_values: dict[str, float]
    metrics: dict[str, float]


class ReadmissionRiskPredictor:
    """Combines live vitals with historical features and executes model inference."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._model_dir = resolve_project_path(self._settings.serving.model_path)
        self._model_path = self._model_dir / self._settings.serving.model_filename
        self._metadata_path = self._model_dir / self._settings.serving.metadata_filename
        self._feature_store = PandasFeatureStoreClient(self._settings)
        self._model: Pipeline | None = None
        self._metadata: ModelMetadata | None = None

    @property
    def metadata(self) -> ModelMetadata:
        if self._metadata is None:
            raise ModelServingError("Model metadata has not been loaded")
        return self._metadata

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._metadata is not None

    def load_model(self) -> None:
        """Load model artifact and metadata from disk."""
        if not self._model_path.exists():
            raise ModelServingError(
                f"Model artifact not found at {self._model_path}. "
                "Run `python -m mlops.train` to generate the initial model."
            )

        try:
            with self._model_path.open("rb") as handle:
                self._model = pickle.load(handle)
        except (OSError, pickle.UnpicklingError) as exc:
            raise ModelServingError(f"Failed to load model artifact: {exc}") from exc

        if not isinstance(self._model, Pipeline):
            raise ModelServingError("Loaded model artifact is not a sklearn Pipeline")

        self._metadata = self._load_metadata()
        logger.info(
            "Model loaded successfully",
            extra={
                "model_path": str(self._model_path),
                "model_version": self._metadata.version,
                "feature_count": len(self._metadata.feature_columns),
            },
        )

    def _load_metadata(self) -> ModelMetadata:
        if not self._metadata_path.exists():
            logger.warning(
                "Metadata file missing; using configured defaults",
                extra={"metadata_path": str(self._metadata_path)},
            )
            return ModelMetadata(
                version=self._settings.serving.model_version,
                feature_columns=list(FEATURE_COLUMNS),
                default_feature_values=dict(DEFAULT_FEATURE_FALLBACKS),
                metrics={},
            )

        try:
            payload = json.loads(self._metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelServingError(f"Failed to load model metadata: {exc}") from exc

        return ModelMetadata(
            version=str(payload.get("version", self._settings.serving.model_version)),
            feature_columns=list(payload.get("feature_columns", FEATURE_COLUMNS)),
            default_feature_values={
                **DEFAULT_FEATURE_FALLBACKS,
                **{k: float(v) for k, v in payload.get("default_feature_values", {}).items()},
            },
            metrics={k: float(v) for k, v in payload.get("metrics", {}).items()},
        )

    def _fetch_historical_features(self, stay_id: int) -> pd.Series | None:
        try:
            features_df = self._feature_store.get_latest_features(stay_ids=[stay_id])
        except FeatureStoreUnavailableError:
            raise
        except Exception as exc:
            raise FeatureStoreUnavailableError(
                f"Unexpected feature store failure for stay_id={stay_id}: {exc}"
            ) from exc

        if features_df.empty:
            return None

        row = features_df.iloc[0]
        logger.info(
            "Historical features retrieved",
            extra={"stay_id": stay_id, "processing_date": row.get("processing_date")},
        )
        return row

    def _build_feature_vector(
        self,
        subject_id: int,
        hadm_id: int,
        stay_id: int,
        vitals: LiveVitals,
    ) -> tuple[pd.DataFrame, bool]:
        """Merge historical Silver features with live vitals; fallback if absent."""
        historical = None
        used_historical = False

        try:
            historical = self._fetch_historical_features(stay_id)
            used_historical = historical is not None
        except FeatureStoreUnavailableError:
            raise

        feature_values: dict[str, float] = dict(self.metadata.default_feature_values)

        if historical is not None:
            if int(historical["subject_id"]) != subject_id:
                raise ModelServingError(
                    f"subject_id mismatch for stay_id={stay_id}: "
                    f"expected {subject_id}, found {historical['subject_id']}"
                )
            if int(historical["hadm_id"]) != hadm_id:
                raise ModelServingError(
                    f"hadm_id mismatch for stay_id={stay_id}: "
                    f"expected {hadm_id}, found {historical['hadm_id']}"
                )

            for column in self.metadata.feature_columns:
                if column in historical and pd.notna(historical[column]):
                    feature_values[column] = float(historical[column])

        for vital_key, feature_col in LIVE_VITAL_TO_FEATURE.items():
            vital_value = getattr(vitals, vital_key)
            if vital_value is not None:
                feature_values[feature_col] = float(vital_value)
                if not used_historical:
                    prefix = feature_col.split("_")[0]
                    feature_values[f"{prefix}_ma_4h"] = float(vital_value)
                    feature_values[f"{prefix}_volatility"] = 0.0

        if not used_historical:
            logger.warning(
                "No historical features found; using live vitals with default fallbacks",
                extra={"stay_id": stay_id, "subject_id": subject_id},
            )

        ordered = {
            column: feature_values.get(column, 0.0) for column in self.metadata.feature_columns
        }
        frame = pd.DataFrame([ordered])
        return frame, used_historical

    def predict(
        self,
        subject_id: int,
        hadm_id: int,
        stay_id: int,
        vitals: LiveVitals,
    ) -> ReadmissionPredictResponse:
        """Execute readmission risk inference for a patient stay."""
        if self._model is None:
            raise ModelServingError("Model has not been loaded")

        features, used_historical = self._build_feature_vector(
            subject_id=subject_id,
            hadm_id=hadm_id,
            stay_id=stay_id,
            vitals=vitals,
        )

        try:
            probability = float(self._model.predict_proba(features)[0][1])
        except Exception as exc:
            raise ModelServingError(f"Model inference failed: {exc}") from exc

        threshold = self._settings.serving.high_risk_threshold
        response = ReadmissionPredictResponse(
            stay_id=stay_id,
            readmission_probability=round(probability, 4),
            high_risk_flag=probability >= threshold,
            model_version=self.metadata.version,
            timestamp=pd.Timestamp.utcnow().to_pydatetime(),
            used_historical_features=used_historical,
        )

        logger.info(
            "Readmission prediction completed",
            extra={
                "stay_id": stay_id,
                "subject_id": subject_id,
                "readmission_probability": response.readmission_probability,
                "high_risk_flag": response.high_risk_flag,
                "used_historical_features": used_historical,
            },
        )
        return response

    def get_model_info(self) -> dict[str, Any]:
        """Return model metadata for health and diagnostics endpoints."""
        if not self.is_loaded:
            return {"loaded": False}
        return {
            "loaded": True,
            "version": self.metadata.version,
            "metrics": self.metadata.metrics,
            "feature_columns": self.metadata.feature_columns,
        }
