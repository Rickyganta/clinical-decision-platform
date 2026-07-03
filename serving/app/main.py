"""
Production FastAPI application for clinical readmission risk evaluation.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from minio import Minio
from minio.error import S3Error

from cdp.common.config import Settings, get_settings
from cdp.common.exceptions import FeatureStoreUnavailableError, ModelServingError
from cdp.common.logging import configure_logging
from processing.feature_store import PandasFeatureStoreClient
from serving.app.predict import ReadmissionRiskPredictor
from serving.app.schemas import (
    HealthComponentStatus,
    HealthResponse,
    ReadmissionPredictRequest,
    ReadmissionPredictResponse,
)

logger = logging.getLogger(__name__)

_predictor: ReadmissionRiskPredictor | None = None
_settings: Settings | None = None


def get_predictor() -> ReadmissionRiskPredictor:
    if _predictor is None:
        raise RuntimeError("Predictor has not been initialized")
    return _predictor


def get_app_settings() -> Settings:
    if _settings is None:
        raise RuntimeError("Settings have not been initialized")
    return _settings


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global _predictor, _settings

    _settings = get_settings()
    configure_logging(_settings.app.log_level)

    _predictor = ReadmissionRiskPredictor(_settings)
    try:
        _predictor.load_model()
    except ModelServingError as exc:
        logger.error(
            "Model failed to load at startup; /health will report degraded status",
            extra={"error": str(exc)},
        )

    logger.info(
        "Serving application started",
        extra={
            "environment": _settings.app.environment,
            "model_path": _settings.serving.model_path,
        },
    )
    yield
    logger.info("Serving application shutting down")


app = FastAPI(
    title="Clinical Decision Platform — Readmission Risk API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(FeatureStoreUnavailableError)
async def feature_store_unavailable_handler(
    _request: Request,
    exc: FeatureStoreUnavailableError,
) -> JSONResponse:
    logger.error("Feature store unavailable", extra={"error": str(exc)})
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Feature store temporarily unavailable", "error": str(exc)},
    )


@app.exception_handler(ModelServingError)
async def model_serving_error_handler(
    _request: Request,
    exc: ModelServingError,
) -> JSONResponse:
    logger.error("Model serving error", extra={"error": str(exc)})
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "Model serving error", "error": str(exc)},
    )


def _check_minio_connectivity(settings: Settings) -> HealthComponentStatus:
    minio_cfg = settings.minio
    client = Minio(
        endpoint=minio_cfg.endpoint,
        access_key=minio_cfg.access_key,
        secret_key=minio_cfg.secret_key,
        secure=minio_cfg.secure,
    )
    try:
        bucket = minio_cfg.buckets.raw_vitals
        if client.bucket_exists(bucket):
            return HealthComponentStatus(status="ok", detail=f"bucket={bucket}")
        return HealthComponentStatus(status="degraded", detail=f"bucket missing: {bucket}")
    except S3Error as exc:
        logger.exception("MinIO health check failed", extra={"error": str(exc)})
        return HealthComponentStatus(status="error", detail=str(exc))


def _check_feature_store_connectivity(settings: Settings) -> HealthComponentStatus:
    try:
        reader = PandasFeatureStoreClient(settings)
        object_count = reader.count_silver_objects()
        if object_count > 0:
            return HealthComponentStatus(status="ok", detail=f"objects={object_count}")
        return HealthComponentStatus(status="degraded", detail="no silver feature files found")
    except FeatureStoreUnavailableError as exc:
        logger.exception("Feature store health check failed", extra={"error": str(exc)})
        return HealthComponentStatus(status="error", detail=str(exc))


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return application, model, MinIO, and feature store health status."""
    settings = get_app_settings()
    predictor = get_predictor()

    minio_status = _check_minio_connectivity(settings)
    feature_store_status = _check_feature_store_connectivity(settings)

    model_loaded = predictor.is_loaded
    model_version = predictor.metadata.version if model_loaded else settings.serving.model_version

    components_ok = (
        minio_status.status == "ok"
        and feature_store_status.status in {"ok", "degraded"}
        and model_loaded
    )
    overall_status = "ok" if components_ok else "degraded"

    return HealthResponse(
        status=overall_status,
        model_version=model_version,
        model_loaded=model_loaded,
        minio=minio_status,
        feature_store=feature_store_status,
    )


@app.post(
    "/v1/predict-readmission",
    response_model=ReadmissionPredictResponse,
    status_code=status.HTTP_200_OK,
)
async def predict_readmission(payload: ReadmissionPredictRequest) -> ReadmissionPredictResponse:
    """Evaluate 30-day readmission risk for an active patient stay."""
    logger.info(
        "Incoming readmission prediction request",
        extra={
            "subject_id": payload.subject_id,
            "hadm_id": payload.hadm_id,
            "stay_id": payload.stay_id,
        },
    )

    predictor = get_predictor()
    if not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded. Run training pipeline to produce model.pkl.",
        )

    try:
        return predictor.predict(
            subject_id=payload.subject_id,
            hadm_id=payload.hadm_id,
            stay_id=payload.stay_id,
            vitals=payload.vitals,
        )
    except FeatureStoreUnavailableError:
        raise
    except ModelServingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


def main() -> None:
    import uvicorn

    settings = get_settings()
    configure_logging(settings.app.log_level)
    uvicorn.run(
        "serving.app.main:app",
        host=settings.serving.host,
        port=settings.serving.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
