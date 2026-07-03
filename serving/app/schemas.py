"""Pydantic request/response schemas for the serving API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class LiveVitals(BaseModel):
    """Real-time vital sign readings supplied at inference time."""

    heart_rate: float | None = Field(default=None, ge=0, le=300)
    spo2: float | None = Field(default=None, ge=0, le=100)
    systolic_bp: float | None = Field(default=None, ge=0, le=300)


class ReadmissionPredictRequest(BaseModel):
    """Clinical inference request payload."""

    subject_id: int = Field(..., ge=1)
    hadm_id: int = Field(..., ge=1)
    stay_id: int = Field(..., ge=1)
    vitals: LiveVitals = Field(default_factory=LiveVitals)


class ReadmissionPredictResponse(BaseModel):
    """Clinical inference response payload."""

    stay_id: int
    readmission_probability: float = Field(..., ge=0.0, le=1.0)
    high_risk_flag: bool
    model_version: str
    timestamp: datetime
    used_historical_features: bool


class HealthComponentStatus(BaseModel):
    """Status of an individual dependency."""

    status: str
    detail: str | None = None


class HealthResponse(BaseModel):
    """Application health check response."""

    status: str
    model_version: str
    model_loaded: bool
    minio: HealthComponentStatus
    feature_store: HealthComponentStatus
