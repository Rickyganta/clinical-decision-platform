"""Configuration loader with environment-variable overrides."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from cdp.common.exceptions import ConfigurationError

_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::([^}]*))?\}")


def _resolve_env(value: Any) -> Any:
    """Recursively substitute ``${VAR:default}`` placeholders."""
    if isinstance(value, str):

        def replacer(match: re.Match[str]) -> str:
            var_name, default = match.group(1), match.group(2)
            return os.environ.get(var_name, default if default is not None else "")

        return _ENV_PATTERN.sub(replacer, value)
    if isinstance(value, dict):
        return {k: _resolve_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_env(item) for item in value]
    return value


def _default_settings_path() -> Path:
    return project_root() / "config" / "settings.yaml"


def project_root() -> Path:
    """Return the repository root directory (portable across machines)."""
    return Path(__file__).resolve().parents[2]


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the repository root, or return absolute paths unchanged."""
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return project_root() / path


class KafkaProducerSettings(BaseModel):
    acks: str = "all"
    linger_ms: int = 10
    batch_size: int = 16384


class KafkaConsumerSettings(BaseModel):
    auto_offset_reset: str = "earliest"
    enable_auto_commit: bool = False
    max_poll_records: int = 500


class KafkaSettings(BaseModel):
    bootstrap_servers: str = "localhost:9092"
    topic_vitals: str = "patient.vitals.raw"
    consumer_group: str = "cdp-vitals-consumer"
    producer: KafkaProducerSettings = Field(default_factory=KafkaProducerSettings)
    consumer: KafkaConsumerSettings = Field(default_factory=KafkaConsumerSettings)


class MinioBucketSettings(BaseModel):
    raw_vitals: str = "raw-vitals"
    feature_store: str = "feature-store"
    models: str = "models"


class MinioSettings(BaseModel):
    endpoint: str = "localhost:9000"
    access_key: str = "minioadmin"
    secret_key: str = "minioadmin"
    secure: bool = False
    buckets: MinioBucketSettings = Field(default_factory=MinioBucketSettings)


class StorageSettings(BaseModel):
    format: Literal["parquet", "delta"] = "parquet"
    raw_vitals_prefix: str = "bronze/vitals"
    silver_features_prefix: str = "silver/patient_features"
    partition_cols: list[str] = Field(default_factory=lambda: ["event_date"])
    feature_partition_col: str = "processing_date"


class StreamingProducerSettings(BaseModel):
    events_per_second: float = 5.0
    patient_pool_size: int = 50
    simulation_seed: int = 42


class StreamingConsumerSettings(BaseModel):
    flush_interval_seconds: int = 10
    max_buffer_records: int = 1000


class StreamingSettings(BaseModel):
    producer: StreamingProducerSettings = Field(default_factory=StreamingProducerSettings)
    consumer: StreamingConsumerSettings = Field(default_factory=StreamingConsumerSettings)


class SparkSettings(BaseModel):
    master: str = "local[*]"
    app_name: str = "cdp-feature-engineering"
    bronze_uri: str = "s3a://raw-vitals/bronze/vitals/"
    silver_uri: str = "s3a://raw-vitals/silver/patient_features/"
    jars_packages: str = (
        "org.apache.hadoop:hadoop-aws:3.3.4,com.amazonaws:aws-java-sdk-bundle:1.12.262"
    )


class AirflowSettings(BaseModel):
    dag_id: str = "cdp_feature_pipeline"
    schedule: str = "@hourly"
    bronze_sensor_timeout_minutes: int = 30
    default_retries: int = 1


class ServingSettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    model_path: str = "models/readmission_risk/v1"
    model_filename: str = "model.pkl"
    metadata_filename: str = "metadata.json"
    model_version: str = "v1.0.0"
    high_risk_threshold: float = 0.5
    feature_store_timeout_seconds: int = 5
    minio_timeout_seconds: int = 3


class DriftSettings(BaseModel):
    psi_threshold: float = 0.2
    ks_alpha: float = 0.05
    baseline_filename: str = "baseline_features.parquet"
    retrain_webhook_url: str = ""


class TrainingSettings(BaseModel):
    target_column: str = "readmission_30d"
    test_size: float = 0.2
    random_state: int = 42
    min_auroc: float = 0.65
    min_f1: float = 0.40
    baseline_filename: str = "baseline_features.parquet"


class MLOpsSettings(BaseModel):
    drift: DriftSettings = Field(default_factory=DriftSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)


class AppSettings(BaseModel):
    name: str = "clinical-decision-platform"
    environment: str = "local"
    log_level: str = "INFO"


class Settings(BaseSettings):
    """Root application settings loaded from YAML."""

    model_config = SettingsConfigDict(extra="ignore")

    app: AppSettings = Field(default_factory=AppSettings)
    kafka: KafkaSettings = Field(default_factory=KafkaSettings)
    minio: MinioSettings = Field(default_factory=MinioSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)
    spark: SparkSettings = Field(default_factory=SparkSettings)
    airflow: AirflowSettings = Field(default_factory=AirflowSettings)
    serving: ServingSettings = Field(default_factory=ServingSettings)
    mlops: MLOpsSettings = Field(default_factory=MLOpsSettings)


def load_settings(path: Path | None = None) -> Settings:
    """Load and validate settings from YAML with env-var substitution."""
    settings_path = path or _default_settings_path()
    if not settings_path.exists():
        raise ConfigurationError(f"Settings file not found: {settings_path}")

    with settings_path.open(encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    resolved = _resolve_env(raw)

    log_level_override = os.environ.get("CDP_LOG_LEVEL")
    if log_level_override:
        resolved.setdefault("app", {})["log_level"] = log_level_override

    model_path_override = os.environ.get("CDP_MODEL_PATH")
    if model_path_override:
        resolved.setdefault("serving", {})["model_path"] = model_path_override

    return Settings.model_validate(resolved)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return load_settings()
