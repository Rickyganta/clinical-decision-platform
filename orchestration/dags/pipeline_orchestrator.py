"""
Airflow DAG — CDP batch feature pipeline orchestrator.

Schedules daily (hourly for local testing) feature engineering:
  1. Verify bronze vitals exist for the execution date
  2. Run PySpark feature transformation
  3. Emit pipeline telemetry to structured logs
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.operators.python import PythonOperator
from minio import Minio
from minio.error import S3Error

from cdp.common.config import get_settings
from cdp.common.exceptions import ProcessingError
from cdp.common.logging import configure_logging

logger = logging.getLogger(__name__)

settings = get_settings()
DAG_ID = settings.airflow.dag_id
SCHEDULE = settings.airflow.schedule


def _build_minio_client() -> Minio:
    minio_cfg = settings.minio
    return Minio(
        endpoint=minio_cfg.endpoint,
        access_key=minio_cfg.access_key,
        secret_key=minio_cfg.secret_key,
        secure=minio_cfg.secure,
    )


def check_bronze_data(**context: Any) -> None:
    """Sensor task: verify bronze vitals exist for the Airflow execution date."""
    configure_logging(settings.app.log_level)
    execution_date: str = context["ds"]
    bucket = settings.minio.buckets.raw_vitals
    prefix = f"{settings.storage.raw_vitals_prefix}/event_date={execution_date}/"

    client = _build_minio_client()
    try:
        objects = list(client.list_objects(bucket, prefix=prefix, recursive=True))
    except S3Error as exc:
        raise ProcessingError(f"Bronze bucket check failed: {exc}") from exc

    if not objects:
        raise ProcessingError(
            f"No bronze vitals found for execution_date={execution_date} at s3://{bucket}/{prefix}"
        )

    logger.info(
        "Bronze data sensor passed",
        extra={
            "execution_date": execution_date,
            "bucket": bucket,
            "prefix": prefix,
            "object_count": len(objects),
        },
    )


def run_spark_transform(**context: Any) -> dict[str, Any]:
    """Execute the PySpark feature engineering job for the execution date."""
    configure_logging(settings.app.log_level)
    processing_date: str = context["ds"]

    from processing.spark_transform import FeatureEngineeringJob

    job = FeatureEngineeringJob(settings)
    try:
        result = job.run(processing_date=processing_date)
        payload = asdict(result)
        logger.info("Spark transform task completed", extra=payload)
        return payload
    finally:
        job.stop()


def log_pipeline_telemetry(**context: Any) -> None:
    """Emit final pipeline execution metadata to structured logs."""
    configure_logging(settings.app.log_level)
    ti = context["ti"]
    metrics: dict[str, Any] | None = ti.xcom_pull(task_ids="run_spark_transform")

    if metrics is None:
        raise ProcessingError("Missing XCom payload from run_spark_transform task")

    logger.info(
        "Pipeline telemetry",
        extra={
            "dag_id": DAG_ID,
            "execution_date": context["ds"],
            "run_id": context["run_id"],
            "processing_date": metrics.get("processing_date"),
            "input_row_count": metrics.get("input_row_count"),
            "output_row_count": metrics.get("output_row_count"),
            "output_uri": metrics.get("output_uri"),
            "duration_seconds": metrics.get("duration_seconds"),
        },
    )


default_args = {
    "owner": "cdp",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": settings.airflow.default_retries,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id=DAG_ID,
    default_args=default_args,
    description="Batch feature engineering pipeline for readmission risk modeling",
    schedule=SCHEDULE,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["cdp", "feature-engineering", "spark"],
) as dag:
    bronze_sensor = PythonOperator(
        task_id="check_bronze_data",
        python_callable=check_bronze_data,
        execution_timeout=timedelta(minutes=settings.airflow.bronze_sensor_timeout_minutes),
    )

    spark_transform = PythonOperator(
        task_id="run_spark_transform",
        python_callable=run_spark_transform,
        execution_timeout=timedelta(minutes=60),
    )

    pipeline_telemetry = PythonOperator(
        task_id="log_pipeline_telemetry",
        python_callable=log_pipeline_telemetry,
    )

    bronze_sensor >> spark_transform >> pipeline_telemetry
