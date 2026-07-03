"""
PySpark feature engineering job — Bronze vitals to Silver patient features.

Reads partitioned Parquet from MinIO, computes rolling clinical window features,
and writes feature vectors to the Silver layer for downstream ML and serving.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from typing import Final

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from cdp.common.config import Settings, get_settings
from cdp.common.exceptions import ProcessingError
from cdp.common.logging import configure_logging
from cdp.common.schema import MimicVitalItemId
from processing.feature_store import FeatureStoreClient

logger = logging.getLogger(__name__)

FOUR_HOURS_SECONDS: Final[int] = 4 * 3600
TWELVE_HOURS_SECONDS: Final[int] = 12 * 3600

FEATURE_ITEMIDS: Final[dict[int, str]] = {
    MimicVitalItemId.HEART_RATE: "hr",
    MimicVitalItemId.SPO2: "spo2",
    MimicVitalItemId.NIBP_SYSTOLIC: "sbp",
}


@dataclass(frozen=True)
class PipelineResult:
    """Structured result returned after a successful feature engineering run."""

    processing_date: str
    input_row_count: int
    output_row_count: int
    output_uri: str
    duration_seconds: float


class SparkSessionFactory:
    """Builds a SparkSession configured for MinIO S3A access."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def create(self) -> SparkSession:
        minio = self._settings.minio
        spark_cfg = self._settings.spark
        ssl_enabled = "true" if minio.secure else "false"

        builder = (
            SparkSession.builder.appName(spark_cfg.app_name)
            .master(spark_cfg.master)
            .config("spark.jars.packages", spark_cfg.jars_packages)
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config("spark.hadoop.fs.s3a.endpoint", minio.endpoint)
            .config("spark.hadoop.fs.s3a.access.key", minio.access_key)
            .config("spark.hadoop.fs.s3a.secret.key", minio.secret_key)
            .config("spark.hadoop.fs.s3a.connection.ssl.enabled", ssl_enabled)
            .config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "org.apache.hadoop.fs.s3a.SimpleAWSCredentialsProvider",
            )
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        )

        try:
            spark = builder.getOrCreate()
            spark.sparkContext.setLogLevel("WARN")
            logger.info(
                "Spark session initialized",
                extra={
                    "master": spark_cfg.master,
                    "app_name": spark_cfg.app_name,
                    "minio_endpoint": minio.endpoint,
                },
            )
            return spark
        except Exception as exc:
            raise ProcessingError(f"Failed to initialize Spark session: {exc}") from exc


class VitalFeatureTransformer:
    """Applies rolling window clinical feature transformations to bronze vitals."""

    def __init__(self, spark: SparkSession) -> None:
        self._spark = spark

    def read_bronze(self, bronze_uri: str, processing_date: str) -> DataFrame:
        """Load bronze vitals up to and including the processing date."""
        try:
            bronze = self._spark.read.parquet(bronze_uri)
        except Exception as exc:
            raise ProcessingError(f"Failed to read bronze data from {bronze_uri}: {exc}") from exc

        if bronze.rdd.isEmpty():
            raise ProcessingError(f"No bronze vitals found at {bronze_uri}")

        bronze = bronze.withColumn("charttime_ts", F.to_timestamp("charttime"))
        bronze = bronze.filter(
            F.col("event_date").isNotNull() & (F.col("event_date") <= F.lit(processing_date))
        )

        itemid_values = list(FEATURE_ITEMIDS.keys())
        filtered = bronze.filter(
            F.col("itemid").isin(itemid_values) & F.col("valuenum").isNotNull()
        )

        row_count = filtered.count()
        if row_count == 0:
            raise ProcessingError(
                f"No qualifying vitals for processing_date={processing_date} at {bronze_uri}"
            )

        logger.info(
            "Loaded bronze vitals",
            extra={"processing_date": processing_date, "row_count": row_count},
        )
        return filtered

    def _apply_rolling_windows(self, vitals: DataFrame) -> DataFrame:
        vitals = vitals.withColumn("event_ts", F.unix_timestamp("charttime_ts"))

        window_keys = ["subject_id", "hadm_id", "stay_id", "itemid"]
        order_col = F.col("event_ts")

        window_4h = (
            Window.partitionBy(*window_keys)
            .orderBy(order_col)
            .rangeBetween(-FOUR_HOURS_SECONDS, Window.currentRow)
        )
        window_12h = (
            Window.partitionBy(*window_keys)
            .orderBy(order_col)
            .rangeBetween(-TWELVE_HOURS_SECONDS, Window.currentRow)
        )

        enriched = (
            vitals.withColumn("ma_4h", F.avg("valuenum").over(window_4h))
            .withColumn("var_4h", F.variance("valuenum").over(window_4h))
            .withColumn("ma_12h", F.avg("valuenum").over(window_12h))
            .withColumn("var_12h", F.variance("valuenum").over(window_12h))
            .withColumn("volatility", F.col("valuenum") - F.col("ma_4h"))
        )

        return enriched

    def _pivot_to_wide(self, enriched: DataFrame) -> DataFrame:
        """Pivot long-format rolling metrics into wide feature columns per observation."""
        stay_keys = ["subject_id", "hadm_id", "stay_id", "charttime_ts", "readmission_30d"]
        grouped = enriched.groupBy(*stay_keys)

        aggregations = []
        for itemid, prefix in FEATURE_ITEMIDS.items():
            itemid_literal = F.lit(itemid)
            aggregations.extend(
                [
                    F.max(F.when(F.col("itemid") == itemid_literal, F.col("valuenum"))).alias(
                        f"{prefix}_current"
                    ),
                    F.max(F.when(F.col("itemid") == itemid_literal, F.col("ma_4h"))).alias(
                        f"{prefix}_ma_4h"
                    ),
                    F.max(F.when(F.col("itemid") == itemid_literal, F.col("var_4h"))).alias(
                        f"{prefix}_var_4h"
                    ),
                    F.max(F.when(F.col("itemid") == itemid_literal, F.col("ma_12h"))).alias(
                        f"{prefix}_ma_12h"
                    ),
                    F.max(F.when(F.col("itemid") == itemid_literal, F.col("var_12h"))).alias(
                        f"{prefix}_var_12h"
                    ),
                    F.max(F.when(F.col("itemid") == itemid_literal, F.col("volatility"))).alias(
                        f"{prefix}_volatility"
                    ),
                ]
            )

        wide = grouped.agg(*aggregations)
        return wide.withColumnRenamed("charttime_ts", "feature_as_of")

    def _latest_snapshot_per_stay(self, wide: DataFrame) -> DataFrame:
        """Select the most recent feature vector per patient stay."""
        stay_window = Window.partitionBy("subject_id", "hadm_id", "stay_id").orderBy(
            F.col("feature_as_of").desc()
        )
        return (
            wide.withColumn("_row_rank", F.row_number().over(stay_window))
            .filter(F.col("_row_rank") == 1)
            .drop("_row_rank")
        )

    def transform(self, bronze: DataFrame) -> DataFrame:
        """Execute the full bronze-to-feature-vector transformation pipeline."""
        enriched = self._apply_rolling_windows(bronze)
        wide = self._pivot_to_wide(enriched)
        latest = self._latest_snapshot_per_stay(wide)
        logger.info(
            "Feature transformation complete",
            extra={"feature_row_count": latest.count()},
        )
        return latest


class FeatureEngineeringJob:
    """Orchestrates the end-to-end Spark feature engineering workflow."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._spark: SparkSession | None = None

    def _get_spark(self) -> SparkSession:
        if self._spark is None:
            self._spark = SparkSessionFactory(self._settings).create()
        return self._spark

    def run(self, processing_date: str) -> PipelineResult:
        """Run feature engineering for the given ISO processing date (YYYY-MM-DD)."""
        start = time.monotonic()
        spark = self._get_spark()
        spark_cfg = self._settings.spark

        logger.info(
            "Starting feature engineering job",
            extra={"processing_date": processing_date, "bronze_uri": spark_cfg.bronze_uri},
        )

        transformer = VitalFeatureTransformer(spark)
        bronze = transformer.read_bronze(spark_cfg.bronze_uri, processing_date)
        input_row_count = bronze.count()

        features = transformer.transform(bronze)
        output_row_count = features.count()
        if output_row_count == 0:
            raise ProcessingError("Feature transformation produced zero rows")

        feature_store = FeatureStoreClient(spark, self._settings)
        output_uri = feature_store.save_features(features, partition=processing_date)

        duration = time.monotonic() - start
        result = PipelineResult(
            processing_date=processing_date,
            input_row_count=input_row_count,
            output_row_count=output_row_count,
            output_uri=output_uri,
            duration_seconds=round(duration, 3),
        )

        logger.info(
            "Feature engineering job completed",
            extra={
                "processing_date": result.processing_date,
                "input_row_count": result.input_row_count,
                "output_row_count": result.output_row_count,
                "output_uri": result.output_uri,
                "duration_seconds": result.duration_seconds,
            },
        )
        return result

    def stop(self) -> None:
        if self._spark is not None:
            self._spark.stop()
            self._spark = None
            logger.info("Spark session stopped")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CDP PySpark feature engineering job")
    parser.add_argument(
        "--processing-date",
        required=True,
        help="Target processing date in ISO format (YYYY-MM-DD)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.app.log_level)
    args = parse_args(argv)

    job = FeatureEngineeringJob(settings)
    try:
        job.run(processing_date=args.processing_date)
        return 0
    except ProcessingError as exc:
        logger.error("Feature engineering job failed", extra={"error": str(exc)})
        return 1
    finally:
        job.stop()


if __name__ == "__main__":
    sys.exit(main())
