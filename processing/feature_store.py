"""
Feature Store client — Silver layer read/write abstraction.

Provides a typed interface for persisting engineered feature vectors to MinIO
and retrieving the latest feature snapshots for model training and serving.
"""

from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow.parquet as pq
from minio import Minio
from minio.error import S3Error
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from cdp.common.config import Settings, get_settings
from cdp.common.exceptions import FeatureStoreUnavailableError, ProcessingError

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class PandasFeatureStoreClient:
    """
    Lightweight feature store reader for low-latency serving workloads.

    Reads Silver-layer Parquet directly from MinIO without a Spark session.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        minio_cfg = self._settings.minio
        self._bucket = minio_cfg.buckets.raw_vitals
        self._silver_prefix = self._settings.storage.silver_features_prefix
        self._partition_col = self._settings.storage.feature_partition_col
        self._timeout = self._settings.serving.feature_store_timeout_seconds
        self._client = Minio(
            endpoint=minio_cfg.endpoint,
            access_key=minio_cfg.access_key,
            secret_key=minio_cfg.secret_key,
            secure=minio_cfg.secure,
        )

    def _list_parquet_objects(self) -> list[str]:
        try:
            return [
                obj.object_name
                for obj in self._client.list_objects(
                    self._bucket,
                    prefix=f"{self._silver_prefix}/",
                    recursive=True,
                )
                if obj.object_name.endswith(".parquet")
            ]
        except S3Error as exc:
            raise FeatureStoreUnavailableError(
                f"Failed to list Silver features in MinIO: {exc}"
            ) from exc

    def _read_parquet_object(self, object_name: str) -> pd.DataFrame:
        try:
            response = self._client.get_object(self._bucket, object_name)
            payload = response.read()
            response.close()
            response.release_conn()
            return pq.read_table(io.BytesIO(payload)).to_pandas()
        except S3Error as exc:
            raise FeatureStoreUnavailableError(
                f"Failed to read feature object {object_name}: {exc}"
            ) from exc

    def _load_all_features(self) -> pd.DataFrame:
        object_keys = self._list_parquet_objects()
        if not object_keys:
            raise FeatureStoreUnavailableError(
                f"No Silver feature files found under s3://{self._bucket}/{self._silver_prefix}/"
            )

        frames = [self._read_parquet_object(key) for key in object_keys]
        combined = pd.concat(frames, ignore_index=True)
        logger.info(
            "Loaded Silver features from MinIO",
            extra={"object_count": len(object_keys), "row_count": len(combined)},
        )
        return combined

    def _run_with_timeout(self, func: object, *args: object, **kwargs: object) -> pd.DataFrame:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args, **kwargs)
            try:
                result = future.result(timeout=self._timeout)
            except FuturesTimeoutError as exc:
                raise FeatureStoreUnavailableError(
                    f"Feature store lookup timed out after {self._timeout}s"
                ) from exc
        if not isinstance(result, pd.DataFrame):
            raise FeatureStoreUnavailableError("Feature store returned unexpected payload type")
        return result

    def get_latest_features(
        self,
        patient_ids: list[int] | None = None,
        stay_ids: list[int] | None = None,
    ) -> pd.DataFrame:
        """
        Retrieve the latest feature snapshot per stay from the Silver layer.

        Args:
            patient_ids: Optional ``subject_id`` filter.
            stay_ids: Optional ``stay_id`` filter (preferred for serving lookups).
        """

        def _fetch() -> pd.DataFrame:
            features = self._load_all_features()

            if patient_ids is not None:
                if not patient_ids:
                    raise ProcessingError("patient_ids must be non-empty when provided")
                features = features[features["subject_id"].isin(patient_ids)]

            if stay_ids is not None:
                if not stay_ids:
                    raise ProcessingError("stay_ids must be non-empty when provided")
                features = features[features["stay_id"].isin(stay_ids)]

            if features.empty:
                return features

            features = features.sort_values(
                by=[self._partition_col, "feature_as_of"],
                ascending=[False, False],
            )
            latest = features.drop_duplicates(
                subset=["subject_id", "hadm_id", "stay_id"],
                keep="first",
            )
            logger.info(
                "Retrieved latest Silver features",
                extra={
                    "patient_filter_applied": patient_ids is not None,
                    "stay_filter_applied": stay_ids is not None,
                    "row_count": len(latest),
                },
            )
            return latest

        return self._run_with_timeout(_fetch)

    def load_training_dataset(self) -> pd.DataFrame:
        """Load all historical Silver feature rows for model training."""
        return self._run_with_timeout(self._load_all_features)

    def count_silver_objects(self) -> int:
        """Return the number of Parquet objects in the Silver layer."""
        return len(self._list_parquet_objects())


class FeatureStoreClient:
    """Enterprise-ready abstraction for Silver layer feature store operations."""

    def __init__(self, spark: SparkSession, settings: Settings | None = None) -> None:
        self._spark = spark
        self._settings = settings or get_settings()
        self._silver_uri = self._settings.spark.silver_uri
        self._partition_col = self._settings.storage.feature_partition_col

    def save_features(self, df: DataFrame, partition: str) -> str:
        """
        Persist a feature DataFrame to the Silver layer.

        Args:
            df: Spark DataFrame containing engineered feature columns.
            partition: Processing date partition value (YYYY-MM-DD).

        Returns:
            The URI where features were written.
        """
        if df.rdd.isEmpty():
            raise ProcessingError("Cannot save empty feature DataFrame to the feature store")

        output_df = df.withColumn(self._partition_col, F.lit(partition))
        output_path = f"{self._silver_uri.rstrip('/')}/{self._partition_col}={partition}"

        try:
            (
                output_df.write.mode("overwrite")
                .format("parquet")
                .option("compression", "snappy")
                .save(output_path)
            )
        except Exception as exc:
            raise ProcessingError(f"Failed to write features to {output_path}: {exc}") from exc

        row_count = output_df.count()
        logger.info(
            "Saved features to Silver layer",
            extra={
                "uri": output_path,
                "partition": partition,
                "row_count": row_count,
            },
        )
        return output_path

    def get_latest_features(
        self,
        patient_ids: list[int] | None = None,
        stay_ids: list[int] | None = None,
    ) -> DataFrame:
        """
        Retrieve the latest feature snapshot per patient stay from the Silver layer.

        Args:
            patient_ids: Optional list of ``subject_id`` values to filter on.
            stay_ids: Optional list of ``stay_id`` values to filter on.
        """
        try:
            features = self._spark.read.parquet(self._silver_uri)
        except Exception as exc:
            raise ProcessingError(
                f"Failed to read Silver features from {self._silver_uri}: {exc}"
            ) from exc

        if features.rdd.isEmpty():
            raise ProcessingError(f"No features found in Silver layer at {self._silver_uri}")

        if patient_ids is not None:
            if not patient_ids:
                raise ProcessingError("patient_ids must be non-empty when provided")
            features = features.filter(F.col("subject_id").isin(patient_ids))

        if stay_ids is not None:
            if not stay_ids:
                raise ProcessingError("stay_ids must be non-empty when provided")
            features = features.filter(F.col("stay_id").isin(stay_ids))

        rank_window = Window.partitionBy("subject_id", "hadm_id", "stay_id").orderBy(
            F.col(self._partition_col).desc(),
            F.col("feature_as_of").desc(),
        )

        latest = (
            features.withColumn("_feature_rank", F.row_number().over(rank_window))
            .filter(F.col("_feature_rank") == 1)
            .drop("_feature_rank")
        )

        logger.info(
            "Retrieved latest features from Silver layer",
            extra={
                "patient_filter_applied": patient_ids is not None,
                "stay_filter_applied": stay_ids is not None,
                "row_count": latest.count(),
            },
        )
        return latest

    def list_partitions(self) -> list[str]:
        """Return available processing date partitions in the Silver layer."""
        try:
            partitions_df = (
                self._spark.read.parquet(self._silver_uri)
                .select(self._partition_col)
                .distinct()
                .orderBy(F.col(self._partition_col).desc())
            )
            return [row[self._partition_col] for row in partitions_df.collect()]
        except Exception as exc:
            raise ProcessingError(f"Failed to list Silver partitions: {exc}") from exc
