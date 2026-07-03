"""MinIO / S3-compatible lakehouse storage client."""

from __future__ import annotations

import io
import logging
import uuid
from datetime import datetime, timezone
from typing import Literal

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from deltalake import write_deltalake
from minio import Minio
from minio.error import S3Error

from cdp.common.config import MinioSettings, StorageSettings
from cdp.common.exceptions import StorageError
from cdp.common.schema import VitalSignEvent

logger = logging.getLogger(__name__)


class LakehouseWriter:
    """Writes vital sign event batches to MinIO as Parquet or Delta Lake."""

    def __init__(self, minio: MinioSettings, storage: StorageSettings) -> None:
        self._minio_settings = minio
        self._storage = storage
        self._client = Minio(
            endpoint=minio.endpoint,
            access_key=minio.access_key,
            secret_key=minio.secret_key,
            secure=minio.secure,
        )
        self._bucket = minio.buckets.raw_vitals

    def _ensure_bucket(self) -> None:
        try:
            if not self._client.bucket_exists(self._bucket):
                self._client.make_bucket(self._bucket)
                logger.info("Created MinIO bucket", extra={"bucket": self._bucket})
        except S3Error as exc:
            raise StorageError(f"Failed to ensure bucket exists: {exc}") from exc

    def _build_object_key(self, event_date: str) -> str:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        unique = uuid.uuid4().hex[:8]
        extension = "parquet"
        return (
            f"{self._storage.raw_vitals_prefix}/"
            f"event_date={event_date}/"
            f"vitals_{timestamp}_{unique}.{extension}"
        )

    def _events_to_dataframe(self, events: list[VitalSignEvent]) -> pd.DataFrame:
        records = [event.to_dict() for event in events]
        frame = pd.DataFrame(records)
        for column in self._storage.partition_cols:
            if column not in frame.columns:
                raise StorageError(f"Partition column missing from batch: {column}")
        return frame

    def _write_parquet(self, frame: pd.DataFrame, object_key: str) -> str:
        table = pa.Table.from_pandas(frame, preserve_index=False)
        buffer = io.BytesIO()
        pq.write_table(table, buffer, compression="snappy")
        buffer.seek(0)

        try:
            self._client.put_object(
                bucket_name=self._bucket,
                object_name=object_key,
                data=buffer,
                length=buffer.getbuffer().nbytes,
                content_type="application/vnd.apache.parquet",
            )
        except S3Error as exc:
            raise StorageError(f"Parquet upload failed: {exc}") from exc

        return f"s3://{self._bucket}/{object_key}"

    def _write_delta(self, frame: pd.DataFrame) -> str:
        storage_options = {
            "AWS_ACCESS_KEY_ID": self._minio_settings.access_key,
            "AWS_SECRET_ACCESS_KEY": self._minio_settings.secret_key,
            "AWS_ENDPOINT_URL": self._minio_endpoint_url(),
            "AWS_ALLOW_HTTP": "true",
            "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
        }
        table_uri = f"s3://{self._bucket}/{self._storage.raw_vitals_prefix}"

        try:
            write_deltalake(
                table_uri,
                frame,
                mode="append",
                partition_by=self._storage.partition_cols,
                storage_options=storage_options,
            )
        except Exception as exc:  # deltalake raises varied exception types
            raise StorageError(f"Delta write failed: {exc}") from exc

        return table_uri

    def _minio_endpoint_url(self) -> str:
        scheme = "https" if self._minio_settings.secure else "http"
        return f"{scheme}://{self._minio_settings.endpoint}"

    def write_batch(self, events: list[VitalSignEvent]) -> str:
        """Persist a batch of events and return the storage URI."""
        if not events:
            raise StorageError("Cannot write empty event batch")

        self._ensure_bucket()
        frame = self._events_to_dataframe(events)
        storage_format: Literal["parquet", "delta"] = self._storage.format

        if storage_format == "delta":
            uri = self._write_delta(frame)
        else:
            event_date = str(frame["event_date"].iloc[0])
            object_key = self._build_object_key(event_date)
            uri = self._write_parquet(frame, object_key)

        logger.info(
            "Wrote vitals batch to lakehouse",
            extra={
                "uri": uri,
                "record_count": len(events),
                "format": storage_format,
            },
        )
        return uri

    def list_objects(self, prefix: str | None = None) -> list[str]:
        """List object keys under an optional prefix (for diagnostics)."""
        effective_prefix = prefix or self._storage.raw_vitals_prefix
        try:
            return [
                obj.object_name
                for obj in self._client.list_objects(
                    self._bucket, prefix=effective_prefix, recursive=True
                )
            ]
        except S3Error as exc:
            raise StorageError(f"Failed to list objects: {exc}") from exc
