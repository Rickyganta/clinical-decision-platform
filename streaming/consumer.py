"""
Kafka vitals consumer — lakehouse landing zone writer.

Consumes MIMIC-IV-shaped vital sign events from Kafka, buffers them, and
flushes batches to MinIO as Parquet (or Delta Lake when configured).
"""

from __future__ import annotations

import logging
import signal
import sys
import time
from dataclasses import dataclass, field

from confluent_kafka import Message

from cdp.clients.kafka_client import VitalSignsConsumer
from cdp.clients.storage_client import LakehouseWriter
from cdp.common.config import get_settings
from cdp.common.exceptions import CDPError, SerializationError, StorageError
from cdp.common.logging import configure_logging
from cdp.common.schema import VitalSignEvent

logger = logging.getLogger(__name__)


@dataclass
class EventBuffer:
    """In-memory buffer with size and time-based flush triggers."""

    max_records: int
    flush_interval_seconds: int
    events: list[VitalSignEvent] = field(default_factory=list)
    last_flush_at: float = field(default_factory=time.monotonic)
    last_message: Message | None = None

    def add(self, event: VitalSignEvent, message: Message) -> None:
        self.events.append(event)
        self.last_message = message

    def should_flush(self) -> bool:
        if len(self.events) >= self.max_records:
            return True
        elapsed = time.monotonic() - self.last_flush_at
        return bool(self.events) and elapsed >= self.flush_interval_seconds

    def drain(self) -> tuple[list[VitalSignEvent], Message | None]:
        batch = list(self.events)
        last_msg = self.last_message
        self.events.clear()
        self.last_message = None
        self.last_flush_at = time.monotonic()
        return batch, last_msg


class StreamingConsumerService:
    """Long-running consumer that lands vitals into the raw lakehouse layer."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._running = True
        self._consumer = VitalSignsConsumer(self._settings.kafka)
        self._writer = LakehouseWriter(self._settings.minio, self._settings.storage)
        consumer_cfg = self._settings.streaming.consumer
        self._buffer = EventBuffer(
            max_records=consumer_cfg.max_buffer_records,
            flush_interval_seconds=consumer_cfg.flush_interval_seconds,
        )
        self._total_written = 0
        self._total_batches = 0

    def _handle_shutdown(self, signum: int, _frame: object) -> None:
        logger.info("Shutdown signal received", extra={"signal": signum})
        self._running = False

    def _parse_message(self, message: Message) -> VitalSignEvent:
        raw = message.value()
        if raw is None:
            raise SerializationError("Received Kafka message with empty payload")
        return VitalSignEvent.from_json(raw.decode("utf-8"))

    def _flush_buffer(self) -> None:
        if not self._buffer.events:
            return

        batch = list(self._buffer.events)
        last_message = self._buffer.last_message

        try:
            uri = self._writer.write_batch(batch)
        except StorageError:
            logger.exception(
                "Lakehouse write failed; will retry batch",
                extra={"batch_size": len(batch)},
            )
            time.sleep(2.0)
            return

        self._buffer.drain()
        self._consumer.commit(message=last_message)
        self._total_written += len(batch)
        self._total_batches += 1
        logger.info(
            "Flushed vitals batch",
            extra={
                "uri": uri,
                "batch_size": len(batch),
                "total_written": self._total_written,
                "total_batches": self._total_batches,
            },
        )

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        self._consumer.subscribe()

        logger.info(
            "Starting vitals consumer",
            extra={
                "topic": self._settings.kafka.topic_vitals,
                "consumer_group": self._settings.kafka.consumer_group,
                "flush_interval_seconds": self._settings.streaming.consumer.flush_interval_seconds,
                "max_buffer_records": self._settings.streaming.consumer.max_buffer_records,
                "storage_format": self._settings.storage.format,
            },
        )

        try:
            while self._running:
                messages = self._consumer.poll_messages(timeout=1.0)
                for message in messages:
                    try:
                        event = self._parse_message(message)
                    except SerializationError as exc:
                        logger.warning(
                            "Skipping malformed message",
                            extra={"error": str(exc), "partition": message.partition()},
                        )
                        self._consumer.commit(message=message)
                        continue

                    self._buffer.add(event, message)

                if self._buffer.should_flush():
                    self._flush_buffer()
        finally:
            if self._buffer.events:
                logger.info(
                    "Final flush on shutdown", extra={"pending_records": len(self._buffer.events)}
                )
                self._flush_buffer()
            self._consumer.close()
            logger.info(
                "Consumer stopped",
                extra={"total_written": self._total_written, "total_batches": self._total_batches},
            )


def main() -> None:
    settings = get_settings()
    configure_logging(settings.app.log_level)

    try:
        StreamingConsumerService().run()
    except CDPError as exc:
        logger.error("Consumer terminated with error", extra={"error": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()
