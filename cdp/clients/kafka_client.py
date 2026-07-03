"""Kafka producer and consumer wrappers."""

from __future__ import annotations

import logging
from typing import Callable, Iterator

from confluent_kafka import Consumer, KafkaError, KafkaException, Message, Producer

from cdp.common.config import KafkaSettings
from cdp.common.exceptions import KafkaConnectionError

logger = logging.getLogger(__name__)


class VitalSignsProducer:
    """Thin wrapper around confluent-kafka Producer for vital sign events."""

    def __init__(self, settings: KafkaSettings) -> None:
        self._topic = settings.topic_vitals
        self._producer = Producer(
            {
                "bootstrap.servers": settings.bootstrap_servers,
                "acks": settings.producer.acks,
                "linger.ms": settings.producer.linger_ms,
                "batch.size": settings.producer.batch_size,
            }
        )

    def _delivery_callback(self, err: KafkaError | None, msg: Message) -> None:
        if err is not None:
            logger.error(
                "Kafka delivery failed",
                extra={"error": str(err), "topic": msg.topic(), "partition": msg.partition()},
            )
            return
        logger.debug(
            "Kafka message delivered",
            extra={
                "topic": msg.topic(),
                "partition": msg.partition(),
                "offset": msg.offset(),
            },
        )

    def publish(self, key: str, value: str) -> None:
        """Publish a JSON-encoded vital sign event."""
        try:
            self._producer.produce(
                topic=self._topic,
                key=key.encode("utf-8"),
                value=value.encode("utf-8"),
                on_delivery=self._delivery_callback,
            )
            self._producer.poll(0)
        except BufferError as exc:
            raise KafkaConnectionError("Local producer queue full; backpressure applied") from exc
        except KafkaException as exc:
            raise KafkaConnectionError(f"Failed to publish message: {exc}") from exc

    def flush(self, timeout: float = 10.0) -> None:
        """Block until all in-flight messages are delivered."""
        remaining = self._producer.flush(timeout)
        if remaining > 0:
            raise KafkaConnectionError(f"{remaining} message(s) still in flight after flush")

    def close(self) -> None:
        self.flush()


class VitalSignsConsumer:
    """Kafka consumer that yields raw JSON strings from the vitals topic."""

    def __init__(self, settings: KafkaSettings) -> None:
        self._consumer = Consumer(
            {
                "bootstrap.servers": settings.bootstrap_servers,
                "group.id": settings.consumer_group,
                "auto.offset.reset": settings.consumer.auto_offset_reset,
                "enable.auto.commit": settings.consumer.enable_auto_commit,
            }
        )
        self._topic = settings.topic_vitals
        self._max_poll_records = settings.consumer.max_poll_records

    def subscribe(self) -> None:
        self._consumer.subscribe([self._topic])
        logger.info("Subscribed to Kafka topic", extra={"topic": self._topic})

    def poll_messages(self, timeout: float = 1.0) -> list[Message]:
        """Poll up to ``max_poll_records`` messages."""
        messages: list[Message] = []
        while len(messages) < self._max_poll_records:
            msg = self._consumer.poll(timeout if not messages else 0.0)
            if msg is None:
                break
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise KafkaConnectionError(f"Consumer error: {msg.error()}")
            messages.append(msg)
        return messages

    def commit(self, message: Message | None = None) -> None:
        """Commit offsets synchronously."""
        try:
            if message is not None:
                self._consumer.commit(message=message, asynchronous=False)
            else:
                self._consumer.commit(asynchronous=False)
        except KafkaException as exc:
            raise KafkaConnectionError(f"Failed to commit offset: {exc}") from exc

    def stream(
        self,
        should_continue: Callable[[], bool],
        timeout: float = 1.0,
    ) -> Iterator[Message]:
        """Yield messages until ``should_continue`` returns False."""
        while should_continue():
            for message in self.poll_messages(timeout=timeout):
                yield message

    def close(self) -> None:
        self._consumer.close()
        logger.info("Kafka consumer closed")
