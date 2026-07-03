"""
Synthetic MIMIC-IV vital signs producer.

Generates realistic ICU vitals for a pool of patients and publishes JSON events
to the Kafka topic configured in ``config/settings.yaml``.
"""

from __future__ import annotations

import logging
import random
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from cdp.clients.kafka_client import VitalSignsProducer
from cdp.common.config import get_settings
from cdp.common.exceptions import CDPError, KafkaConnectionError
from cdp.common.logging import configure_logging
from cdp.common.schema import (
    ITEMID_TO_UNIT,
    MimicVitalItemId,
    PatientContext,
    VitalSignEvent,
)

logger = logging.getLogger(__name__)

_VITAL_ITEMIDS: tuple[MimicVitalItemId, ...] = (
    MimicVitalItemId.HEART_RATE,
    MimicVitalItemId.NIBP_SYSTOLIC,
    MimicVitalItemId.NIBP_DIASTOLIC,
    MimicVitalItemId.RESPIRATORY_RATE,
    MimicVitalItemId.SPO2,
    MimicVitalItemId.TEMPERATURE_C,
)

_VITAL_RANGES: dict[MimicVitalItemId, tuple[float, float]] = {
    MimicVitalItemId.HEART_RATE: (55.0, 120.0),
    MimicVitalItemId.NIBP_SYSTOLIC: (90.0, 160.0),
    MimicVitalItemId.NIBP_DIASTOLIC: (55.0, 95.0),
    MimicVitalItemId.RESPIRATORY_RATE: (12.0, 28.0),
    MimicVitalItemId.SPO2: (88.0, 100.0),
    MimicVitalItemId.TEMPERATURE_C: (36.0, 39.5),
}


@dataclass
class PatientSimulator:
    """Maintains per-patient baseline vitals with small random walk drift."""

    context: PatientContext
    baselines: dict[MimicVitalItemId, float]

    @classmethod
    def create(cls, rng: random.Random, index: int) -> PatientSimulator:
        subject_id = 10_000 + index
        hadm_id = 20_000 + index
        stay_id = 30_000 + index
        readmission_30d = rng.random() < 0.18

        baselines = {itemid: rng.uniform(*_VITAL_RANGES[itemid]) for itemid in _VITAL_ITEMIDS}

        return cls(
            context=PatientContext(
                subject_id=subject_id,
                hadm_id=hadm_id,
                stay_id=stay_id,
                readmission_30d=readmission_30d,
            ),
            baselines=baselines,
        )

    def next_vital(self, rng: random.Random, itemid: MimicVitalItemId) -> float:
        low, high = _VITAL_RANGES[itemid]
        baseline = self.baselines[itemid]
        drift = rng.gauss(0.0, 0.05 * (high - low))
        updated = min(high, max(low, baseline + drift))
        self.baselines[itemid] = updated
        return round(updated, 2)


class VitalSignSimulator:
    """Orchestrates synthetic event generation for the patient pool."""

    def __init__(self, pool_size: int, seed: int) -> None:
        self._rng = random.Random(seed)
        self._patients = [PatientSimulator.create(self._rng, i) for i in range(pool_size)]

    def generate_event(self) -> VitalSignEvent:
        patient = self._rng.choice(self._patients)
        itemid = self._rng.choice(_VITAL_ITEMIDS)
        valuenum = patient.next_vital(self._rng, itemid)
        unit = ITEMID_TO_UNIT[itemid.value]
        now = datetime.now(timezone.utc)
        store_lag = timedelta(seconds=self._rng.randint(1, 30))

        return VitalSignEvent(
            subject_id=patient.context.subject_id,
            hadm_id=patient.context.hadm_id,
            stay_id=patient.context.stay_id,
            charttime=now,
            storetime=now + store_lag,
            itemid=itemid.value,
            value=str(valuenum),
            valuenum=valuenum,
            valueuom=unit,
            warning=0,
            readmission_30d=patient.context.readmission_30d,
        )


class StreamingProducerService:
    """Long-running service that publishes vitals at a configured rate."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._running = True
        self._producer = VitalSignsProducer(self._settings.kafka)
        producer_cfg = self._settings.streaming.producer
        self._simulator = VitalSignSimulator(
            pool_size=producer_cfg.patient_pool_size,
            seed=producer_cfg.simulation_seed,
        )
        self._interval = 1.0 / producer_cfg.events_per_second

    def _handle_shutdown(self, signum: int, _frame: object) -> None:
        logger.info("Shutdown signal received", extra={"signal": signum})
        self._running = False

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

        logger.info(
            "Starting vitals producer",
            extra={
                "topic": self._settings.kafka.topic_vitals,
                "events_per_second": self._settings.streaming.producer.events_per_second,
                "patient_pool_size": self._settings.streaming.producer.patient_pool_size,
            },
        )

        published = 0
        try:
            while self._running:
                loop_start = time.monotonic()
                event = self._simulator.generate_event()
                key = str(event.stay_id)
                self._producer.publish(key=key, value=event.to_json())
                published += 1

                if published % 100 == 0:
                    logger.info("Producer heartbeat", extra={"published_total": published})

                elapsed = time.monotonic() - loop_start
                sleep_for = max(0.0, self._interval - elapsed)
                time.sleep(sleep_for)
        except KafkaConnectionError:
            logger.exception("Kafka publish failure; stopping producer")
            raise
        finally:
            try:
                self._producer.close()
            except KafkaConnectionError as exc:
                logger.warning("Producer flush on shutdown failed", extra={"error": str(exc)})
            logger.info("Producer stopped", extra={"published_total": published})


def main() -> None:
    settings = get_settings()
    configure_logging(settings.app.log_level)

    try:
        StreamingProducerService().run()
    except CDPError as exc:
        logger.error("Producer terminated with error", extra={"error": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()
