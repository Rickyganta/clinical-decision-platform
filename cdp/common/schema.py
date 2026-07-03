"""MIMIC-IV-shaped schemas for synthetic clinical vitals streaming."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from typing import Any, Final

from cdp.common.exceptions import SerializationError


class MimicVitalItemId(IntEnum):
    """Common MIMIC-IV chartevents itemids for ICU vitals."""

    HEART_RATE = 220045
    NIBP_SYSTOLIC = 220179
    NIBP_DIASTOLIC = 220180
    RESPIRATORY_RATE = 220210
    SPO2 = 220277
    TEMPERATURE_C = 223762
    TEMPERATURE_F = 223761


ITEMID_TO_LABEL: Final[dict[int, str]] = {
    MimicVitalItemId.HEART_RATE: "Heart Rate",
    MimicVitalItemId.NIBP_SYSTOLIC: "Non Invasive Blood Pressure systolic",
    MimicVitalItemId.NIBP_DIASTOLIC: "Non Invasive Blood Pressure diastolic",
    MimicVitalItemId.RESPIRATORY_RATE: "Respiratory Rate",
    MimicVitalItemId.SPO2: "O2 saturation pulseoxymetry",
    MimicVitalItemId.TEMPERATURE_C: "Temperature Celsius",
    MimicVitalItemId.TEMPERATURE_F: "Temperature Fahrenheit",
}

ITEMID_TO_UNIT: Final[dict[int, str]] = {
    MimicVitalItemId.HEART_RATE: "bpm",
    MimicVitalItemId.NIBP_SYSTOLIC: "mmHg",
    MimicVitalItemId.NIBP_DIASTOLIC: "mmHg",
    MimicVitalItemId.RESPIRATORY_RATE: "insp/min",
    MimicVitalItemId.SPO2: "%",
    MimicVitalItemId.TEMPERATURE_C: "C",
    MimicVitalItemId.TEMPERATURE_F: "F",
}


@dataclass(frozen=True)
class PatientContext:
    """Minimal patient/admission identifiers mirroring MIMIC-IV keys."""

    subject_id: int
    hadm_id: int
    stay_id: int
    readmission_30d: bool = False


@dataclass
class VitalSignEvent:
    """
    Synthetic chartevents row aligned with MIMIC-IV schema.

    Mirrors core columns used for real-time vitals monitoring pipelines.
    """

    subject_id: int
    hadm_id: int
    stay_id: int
    charttime: datetime
    storetime: datetime
    itemid: int
    value: str | None
    valuenum: float | None
    valueuom: str | None
    warning: int = 0
    readmission_30d: bool = False
    event_date: str = field(default="")

    def __post_init__(self) -> None:
        if not self.event_date:
            self.event_date = self.charttime.date().isoformat()

    @property
    def label(self) -> str:
        return ITEMID_TO_LABEL.get(self.itemid, f"itemid_{self.itemid}")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["charttime"] = self.charttime.isoformat()
        payload["storetime"] = self.storetime.isoformat()
        return payload

    def to_json(self) -> str:
        try:
            return json.dumps(self.to_dict())
        except (TypeError, ValueError) as exc:
            raise SerializationError(f"Failed to serialize vital event: {exc}") from exc

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> VitalSignEvent:
        try:
            charttime = datetime.fromisoformat(str(payload["charttime"]))
            storetime = datetime.fromisoformat(str(payload["storetime"]))
            if charttime.tzinfo is None:
                charttime = charttime.replace(tzinfo=timezone.utc)
            if storetime.tzinfo is None:
                storetime = storetime.replace(tzinfo=timezone.utc)

            return cls(
                subject_id=int(payload["subject_id"]),
                hadm_id=int(payload["hadm_id"]),
                stay_id=int(payload["stay_id"]),
                charttime=charttime,
                storetime=storetime,
                itemid=int(payload["itemid"]),
                value=payload.get("value"),
                valuenum=float(payload["valuenum"])
                if payload.get("valuenum") is not None
                else None,
                valueuom=payload.get("valueuom"),
                warning=int(payload.get("warning", 0)),
                readmission_30d=bool(payload.get("readmission_30d", False)),
                event_date=str(payload.get("event_date", charttime.date().isoformat())),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SerializationError(f"Invalid vital event payload: {exc}") from exc

    @classmethod
    def from_json(cls, raw: str) -> VitalSignEvent:
        try:
            return cls.from_dict(json.loads(raw))
        except json.JSONDecodeError as exc:
            raise SerializationError(f"Invalid JSON for vital event: {exc}") from exc
