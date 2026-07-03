"""Shared ML feature column definitions."""

from __future__ import annotations

from typing import Final

FEATURE_COLUMNS: Final[list[str]] = [
    "hr_current",
    "hr_ma_4h",
    "hr_var_4h",
    "hr_ma_12h",
    "hr_var_12h",
    "hr_volatility",
    "spo2_current",
    "spo2_ma_4h",
    "spo2_var_4h",
    "spo2_ma_12h",
    "spo2_var_12h",
    "spo2_volatility",
    "sbp_current",
    "sbp_ma_4h",
    "sbp_var_4h",
    "sbp_ma_12h",
    "sbp_var_12h",
    "sbp_volatility",
]

DRIFT_MONITOR_COLUMNS: Final[list[str]] = [
    "hr_ma_4h",
    "hr_var_4h",
    "spo2_ma_4h",
    "spo2_var_12h",
    "sbp_ma_4h",
    "sbp_volatility",
]

LIVE_VITAL_TO_FEATURE: Final[dict[str, str]] = {
    "heart_rate": "hr_current",
    "spo2": "spo2_current",
    "systolic_bp": "sbp_current",
}

DEFAULT_FEATURE_FALLBACKS: Final[dict[str, float]] = {
    "hr_current": 80.0,
    "hr_ma_4h": 80.0,
    "hr_var_4h": 25.0,
    "hr_ma_12h": 80.0,
    "hr_var_12h": 30.0,
    "hr_volatility": 0.0,
    "spo2_current": 97.0,
    "spo2_ma_4h": 97.0,
    "spo2_var_4h": 2.0,
    "spo2_ma_12h": 97.0,
    "spo2_var_12h": 3.0,
    "spo2_volatility": 0.0,
    "sbp_current": 120.0,
    "sbp_ma_4h": 120.0,
    "sbp_var_4h": 40.0,
    "sbp_ma_12h": 120.0,
    "sbp_var_12h": 50.0,
    "sbp_volatility": 0.0,
}
