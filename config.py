"""Shared constants and environment-driven settings."""
from __future__ import annotations

import os
from dataclasses import dataclass

# ---- Sensor schema ---------------------------------------------------------
SENSORS: tuple[str, ...] = (
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "rpm",
    "current_a",
    "oil_debris_ppm",
)

# Physically plausible ranges. Readings outside are treated as sensor faults
# and handled exactly like missing values.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "temperature_c": (-20.0, 200.0),
    "vibration_mm_s": (0.0, 50.0),
    "pressure_bar": (0.0, 20.0),
    "rpm": (0.0, 5000.0),
    "current_a": (0.0, 200.0),
    "oil_debris_ppm": (0.0, 500.0),
}

# ---- Time model ------------------------------------------------------------
TICK_MINUTES = 10                                # one reading = 10 simulated minutes
HORIZON_HOURS = 24                               # "fails within 24 hours"
HORIZON_TICKS = HORIZON_HOURS * 60 // TICK_MINUTES  # 144

# ---- Feature windows (in readings) -----------------------------------------
SHORT_WINDOW = 6
LONG_WINDOW = 48
MIN_READINGS = 12   # below this a machine is "warming up" and cannot alert


def _env(name: str, default, cast=str):
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    if cast is bool:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return cast(raw)


@dataclass(frozen=True)
class Settings:
    model_path: str
    alert_threshold: float
    watch_threshold: float
    alert_consecutive: int
    alert_hysteresis: float
    alert_renotify_seconds: int
    alert_log_path: str
    drift_threshold: float
    webhook_url: str
    smtp_host: str
    smtp_port: int
    smtp_user: str
    smtp_password: str
    smtp_starttls: bool
    email_from: str
    email_to: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_path=_env("MODEL_PATH", "models/model.joblib"),
            alert_threshold=_env("ALERT_THRESHOLD", 0.7, float),
            watch_threshold=_env("WATCH_THRESHOLD", 0.4, float),
            alert_consecutive=_env("ALERT_CONSECUTIVE", 2, int),
            alert_hysteresis=_env("ALERT_HYSTERESIS", 0.8, float),
            alert_renotify_seconds=_env("ALERT_RENOTIFY_SECONDS", 1800, int),
            alert_log_path=_env("ALERT_LOG_PATH", "data/alerts.jsonl"),
            drift_threshold=_env("DRIFT_THRESHOLD", 1.0, float),
            webhook_url=_env("ALERT_WEBHOOK_URL", ""),
            smtp_host=_env("SMTP_HOST", ""),
            smtp_port=_env("SMTP_PORT", 587, int),
            smtp_user=_env("SMTP_USER", ""),
            smtp_password=_env("SMTP_PASSWORD", ""),
            smtp_starttls=_env("SMTP_STARTTLS", True, bool),
            email_from=_env("ALERT_EMAIL_FROM", "pm-alerts@localhost"),
            email_to=_env("ALERT_EMAIL_TO", ""),
        )
