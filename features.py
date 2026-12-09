"""Feature engineering shared by training (pandas, whole history) and serving (numpy, latest row).

``build_features`` and ``latest_features`` must produce identical values; a test enforces it.
Per sensor the features are: raw value, short-window mean/std, long-window mean, and
the trend (short mean minus long mean).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pm.config import LONG_WINDOW, SENSORS, SHORT_WINDOW, VALID_RANGES

SUFFIXES = ("", "_mean6", "_std6", "_mean48", "_trend")
FEATURE_NAMES: list[str] = [f"{s}{suf}" for s in SENSORS for suf in SUFFIXES]
N_SENSORS = len(SENSORS)
_LO = np.array([VALID_RANGES[s][0] for s in SENSORS])
_HI = np.array([VALID_RANGES[s][1] for s in SENSORS])


# ---- Cleaning ---------------------------------------------------------------
def sanitize_vector(raw: dict) -> np.ndarray:
    """Dict of raw readings -> array with NaN where missing, non-numeric or out of range."""
    vec = np.full(N_SENSORS, np.nan)
    for i, s in enumerate(SENSORS):
        v = raw.get(s)
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and _LO[i] <= v <= _HI[i]:
            vec[i] = v
    return vec


def sanitize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised version of ``sanitize_vector`` for training data."""
    out = df.copy()
    for s in SENSORS:
        lo, hi = VALID_RANGES[s]
        out[s] = out[s].where(out[s].between(lo, hi))
    return out


def impute_frame(df: pd.DataFrame, group_col: str, medians: dict[str, float]) -> pd.DataFrame:
    """Forward-fill within each life, then fall back to training medians.

    Serving does the same per machine (see ``engine.MachineState``).
    """
    out = df.copy()
    out[list(SENSORS)] = out.groupby(group_col)[list(SENSORS)].ffill()
    return out.fillna({s: medians[s] for s in SENSORS})


# ---- Features ---------------------------------------------------------------
def build_features(life: pd.DataFrame) -> pd.DataFrame:
    """Rolling features for ONE life (rows in time order, already imputed)."""
    cols = {}
    for s in SENSORS:
        x = life[s]
        mean6 = x.rolling(SHORT_WINDOW, min_periods=1).mean()
        mean48 = x.rolling(LONG_WINDOW, min_periods=1).mean()
        cols[s] = x
        cols[f"{s}_mean6"] = mean6
        cols[f"{s}_std6"] = x.rolling(SHORT_WINDOW, min_periods=2).std().fillna(0.0)
        cols[f"{s}_mean48"] = mean48
        cols[f"{s}_trend"] = mean6 - mean48
    return pd.DataFrame(cols, index=life.index)[FEATURE_NAMES]


def latest_features(window: np.ndarray) -> np.ndarray:
    """Features of the newest row from a (n, n_sensors) window of imputed readings.

    Pure numpy so serving stays fast under high-velocity streams.
    """
    w = window[-LONG_WINDOW:]
    short = w[-SHORT_WINDOW:]
    mean6 = short.mean(axis=0)
    std6 = short.std(axis=0, ddof=1) if len(short) > 1 else np.zeros(N_SENSORS)
    mean48 = w.mean(axis=0)
    return np.stack([w[-1], mean6, std6, mean48, mean6 - mean48], axis=1).ravel()
