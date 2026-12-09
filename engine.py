"""Stateful scoring engine: validation, imputation, feature windows, prediction, drift.

All per-machine state lives in memory. On restart a machine simply "warms up" again
(``MIN_READINGS`` readings) before it can raise alerts.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import joblib
import numpy as np

from pm.alerts import AlertManager
from pm.config import LONG_WINDOW, MIN_READINGS, SENSORS, Settings
from pm.features import FEATURE_NAMES, N_SENSORS, latest_features, sanitize_vector

log = logging.getLogger("pm.engine")
HISTORY_LEN = 400
HEALTHY_PROB = 0.3          # readings below this feed the drift monitor
DRIFT_WINDOW = 300
DRIFT_MIN_SAMPLES = 100


@dataclass
class MachineState:
    machine_id: str
    medians: np.ndarray
    window: deque = field(default_factory=lambda: deque(maxlen=LONG_WINDOW))
    missing_mask: deque = field(default_factory=lambda: deque(maxlen=LONG_WINDOW))
    last_good: np.ndarray = field(default_factory=lambda: np.full(N_SENSORS, np.nan))
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_LEN))
    latest: dict = field(default_factory=dict)
    n_readings: int = 0

    def reset(self) -> None:
        """Machine serviced: drop learned wear history, like the start of a new life in training."""
        self.window.clear()
        self.missing_mask.clear()
        self.last_good = np.full(N_SENSORS, np.nan)

    def ingest(self, raw: dict) -> tuple[np.ndarray, np.ndarray]:
        """Validate + impute (last good value, else training median). Returns (vector, missing mask)."""
        vec = sanitize_vector(raw)
        missing = np.isnan(vec)
        fill = np.where(np.isnan(self.last_good), self.medians, self.last_good)
        vec = np.where(missing, fill, vec)
        self.last_good = vec.copy()
        self.window.append(vec)
        self.missing_mask.append(missing)
        self.n_readings += 1
        return vec, missing

    @property
    def warming_up(self) -> bool:
        return len(self.window) < MIN_READINGS

    @property
    def data_quality(self) -> float:
        """Share of the last ~48 readings' sensor values that were real (not imputed)."""
        return 1.0 - float(np.mean(self.missing_mask)) if self.missing_mask else 1.0


class DriftMonitor:
    """Flags a persistent shift of the fleet's *healthy* readings away from the training baseline.

    Effect size = (recent mean - training mean) / training std, per sensor. Only readings the
    model rates as healthy are used, so genuine wear does not trigger it. A flag means
    "recalibrate sensors / retrain before trusting alerts".
    """

    def __init__(self, reference: dict, threshold: float):
        self.ref, self.threshold = reference, threshold
        self.buffers = {s: deque(maxlen=DRIFT_WINDOW) for s in SENSORS}

    def update(self, vec: np.ndarray) -> None:
        for i, s in enumerate(SENSORS):
            self.buffers[s].append(vec[i])

    def status(self) -> dict:
        out = {}
        for s in SENSORS:
            buf = self.buffers[s]
            if len(buf) < DRIFT_MIN_SAMPLES:
                out[s] = {"effect": None, "flagged": False}
                continue
            effect = (float(np.mean(buf)) - self.ref[s]["mean"]) / self.ref[s]["std"]
            out[s] = {"effect": round(effect, 2), "flagged": abs(effect) >= self.threshold}
        return out


class Engine:
    def __init__(self, settings: Settings, alerts: AlertManager):
        art = joblib.load(settings.model_path)
        if art["feature_names"] != FEATURE_NAMES:
            raise RuntimeError("model feature schema does not match code; retrain the model")
        self.model = art["model"]
        self.model.n_jobs = 1
        self.version: str = art["version"]
        self.medians = np.array([art["medians"][s] for s in SENSORS])
        self.reference: dict = art["reference"]
        self.settings, self.alerts = settings, alerts
        self.drift = DriftMonitor(self.reference, settings.drift_threshold)
        self.machines: dict[str, MachineState] = {}
        self.started = time.time()
        self.processed = 0
        self._latency_ms: deque = deque(maxlen=200)
        self._lock = threading.Lock()
        self._ref_mean = np.array([self.reference[s]["mean"] for s in SENSORS])
        self._ref_std = np.array([self.reference[s]["std"] for s in SENSORS])

    # -- scoring ---------------------------------------------------------------
    def process(self, readings: list[dict]) -> list[dict]:
        """Score a batch of readings (dicts with machine_id, timestamp, sensors, maintenance_reset)."""
        t0 = time.perf_counter()
        with self._lock:
            rows, ctx = [], []
            for r in readings:
                st = self.machines.setdefault(r["machine_id"], MachineState(r["machine_id"], self.medians))
                if r.get("maintenance_reset"):
                    st.reset()
                    self.alerts.reset_machine(st.machine_id)
                vec, missing = st.ingest(r["sensors"])
                rows.append(latest_features(np.asarray(st.window)))
                ctx.append((st, r, vec, missing))
            probs = self.model.predict_proba(np.vstack(rows))[:, 1]
            results = [self._commit(st, r, vec, missing, float(p), rows[i])
                       for i, ((st, r, vec, missing), p) in enumerate(zip(ctx, probs))]
            self.processed += len(results)
            self._latency_ms.append((time.perf_counter() - t0) * 1000 / max(len(readings), 1))
        return results

    def _commit(self, st: MachineState, r: dict, vec: np.ndarray, missing: np.ndarray, prob: float,
                feats: np.ndarray) -> dict:
        s = self.settings
        warming = st.warming_up
        signals = self._top_signals(vec)
        alert = self.alerts.evaluate(st.machine_id, prob, r["timestamp"], signals, warming)
        if prob < HEALTHY_PROB and not warming:
            self.drift.update(vec)
        if warming:
            status = "warming_up"
        elif prob >= s.alert_threshold:
            status = "alert"
        elif prob >= s.watch_threshold:
            status = "watch"
        else:
            status = "ok"
        point = {"t": r["timestamp"], "prob": round(prob, 4),
                 "values": {k: round(float(v), 3) for k, v in zip(SENSORS, vec)}}
        st.history.append(point)
        st.latest = {
            "machine_id": st.machine_id, "timestamp": r["timestamp"], "probability": round(prob, 4),
            "status": status, "values": point["values"],
            "missing_sensors": [k for k, m in zip(SENSORS, missing) if m],
            "data_quality": round(st.data_quality, 3), "top_signals": signals,
            "alert_active": st.machine_id in self.alerts.active_machines,
            "readings": st.n_readings,
        }
        return {"machine_id": st.machine_id, "probability": round(prob, 4), "status": status,
                "alert_triggered": alert is not None}

    def _top_signals(self, vec: np.ndarray, k: int = 3) -> list[str]:
        """Sensors furthest from the healthy fleet baseline (indicative, not a causal explanation)."""
        z = (vec - self._ref_mean) / self._ref_std
        order = np.argsort(-np.abs(z))[:k]
        return [f"{SENSORS[i]} ({z[i]:+.1f}σ)" for i in order if abs(z[i]) >= 1.5]

    # -- read side ---------------------------------------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            machines = []
            for mid in sorted(self.machines):
                st = self.machines[mid]
                if not st.latest:
                    continue
                machines.append({**st.latest, "prob_history": [p["prob"] for p in list(st.history)[-120:]]})
            drift = self.drift.status()
        return {"machines": machines, "drift": drift, "drift_flagged": [s for s, d in drift.items() if d["flagged"]]}

    def history(self, machine_id: str, limit: int) -> list[dict] | None:
        with self._lock:
            st = self.machines.get(machine_id)
            return None if st is None else list(st.history)[-limit:]

    def health(self) -> dict:
        lat = list(self._latency_ms)
        return {"status": "ok", "model_version": self.version, "uptime_s": round(time.time() - self.started),
                "readings_processed": self.processed, "machines": len(self.machines),
                "avg_latency_ms_per_reading": round(float(np.mean(lat)), 3) if lat else None}
