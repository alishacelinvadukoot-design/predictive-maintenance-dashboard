"""Sensor stream simulator.

Each machine runs until failure, is repaired (``maintenance_reset``), and starts
a new life. Wear grows over the last 200-480 ticks of a
life, shifting all six sensors on top of a daily load cycle, per-machine
baselines and noise. The same physics generates both the labelled training
history and the live stream, so the model sees the distribution it was trained on.

Realism hooks: random missing values, multi-tick sensor dropouts, out-of-range
spikes, and optional fleet-wide calibration drift on one sensor.

Run as a stream:  python -m pm.simulator --api http://localhost:8000
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from pm.config import HORIZON_TICKS, SENSORS, TICK_MINUTES

log = logging.getLogger("pm.simulator")

DEGRADATION_ONSET = 360          # nominal ticks (60 h) over which wear becomes visible
ONSET_RANGE = (200, 480)         # per-life variation of the wear horizon
LIFE_RANGE = (600, 1500)         # ticks per life (100-250 h)

NOMINAL = {
    "temperature_c": 70.0, "vibration_mm_s": 2.0, "pressure_bar": 6.0,
    "rpm": 1480.0, "current_a": 32.0, "oil_debris_ppm": 15.0,
}
NOISE = {
    "temperature_c": 2.0, "vibration_mm_s": 0.4, "pressure_bar": 0.2,
    "rpm": 12.0, "current_a": 1.0, "oil_debris_ppm": 5.0,
}


@dataclass
class MachineSim:
    machine_id: str
    rng: np.random.Generator
    random_start: bool = False        # start mid-life (live demo) vs. brand new (history)
    missing_rate: float = 0.02
    spike_rate: float = 0.001
    dropout_rate: float = 0.002
    drift: dict[str, float] = field(default_factory=dict)   # sensor -> bias added per tick

    def __post_init__(self) -> None:
        self.base = {s: NOMINAL[s] * (1 + self.rng.normal(0, 0.03)) for s in SENSORS}
        self.tick = int(self.rng.integers(0, HORIZON_TICKS))   # daily-cycle phase
        self.global_ticks = 0
        self.lives_completed = 0
        self._dropouts: dict[str, int] = {}
        self._transient = 0              # ticks left in a harmless load transient
        self._new_life(initial=True)

    # -- life cycle ----------------------------------------------------------
    def _new_life(self, initial: bool = False) -> None:
        self.life = int(self.rng.integers(*LIFE_RANGE))
        # Not every failure looks the same: wear starts earlier/later and varies in severity.
        self.onset = int(self.rng.integers(*ONSET_RANGE))
        self.severity = float(self.rng.lognormal(0, 0.3))
        self.age = int(self.rng.integers(0, self.life - 20)) if (initial and self.random_start) else 0
        self._reset_flag = not initial

    # -- one reading ---------------------------------------------------------
    def step(self) -> dict:
        rul = self.life - self.age
        wear = self.severity * float(np.clip(1 - rul / self.onset, 0, 1)) ** 2
        if self._transient == 0 and self.rng.random() < 0.004:
            self._transient = int(self.rng.integers(3, 9))     # e.g. heavy batch: looks like wear, isn't
        transient = 1.0 if self._transient > 0 else 0.0
        self._transient = max(self._transient - 1, 0)
        load = 1 + 0.15 * np.sin(2 * np.pi * self.tick / HORIZON_TICKS)
        b = self.base
        clean = {
            "temperature_c": b["temperature_c"] + 20 * (load - 1) + 18 * wear + 4 * transient,
            "vibration_mm_s": b["vibration_mm_s"] + 3.5 * wear + 1.0 * transient,
            "pressure_bar": b["pressure_bar"] - 1.2 * wear,
            "rpm": b["rpm"] + 40 * (load - 1) - 60 * wear,
            "current_a": b["current_a"] * load + 6 * wear + 2 * transient,
            "oil_debris_ppm": b["oil_debris_ppm"] + 45 * wear,
        }
        values: dict[str, float | None] = {}
        for s in SENSORS:
            v = clean[s] + self.rng.normal(0, NOISE[s]) + self.drift.get(s, 0.0) * self.global_ticks
            values[s] = max(v, 0.0)
        values = self._corrupt(values)

        record = {
            "machine_id": self.machine_id,
            "values": values,
            "maintenance_reset": self._reset_flag,
            "rul_ticks": rul,                 # ground truth, never sent to the API
            "life_index": self.lives_completed,
        }
        self._reset_flag = False
        self.age += 1
        self.tick += 1
        self.global_ticks += 1
        if self.age >= self.life:
            self.lives_completed += 1
            self._new_life()
        return record

    def _corrupt(self, values: dict) -> dict:
        for s in SENSORS:
            if self._dropouts.get(s, 0) > 0:
                self._dropouts[s] -= 1
                values[s] = None
            elif self.rng.random() < self.dropout_rate:
                self._dropouts[s] = int(self.rng.integers(3, 8))
                values[s] = None
            elif self.rng.random() < self.missing_rate:
                values[s] = None
            elif self.rng.random() < self.spike_rate:
                values[s] = 9999.0   # out-of-range spike; the pipeline must reject it
        return values


# ---- Historical labelled data ----------------------------------------------
def generate_history(n_machines: int = 40, lives_per_machine: int = 2, seed: int = 42,
                     missing_rate: float = 0.02) -> pd.DataFrame:
    """Run-to-failure history. label = 1 when failure occurs within the next 24 h."""
    root = np.random.default_rng(seed)
    rows: list[dict] = []
    for m in range(n_machines):
        sim = MachineSim(f"H-{m:03d}", np.random.default_rng(root.integers(2**32)),
                         missing_rate=missing_rate)
        while sim.lives_completed < lives_per_machine:
            rec = sim.step()
            rows.append({
                "machine_id": sim.machine_id,
                "life_id": f"{sim.machine_id}-{rec['life_index']}",
                **rec["values"],
                "rul_ticks": rec["rul_ticks"],
                "label": int(rec["rul_ticks"] <= HORIZON_TICKS),
            })
    return pd.DataFrame(rows)


# ---- Live stream -------------------------------------------------------------
def _wait_for_api(api: str, timeout: float = 120.0) -> None:
    import requests
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{api}/health", timeout=3).ok:
                return
        except requests.RequestException:
            pass
        log.info("waiting for API at %s ...", api)
        time.sleep(2)
    raise SystemExit(f"API at {api} not reachable after {timeout:.0f}s")


def stream(api: str, machines: int, tick_seconds: float, seed: int, missing_rate: float,
           drift: dict[str, float], max_ticks: int | None) -> None:
    import requests
    _wait_for_api(api)
    root = np.random.default_rng(seed)
    sims = [MachineSim(f"M-{i + 1:02d}", np.random.default_rng(root.integers(2**32)),
                       random_start=True, missing_rate=missing_rate, drift=drift)
            for i in range(machines)]
    sim_time = datetime.now(timezone.utc).replace(microsecond=0)
    session = requests.Session()
    sent = 0
    log.info("streaming %d machines every %.2fs to %s (drift=%s)", machines, tick_seconds, api, drift or "none")
    while max_ticks is None or sent < max_ticks:
        t0 = time.time()
        sim_time += timedelta(minutes=TICK_MINUTES)
        batch = []
        for sim in sims:
            rec = sim.step()
            batch.append({"machine_id": rec["machine_id"], "timestamp": sim_time.isoformat(),
                          "sensors": rec["values"], "maintenance_reset": rec["maintenance_reset"]})
        try:
            session.post(f"{api}/api/ingest", json={"readings": batch}, timeout=10).raise_for_status()
        except requests.RequestException as exc:
            log.warning("ingest failed: %s", exc)
        sent += 1
        time.sleep(max(0.0, tick_seconds - (time.time() - t0)))


def _parse_drift(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        sensor, _, rate = item.partition(":")
        if sensor not in SENSORS:
            raise SystemExit(f"unknown sensor for --drift: {sensor}")
        out[sensor] = float(rate)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--machines", type=int, default=5)
    p.add_argument("--tick-seconds", type=float, default=1.0, help="wall-clock seconds per 10-minute reading")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--missing-rate", type=float, default=0.02)
    p.add_argument("--drift", action="append", default=[], metavar="SENSOR:PER_TICK",
                   help="inject fleet-wide calibration drift, e.g. temperature_c:0.04")
    p.add_argument("--max-ticks", type=int, default=None)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    stream(a.api, a.machines, a.tick_seconds, a.seed, a.missing_rate, _parse_drift(a.drift), a.max_ticks)


if __name__ == "__main__":
    main()
