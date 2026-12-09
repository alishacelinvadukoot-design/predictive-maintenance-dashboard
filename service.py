"""FastAPI app: ingestion, model serving, live state for the dashboard, alert feed.

    uvicorn pm.service:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pm.alerts import AlertManager
from pm.config import SENSORS, Settings
from pm.engine import Engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("pm.service")
STATIC = Path(__file__).parent / "static"


class ReadingIn(BaseModel):
    machine_id: str = Field(min_length=1, max_length=64)
    timestamp: datetime | None = None
    sensors: dict[str, float | None] = Field(description="Any subset of the configured sensors; null/missing = unavailable")
    maintenance_reset: bool = Field(False, description="True on the first reading after the machine was serviced")


class IngestRequest(BaseModel):
    readings: list[ReadingIn] = Field(min_length=1, max_length=5000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    if not Path(settings.model_path).exists():
        raise RuntimeError(f"model not found at {settings.model_path}; run `python -m pm.train` first")
    app.state.settings = settings
    app.state.alerts = AlertManager(settings)
    app.state.engine = Engine(settings, app.state.alerts)
    log.info("model %s loaded; alert threshold %.2f; channels: %s", app.state.engine.version,
             settings.alert_threshold, [n.name for n in app.state.alerts.notifiers] or "log only")
    yield
    app.state.alerts.shutdown()


app = FastAPI(title="Predictive Maintenance", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return app.state.engine.health()


@app.post("/api/ingest")
def ingest(body: IngestRequest) -> dict:
    now = datetime.now(timezone.utc).isoformat()
    readings = [{"machine_id": r.machine_id,
                 "timestamp": r.timestamp.isoformat() if r.timestamp else now,
                 "sensors": {k: v for k, v in r.sensors.items() if k in SENSORS},
                 "maintenance_reset": r.maintenance_reset} for r in body.readings]
    results = app.state.engine.process(readings)
    return {"processed": len(results), "results": results}


@app.get("/api/state")
def state() -> dict:
    s: Settings = app.state.settings
    snap = app.state.engine.snapshot()
    return {"server_time": datetime.now(timezone.utc).isoformat(), "threshold": s.alert_threshold,
            "watch_threshold": s.watch_threshold, "sensors": list(SENSORS),
            "active_alerts": len(app.state.alerts.active_machines),
            "channels": [n.name for n in app.state.alerts.notifiers], **snap}


@app.get("/api/history/{machine_id}")
def history(machine_id: str, limit: int = Query(150, ge=1, le=400)) -> dict:
    points = app.state.engine.history(machine_id, limit)
    if points is None:
        raise HTTPException(404, f"unknown machine {machine_id}")
    return {"machine_id": machine_id, "points": points}


@app.get("/api/alerts")
def alerts(limit: int = Query(50, ge=1, le=200)) -> dict:
    return {"alerts": list(app.state.alerts.history)[:limit]}


@app.post("/api/test-alert")
def test_alert() -> dict:
    """Push a synthetic alert through every configured channel to verify the wiring."""
    event = app.state.alerts.send_test()
    return {"sent_to": [n.name for n in app.state.alerts.notifiers] or ["log only"], "alert_id": event["id"]}
