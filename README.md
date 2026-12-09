# Predictive Maintenance Dashboard with Real-Time Alerts

End-to-end predictive maintenance for industrial equipment: a streaming sensor source, a
24-hour failure classifier, a live dashboard, automated alerts (webhook + email), and a
Dockerised deployment with a runbook.

![dashboard](docs/dashboard.png)

## Requirements coverage

| Requirement | Where |
|---|---|
| Streaming ingestion, ≥ 5 sensor metrics | `src/pm/simulator.py` streams **6 metrics** (temperature, vibration, pressure, speed, current, oil debris) from 5+ machines to `POST /api/ingest`. A Kafka swap-in is described under *Production notes*. |
| Binary classifier, failure within 24 h | `src/pm/train.py`: Random Forest, labels = "fails within the next 24 h", evaluated on **held-out machines**. |
| Real-time dashboard | Custom web app served by the API at `/`: live sensor values, failure probability, alert status and feed. |
| Alerting above a threshold (0.7) | `src/pm/alerts.py`: webhook and email, debounced, latched, retried, never blocks ingestion. |
| Docker + runbook | `Dockerfile`, `docker-compose.yml`, and the runbook below. |
| Robust to missing data, drift, high velocity | See *Robustness* below. |

## Architecture

```
 simulator (or Kafka consumer / PLC gateway)
        │  POST /api/ingest   (batches of readings)
        ▼
 ┌──────────────────────── api container ─────────────────────────┐
 │ validate → impute → rolling features → Random Forest → P(fail) │
 │                                    │                           │
 │            drift monitor ◄─────────┤                           │
 │                                    ▼                           │
 │                         AlertManager ──► webhook / email       │
 │                                    │                           │
 │   GET /api/state, /api/history ◄───┘      alerts.jsonl (volume)│
 └───────────────▲────────────────────────────────────────────────┘
                 │ polls every 1 s
            dashboard (browser)

 trainer container (one-shot) ──► models volume ──► api (read-only)
```

## Runbook

### 1. Prerequisites
Docker 24+ with Compose 2.24 or newer, and free port 8000. About 1 GB of disk for the image.

### 2. Deploy
```bash
cp .env.example .env        # optional: set a webhook URL or SMTP details
docker compose up --build -d
docker compose logs -f trainer     # wait for "saved /models/model.joblib" (about 30-60 s)
```
Compose runs four services in order: `trainer` (trains the model, exits) → `api` (waits for a
healthy model load) → `simulator` (starts streaming) and `webhook-sink` (demo alert receiver).

### 3. Verify
```bash
curl localhost:8000/health                      # {"status":"ok","model_version":...}
open http://localhost:8000                      # dashboard (machines appear within ~2 s)
curl -X POST localhost:8000/api/test-alert      # pushes a synthetic alert through every channel
docker compose logs webhook-sink                # shows "WEBHOOK ALERT ..." lines
```
Simulated machines start at random points in their life, so the first real alert usually
appears within one to three minutes.

### 4. Configure alert channels
Set values in `.env`, then `docker compose up -d api`.

| Variable | Default | Meaning |
|---|---|---|
| `ALERT_THRESHOLD` | `0.7` | Failure probability that triggers an alert |
| `ALERT_CONSECUTIVE` | `2` | Consecutive readings above threshold required (debounce) |
| `ALERT_HYSTERESIS` | `0.8` | Alert clears when probability < threshold × this |
| `ALERT_RENOTIFY_SECONDS` | `1800` | Re-send while an alert stays active |
| `ALERT_WEBHOOK_URL` | demo sink | Slack / Teams / PagerDuty incoming webhook, or an SMS gateway endpoint |
| `SMTP_HOST`, `ALERT_EMAIL_TO` (+ `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_STARTTLS`, `ALERT_EMAIL_FROM`) | off | Email alerts; enabled when host and recipient are set |
| `DRIFT_THRESHOLD` | `1.0` | Sensor-drift flag, in training standard deviations |
| `SIM_MACHINES`, `SIM_TICK_SECONDS` | `5`, `1.0` | Simulator size and speed (1 tick = 10 simulated minutes) |

SMS: point `ALERT_WEBHOOK_URL` at an SMS gateway (e.g. a Twilio Function) that accepts the JSON payload.

Alert payload:
```json
{"id":"3f9c…","type":"failure_risk","machine_id":"M-03","probability":0.8123,"threshold":0.7,
 "timestamp":"2026-12-09T09:20:00+00:00","top_signals":["oil_debris_ppm (+3.3σ)","vibration_mm_s (+3.0σ)"],
 "status":"active","repeat":false}
```

### 5. Operate
| Task | Command |
|---|---|
| Logs | `docker compose logs -f api` |
| Stop / start | `docker compose stop` / `docker compose start` |
| Retrain the model | `docker compose run --rm trainer && docker compose restart api` |
| View alert history | `docker compose exec api tail -n 20 /data/alerts.jsonl` |
| Health / throughput | `curl localhost:8000/health` |
| Full reset (deletes model and alert log) | `docker compose down -v` |

The API is stateless between restarts except for `alerts.jsonl`; after a restart each machine
"warms up" for 12 readings (no alerts during warm-up) while its feature window refills.

### 6. Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `api` exits with "model not found" | Trainer failed or has not finished: `docker compose logs trainer`. |
| Dashboard shows "disconnected" | API down or restarting: `docker compose ps`, `docker compose logs api`. |
| No alerts appear | Normal for the first minutes. Speed up with `SIM_TICK_SECONDS=0.2`, or check `POST /api/test-alert`. |
| Webhook shows `✗` in the alert feed | Endpoint unreachable. Delivery retries 3× with backoff; the error is in `/api/alerts` and the API log. |
| Orange "possible sensor drift" banner | The healthy fleet's readings have shifted from the training baseline. Recalibrate the sensor, or retrain on recent data. |
| "model feature schema does not match code" | Model file is from an older code version. Retrain. |

### 7. Run without Docker
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src
python -m pm.train --out models/model.joblib
python -m pm.webhook_sink &                                    # optional demo receiver
ALERT_WEBHOOK_URL=http://localhost:9000/alert uvicorn pm.service:app --port 8000 &
python -m pm.simulator --api http://localhost:8000
pytest                                                          # 14 tests
```
Try sensor drift: `python -m pm.simulator --drift temperature_c:0.03` (fleet-wide calibration drift).

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/ingest` | `{"readings":[{"machine_id","timestamp","sensors":{...},"maintenance_reset":false}]}` (1-5000 per call) |
| `GET /api/state` | Latest reading, probability, status, data quality and drift for every machine |
| `GET /api/history/{machine_id}?limit=150` | Recent sensor values and probabilities |
| `GET /api/alerts?limit=50` | Alert feed with delivery results |
| `POST /api/test-alert` | Fire a synthetic alert through all channels |
| `GET /health` | Liveness, model version, throughput counters |
| `GET /docs` | Interactive OpenAPI docs |

## Model

- **Data:** 40 simulated machines × 2 run-to-failure lives (about 82k readings, 14 % positive). One reading = 10 minutes; label = 1 when the machine fails within the next 144 readings (24 h).
- **Features (30):** per sensor, the raw value, 1-hour mean and std, 8-hour mean, and short-vs-long trend.
- **Model:** Random Forest (120 trees, balanced class weights). Held-out machines are never seen in training; the deployed model is refit on all data.

Holdout results (`docs/metrics.json`):

| Metric | Value |
|---|---|
| ROC-AUC / PR-AUC | 0.975 / 0.910 |
| Precision / recall at threshold 0.7 | 0.865 / 0.749 (per reading) |
| Failures alerted before they happened (0.7, 2 consecutive) | 20 of 20 |
| Median time from first alert to failure | 23.3 h (the label window is 24 h) |
| False alert episodes | 31 in the holdout, about 11 per 1000 healthy machine-hours |

Top drivers: oil debris and vibration long-window means, then pressure and temperature.

**Read these numbers with care.** The data is simulated, so they show that the pipeline works
and how the alert rule behaves, not what you will get on a real plant. Real data needs
retraining; expect lower scores. The false-alert rate is the main tuning lever: raise
`ALERT_THRESHOLD` or `ALERT_CONSECUTIVE` for fewer alerts at the cost of later warning.

## Robustness

- **Missing data / bad readings:** null, non-numeric and out-of-range values (for example a 9999 spike) are rejected per sensor and imputed with the last good value, falling back to the training median. The dashboard marks estimated values and shows data quality per machine. Training uses the same imputation, with 2 % random gaps, multi-reading dropouts and spikes in the data.
- **Sensor drift:** the drift monitor compares recent *healthy* readings (probability < 0.3) against the training baseline and raises a banner when a sensor shifts by ≥ 1 standard deviation. It is fleet-level, so it will not catch drift on a single machine.
- **Training/serving consistency:** a test checks that the streaming numpy features equal the batch pandas features, including imputation.
- **Alert noise:** debounce (2 consecutive readings), latch with hysteresis, no alerts during warm-up, and an alert clears automatically when the machine reports `maintenance_reset`.
- **Delivery failures:** notifications run on a thread pool with retries; a dead webhook or SMTP server cannot slow or crash ingestion, and failures are recorded on the alert.
- **High velocity:** features are computed with numpy on a 48-reading window and a whole batch is scored in one model call. Measured on one worker in the sandbox this was built in: about **9,000 readings/s** in batches of 1,000 across 200 machines, about 100 single-reading requests/s.

## Production notes

- **Kafka:** the engine does not care where readings come from. Replace the simulator with a consumer that batches messages and calls `Engine.process(...)` (in-process) or posts to `/api/ingest`. A Kafka service in Compose was left out to keep the demo to a single command.
- **Scale-out:** per-machine state is in memory, so run one API replica per machine shard (partition Kafka by `machine_id`), or move state to Redis.
- **Persistence:** history for the dashboard is in memory (last 400 readings per machine). Store readings and predictions in a time-series database if you need long-term charts or retraining data.
- **Security:** the API has no authentication or TLS. Put it behind a reverse proxy with both before exposing it, and do not commit `.env`.
- **Docker note:** the compose file passes `docker compose config` validation; this project was developed and tested without a Docker daemon, so run step 2 once to confirm the image builds in your environment.

## Layout

```
src/pm/config.py         constants, env settings
src/pm/simulator.py      sensor physics, history generator, stream client
src/pm/features.py       cleaning + feature engineering (batch and streaming)
src/pm/train.py          training, holdout and alert-episode evaluation
src/pm/engine.py         per-machine state, scoring, drift monitor
src/pm/alerts.py         alert rules, webhook/email delivery
src/pm/service.py        FastAPI app
src/pm/static/           dashboard (Chart.js is vendored, so it works offline)
src/pm/webhook_sink.py   demo alert receiver
tests/test_pipeline.py   14 tests
```
