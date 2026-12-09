"""Alert decisioning and delivery (webhook, email, log).

Decisioning (``AlertManager``): an alert fires when the failure probability stays at or
above the threshold for N consecutive readings. It then stays *latched* for that machine
(no repeat spam) until the probability falls below ``threshold * hysteresis`` or the
machine is serviced. A still-active alert is re-sent after ``renotify_seconds``.

Delivery (``Notifier`` subclasses) runs on a small thread pool so a slow webhook or SMTP
server can never block ingestion. Webhook delivery retries with exponential backoff.
"""
from __future__ import annotations

import json
import logging
import smtplib
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

import requests

from pm.config import Settings

log = logging.getLogger("pm.alerts")


# ---- Delivery channels --------------------------------------------------------
class Notifier:
    name = "base"

    def send(self, event: dict) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class WebhookNotifier(Notifier):
    """POSTs the alert as JSON. Works with Slack/Teams/PagerDuty-style endpoints or any SMS gateway."""
    name = "webhook"

    def __init__(self, url: str, attempts: int = 3, timeout: float = 5.0):
        self.url, self.attempts, self.timeout = url, attempts, timeout

    def send(self, event: dict) -> None:
        delay = 0.5
        for attempt in range(1, self.attempts + 1):
            try:
                requests.post(self.url, json=event, timeout=self.timeout).raise_for_status()
                return
            except requests.RequestException as exc:
                if attempt == self.attempts:
                    raise
                log.warning("webhook attempt %d/%d failed (%s); retrying in %.1fs", attempt, self.attempts, exc, delay)
                time.sleep(delay)
                delay *= 2


class EmailNotifier(Notifier):
    name = "email"

    def __init__(self, s: Settings):
        self.s = s

    def send(self, event: dict) -> None:
        msg = EmailMessage()
        msg["Subject"] = f"[ALERT] {event['machine_id']} failure risk {event['probability']:.0%}"
        msg["From"], msg["To"] = self.s.email_from, self.s.email_to
        msg.set_content(
            f"Machine {event['machine_id']} is predicted to fail within 24 hours.\n"
            f"Failure probability: {event['probability']:.1%} (threshold {event['threshold']:.0%})\n"
            f"Reading time: {event['timestamp']}\n"
            f"Top signals: {', '.join(event['top_signals']) or 'n/a'}\n"
            f"Alert id: {event['id']}\n"
        )
        with smtplib.SMTP(self.s.smtp_host, self.s.smtp_port, timeout=10) as smtp:
            if self.s.smtp_starttls:
                smtp.starttls()
            if self.s.smtp_user:
                smtp.login(self.s.smtp_user, self.s.smtp_password)
            smtp.send_message(msg)


def build_notifiers(s: Settings) -> list[Notifier]:
    notifiers: list[Notifier] = []
    if s.webhook_url:
        notifiers.append(WebhookNotifier(s.webhook_url))
    if s.smtp_host and s.email_to:
        notifiers.append(EmailNotifier(s))
    return notifiers


# ---- Decisioning --------------------------------------------------------------
class AlertManager:
    def __init__(self, s: Settings, notifiers: list[Notifier] | None = None):
        self.s = s
        self.notifiers = notifiers if notifiers is not None else build_notifiers(s)
        self.history: deque[dict] = deque(maxlen=200)
        self._streak: dict[str, int] = {}
        self._active: dict[str, dict] = {}
        self._last_sent: dict[str, float] = {}
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="notify")
        self._lock = threading.Lock()
        self._log_path = Path(s.alert_log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def active_machines(self) -> set[str]:
        return set(self._active)

    def evaluate(self, machine_id: str, prob: float, timestamp: str, top_signals: list[str],
                 warming_up: bool = False) -> dict | None:
        """Feed one prediction; returns the alert event if a notification was triggered."""
        if warming_up:
            return None
        s = self.s
        if machine_id in self._active:
            if prob < s.alert_threshold * s.alert_hysteresis:
                self._resolve(machine_id, "probability recovered")
                return None
            if time.time() - self._last_sent[machine_id] >= s.alert_renotify_seconds:
                return self._fire(machine_id, prob, timestamp, top_signals, repeat=True)
            return None
        self._streak[machine_id] = self._streak.get(machine_id, 0) + 1 if prob >= s.alert_threshold else 0
        if self._streak[machine_id] >= s.alert_consecutive:
            return self._fire(machine_id, prob, timestamp, top_signals)
        return None

    def reset_machine(self, machine_id: str, reason: str = "maintenance performed") -> None:
        self._streak.pop(machine_id, None)
        if machine_id in self._active:
            self._resolve(machine_id, reason)

    def send_test(self) -> dict:
        event = self._fire("TEST-MACHINE", 0.99, datetime.now(timezone.utc).isoformat(), ["test"], test=True)
        self._active.pop("TEST-MACHINE", None)
        return event

    # -- internals -------------------------------------------------------------
    def _fire(self, machine_id: str, prob: float, timestamp: str, top_signals: list[str],
              repeat: bool = False, test: bool = False) -> dict:
        event = {
            "id": uuid.uuid4().hex[:12], "type": "failure_risk", "machine_id": machine_id,
            "probability": round(prob, 4), "threshold": self.s.alert_threshold,
            "timestamp": timestamp, "fired_at": datetime.now(timezone.utc).isoformat(),
            "top_signals": top_signals, "repeat": repeat, "test": test,
            "status": "active", "deliveries": [],
        }
        self._active[machine_id] = event
        self._last_sent[machine_id] = time.time()
        with self._lock:
            self.history.appendleft(event)
        self._append_log(event)
        log.warning("ALERT %s p=%.2f signals=%s", machine_id, prob, top_signals)
        for n in self.notifiers:
            self._pool.submit(self._deliver, n, event)
        return event

    def _resolve(self, machine_id: str, reason: str) -> None:
        event = self._active.pop(machine_id, None)
        if event:
            event["status"] = "resolved"
            event["resolved_reason"] = reason
            event["resolved_at"] = datetime.now(timezone.utc).isoformat()
            self._append_log({"type": "resolved", "id": event["id"], "machine_id": machine_id, "reason": reason,
                              "resolved_at": event["resolved_at"]})
        self._streak.pop(machine_id, None)

    def _deliver(self, notifier: Notifier, event: dict) -> None:
        try:
            notifier.send(event)
            event["deliveries"].append({"channel": notifier.name, "ok": True})
        except Exception as exc:  # noqa: BLE001 - delivery must never crash the service
            log.error("%s delivery failed for alert %s: %s", notifier.name, event["id"], exc)
            event["deliveries"].append({"channel": notifier.name, "ok": False, "error": str(exc)[:200]})

    def _append_log(self, record: dict) -> None:
        try:
            with self._lock, self._log_path.open("a") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        except OSError as exc:
            log.error("could not write alert log: %s", exc)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)
