"""Tiny local webhook receiver for demos: logs every alert it receives.

    python -m pm.webhook_sink            # listens on :9000
    GET /alerts returns the alerts received so far.
"""
from __future__ import annotations

import json
import logging
import os
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
RECEIVED: deque = deque(maxlen=100)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            event = json.loads(body)
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return
        RECEIVED.appendleft(event)
        logging.info("WEBHOOK ALERT %s p=%s signals=%s", event.get("machine_id"), event.get("probability"),
                     event.get("top_signals"))
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        payload = json.dumps(list(RECEIVED)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args) -> None:  # silence default access log
        pass


if __name__ == "__main__":
    port = int(os.getenv("PORT", "9000"))
    logging.info("webhook sink listening on :%d", port)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
