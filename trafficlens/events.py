"""Events and where they go: JSON Lines file, SQLite, and an HTTP webhook (e.g. a city command centre)."""

from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

SEVERITY = {
    "line_crossing": "info",
    "zone_enter": "info",
    "zone_exit": "info",
    "congestion_change": "warning",
    "illegal_parking": "warning",
    "zone_intrusion": "warning",
    "wrong_way": "critical",
    "overspeed": "critical",
}


@dataclass
class Event:
    type: str
    camera_id: str
    video_time_s: float
    frame: int
    track_id: int | None = None
    object_class: str | None = None
    where: str | None = None  # line / zone id
    details: dict = field(default_factory=dict)
    snapshot: str | None = None
    wall_time: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def severity(self) -> str:
        return SEVERITY.get(self.type, "info")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity
        return d


class EventSink:
    def emit(self, event: Event) -> None: ...

    def close(self) -> None: ...


class JsonlSink(EventSink):
    def __init__(self, path: Path):
        self.fh = open(path, "a", encoding="utf-8")  # noqa: SIM115 - kept open for the run, closed in close()

    def emit(self, event: Event) -> None:
        self.fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


class SqliteSink(EventSink):
    """One row per event, indexed for the queries an operator actually runs (by type, by time)."""

    def __init__(self, path: Path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY, type TEXT NOT NULL, severity TEXT NOT NULL, camera_id TEXT NOT NULL,
                video_time_s REAL, frame INTEGER, track_id INTEGER, object_class TEXT, location TEXT,
                details TEXT, snapshot TEXT, wall_time TEXT)"""
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_events_type_time ON events(type, video_time_s)")
        self.db.commit()

    def emit(self, e: Event) -> None:
        self.db.execute(
            "INSERT INTO events (type, severity, camera_id, video_time_s, frame, track_id, object_class, "
            "location, details, snapshot, wall_time) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                e.type,
                e.severity,
                e.camera_id,
                e.video_time_s,
                e.frame,
                e.track_id,
                e.object_class,
                e.where,
                json.dumps(e.details),
                e.snapshot,
                e.wall_time,
            ),
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()


class WebhookSink(EventSink):
    """POSTs warning/critical events as JSON from a background thread, so a slow server never stalls video.

    Retries with exponential backoff; if the queue fills up (server down for long), the oldest events are
    dropped and counted, never blocking the pipeline.
    """

    def __init__(
        self, url: str, timeout_s: float = 3.0, min_severity: str = "warning", max_queue: int = 1000
    ):
        self.url, self.timeout = url, timeout_s
        order = ["info", "warning", "critical"]
        self.allowed = set(order[order.index(min_severity) :])
        self.q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.sent = self.failed = self.dropped = 0
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="webhook", daemon=True)
        self.thread.start()

    def emit(self, event: Event) -> None:
        if event.severity not in self.allowed:
            return
        try:
            self.q.put_nowait(event.to_dict())
        except queue.Full:
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self.q.put_nowait(event.to_dict())

    def _post(self, payload: dict) -> None:
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "trafficlens/1.0"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            if resp.status >= 300:
                raise OSError(f"HTTP {resp.status}")

    def _run(self) -> None:
        while not (self._stop.is_set() and self.q.empty()):
            try:
                payload = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            for attempt in range(3):
                try:
                    self._post(payload)
                    self.sent += 1
                    break
                except Exception as exc:  # network errors must never crash analytics
                    if attempt == 2:
                        self.failed += 1
                        log.warning("webhook failed for %s event: %s", payload.get("type"), exc)
                    else:
                        time.sleep(0.5 * 2**attempt)

    def close(self) -> None:
        self._stop.set()
        self.thread.join(timeout=self.timeout * 3 + 2)


class EventBus(EventSink):
    """Fans events out to every sink and keeps them in memory for the summary and report."""

    def __init__(self, sinks: list[EventSink] | None = None):
        self.sinks = sinks or []
        self.events: list[Event] = []

    def emit(self, event: Event) -> None:
        self.events.append(event)
        for s in self.sinks:
            try:
                s.emit(event)
            except Exception:  # one broken sink must not stop the others
                log.exception("event sink %s failed", type(s).__name__)

    def close(self) -> None:
        for s in self.sinks:
            s.close()
