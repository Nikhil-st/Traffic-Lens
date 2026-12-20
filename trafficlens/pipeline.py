"""End-to-end processing of one camera stream or video file."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .analytics import AnalyticsEngine, FrameContext
from .config import AppConfig
from .detector import Detector, OnnxYoloDetector
from .events import EventBus, JsonlSink, SqliteSink, WebhookSink
from .render import Renderer
from .tracker import ByteTracker, Track

log = logging.getLogger(__name__)


def open_source(source: str) -> cv2.VideoCapture:
    src: int | str = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {source}")
    return cap


def is_live_stream(source: str) -> bool:
    return source.isdigit() or source.split("://")[0].lower() in {"rtsp", "rtsps", "rtmp", "http", "https"}


class StageTimer:
    """Per-stage latency in milliseconds, for p50/p95 reporting."""

    def __init__(self):
        self.samples: dict[str, list[float]] = defaultdict(list)

    def time(self, stage: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                timer.samples[stage].append((time.perf_counter() - self.t0) * 1000)

        return _Ctx()

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for k, v in self.samples.items():
            a = np.asarray(v)
            out[k] = {
                "mean_ms": round(float(a.mean()), 2),
                "p50_ms": round(float(np.percentile(a, 50)), 2),
                "p95_ms": round(float(np.percentile(a, 95)), 2),
                "n": len(v),
            }
        return out


@dataclass
class RunSummary:
    camera_id: str
    camera_name: str
    source: str
    version: str
    frames: int
    duration_s: float
    resolution: tuple[int, int]
    video_fps: float
    processing_fps: float
    realtime_factor: float
    provider: str
    unique_objects: dict[str, int]
    lines: list[dict]
    zones: list[dict]
    speed: dict | None
    events_by_type: dict[str, int]
    latency: dict[str, dict[str, float]]
    outputs: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    def __init__(self, cfg: AppConfig, detector: Detector | None = None):
        self.cfg = cfg
        m = cfg.model
        self.detector = detector or OnnxYoloDetector(
            m.path,
            m.input_size,
            conf=min(cfg.tracker.low_thresh, m.conf),
            iou=m.iou,
            classes=m.classes,
            providers=m.providers,
            threads=m.threads,
        )
        self.stop_flag = threading.Event()

    reconnect_attempts = 5

    def _reconnect(self, cap: cv2.VideoCapture, source: str) -> cv2.VideoCapture | None:
        """Live cameras drop out (network, power, NVR restarts): retry with exponential backoff."""
        cap.release()
        for attempt in range(self.reconnect_attempts):
            if self.stop_flag.is_set():
                return None
            delay = min(30.0, 2.0**attempt)
            log.warning(
                "stream lost, reconnecting in %.0fs (attempt %d/%d)",
                delay,
                attempt + 1,
                self.reconnect_attempts,
            )
            if self.stop_flag.wait(delay):
                return None
            new = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if new.isOpened():
                log.info("stream reconnected")
                return new
            new.release()
        log.error("stream did not come back after %d attempts", self.reconnect_attempts)
        return None

    def run(
        self,
        source: str | None = None,
        out_dir: str | Path | None = None,
        max_frames: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> RunSummary:
        cfg = self.cfg
        source = source or cfg.camera.source
        if not source:
            raise ValueError("No video source given (config camera.source or --source)")
        out = Path(out_dir or Path(cfg.output.dir) / f"{cfg.camera.id}_{time.strftime('%Y%m%d-%H%M%S')}")
        out.mkdir(parents=True, exist_ok=True)
        snaps = out / "snapshots"
        if cfg.output.save_snapshots:
            snaps.mkdir(exist_ok=True)

        cap = open_source(source)
        fps = cfg.camera.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not 1 <= fps <= 240:
            fps = 25.0
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if max_frames:
            total = min(total, max_frames) if total else max_frames

        sinks = []
        if cfg.output.jsonl:
            sinks.append(JsonlSink(out / "events.jsonl"))
        if cfg.output.sqlite:
            sinks.append(SqliteSink(out / "events.db"))
        webhook = (
            WebhookSink(cfg.output.webhook_url, cfg.output.webhook_timeout_s)
            if cfg.output.webhook_url
            else None
        )
        if webhook:
            sinks.append(webhook)
        bus = EventBus(sinks)

        stride = cfg.camera.frame_stride
        tracker = ByteTracker(
            fps / stride,
            low_thresh=cfg.tracker.low_thresh,
            high_thresh=cfg.model.conf,
            match_thresh=cfg.tracker.match_thresh,
            track_buffer_s=cfg.tracker.track_buffer_s,
            min_hits=cfg.tracker.min_hits,
        )
        engine = AnalyticsEngine(cfg, width, height)
        renderer = Renderer(engine, cfg.camera.name)
        names = self.detector.names

        writer = None
        raw_video = out / "annotated_raw.mp4"
        if cfg.output.save_video:
            writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        current: dict[str, np.ndarray] = {}

        def snapshot(track: Track, tag: str) -> str | None:
            if not cfg.output.save_snapshots or "frame" not in current:
                return None
            f = current["frame"]
            x1, y1, x2, y2 = track.xyxy
            mx, my = (x2 - x1) * 0.6 + 20, (y2 - y1) * 0.6 + 20
            crop = f[
                int(max(0, y1 - my)) : int(min(height, y2 + my)),
                int(max(0, x1 - mx)) : int(min(width, x2 + mx)),
            ]
            if crop.size == 0:
                return None
            crop = crop.copy()
            cv2.rectangle(
                crop,
                (int(x1 - max(0, x1 - mx)), int(y1 - max(0, y1 - my))),
                (int(x2 - max(0, x1 - mx)), int(y2 - max(0, y1 - my))),
                (0, 0, 255),
                2,
            )
            name = f"{tag}_{track.track_id}_{ctx.frame}.jpg"
            if not cv2.imwrite(str(snaps / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                log.warning("could not write snapshot %s", name)
                return None
            return f"snapshots/{name}"

        timer = StageTimer()
        frame_idx = 0
        tracks: list[Track] = []
        t_start = time.perf_counter()
        seen_events = 0
        ctx = FrameContext(0.0, 0, width, height, names, cfg.camera.id, bus, snapshot)
        try:
            while not self.stop_flag.is_set():
                with timer.time("decode"):
                    ok, frame = cap.read()
                if not ok and is_live_stream(source):
                    cap = self._reconnect(cap, source)
                    if cap is not None:
                        continue
                    cap = cv2.VideoCapture()  # gave up; released below
                if not ok or (max_frames and frame_idx >= max_frames):
                    break
                current["frame"] = frame
                ctx.t, ctx.frame = frame_idx / fps, frame_idx
                if frame_idx % stride == 0:
                    with timer.time("detect"):
                        dets = self.detector(frame)
                    with timer.time("track"):
                        tracks = tracker.update(dets, ctx.t)
                    with timer.time("analytics"):
                        engine.update(tracks, ctx)
                    for ev in bus.events[seen_events:]:
                        renderer.push_event(ev, ctx.t)
                    seen_events = len(bus.events)
                if writer is not None:
                    with timer.time("render"):
                        elapsed = time.perf_counter() - t_start
                        live_fps = (frame_idx + 1) / elapsed if elapsed > 0 else None
                        writer.write(renderer.draw(frame, tracks, ctx, live_fps))
                frame_idx += 1
                if progress and frame_idx % 10 == 0:
                    progress(frame_idx, total)
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            engine.finish(ctx.t)
            bus.close()

        wall = time.perf_counter() - t_start
        outputs = {}
        if writer is not None and raw_video.exists():
            outputs["video"] = _browser_friendly(raw_video, out / "annotated.mp4")
        if cfg.output.jsonl:
            outputs["events_jsonl"] = "events.jsonl"
        if cfg.output.sqlite:
            outputs["events_db"] = "events.db"

        counts_by_type: dict[str, int] = defaultdict(int)
        for ev in bus.events:
            counts_by_type[ev.type] += 1
        duration = frame_idx / fps
        summary = RunSummary(
            camera_id=cfg.camera.id,
            camera_name=cfg.camera.name,
            source=str(source),
            version=__version__,
            frames=frame_idx,
            duration_s=round(duration, 2),
            resolution=(width, height),
            video_fps=round(fps, 2),
            processing_fps=round(frame_idx / wall, 2) if wall else 0.0,
            realtime_factor=round(duration / wall, 2) if wall else 0.0,
            provider=getattr(self.detector, "provider", "custom"),
            unique_objects={k: len(v) for k, v in sorted(engine.class_seen.items())},
            lines=[
                {
                    "id": ln.cfg.id,
                    "name": ln.cfg.name,
                    "total": ln.total,
                    "counts": {d: dict(c) for d, c in ln.counts.items()},
                    "timeline": [list(x) for x in ln.timeline],
                }
                for ln in engine.lines
            ],
            zones=[
                {
                    "id": z.cfg.id,
                    "name": z.cfg.name,
                    "kind": z.cfg.kind,
                    "visitors": z.stats.visitors,
                    "max_occupancy": z.stats.max_occupancy,
                    "avg_occupancy": round(z.stats.avg_occupancy, 2),
                    "avg_dwell_s": round(float(np.mean(z.stats.dwell_times)), 1)
                    if z.stats.dwell_times
                    else 0.0,
                    "congestion_timeline": z.level_timeline if z.cfg.capacity else None,
                }
                for z in engine.zones
            ],
            speed=(
                {
                    "avg_kmh_by_class": {
                        k: round(float(np.median(v)), 1) for k, v in engine.speed.by_class.items()
                    },
                    "limit_kmh": cfg.speed.limit_kmh,
                }
                if engine.speed
                else None
            ),
            events_by_type=dict(counts_by_type),
            latency=timer.summary(),
            outputs=outputs,
        )
        if webhook:
            summary.outputs["webhook"] = (
                f"sent={webhook.sent} failed={webhook.failed} dropped={webhook.dropped}"
            )
        (out / "summary.json").write_text(json.dumps(summary.to_dict(), indent=2))
        summary.outputs["summary"] = "summary.json"
        if cfg.output.report:
            from .report import write_report

            write_report(out, summary, bus.events, cfg)
            summary.outputs["report"] = "report.html"
            (out / "summary.json").write_text(json.dumps(summary.to_dict(), indent=2))
        log.info(
            "processed %d frames in %.1fs (%.1f FPS) -> %s", frame_idx, wall, frame_idx / max(wall, 1e-9), out
        )
        self.out_dir = out
        return summary


def _browser_friendly(raw: Path, final: Path) -> str:
    """Re-encode OpenCV's mp4v output to H.264 so it plays in browsers and WhatsApp; keep raw if no ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(final),
        ]
        if subprocess.run(cmd, check=False).returncode == 0:
            raw.unlink(missing_ok=True)
            return final.name
    raw.rename(final)
    return final.name
