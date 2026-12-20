"""REST API: upload a clip (or point at a stored camera config), get counts, events, report and video back.

Jobs run one at a time in a worker thread (inference is CPU/GPU bound; queueing beats thrashing).
Configuration comes from environment variables:
  TRAFFICLENS_CONFIG_DIR  directory with camera YAML files   (default: configs)
  TRAFFICLENS_DATA_DIR    where uploads and results are kept  (default: data/jobs)
  TRAFFICLENS_MAX_UPLOAD_MB                                   (default: 500)
  TRAFFICLENS_API_KEY     if set, required in the X-API-Key header
  TRAFFICLENS_MAX_SECONDS only the first N seconds of an upload are analysed (0 = all; for public demos)
  TRAFFICLENS_DETECT_FPS  cap detector runs per second of video (0 = use the config's frame_stride)
  TRAFFICLENS_JOBS_PER_HOUR  uploads allowed per client IP per hour (0 = unlimited)
  TRAFFICLENS_KEEP_JOBS   finished jobs kept on disk (oldest are deleted)
  TRAFFICLENS_DEMO_DIR    pre-computed demo run served at /demo (default: demo)
"""

from __future__ import annotations

import os
import queue
import re
import secrets
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import AppConfig
from .pipeline import Pipeline

CONFIG_DIR = Path(os.environ.get("TRAFFICLENS_CONFIG_DIR", "configs"))
DATA_DIR = Path(os.environ.get("TRAFFICLENS_DATA_DIR", "data/jobs"))
MAX_UPLOAD = int(os.environ.get("TRAFFICLENS_MAX_UPLOAD_MB", "500")) * 1024 * 1024
API_KEY = os.environ.get("TRAFFICLENS_API_KEY")
MAX_SECONDS = float(os.environ.get("TRAFFICLENS_MAX_SECONDS", "0"))
DETECT_FPS = float(os.environ.get("TRAFFICLENS_DETECT_FPS", "0"))
JOBS_PER_HOUR = int(os.environ.get("TRAFFICLENS_JOBS_PER_HOUR", "0"))
KEEP_JOBS = int(os.environ.get("TRAFFICLENS_KEEP_JOBS", "50"))
DEMO_DIR = Path(os.environ.get("TRAFFICLENS_DEMO_DIR", "demo"))
SAMPLE_VIDEO = Path(os.environ.get("TRAFFICLENS_SAMPLE_VIDEO", "samples/person-bicycle-car-detection.mp4"))
WEB_DIR = Path(__file__).parent / "web"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


@dataclass
class Job:
    id: str
    config_name: str
    video: Path
    out_dir: Path
    status: str = "queued"  # queued | running | done | failed | cancelled
    progress: float = 0.0
    error: str | None = None
    summary: dict | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    pipeline: Pipeline | None = None


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.completed = self.failed = 0
        self.frames_processed = 0
        self.recent: dict[str, list[float]] = {}
        threading.Thread(target=self._worker, name="job-worker", daemon=True).start()

    def submit(self, job: Job) -> None:
        with self.lock:
            self.jobs[job.id] = job
        self.q.put(job.id)

    def _worker(self) -> None:
        while True:
            job = self.jobs.get(self.q.get())
            if job is None or job.status == "cancelled":
                continue
            job.status = "running"
            try:
                cfg = AppConfig.load(CONFIG_DIR / f"{job.config_name}.yaml")
                cap = cv2.VideoCapture(str(job.video))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                readable = cap.isOpened()
                cap.release()
                if not readable:
                    raise ValueError("the uploaded file is not a readable video")
                max_frames = int(fps * MAX_SECONDS) if MAX_SECONDS > 0 else None
                if DETECT_FPS > 0:
                    cfg.camera.frame_stride = max(cfg.camera.frame_stride, min(10, round(fps / DETECT_FPS)))
                job.pipeline = Pipeline(cfg)

                def progress(done, total, job=job):
                    job.progress = round(done / total, 3) if total else 0.0

                summary = job.pipeline.run(
                    source=str(job.video), out_dir=job.out_dir, progress=progress, max_frames=max_frames
                )
                if job.pipeline.stop_flag.is_set():
                    job.status = "cancelled"
                else:
                    job.summary, job.status, job.progress = summary.to_dict(), "done", 1.0
                    self.completed += 1
                    self.frames_processed += summary.frames
            except Exception as exc:
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"
                self.failed += 1
            finally:
                job.finished = time.time()
                job.pipeline = None
                job.video.unlink(missing_ok=True)  # the upload is not needed once analysed
                self._prune()

    def _prune(self) -> None:
        """Keep disk bounded on small servers: delete the oldest finished jobs beyond KEEP_JOBS."""
        finished = sorted((j for j in self.jobs.values() if j.finished), key=lambda j: j.finished)
        for old in finished[: max(0, len(finished) - KEEP_JOBS)]:
            shutil.rmtree(old.video.parent, ignore_errors=True)
            self.jobs.pop(old.id, None)

    def allow(self, client: str) -> bool:
        """Simple sliding-window rate limit per client IP."""
        if JOBS_PER_HOUR <= 0:
            return True
        now = time.time()
        with self.lock:
            recent = [t for t in self.recent.get(client, []) if now - t < 3600]
            if len(recent) >= JOBS_PER_HOUR:
                self.recent[client] = recent
                return False
            self.recent[client] = [*recent, now]
            return True


manager = JobManager()
app = FastAPI(
    title="TrafficLens API",
    version=__version__,
    description="Traffic video analytics: counts, violations and congestion from camera footage.",
)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if API_KEY and not (x_api_key and secrets.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(401, "missing or invalid X-API-Key")


def _job(job_id: str) -> Job:
    job = manager.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


def _public(job: Job) -> dict:
    return {
        "id": job.id,
        "config": job.config_name,
        "status": job.status,
        "progress": job.progress,
        "error": job.error,
        "created": job.created,
        "finished": job.finished,
        "summary": job.summary,
        "links": {
            "events": f"/v1/jobs/{job.id}/events",
            "report": f"/v1/jobs/{job.id}/report",
            "video": f"/v1/jobs/{job.id}/video",
        },
    }


if DEMO_DIR.is_dir():
    app.mount("/demo", StaticFiles(directory=DEMO_DIR, html=True), name="demo")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "queued": manager.q.qsize()}


@app.get("/v1/limits")
def limits() -> dict:
    """What the public page tells visitors before they upload."""
    return {
        "max_upload_mb": MAX_UPLOAD // 1024 // 1024,
        "max_seconds": MAX_SECONDS or None,
        "jobs_per_hour": JOBS_PER_HOUR or None,
        "api_key_required": bool(API_KEY),
    }


@app.get("/v1/configs", dependencies=[Depends(require_key)])
def list_configs() -> list[dict]:
    out = []
    for p in sorted(CONFIG_DIR.glob("*.yaml")):
        try:
            c = AppConfig.load(p)
            out.append(
                {
                    "name": p.stem,
                    "camera": c.camera.name,
                    "lines": [ln.id for ln in c.lines],
                    "zones": [z.id for z in c.zones],
                }
            )
        except Exception as exc:
            out.append({"name": p.stem, "error": str(exc)})
    return out


@app.post("/v1/jobs", status_code=202, dependencies=[Depends(require_key)])
async def create_job(request: Request, config: str = Form(...), video: UploadFile = File(...)) -> dict:
    if not SAFE_NAME.match(config) or not (CONFIG_DIR / f"{config}.yaml").exists():
        raise HTTPException(400, f"unknown config '{config}'")
    ext = Path(video.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(415, f"unsupported video type '{ext}', use one of {sorted(VIDEO_EXT)}")
    if not manager.allow(_client_ip(request)):
        raise HTTPException(429, f"limit of {JOBS_PER_HOUR} uploads per hour reached, please try later")
    job_id = uuid.uuid4().hex[:12]
    job_dir = DATA_DIR / job_id
    job_dir.mkdir(parents=True)
    dest = job_dir / f"input{ext}"
    size = 0
    with open(dest, "wb") as fh:
        while chunk := await video.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD:
                fh.close()
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(413, f"file larger than {MAX_UPLOAD // 1024 // 1024} MB")
            fh.write(chunk)
    job = Job(job_id, config, dest, job_dir / "result")
    manager.submit(job)
    return _public(job)


@app.post("/v1/jobs/sample", status_code=202, dependencies=[Depends(require_key)])
def create_sample_job(request: Request, config: str = Form("parking_lot_demo")) -> dict:
    """Analyse the bundled sample clip on the server: lets visitors see live processing without a file."""
    if not SAFE_NAME.match(config) or not (CONFIG_DIR / f"{config}.yaml").exists():
        raise HTTPException(400, f"unknown config '{config}'")
    if not SAMPLE_VIDEO.exists():
        raise HTTPException(404, "no sample video on this server")
    if not manager.allow(_client_ip(request)):
        raise HTTPException(429, f"limit of {JOBS_PER_HOUR} runs per hour reached, please try later")
    job_id = uuid.uuid4().hex[:12]
    job_dir = DATA_DIR / job_id
    job_dir.mkdir(parents=True)
    dest = job_dir / f"input{SAMPLE_VIDEO.suffix}"
    shutil.copyfile(SAMPLE_VIDEO, dest)
    job = Job(job_id, config, dest, job_dir / "result")
    manager.submit(job)
    return _public(job)


@app.get("/v1/jobs", dependencies=[Depends(require_key)])
def list_jobs() -> list[dict]:
    return [_public(j) | {"summary": None} for j in sorted(manager.jobs.values(), key=lambda j: -j.created)]


@app.get("/v1/jobs/{job_id}", dependencies=[Depends(require_key)])
def get_job(job_id: str) -> dict:
    return _public(_job(job_id))


@app.delete("/v1/jobs/{job_id}", dependencies=[Depends(require_key)])
def cancel_job(job_id: str) -> dict:
    job = _job(job_id)
    if job.status in ("queued", "running"):
        job.status = "cancelled"
        if job.pipeline:
            job.pipeline.stop_flag.set()
    return _public(job)


@app.get("/v1/jobs/{job_id}/events", dependencies=[Depends(require_key)])
def get_events(
    job_id: str, type: str | None = None, severity: str | None = None, limit: int = 500
) -> list[dict]:
    import json

    job = _job(job_id)
    path = job.out_dir / "events.jsonl"
    if not path.exists():
        return []
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if type:
        events = [e for e in events if e["type"] == type]
    if severity:
        events = [e for e in events if e["severity"] == severity]
    return events[: max(1, min(limit, 5000))]


def _result_file(job_id: str, name: str, media: str) -> FileResponse:
    job = _job(job_id)
    if job.status != "done":
        raise HTTPException(409, f"job is {job.status}")
    path = job.out_dir / name
    if not path.exists():
        raise HTTPException(404, f"{name} not produced for this job")
    return FileResponse(path, media_type=media)


@app.get("/v1/jobs/{job_id}/report", dependencies=[Depends(require_key)])
def get_report(job_id: str) -> FileResponse:
    return _result_file(job_id, "report.html", "text/html")


@app.get("/v1/jobs/{job_id}/video", dependencies=[Depends(require_key)])
@app.get("/v1/jobs/{job_id}/annotated.mp4", dependencies=[Depends(require_key)], include_in_schema=False)
def get_video(job_id: str) -> FileResponse:
    return _result_file(job_id, "annotated.mp4", "video/mp4")


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    """Prometheus text format."""
    by_status: dict[str, int] = {}
    for j in manager.jobs.values():
        by_status[j.status] = by_status.get(j.status, 0) + 1
    lines = ["# HELP trafficlens_jobs Jobs by status", "# TYPE trafficlens_jobs gauge"]
    lines += [f'trafficlens_jobs{{status="{k}"}} {v}' for k, v in sorted(by_status.items())]
    lines += [
        "# HELP trafficlens_frames_processed_total Frames analysed",
        "# TYPE trafficlens_frames_processed_total counter",
        f"trafficlens_frames_processed_total {manager.frames_processed}",
    ]
    return "\n".join(lines) + "\n"
