"""Command line: run a camera config, draw a coordinate grid, benchmark the model, serve the API."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def _progress(done: int, total: int) -> None:
    if total:
        pct = 100 * done / total
        bar = "#" * int(pct / 4)
        sys.stderr.write(f"\r  [{bar:<25}] {pct:5.1f}%  {done}/{total} frames")
    else:
        sys.stderr.write(f"\r  {done} frames")
    sys.stderr.flush()


def cmd_run(a) -> int:
    from .config import AppConfig
    from .pipeline import Pipeline

    cfg = AppConfig.load(a.config)
    if a.model:
        cfg.model.path = a.model
    if a.no_video:
        cfg.output.save_video = False
    if a.webhook:
        cfg.output.webhook_url = a.webhook
    summary = Pipeline(cfg).run(source=a.source, out_dir=a.out, max_frames=a.max_frames, progress=_progress)
    sys.stderr.write("\n")
    print(
        f"\nProcessed {summary.frames} frames ({summary.duration_s}s) at {summary.processing_fps} FPS "
        f"[{summary.realtime_factor}x real time] on {summary.provider}"
    )
    for ln in summary.lines:
        dirs = ", ".join(f"{d}: {sum(c.values())}" for d, c in ln["counts"].items())
        print(f"  line {ln['name']}: {ln['total']} ({dirs})")
    print(f"  objects: {summary.unique_objects}")
    print(f"  events:  {summary.events_by_type}")
    out = Path(a.out) if a.out else None
    print(f"\nOutputs in {out or 'runs/'}: " + ", ".join(summary.outputs.values()))
    return 0


def cmd_grid(a) -> int:
    """Save one frame with a 0.1 grid so lines and zones can be read off as normalised coordinates."""
    from .pipeline import open_source

    cap = open_source(a.source)
    if a.time:
        cap.set(cv2.CAP_PROP_POS_MSEC, a.time * 1000)
    ok, f = cap.read()
    cap.release()
    if not ok:
        print("could not read a frame", file=sys.stderr)
        return 1
    h, w = f.shape[:2]
    for i in range(1, 10):
        x, y = int(w * i / 10), int(h * i / 10)
        cv2.line(f, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.line(f, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(
            f, f"{i / 10:.1f}", (x + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            f, f"{i / 10:.1f}", (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA
        )
    cv2.imwrite(a.out, f)
    print(f"saved {a.out} ({w}x{h})")
    return 0


def cmd_benchmark(a) -> int:
    """Model latency on this machine: warm-up, then N timed runs on a real frame (or noise)."""
    from .detector import OnnxYoloDetector

    det = OnnxYoloDetector(a.model, input_size=a.imgsz, conf=0.25, threads=a.threads)
    if a.source:
        from .pipeline import open_source

        cap = open_source(a.source)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return 1
    else:
        frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    for _ in range(5):
        det(frame)
    times = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        det(frame)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.asarray(times)
    result = {
        "model": Path(a.model).name,
        "provider": det.provider,
        "input": det.input_size,
        "frame": f"{frame.shape[1]}x{frame.shape[0]}",
        "runs": a.runs,
        "mean_ms": round(float(t.mean()), 2),
        "p50_ms": round(float(np.percentile(t, 50)), 2),
        "p95_ms": round(float(np.percentile(t, 95)), 2),
        "fps": round(1000 / float(t.mean()), 1),
    }
    print(json.dumps(result, indent=2))
    return 0


def cmd_serve(a) -> int:
    import uvicorn

    uvicorn.run("trafficlens.api:app", host=a.host, port=a.port, workers=1)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(
        prog="trafficlens", description="Traffic video analytics for smart-city cameras"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process a video file or stream with a camera config")
    r.add_argument("--config", required=True)
    r.add_argument("--source", help="override camera.source (file, rtsp:// URL or webcam index)")
    r.add_argument("--out", help="output directory (default runs/<camera>_<time>)")
    r.add_argument("--model", help="override model.path")
    r.add_argument("--max-frames", type=int)
    r.add_argument("--no-video", action="store_true", help="skip the annotated video (faster)")
    r.add_argument("--webhook", help="POST warning/critical events to this URL")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("grid", help="save a frame with a normalised coordinate grid for drawing lines/zones")
    g.add_argument("--source", required=True)
    g.add_argument("--time", type=float, default=0.0, help="seconds into the video")
    g.add_argument("--out", default="grid.jpg")
    g.set_defaults(fn=cmd_grid)

    b = sub.add_parser("benchmark", help="measure detector latency on this machine")
    b.add_argument("--model", default="models/yolo11n.onnx")
    b.add_argument("--source")
    b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--runs", type=int, default=50)
    b.add_argument("--threads", type=int, default=0)
    b.set_defaults(fn=cmd_benchmark)

    s = sub.add_parser("serve", help="start the REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
