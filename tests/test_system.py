"""Event sinks, the full pipeline on a synthetic clip, the REST API, and (if present) the real model."""

import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import cv2
import pytest

from tests.conftest import ROOT, ScriptedDetector, moving_box, write_video
from trafficlens.config import AppConfig
from trafficlens.events import Event, EventBus, JsonlSink, SqliteSink, WebhookSink
from trafficlens.pipeline import Pipeline


# --------------------------------------------------------------------------- events
def _event(type_="wrong_way"):
    return Event(
        type=type_,
        camera_id="c1",
        video_time_s=1.5,
        frame=15,
        track_id=3,
        object_class="car",
        where="lane",
        details={"angle_deg": 170},
    )


def test_jsonl_and_sqlite_sinks(tmp_path):
    bus = EventBus([JsonlSink(tmp_path / "e.jsonl"), SqliteSink(tmp_path / "e.db")])
    bus.emit(_event())
    bus.emit(_event("line_crossing"))
    bus.close()
    rows = [json.loads(x) for x in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert [r["severity"] for r in rows] == ["critical", "info"]
    db = sqlite3.connect(tmp_path / "e.db")
    assert db.execute("SELECT type, track_id FROM events ORDER BY id").fetchall() == [
        ("wrong_way", 3),
        ("line_crossing", 3),
    ]


class _Collector(BaseHTTPRequestHandler):
    received: ClassVar[list] = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).received.append(json.loads(body))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


def test_webhook_posts_only_alerts():
    _Collector.received = []
    server = HTTPServer(("127.0.0.1", 0), _Collector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sink = WebhookSink(f"http://127.0.0.1:{server.server_port}/events")
    sink.emit(_event("line_crossing"))  # info: not sent
    sink.emit(_event("wrong_way"))
    sink.close()
    server.shutdown()
    assert [e["type"] for e in _Collector.received] == ["wrong_way"]
    assert sink.sent == 1 and sink.failed == 0


def test_webhook_never_blocks_when_server_is_down():
    sink = WebhookSink("http://127.0.0.1:9/unreachable", timeout_s=0.2)
    t0 = time.perf_counter()
    for _ in range(50):
        sink.emit(_event())
    assert time.perf_counter() - t0 < 0.1  # emitting is a queue put
    sink.close()


# --------------------------------------------------------------------------- pipeline
def test_pipeline_end_to_end(tmp_path):
    video = write_video(tmp_path / "clip.mp4", 30, w=320, h=240, fps=10)
    script = {
        i: [(*moving_box(i, start=(160, 230), velocity=(0, -7), size=(30, 40)), 0.9, 2)] for i in range(30)
    }
    cfg = AppConfig.model_validate(
        {
            "camera": {"id": "test-cam", "name": "Test"},
            "lines": [{"id": "mid", "name": "Mid", "points": [[0.0, 0.5], [1.0, 0.5]]}],
            "zones": [
                {
                    "id": "top",
                    "name": "Top",
                    "kind": "restricted",
                    "polygon": [[0, 0], [1, 0], [1, 0.3], [0, 0.3]],
                }
            ],
            "output": {"dir": str(tmp_path)},
        }
    )
    summary = Pipeline(cfg, detector=ScriptedDetector(script)).run(
        source=str(video), out_dir=tmp_path / "out"
    )
    out = tmp_path / "out"
    assert summary.frames == 30 and summary.lines[0]["counts"]["in"] == {"car": 1}
    assert summary.events_by_type == {"line_crossing": 1, "zone_intrusion": 1}
    for name in ("annotated.mp4", "events.jsonl", "events.db", "summary.json", "report.html"):
        assert (out / name).exists(), name
    assert len(list((out / "snapshots").glob("*.jpg"))) == 1  # alerts get a snapshot, info events don't
    html = (out / "report.html").read_text()
    assert "Traffic counts" in html and "zone intrusion" in html and "<svg" in html
    cap = cv2.VideoCapture(str(out / "annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 30


def test_frame_stride_still_counts(tmp_path):
    video = write_video(tmp_path / "clip.mp4", 40, w=320, h=240, fps=10)
    script = {
        k: [(*moving_box(2 * k, start=(160, 230), velocity=(0, -5), size=(30, 40)), 0.9, 2)]
        for k in range(20)
    }
    cfg = AppConfig.model_validate(
        {
            "camera": {"id": "c", "frame_stride": 2},
            "lines": [{"id": "m", "name": "M", "points": [[0, 0.5], [1, 0.5]]}],
            "output": {"save_video": False, "report": False},
        }
    )
    s = Pipeline(cfg, detector=ScriptedDetector(script)).run(source=str(video), out_dir=tmp_path / "o")
    assert s.lines[0]["total"] == 1 and s.latency["detect"]["n"] == 20


# --------------------------------------------------------------------------- API
@pytest.fixture
def api_client(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from trafficlens import api

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "test.yaml").write_text(
        "camera: {id: api-cam, name: API cam}\n"
        "lines: [{id: mid, name: Mid, points: [[0.0, 0.5], [1.0, 0.5]]}]\n"
        "output: {save_video: false}\n"
    )
    monkeypatch.setattr(api, "CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(api, "DATA_DIR", tmp_path / "jobs")
    script = {
        i: [(*moving_box(i, start=(160, 230), velocity=(0, -7), size=(30, 40)), 0.9, 2)] for i in range(30)
    }
    monkeypatch.setattr(api, "Pipeline", lambda cfg: Pipeline(cfg, detector=ScriptedDetector(script)))
    return TestClient(api.app), tmp_path


def test_api_job_lifecycle(api_client):
    client, tmp = api_client
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/configs").json()[0]["name"] == "test"
    video = write_video(tmp / "up.mp4", 30)
    with open(video, "rb") as fh:
        r = client.post("/v1/jobs", data={"config": "test"}, files={"video": ("up.mp4", fh, "video/mp4")})
    assert r.status_code == 202
    job_id = r.json()["id"]
    for _ in range(100):
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "done", job["error"]
    assert job["summary"]["lines"][0]["total"] == 1
    events = client.get(f"/v1/jobs/{job_id}/events", params={"type": "line_crossing"}).json()
    assert len(events) == 1 and events[0]["object_class"] == "car"
    assert client.get(f"/v1/jobs/{job_id}/report").headers["content-type"].startswith("text/html")
    assert client.get(f"/v1/jobs/{job_id}/video").status_code == 404  # video disabled in this config
    assert 'trafficlens_jobs{status="done"} 1' in client.get("/metrics").text


def test_api_validates_input(api_client, monkeypatch):
    client, _ = api_client
    r = client.post(
        "/v1/jobs", data={"config": "../etc/passwd"}, files={"video": ("a.mp4", b"x", "video/mp4")}
    )
    assert r.status_code == 400
    r = client.post(
        "/v1/jobs", data={"config": "test"}, files={"video": ("a.exe", b"x", "application/x-msdownload")}
    )
    assert r.status_code == 415
    assert client.get("/v1/jobs/nope").status_code == 404
    from trafficlens import api

    monkeypatch.setattr(api, "API_KEY", "s3cret")
    assert client.get("/v1/configs").status_code == 401
    assert client.get("/v1/configs", headers={"X-API-Key": "s3cret"}).status_code == 200


# --------------------------------------------------------------------------- real model (integration)
MODEL = ROOT / "models" / "yolo11n.onnx"
SAMPLE = ROOT / "samples" / "person-bicycle-car-detection.mp4"


@pytest.mark.skipif(not (MODEL.exists() and SAMPLE.exists()), reason="model or sample video not downloaded")
def test_real_model_detects_person_and_car():
    from trafficlens.detector import OnnxYoloDetector

    det = OnnxYoloDetector(MODEL, conf=0.35, classes=["person", "bicycle", "car"])
    cap = cv2.VideoCapture(str(SAMPLE))
    found = set()
    for idx in (60, 570):  # a pedestrian at ~5 s, a car at ~47.5 s
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        assert ok
        found |= {det.names[c] for c in det(frame).cls}
    assert {"person", "car"} <= found


def test_live_stream_detection_and_reconnect_gives_up(monkeypatch):
    from trafficlens import pipeline as pl

    assert pl.is_live_stream("rtsp://10.0.0.5/stream") and pl.is_live_stream("0")
    assert not pl.is_live_stream("samples/clip.mp4")
    cfg = AppConfig.model_validate({"camera": {"id": "c"}})
    p = Pipeline(cfg, detector=ScriptedDetector({}))
    p.reconnect_attempts = 2
    monkeypatch.setattr(p.stop_flag, "wait", lambda delay: False)  # no real sleeping in tests

    class Dead:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(pl.cv2, "VideoCapture", lambda *a: Dead())
    assert p._reconnect(Dead(), "rtsp://10.0.0.5/stream") is None


def test_public_page_demo_and_limits(api_client, monkeypatch, tmp_path):
    from trafficlens import api

    client, _ = api_client
    home = client.get("/")
    assert home.status_code == 200 and "Try it with your own clip" in home.text
    monkeypatch.setattr(api, "MAX_SECONDS", 20.0)
    monkeypatch.setattr(api, "JOBS_PER_HOUR", 6)
    assert client.get("/v1/limits").json() == {
        "max_upload_mb": api.MAX_UPLOAD // 1024 // 1024,
        "max_seconds": 20.0,
        "jobs_per_hour": 6,
        "api_key_required": False,
    }


def test_rate_limit_per_client(api_client, monkeypatch):
    from trafficlens import api

    client, tmp = api_client
    monkeypatch.setattr(api, "JOBS_PER_HOUR", 1)
    video = write_video(tmp / "v.mp4", 10)
    codes = []
    for _ in range(2):
        with open(video, "rb") as fh:
            r = client.post(
                "/v1/jobs",
                data={"config": "test"},
                files={"video": ("v.mp4", fh, "video/mp4")},
                headers={"X-Forwarded-For": "203.0.113.7"},
            )
        codes.append(r.status_code)
    assert codes == [202, 429]


def test_max_seconds_limits_analysis_and_upload_is_deleted(api_client, monkeypatch):
    from trafficlens import api

    client, tmp = api_client
    monkeypatch.setattr(api, "MAX_SECONDS", 1.0)  # clip is 10 FPS -> 10 frames analysed
    video = write_video(tmp / "long.mp4", 30)
    with open(video, "rb") as fh:
        job_id = client.post(
            "/v1/jobs", data={"config": "test"}, files={"video": ("long.mp4", fh, "video/mp4")}
        ).json()["id"]
    for _ in range(100):
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "done" and job["summary"]["frames"] == 10
    assert not (tmp / "jobs" / job_id / "input.mp4").exists()


def test_unreadable_upload_fails_cleanly(api_client):
    client, _ = api_client
    job_id = client.post(
        "/v1/jobs", data={"config": "test"}, files={"video": ("fake.mp4", b"not a video", "video/mp4")}
    ).json()["id"]
    for _ in range(50):
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "failed" and "not a readable video" in job["error"]


def test_sample_job_runs_without_upload(api_client, monkeypatch):
    from trafficlens import api

    client, tmp = api_client
    monkeypatch.setattr(api, "SAMPLE_VIDEO", write_video(tmp / "sample.mp4", 30))
    r = client.post("/v1/jobs/sample", data={"config": "test"})
    assert r.status_code == 202
    for _ in range(100):
        job = client.get(f"/v1/jobs/{r.json()['id']}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "done" and job["summary"]["lines"][0]["total"] == 1
    assert client.post("/v1/jobs/sample", data={"config": "nope"}).status_code == 400
