# TrafficLens

**Real-time traffic video analytics for smart-city cameras.** TrafficLens turns a CCTV stream or video file
into counts, violations and congestion alerts. It detects vehicles and people, tracks each one with a stable
ID, and applies rules you draw on the camera view: counting lines, no-parking zones, restricted areas,
one-way lanes and speed limits. Events go to a JSON log, an SQLite database and, optionally, a command-centre
webhook. Each run also produces an annotated video and a one-file HTML report.

**Live demo:** https://trafficlens-i0b3.onrender.com (upload a clip, or run the analysis on the demo clip; the free server sleeps when idle, so the first load takes about a minute)

![Demo: a car enters the lot through the one-way exit lane and triggers wrong-way and overspeed alerts](docs/images/demo.gif)

| | |
|---|---|
| ![Person counted on the gate line](docs/images/person_entering.jpg) | ![Wrong-way, overspeed and restricted-area alerts](docs/images/second_car_alerts.jpg) |

## What it does

| Capability | How |
|---|---|
| Detection | YOLO11 exported to **ONNX**, run with ONNX Runtime. No PyTorch at runtime, so the same file runs on CPU, NVIDIA GPU or an edge gateway |
| Tracking | **ByteTrack**, implemented from the paper, with a Kalman filter. Low-score boxes keep partly hidden vehicles on the same ID |
| Counting lines | Per class and direction (`entering`/`leaving`, `northbound`/`southbound`…). Each object is counted once, even if its box jitters on the line |
| Zones | Occupancy and dwell time; **no-parking** (stopped longer than N s); **restricted** (intrusion); **wrong-way** (moving against the lane direction for over 1 s) |
| Speed | Ground-plane **homography** from four known road points, giving km/h per vehicle; median-smoothed; **overspeed** events |
| Congestion | free / moderate / heavy / jammed per zone, from occupancy and median speed, with hysteresis so the level doesn't flicker |
| Events | JSON Lines, SQLite and an HTTP webhook (background thread, retries, never blocks video); each alert gets a snapshot |
| Outputs | Annotated H.264 video, `summary.json`, self-contained `report.html` (charts, tables, snapshots; works offline) |
| Interfaces | CLI (`trafficlens run / grid / benchmark / serve`) and a REST API (FastAPI) with a job queue, API-key auth and Prometheus `/metrics` |
| Operations | Config per camera (YAML, validated), normalised coordinates (independent of resolution), RTSP reconnect with backoff, frame-stride for cheaper inference, Docker, CI |

## Results

On the demo clip (54 s, 768×432, 12 FPS; hand-annotated ground truth in `data/ground_truth`), measured on a
**2-vCPU cloud VM without a GPU**:

| Model | Frame stride | Line counts (3 crossings) | Wrong-way (2) | Intrusion (2) | Throughput |
|---|---:|---:|---:|---:|---:|
| yolo11n | 1 | 2 of 3 (67%) | 1 | 2 | 14.5 FPS (1.2× real time) |
| **yolo11s** | **2** | **3 of 3 (100%)** | **2** | **2** | **10.8 FPS (0.9× real time)** |
| yolo11s | 3 | 3 of 3 (100%) | 2 | 2 | 15.8 FPS (1.3× real time) |

Overspeed alerts are not in the ground truth because they depend on the speed calibration, which is
approximate for this clip. yolo11s raises 2 at stride 1–2 and 1 at stride 3.

Full table, per-class breakdown and the domain-shift experiment: [docs/evaluation.md](docs/evaluation.md).
Re-run it with `python scripts/evaluate.py`.

Model latency on the same VM (`trafficlens benchmark`): yolo11n 61 ms per frame, yolo11s 161 ms.
Tracking and analytics together take under 0.5 ms per frame; the detector is the whole budget.

### Findings worth knowing

- **Running the bigger model on every 2nd frame beats running the small model on every frame.**
  yolo11n scores one car at 0.00–0.27 for 20 frames while it is seen from above; yolo11s scores the same car 0.81–0.95.
  Using a frame stride halves the cost, and the tracker carries IDs across the skipped frames.
- **Low-score boxes matter.** With yolo11n, the second car's score drops from 0.59 to **0.14** at frame 560.
  A tracker that drops boxes under 0.35 loses the ID there, and the car would be counted twice. ByteTrack's
  second matching pass keeps it as the same vehicle.
- **Domain shift is real.** On `samples/car-detection.mp4`, filmed straight down, a COCO-trained model labels
  most cars as `cell phone`. Car recall is 11% (yolo11n) and 20% (yolo11s), and count accuracy is 0%.
  Production cameras need a model fine-tuned on their own viewpoint; see [Next steps](#limitations-and-next-steps).

## Quick start

Requires Python 3.10+. The ONNX models and sample clips are included.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -e ".[api,dev]"

trafficlens run --config configs/parking_lot_demo.yaml --out runs/demo
```

Then open `runs/demo/report.html`. You will see:

```
Processed 647 frames (53.92s) at 11.17 FPS [0.93x real time] on CPUExecutionProvider
  line Gate line: 3 (entering: 3, leaving: 0)
  events:  {'line_crossing': 3, 'wrong_way': 2, 'overspeed': 2, 'zone_intrusion': 2}
Outputs in runs/demo: annotated.mp4, events.jsonl, events.db, summary.json, report.html
```

Other useful commands:

```bash
trafficlens run --config configs/parking_lot_demo.yaml --source rtsp://user:pass@10.0.0.23/stream1
trafficlens run --config configs/parking_lot_demo.yaml --webhook https://example.org/hooks/traffic
trafficlens grid --source my_clip.mp4 --time 12 --out grid.jpg     # frame with a 0.1 grid, for drawing lines
trafficlens benchmark --model models/yolo11s.onnx --source my_clip.mp4
pytest                                                              # 38 tests
```

## Configuring a camera

One YAML file per camera. Coordinates are **normalised** (0..1), so a config survives a resolution change.
Run `trafficlens grid` on your footage and read the coordinates off the grid.

```yaml
camera:
  id: jn-mg-road-cam-03
  name: "MG Road Junction - Approach 3"
  source: rtsp://user:password@10.0.0.23:554/stream1
  frame_stride: 2

lines:
  - id: stop-line
    name: Stop line
    points: [[0.10, 0.70], [0.90, 0.70]]   # stand at A facing B: right-to-left crossing = in_label
    in_label: approaching
    out_label: departing

zones:
  - id: bus-bay
    name: Bus bay (no parking)
    kind: no_parking                          # monitor | no_parking | restricted
    classes: [car, motorcycle, truck]
    polygon: [[0.80, 0.55], [0.98, 0.55], [0.98, 0.80], [0.85, 0.80]]
    dwell_s: 60
  - id: approach
    name: Approach lanes
    polygon: [[0.15, 0.35], [0.85, 0.35], [0.95, 0.95], [0.05, 0.95]]
    allowed_direction: [0, 1]                 # wrong-way check: traffic must move down the frame
    capacity: 25                              # enables congestion levels

speed:
  enabled: true
  image_points: [[0.30, 0.45], [0.62, 0.45], [0.80, 0.90], [0.15, 0.90]]
  world_points_m: [[0, 0], [7, 0], [7, 30], [0, 30]]   # the same four points on the road, in metres
  limit_kmh: 40
```

Every field is validated at start-up (pydantic). A typo, pixel coordinates instead of normalised ones, or a
three-point speed calibration fails with a clear message, not halfway through a night's footage.
See `configs/` for complete examples, including `junction_template.yaml`.

## REST API

```bash
trafficlens serve --port 8000            # or: docker build -t trafficlens . && docker run -p 8000:8000 trafficlens
```

| Method | Path | |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/v1/configs` | camera configs available on the server |
| POST | `/v1/jobs` | upload a clip (`config`, `video` as multipart form) → `202` with a job id |
| GET | `/v1/jobs/{id}` | status, progress and summary |
| DELETE | `/v1/jobs/{id}` | cancel |
| GET | `/v1/jobs/{id}/events?type=&severity=` | events as JSON |
| GET | `/v1/jobs/{id}/report` · `/video` | HTML report, annotated video |
| GET | `/metrics` | Prometheus metrics |

```bash
curl -F config=parking_lot_demo -F video=@samples/person-bicycle-car-detection.mp4 localhost:8000/v1/jobs
curl "localhost:8000/v1/jobs/<id>/events?severity=critical"
```

Set `TRAFFICLENS_API_KEY` to require an `X-API-Key` header. Uploads are checked for type and size, and config
names are checked against a strict pattern, so a request can't reach files outside the config directory.
Interactive docs are at `/docs`.

## Architecture

```mermaid
flowchart LR
    A[Camera / RTSP / file] --> B[Decode]
    B --> C[Detector<br/>YOLO11 ONNX]
    C --> D[ByteTrack<br/>Kalman + 2-stage matching]
    D --> E[Analytics engine]
    E --> E1[Line counters]
    E --> E2[Zone monitors<br/>parking · intrusion · wrong-way · congestion]
    E --> E3[Speed<br/>homography]
    E1 & E2 & E3 --> F[Event bus]
    F --> G[(JSONL)]
    F --> H[(SQLite)]
    F --> I[Webhook → command centre]
    D --> J[Renderer → annotated video]
    E --> K[summary.json + report.html]
```

| Module | Responsibility |
|---|---|
| `config.py` | Typed, validated camera configuration |
| `detector.py` | ONNX Runtime session, letterbox, YOLO decode, class-aware NMS |
| `tracker.py` | Kalman filter and ByteTrack; IDs handed out only on confirmation |
| `analytics.py` | Line counting, zones, wrong-way, congestion, speed |
| `events.py` | Event model and sinks (JSONL, SQLite, webhook) |
| `pipeline.py` | Frame loop, stage timing, outputs, stream reconnect |
| `render.py` · `report.py` | Operator overlay; offline HTML report |
| `api.py` · `cli.py` | REST API with a job queue; command line |

### Design decisions

- **Anchor at the bottom-centre of the box.** That is where a vehicle touches the road. Lines, zones and
  speed use it, so a tall bus and a small scooter crossing the same spot are treated the same.
- **Count once per track per line.** Counting every sign change would double-count objects whose box
  wobbles on the line. Stable IDs make "once per track" correct.
- **The Kalman box for matching, the detection box for display and rules.** A constant-velocity filter lags
  behind turning or braking vehicles; the measured box is what's really there.
- **Velocity over a 1-second window.** Frame-to-frame motion is mostly box noise. A window gives a usable
  "stopped or moving" signal for parking, wrong-way and speed.
- **Events are deduplicated per object.** One wrong-way vehicle raises one alert, not 30 per second.
- **The webhook can never slow the video.** Delivery runs on its own thread with a bounded queue and retries.
  If the command centre is down, the oldest alerts are dropped and counted.
- **ONNX Runtime, not PyTorch, at runtime.** The image is small, starts fast, and runs on CPU, CUDA,
  TensorRT or OpenVINO by changing the execution provider. Pre- and post-processing are explicit code, so
  results are reproducible.

## Deploying at city scale

- **One process per camera** (or a few cameras per GPU). ONNX Runtime's CUDA or TensorRT providers are used
  automatically when present: `providers` in the config.
- **Edge first:** run detection next to the camera and send only events, which saves bandwidth. The webhook
  sends JSON of about 300 bytes per alert, not video.
- **Integrations:** the webhook payload fits an ICCC or VMS event API. For high volume, swap `WebhookSink`
  for a Kafka or MQTT sink; the `EventSink` interface is one method.
- **Monitoring:** `/metrics` for Prometheus. The per-stage latency in each `summary.json` shows whether
  decode, detection or rendering is the bottleneck.
- **Privacy:** no face recognition and no identity data. Snapshots are tight crops linked to an event.
  Retention can be set per deployment to match the DPDP Act and the city's policy.

## Limitations and next steps

1. **Fine-tune on the target viewpoint.** COCO weights fail on top-down footage (see the findings above).
   Next steps: label 1–2k frames from the city's own cameras (CVAT), fine-tune YOLO11 (also try the
   VisDrone dataset for aerial views), and track precision and recall per camera in CI.
2. **Indian traffic classes.** COCO has no auto-rickshaw, e-rickshaw or tractor, and they get labelled
   car or truck. Adding them needs local training data.
3. **Speed accuracy depends on calibration.** The demo calibration is approximate (bay width and car
   length). On a real site, measure road markings and validate against a radar gun or GPS run.
4. **Number plates (ANPR)** for e-challans need a plate detector and an OCR stage; the event snapshot is
   the hook for it.
5. **Re-identification across cameras** (the same vehicle at two junctions) needs appearance embeddings.
   Today, IDs are per camera.

## Project layout

```
trafficlens/       package (config, detector, tracker, analytics, events, pipeline, render, report, api, cli)
configs/           camera configs: demo, overhead clip, junction template
models/            yolo11n.onnx, yolo11s.onnx (re-create with scripts/export_model.py)
samples/           sample clips (re-download with scripts/download_samples.py)
data/ground_truth/ hand-annotated counts used by scripts/evaluate.py
docs/              evaluation results and images
tests/             38 tests: geometry, decoding, tracker, analytics, events, pipeline, API, real model
```

## Licences

- **Code:** MIT (see `LICENSE`).
- **Model weights** (`models/*.onnx`): exported from [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), **AGPL-3.0**.
  Commercial closed-source use needs an Ultralytics Enterprise licence, or another model with a YOLOv8-style
  output head and a permissive licence. The detector only depends on that output format.
- **Sample videos** (`samples/`): [Intel IoT DevKit sample videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0.
