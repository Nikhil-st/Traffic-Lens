"""Compare TrafficLens counts with hand-made ground truth, for one or more models.

    python scripts/evaluate.py                          # default model/stride grid
    python scripts/evaluate.py --runs yolo11n:1 yolo11s:2  # model:frame_stride

Writes a Markdown table to docs/evaluation.md. Also measures per-frame car recall on the overhead clip,
which shows the domain-shift problem (COCO models rarely see cars from directly above).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trafficlens.config import AppConfig  # noqa: E402
from trafficlens.detector import OnnxYoloDetector  # noqa: E402
from trafficlens.pipeline import Pipeline  # noqa: E402


def count_errors(gt_lines: dict, pred_lines: list[dict]) -> tuple[int, int, list[str]]:
    """Returns (absolute error, ground-truth total, readable rows) over every line/direction/class."""
    pred = {ln["id"]: ln["counts"] for ln in pred_lines}
    err = total = 0
    rows = []
    for line_id, directions in gt_lines.items():
        for direction, classes in directions.items():
            p = pred.get(line_id, {}).get(direction, {})
            for cls in sorted(set(classes) | set(p)):
                g, q = classes.get(cls, 0), p.get(cls, 0)
                err += abs(g - q)
                total += g
                rows.append(f"{line_id}/{direction}/{cls}: gt {g}, predicted {q}")
    return err, total, rows


def frame_recall(model: str, video: Path, intervals: list[list[int]]) -> dict:
    det = OnnxYoloDetector(model, conf=0.35)
    cap = cv2.VideoCapture(str(video))
    hits = frames = 0
    labels: Counter = Counter()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if any(a <= idx <= b for a, b in intervals):
            frames += 1
            d = det(frame)
            names = [det.names[c] for c in d.cls]
            labels.update(names)
            hits += "car" in names
        idx += 1
    return {
        "frames": frames,
        "car_recall": round(hits / max(frames, 1), 3),
        "top_labels": labels.most_common(3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        default=["yolo11n:1", "yolo11s:1", "yolo11s:2", "yolo11s:3"],
        help="model:frame_stride, model = file name in models/ without .onnx",
    )
    ap.add_argument("--out", default="docs/evaluation.md")
    a = ap.parse_args()

    lines = [
        "# Evaluation",
        "",
        "Counts compared with hand-annotated ground truth (`data/ground_truth`).",
        "",
        "| Clip | Model | Stride | GT crossings | Abs. error | Count accuracy | Alert events | FPS "
        "| x real time |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    details, recalls = [], []
    for gt_file in sorted((ROOT / "data/ground_truth").glob("*.json")):
        gt = json.loads(gt_file.read_text())
        done_recall = set()
        for run in a.runs:
            name, stride = run.split(":")
            model = f"models/{name}.onnx"
            cfg = AppConfig.load(ROOT / gt["config"])
            cfg.model.path = str(ROOT / model)
            cfg.camera.frame_stride = int(stride)
            cfg.output.save_video = cfg.output.report = cfg.output.save_snapshots = False
            cfg.output.jsonl = cfg.output.sqlite = False
            s = Pipeline(cfg).run(source=str(ROOT / gt["video"]), out_dir=ROOT / "runs/eval" / gt_file.stem)
            err, total, rows = count_errors(gt["lines"], s.lines)
            acc = max(0.0, 1 - err / total) if total else 1.0
            ev = (
                ", ".join(f"{k} {v}" for k, v in sorted(s.events_by_type.items()) if k != "line_crossing")
                or "-"
            )
            lines.append(
                f"| {gt_file.stem} | {name} | {stride} | {total} | {err} | {acc:.0%} | {ev} | "
                f"{s.processing_fps:.1f} | {s.realtime_factor:.2f} |"
            )
            details.append(f"- **{gt_file.stem} / {name} / stride {stride}**: " + "; ".join(rows))
            print(lines[-1])
            if "car_visible_frames" in gt and name not in done_recall:
                done_recall.add(name)
                r = frame_recall(str(ROOT / model), ROOT / gt["video"], gt["car_visible_frames"])
                recalls.append(
                    f"| {Path(model).stem} | {r['frames']} | {r['car_recall']:.0%} | "
                    + ", ".join(f"{k} ({v})" for k, v in r["top_labels"])
                    + " |"
                )
    lines += [
        "",
        "Hardware: 2 vCPU cloud VM, no GPU, ONNX Runtime CPU. `x real time` > 1 means faster than the video.",
        "",
        "Per line, direction and class:",
        "",
        *details,
    ]
    if recalls:
        lines += [
            "",
            "## Domain shift: cars seen from directly above",
            "",
            "Frames of `overhead_cars` where a car is visible, and how often the model labels one as `car`",
            "(confidence >= 0.35). The most frequent labels show what it predicts instead.",
            "",
            "| Model | Frames with a car | Car recall | Most frequent labels |",
            "|---|---:|---:|---|",
            *recalls,
        ]
    out = ROOT / a.out
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
