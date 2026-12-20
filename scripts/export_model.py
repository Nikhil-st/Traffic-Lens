"""Download YOLO11 weights and export them to ONNX for TrafficLens (needs: pip install ".[export]").

    python scripts/export_model.py                 # yolo11n + yolo11s at 640
    python scripts/export_model.py --models yolo11m --imgsz 960

Runtime never needs PyTorch: only the exported .onnx file is used.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s"])
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    from ultralytics import YOLO

    out_dir = ROOT / "models"
    out_dir.mkdir(exist_ok=True)
    for name in a.models:
        onnx = Path(YOLO(f"{name}.pt").export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True))
        target = out_dir / f"{name}.onnx"
        shutil.move(str(onnx), target)
        print(f"saved {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
