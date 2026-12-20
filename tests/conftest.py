from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from trafficlens.detector import Detections

ROOT = Path(__file__).resolve().parent.parent
NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def dets(*boxes) -> Detections:
    """dets((x1, y1, x2, y2, conf, cls), ...)"""
    if not boxes:
        return Detections.empty()
    a = np.asarray(boxes, dtype=np.float32)
    return Detections(a[:, :4].copy(), a[:, 4].copy(), a[:, 5].astype(np.int32))


class ScriptedDetector:
    """Returns pre-defined detections per frame index; mimics OnnxYoloDetector's interface."""

    provider = "scripted"

    def __init__(self, script: dict[int, list[tuple]]):
        self.script = script
        self.names = NAMES
        self.i = 0

    def __call__(self, frame) -> Detections:
        out = dets(*self.script.get(self.i, []))
        self.i += 1
        return out


def moving_box(frame: int, start=(100, 400), velocity=(0, -10), size=(40, 60)):
    x, y = start[0] + velocity[0] * frame, start[1] + velocity[1] * frame
    return (x - size[0] / 2, y - size[1], x + size[0] / 2, y)  # anchor (bottom-centre) at (x, y)


def write_video(path: Path, frames: int, w=320, h=240, fps=10.0) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(frames):
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.putText(img, str(i), (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        vw.write(img)
    vw.release()
    return path


@pytest.fixture
def tiny_video(tmp_path):
    return write_video(tmp_path / "clip.mp4", 40)
