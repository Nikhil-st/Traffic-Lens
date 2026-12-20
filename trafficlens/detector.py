"""Object detection with a YOLO (v8/11 head) model exported to ONNX.

Runs on ONNX Runtime only, with no PyTorch at inference time, so the same model file deploys to a
server GPU, an x86 NVR box or an ARM edge gateway. Pre- and post-processing (letterbox, decode, NMS)
are implemented here so the numbers are reproducible and auditable.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


@dataclass
class Detections:
    xyxy: np.ndarray  # (N, 4) float32, pixels in the original frame
    conf: np.ndarray  # (N,) float32
    cls: np.ndarray  # (N,) int32, index into Detector.names

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32))

    def __len__(self) -> int:
        return len(self.conf)

    def select(self, mask: np.ndarray) -> Detections:
        return Detections(self.xyxy[mask], self.conf[mask], self.cls[mask])


class Detector(Protocol):
    names: dict[int, str]

    def __call__(self, frame: np.ndarray) -> Detections: ...


def letterbox(img: np.ndarray, size: int, color=(114, 114, 114)) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize keeping aspect ratio and pad to size x size. Returns image, scale, (pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return out, scale, (pad_x, pad_y)


def decode_yolo(
    output: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
    keep_classes: np.ndarray | None,
    scale: float,
    pad: tuple[int, int],
    frame_shape: tuple[int, int],
    max_det: int = 300,
) -> Detections:
    """Decode a (1, 4 + C, A) YOLOv8/11 output to class-aware NMS'd detections in frame pixels."""
    pred = output[0].T  # (A, 4 + C)
    boxes_cxcywh, scores_all = pred[:, :4], pred[:, 4:]
    if keep_classes is not None:
        masked = np.full_like(scores_all, -1.0)
        masked[:, keep_classes] = scores_all[:, keep_classes]
        scores_all = masked
    cls = scores_all.argmax(axis=1)
    conf = scores_all[np.arange(len(cls)), cls]
    m = conf >= conf_thresh
    if not m.any():
        return Detections.empty()
    boxes_cxcywh, conf, cls = boxes_cxcywh[m], conf[m], cls[m]

    # NMS in network space (x, y, w, h), class-aware
    xywh = boxes_cxcywh.copy()
    xywh[:, 0] -= xywh[:, 2] / 2
    xywh[:, 1] -= xywh[:, 3] / 2
    keep = cv2.dnn.NMSBoxesBatched(xywh.tolist(), conf.tolist(), cls.tolist(), conf_thresh, iou_thresh)
    keep = np.asarray(keep, dtype=np.int64).reshape(-1)[:max_det]
    if keep.size == 0:
        return Detections.empty()
    xywh, conf, cls = xywh[keep], conf[keep], cls[keep]

    # undo letterbox
    h, w = frame_shape
    x1 = (xywh[:, 0] - pad[0]) / scale
    y1 = (xywh[:, 1] - pad[1]) / scale
    x2 = x1 + xywh[:, 2] / scale
    y2 = y1 + xywh[:, 3] / scale
    xyxy = np.stack([x1.clip(0, w), y1.clip(0, h), x2.clip(0, w), y2.clip(0, h)], axis=1).astype(np.float32)
    valid = (xyxy[:, 2] - xyxy[:, 0] > 1) & (xyxy[:, 3] - xyxy[:, 1] > 1)
    return Detections(xyxy[valid], conf[valid].astype(np.float32), cls[valid].astype(np.int32))


class OnnxYoloDetector:
    """YOLOv8/YOLO11 ONNX detector.

    `conf` is the *lowest* score kept, because the tracker also uses low-score boxes.
    """

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 640,
        conf: float = 0.1,
        iou: float = 0.5,
        classes: list[str] | None = None,
        providers: list[str] | None = None,
        threads: int = 0,
    ):
        import onnxruntime as ort

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found: {path}. Run `python scripts/export_model.py` (or see README) to create it."
            )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # small containers report the host's cores; TRAFFICLENS_ORT_THREADS caps threads to the real CPU share
        threads = threads or int(os.environ.get("TRAFFICLENS_ORT_THREADS", "0"))
        if threads:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        available = set(ort.get_available_providers())
        chosen = [p for p in (providers or ["CPUExecutionProvider"]) if p in available] or [
            "CPUExecutionProvider"
        ]
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=chosen)
        self.provider = self.session.get_providers()[0]
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        fixed = inp.shape[2] if isinstance(inp.shape[2], int) else None
        self.input_size = fixed or input_size
        self.conf, self.iou = conf, iou

        meta = self.session.get_modelmeta().custom_metadata_map
        self.names: dict[int, str] = (
            {int(k): v for k, v in ast.literal_eval(meta["names"]).items()} if "names" in meta else {}
        )
        if classes:
            unknown = sorted(set(classes) - set(self.names.values()))
            if unknown:
                raise ValueError(f"classes not in model: {unknown}")
            self.keep = np.array([i for i, n in self.names.items() if n in classes], dtype=np.int64)
        else:
            self.keep = None

    def __call__(self, frame: np.ndarray) -> Detections:
        img, scale, pad = letterbox(frame, self.input_size)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)  # (1, 3, S, S) float32 RGB
        out = self.session.run(None, {self.input_name: blob})[0]
        return decode_yolo(out, self.conf, self.iou, self.keep, scale, pad, frame.shape[:2])
