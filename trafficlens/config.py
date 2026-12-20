"""Camera configuration, validated with pydantic.

All geometry (lines, zones, speed calibration points) is written in *normalised* image coordinates
(0..1 on each axis), so one config keeps working if the camera stream changes resolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Point = tuple[float, float]

COCO_VEHICLES = ["bicycle", "car", "motorcycle", "bus", "truck"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _check_points(points: list[Point], what: str) -> list[Point]:
    for x, y in points:
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError(f"{what} points must be normalised to 0..1, got ({x}, {y})")
    return points


class CameraConfig(_Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    name: str = "Camera"
    source: str | None = None  # file path, rtsp://..., or webcam index ("0")
    fps: float | None = Field(default=None, gt=0, description="Override when the stream reports no FPS")
    frame_stride: int = Field(default=1, ge=1, le=10, description="Run detection on every Nth frame")


class ModelConfig(_Strict):
    path: str = "models/yolo11n.onnx"
    input_size: int = Field(default=640, ge=320, le=1536)
    conf: float = Field(default=0.35, gt=0, lt=1, description="Score needed to start a track / be reported")
    iou: float = Field(default=0.5, gt=0, lt=1)
    classes: list[str] = Field(default_factory=lambda: ["person", *COCO_VEHICLES])
    providers: list[str] = Field(default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    threads: int = Field(default=0, ge=0, le=64, description="0 = let ONNX Runtime decide")


class TrackerConfig(_Strict):
    low_thresh: float = Field(default=0.1, gt=0, lt=1)
    match_thresh: float = Field(default=0.8, gt=0, le=1)
    track_buffer_s: float = Field(
        default=1.5, gt=0, description="Keep a lost track this long before dropping it"
    )
    min_hits: int = Field(default=3, ge=1)
    trail_s: float = Field(default=2.0, gt=0)


class LineConfig(_Strict):
    id: str
    name: str
    points: tuple[Point, Point]
    in_label: str = Field(default="in", description="Crossing from the right of A->B to its left")
    out_label: str = "out"
    classes: list[str] | None = None

    @field_validator("points")
    @classmethod
    def _normalised(cls, v):
        _check_points(list(v), "line")
        if v[0] == v[1]:
            raise ValueError("a line needs two different points")
        return v


class ZoneConfig(_Strict):
    id: str
    name: str
    polygon: list[Point] = Field(min_length=3)
    kind: Literal["monitor", "no_parking", "restricted"] = "monitor"
    classes: list[str] | None = None
    dwell_s: float = Field(default=30.0, gt=0, description="no_parking: seconds stationary before an event")
    allowed_direction: Point | None = Field(
        default=None,
        description="Wrong-way check: expected travel direction as an image vector, e.g. [0, -1] = up",
    )
    capacity: int | None = Field(
        default=None, ge=1, description="Vehicles that fill the zone (congestion level)"
    )

    @field_validator("polygon")
    @classmethod
    def _normalised(cls, v):
        return _check_points(v, "zone")

    @field_validator("allowed_direction")
    @classmethod
    def _nonzero(cls, v):
        if v is not None and abs(v[0]) + abs(v[1]) == 0:
            raise ValueError("allowed_direction cannot be [0, 0]")
        return v


class SpeedConfig(_Strict):
    """Ground-plane calibration: four image points and where they are on the road, in metres."""

    enabled: bool = False
    image_points: list[Point] = Field(default_factory=list)
    world_points_m: list[Point] = Field(default_factory=list)
    limit_kmh: float | None = Field(default=None, gt=0)
    window_s: float = Field(default=1.0, gt=0.2, le=5)

    @model_validator(mode="after")
    def _four_points(self):
        if self.enabled:
            if len(self.image_points) != 4 or len(self.world_points_m) != 4:
                raise ValueError("speed calibration needs exactly 4 image_points and 4 world_points_m")
            _check_points(self.image_points, "speed image")
        return self


class EventsConfig(_Strict):
    stationary_speed: float = Field(
        default=0.02, gt=0, description="Below this many frame-heights per second an object counts as stopped"
    )
    wrong_way_min_s: float = Field(
        default=1.0, gt=0, description="Sustained wrong-way motion needed for an event"
    )
    congestion_hold_s: float = Field(default=3.0, ge=0)


class OutputConfig(_Strict):
    dir: str = "runs"
    save_video: bool = True
    save_snapshots: bool = True
    jsonl: bool = True
    sqlite: bool = True
    report: bool = True
    webhook_url: str | None = None
    webhook_timeout_s: float = 3.0


class AppConfig(_Strict):
    camera: CameraConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    lines: list[LineConfig] = Field(default_factory=list)
    zones: list[ZoneConfig] = Field(default_factory=list)
    speed: SpeedConfig = Field(default_factory=SpeedConfig)
    events: EventsConfig = Field(default_factory=EventsConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _unique_ids(self):
        for kind, items in (("line", self.lines), ("zone", self.zones)):
            ids = [i.id for i in items]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {kind} ids: {ids}")
        return self

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        cfg = cls.model_validate(data)
        # relative model paths are resolved against the config file's project root
        model = Path(cfg.model.path)
        if not model.is_absolute() and not model.exists():
            candidate = Path(path).resolve().parent.parent / model
            if candidate.exists():
                cfg.model.path = str(candidate)
        return cfg
