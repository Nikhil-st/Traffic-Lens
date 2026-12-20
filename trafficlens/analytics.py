"""Traffic analytics on top of tracks: line counting, zones (occupancy, parking, intrusion, wrong-way,
congestion) and speed. Each analyser is independent and driven by the camera config."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import median

import cv2
import numpy as np

from .config import AppConfig, LineConfig, SpeedConfig, ZoneConfig
from .events import Event, EventBus
from .geometry import cross, point_in_polygon, segments_intersect, to_pixels
from .tracker import Track

VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck"}


@dataclass
class FrameContext:
    t: float  # seconds since start of video
    frame: int
    width: int
    height: int
    names: dict[int, str]
    camera_id: str
    bus: EventBus
    snapshot: Callable[[Track, str], str | None] = lambda track, tag: None

    def name(self, track: Track) -> str:
        return self.names.get(track.cls, str(track.cls))

    def emit(self, type_: str, track: Track | None, where: str | None, **details) -> Event:
        ev = Event(
            type=type_,
            camera_id=self.camera_id,
            video_time_s=round(self.t, 2),
            frame=self.frame,
            track_id=track.track_id if track else None,
            object_class=self.name(track) if track else None,
            where=where,
            details=details,
        )
        if track is not None and ev.severity != "info":
            ev.snapshot = self.snapshot(track, type_)
        self.bus.emit(ev)
        return ev


# ---------------------------------------------------------------------------- line counting
class LineCounter:
    """Counts each track once when its road-contact point crosses the line.

    Direction: stand at A looking towards B. Crossing from your right to your left is `in`,
    the opposite is `out` (the overlay draws an arrow showing `in`).
    """

    def __init__(self, cfg: LineConfig, width: int, height: int):
        self.cfg = cfg
        self.a, self.b = (tuple(p) for p in to_pixels(cfg.points, width, height))
        self.classes = set(cfg.classes) if cfg.classes else None
        self.prev: dict[int, tuple[float, float]] = {}
        self.counted: set[int] = set()
        self.counts: dict[str, dict[str, int]] = {
            cfg.in_label: defaultdict(int),
            cfg.out_label: defaultdict(int),
        }
        self.timeline: list[tuple[float, str, str]] = []  # (t, direction, class)

    def update(self, tracks: list[Track], ctx: FrameContext) -> None:
        for tr in tracks:
            cur = tr.anchor
            prev = self.prev.get(tr.track_id)
            self.prev[tr.track_id] = cur
            if prev is None or tr.track_id in self.counted:
                continue
            name = ctx.name(tr)
            if self.classes and name not in self.classes:
                continue
            if not segments_intersect(prev, cur, self.a, self.b):
                continue
            s0, s1 = cross(self.a, self.b, prev), cross(self.a, self.b, cur)
            if s0 == s1:
                continue
            direction = self.cfg.in_label if s0 > s1 else self.cfg.out_label
            self.counted.add(tr.track_id)
            self.counts[direction][name] += 1
            self.timeline.append((ctx.t, direction, name))
            ctx.emit("line_crossing", tr, self.cfg.id, direction=direction, line=self.cfg.name)

    @property
    def total(self) -> int:
        return sum(sum(c.values()) for c in self.counts.values())


# ---------------------------------------------------------------------------- zones
CONGESTION_LEVELS = ["free", "moderate", "heavy", "jammed"]


@dataclass
class _ZoneTrackState:
    entered: float
    last_seen: float
    still_since: float | None = None
    wrong_since: float | None = None
    parking_reported: bool = False
    wrong_reported: bool = False


@dataclass
class ZoneStats:
    visitors: int = 0
    max_occupancy: int = 0
    occupancy_area: float = 0.0  # integral of occupancy over time
    observed_s: float = 0.0
    dwell_times: list[float] = field(default_factory=list)

    @property
    def avg_occupancy(self) -> float:
        return self.occupancy_area / self.observed_s if self.observed_s else 0.0


class ZoneMonitor:
    def __init__(
        self,
        cfg: ZoneConfig,
        width: int,
        height: int,
        stationary_speed: float,
        wrong_way_min_s: float,
        congestion_hold_s: float,
    ):
        self.cfg = cfg
        self.poly = to_pixels(cfg.polygon, width, height)
        self.height = height
        self.classes = set(cfg.classes) if cfg.classes else None
        self.still_px_s = stationary_speed * height
        self.wrong_min = wrong_way_min_s
        self.hold = congestion_hold_s
        d = np.asarray(cfg.allowed_direction, float) if cfg.allowed_direction else None
        self.dir = d / np.linalg.norm(d) if d is not None else None
        self.state: dict[int, _ZoneTrackState] = {}
        self.inside: set[int] = set()
        self.stats = ZoneStats()
        self.level = "free"
        self._candidate: tuple[str, float] | None = None
        self.level_timeline: list[tuple[float, str]] = [(0.0, "free")]
        self._last_t: float | None = None

    def update(self, tracks: list[Track], ctx: FrameContext) -> None:
        dt = 0.0 if self._last_t is None else max(0.0, ctx.t - self._last_t)
        self._last_t = ctx.t
        now_inside: set[int] = set()
        speeds_inside: list[float] = []

        for tr in tracks:
            name = ctx.name(tr)
            if self.classes and name not in self.classes:
                continue
            if not point_in_polygon(tr.anchor, self.poly):
                continue
            tid = tr.track_id
            now_inside.add(tid)
            st = self.state.get(tid)
            if st is None:
                st = self.state[tid] = _ZoneTrackState(entered=ctx.t, last_seen=ctx.t)
                self.stats.visitors += 1
                if self.cfg.kind == "restricted":
                    ctx.emit("zone_intrusion", tr, self.cfg.id, zone=self.cfg.name)
            st.last_seen = ctx.t
            vx, vy = tr.velocity(1.0)
            speed = math.hypot(vx, vy)
            if name in VEHICLES:
                speeds_inside.append(speed)

            # stopped too long in a no-parking zone
            if self.cfg.kind == "no_parking":
                if speed < self.still_px_s:
                    st.still_since = st.still_since if st.still_since is not None else ctx.t
                    if not st.parking_reported and ctx.t - st.still_since >= self.cfg.dwell_s:
                        st.parking_reported = True
                        ctx.emit(
                            "illegal_parking",
                            tr,
                            self.cfg.id,
                            zone=self.cfg.name,
                            stopped_s=round(ctx.t - st.still_since, 1),
                        )
                else:
                    st.still_since = None

            # moving against the allowed direction
            if self.dir is not None and name in VEHICLES:
                moving = speed > 2 * self.still_px_s
                cos = (vx * self.dir[0] + vy * self.dir[1]) / speed if speed > 0 else 1.0
                if moving and cos < -0.5:
                    st.wrong_since = st.wrong_since if st.wrong_since is not None else ctx.t
                    if not st.wrong_reported and ctx.t - st.wrong_since >= self.wrong_min:
                        st.wrong_reported = True
                        ctx.emit(
                            "wrong_way",
                            tr,
                            self.cfg.id,
                            zone=self.cfg.name,
                            angle_deg=round(math.degrees(math.acos(max(-1, min(1, cos)))), 1),
                        )
                elif moving:
                    st.wrong_since = None

        # exits (a track not seen inside for 1 s has left)
        for tid in list(self.state):
            st = self.state[tid]
            if tid not in now_inside and ctx.t - st.last_seen > 1.0:
                self.stats.dwell_times.append(st.last_seen - st.entered)
                del self.state[tid]

        self.inside = now_inside
        occ = len(now_inside)
        self.stats.max_occupancy = max(self.stats.max_occupancy, occ)
        self.stats.occupancy_area += occ * dt
        self.stats.observed_s += dt
        if self.cfg.capacity:
            self._update_congestion(len(speeds_inside), speeds_inside, ctx)

    def _update_congestion(self, vehicles: int, speeds: list[float], ctx: FrameContext) -> None:
        ratio = vehicles / self.cfg.capacity
        slow = bool(speeds) and median(speeds) < 2 * self.still_px_s
        if ratio >= 1.0 or (ratio >= 0.5 and slow):
            level = "jammed"
        elif ratio >= 0.7:
            level = "heavy"
        elif ratio >= 0.4:
            level = "moderate"
        else:
            level = "free"
        if level == self.level:
            self._candidate = None
            return
        if self._candidate is None or self._candidate[0] != level:
            self._candidate = (level, ctx.t)
        if ctx.t - self._candidate[1] >= self.hold:
            previous, self.level = self.level, level
            self._candidate = None
            self.level_timeline.append((ctx.t, level))
            ctx.emit(
                "congestion_change",
                None,
                self.cfg.id,
                zone=self.cfg.name,
                level=level,
                previous=previous,
                vehicles=vehicles,
                capacity=self.cfg.capacity,
            )

    def finish(self, t: float) -> None:
        for st in self.state.values():
            self.stats.dwell_times.append(st.last_seen - st.entered)
        self.state.clear()


# ---------------------------------------------------------------------------- speed
class SpeedEstimator:
    """Pixel motion -> km/h through a ground-plane homography (four known points on the road)."""

    def __init__(self, cfg: SpeedConfig, width: int, height: int):
        self.cfg = cfg
        src = to_pixels(cfg.image_points, width, height).astype(np.float32)
        dst = np.asarray(cfg.world_points_m, dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.samples: dict[int, list[float]] = defaultdict(list)
        self.current: dict[int, float] = {}
        self.reported: set[int] = set()
        self.by_class: dict[str, list[float]] = defaultdict(list)

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), self.H).reshape(-1, 2)

    def update(self, tracks: list[Track], ctx: FrameContext) -> None:
        for tr in tracks:
            h = tr.history
            if len(h) < 2:
                continue
            t1, x1, y1 = h[-1]
            t0, x0, y0 = h[0]
            for item in reversed(h):
                t0, x0, y0 = item
                if t1 - t0 >= self.cfg.window_s:
                    break
            if t1 - t0 < self.cfg.window_s * 0.8:
                continue
            w0, w1 = self.to_world(np.array([[x0, y0], [x1, y1]]))
            kmh = float(np.linalg.norm(w1 - w0) / (t1 - t0) * 3.6)
            s = self.samples[tr.track_id]
            s.append(kmh)
            del s[:-7]
            smooth = median(s)  # robust to a single bad box
            self.current[tr.track_id] = smooth
            if len(s) >= 3 and smooth > 1.0:
                self.by_class[ctx.name(tr)].append(smooth)
            limit = self.cfg.limit_kmh
            if limit and len(s) >= 3 and smooth > limit and tr.track_id not in self.reported:
                self.reported.add(tr.track_id)
                ctx.emit("overspeed", tr, "speed", speed_kmh=round(smooth, 1), limit_kmh=limit)


# ---------------------------------------------------------------------------- engine
class AnalyticsEngine:
    def __init__(self, cfg: AppConfig, width: int, height: int):
        e = cfg.events
        self.lines = [LineCounter(lc, width, height) for lc in cfg.lines]
        self.zones = [
            ZoneMonitor(zc, width, height, e.stationary_speed, e.wrong_way_min_s, e.congestion_hold_s)
            for zc in cfg.zones
        ]
        self.speed = SpeedEstimator(cfg.speed, width, height) if cfg.speed.enabled else None
        self.class_seen: dict[str, set[int]] = defaultdict(set)

    def update(self, tracks: list[Track], ctx: FrameContext) -> None:
        for tr in tracks:
            self.class_seen[ctx.name(tr)].add(tr.track_id)
        for line in self.lines:
            line.update(tracks, ctx)
        for zone in self.zones:
            zone.update(tracks, ctx)
        if self.speed:
            self.speed.update(tracks, ctx)

    def finish(self, t: float) -> None:
        for zone in self.zones:
            zone.finish(t)
