"""Draws the operator overlay: zones, counting lines, tracked objects, trails, event banners and a HUD."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from .analytics import AnalyticsEngine, FrameContext
from .events import Event
from .tracker import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA

# BGR, chosen to stay readable on grey asphalt and in daylight footage
CLASS_COLORS = {
    "person": (90, 200, 255),
    "bicycle": (255, 200, 60),
    "car": (80, 220, 120),
    "motorcycle": (240, 120, 255),
    "bus": (60, 160, 255),
    "truck": (70, 110, 255),
}
ZONE_COLORS = {"monitor": (255, 190, 90), "no_parking": (60, 170, 255), "restricted": (70, 70, 240)}
SEVERITY_COLORS = {"info": (200, 200, 200), "warning": (40, 180, 255), "critical": (60, 60, 235)}
LEVEL_COLORS = {
    "free": (90, 200, 90),
    "moderate": (60, 200, 230),
    "heavy": (40, 140, 255),
    "jammed": (50, 50, 230),
}


def _label(img, text, org, fg=(255, 255, 255), bg=(20, 20, 20), scale=0.5, thick=1, pad=4, alpha=0.75):
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = int(org[0]), int(org[1])
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))
    y = max(th + 2 * pad, y)
    x2, y2 = x + tw + 2 * pad, y + base
    roi = img[y - th - 2 * pad : y2, x:x2]
    if roi.size:
        roi[:] = (roi * (1 - alpha) + np.array(bg, np.float32) * alpha).astype(np.uint8)
    cv2.putText(img, text, (x + pad, y - pad + 1), FONT, scale, fg, thick, AA)
    return y2


class Renderer:
    def __init__(self, engine: AnalyticsEngine, camera_name: str, scale: float = 1.0):
        self.engine = engine
        self.camera_name = camera_name
        self.s = scale
        self.trails: dict[int, deque] = {}
        self.banners: deque[tuple[float, Event]] = deque(maxlen=4)

    def push_event(self, ev: Event, t: float) -> None:
        if ev.severity != "info":
            self.banners.appendleft((t, ev))

    def draw(
        self, frame: np.ndarray, tracks: list[Track], ctx: FrameContext, fps: float | None
    ) -> np.ndarray:
        img = frame.copy()
        overlay = img.copy()
        for z in self.engine.zones:
            color = ZONE_COLORS[z.cfg.kind]
            if z.cfg.capacity:
                color = LEVEL_COLORS[z.level]
            pts = z.poly.astype(np.int32)
            cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, dst=img)
        for z in self.engine.zones:
            color = LEVEL_COLORS[z.level] if z.cfg.capacity else ZONE_COLORS[z.cfg.kind]
            pts = z.poly.astype(np.int32)
            cv2.polylines(img, [pts], True, color, 2, AA)
            top = pts[np.argmin(pts[:, 1])]
            tag = f"{z.cfg.name}: {len(z.inside)}"
            if z.cfg.capacity:
                tag += f"/{z.cfg.capacity} {z.level.upper()}"
            _label(img, tag, (top[0], top[1] - 4), fg=(0, 0, 0), bg=color, scale=0.45)

        for line in self.engine.lines:
            a = tuple(int(v) for v in line.a)
            b = tuple(int(v) for v in line.b)
            cv2.line(img, a, b, (255, 255, 255), 4, AA)
            cv2.line(img, a, b, (0, 200, 255), 2, AA)
            # arrow showing the "in" direction (to the left of A->B)
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            dx, dy = b[0] - a[0], b[1] - a[1]
            n = math.hypot(dx, dy) or 1
            lx, ly = dy / n, -dx / n
            cv2.arrowedLine(
                img,
                (int(mx - lx * 18), int(my - ly * 18)),
                (int(mx + lx * 18), int(my + ly * 18)),
                (0, 200, 255),
                2,
                AA,
                tipLength=0.4,
            )
            c_in = sum(line.counts[line.cfg.in_label].values())
            c_out = sum(line.counts[line.cfg.out_label].values())
            _label(
                img,
                f"{line.cfg.name}  {line.cfg.in_label} {c_in} | {line.cfg.out_label} {c_out}",
                (min(a[0], b[0]), min(a[1], b[1]) - 8),
                fg=(0, 0, 0),
                bg=(0, 200, 255),
                scale=0.5,
            )

        speed = self.engine.speed
        alive = set()
        for tr in tracks:
            name = ctx.name(tr)
            color = CLASS_COLORS.get(name, (220, 220, 220))
            x1, y1, x2, y2 = (int(v) for v in tr.xyxy)
            alive.add(tr.track_id)
            trail = self.trails.setdefault(tr.track_id, deque(maxlen=40))
            trail.append((int(tr.anchor[0]), int(tr.anchor[1])))
            for i in range(1, len(trail)):
                cv2.line(img, trail[i - 1], trail[i], color, max(1, i * 3 // len(trail)), AA)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, AA)
            text = f"#{tr.track_id} {name}"
            if speed and tr.track_id in speed.current:
                text += f" {speed.current[tr.track_id]:.0f} km/h"
            _label(img, text, (x1, y1 - 2), fg=(0, 0, 0), bg=color, scale=0.45)
            cv2.circle(img, (int(tr.anchor[0]), int(tr.anchor[1])), 3, (255, 255, 255), -1, AA)
        for tid in list(self.trails):
            if tid not in alive and len(self.trails) > 200:
                del self.trails[tid]

        self._hud(img, ctx, fps)
        self._banners(img, ctx.t)
        return img

    def _hud(self, img, ctx: FrameContext, fps):
        h, w = img.shape[:2]
        lines = [
            self.camera_name,
            f"t={ctx.t:6.1f}s  frame {ctx.frame}" + (f"  {fps:4.1f} FPS" if fps else ""),
        ]
        totals = {k: len(v) for k, v in sorted(self.engine.class_seen.items())}
        if totals:
            lines.append("  ".join(f"{k} {v}" for k, v in totals.items()))
        # bottom-right: away from entry points at the frame top and from the alert banners (bottom-left)
        y = h - 10 - 22 * len(lines)
        for i, t in enumerate(lines):
            y = _label(
                img,
                t,
                (w - 10 - cv2.getTextSize(t, FONT, 0.5, 1)[0][0] - 8, y + 20),
                fg=(255, 255, 255) if i else (0, 220, 255),
                scale=0.5,
                alpha=0.7,
            )

    def _banners(self, img, t):
        h = img.shape[0]
        y = h - 12
        for t0, ev in list(self.banners):
            if t - t0 > 4.0:
                continue
            kind = ev.type.replace("_", " ")
            text = f"{ev.severity.upper()}  {kind}  #{ev.track_id or '-'} {ev.object_class or ''}"
            if "speed_kmh" in ev.details:
                text += f" {ev.details['speed_kmh']} km/h"
            if "level" in ev.details:
                text += f" -> {ev.details['level']}"
            _label(
                img, text, (10, y), fg=(255, 255, 255), bg=SEVERITY_COLORS[ev.severity], scale=0.55, thick=1
            )
            y -= 28
