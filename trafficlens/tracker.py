"""Multi-object tracking: ByteTrack (Zhang et al., ECCV 2022) with a constant-velocity Kalman filter.

Why ByteTrack: in CCTV footage, vehicles are often partly hidden (by another vehicle, a pole, the frame
edge) and the detector's score drops. Most trackers throw low-score boxes away and lose the ID.
ByteTrack first matches confident boxes, then uses the *low-score* boxes to keep existing tracks
alive, which keeps IDs stable. Stable IDs mean each vehicle is counted once.

State per track: [cx, cy, aspect, h, vcx, vcy, va, vh] (pixels and pixels/frame).
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detector import Detections
from .geometry import iou_matrix


class KalmanXYAH:
    """Constant-velocity Kalman filter in (center x, center y, aspect, height) space."""

    _std_pos = 1.0 / 20
    _std_vel = 1.0 / 160

    def __init__(self):
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8)

    def initiate(self, z: np.ndarray):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [
            2 * self._std_pos * h,
            2 * self._std_pos * h,
            1e-2,
            2 * self._std_pos * h,
            10 * self._std_vel * h,
            10 * self._std_vel * h,
            1e-5,
            10 * self._std_vel * h,
        ]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        q = np.diag(
            np.square(
                [
                    self._std_pos * h,
                    self._std_pos * h,
                    1e-2,
                    self._std_pos * h,
                    self._std_vel * h,
                    self._std_vel * h,
                    1e-5,
                    self._std_vel * h,
                ]
            )
        )
        return self.F @ mean, self.F @ cov @ self.F.T + q

    def update(self, mean, cov, z):
        h = mean[3]
        r = np.diag(np.square([self._std_pos * h, self._std_pos * h, 1e-1, self._std_pos * h]))
        s = self.H @ cov @ self.H.T + r
        k = np.linalg.solve(s, (cov @ self.H.T).T).T  # K = P H^T S^-1, without an explicit inverse
        mean = mean + k @ (z - self.H @ mean)
        cov = cov - k @ s @ k.T
        return mean, cov


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h], dtype=np.float64)


def xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    w = m[2] * m[3]
    return np.array([m[0] - w / 2, m[1] - m[3] / 2, m[0] + w / 2, m[1] + m[3] / 2], dtype=np.float32)


class TrackState(IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


@dataclass
class Track:
    track_id: int
    mean: np.ndarray
    cov: np.ndarray
    score: float
    start_frame: int
    last_frame: int
    state: TrackState = TrackState.NEW
    hits: int = 1
    confirmed: bool = False
    class_votes: Counter = field(default_factory=Counter)
    history: deque = field(default_factory=lambda: deque(maxlen=256))  # (t_seconds, anchor_x, anchor_y)
    det_box: np.ndarray | None = None  # last matched detection

    @property
    def predicted_xyxy(self) -> np.ndarray:
        """Kalman estimate: used for association (it bridges missed frames)."""
        return xyah_to_xyxy(self.mean)

    @property
    def xyxy(self) -> np.ndarray:
        """Box used for display and analytics: the latest real detection. A constant-velocity filter lags
        behind turning or braking vehicles, so the measured box is more faithful when one exists."""
        return self.det_box if self.det_box is not None else self.predicted_xyxy

    @property
    def cls(self) -> int:
        """Majority class over the track's life: a car briefly labelled 'truck' stays a car."""
        return self.class_votes.most_common(1)[0][0]

    @property
    def anchor(self) -> tuple[float, float]:
        """Bottom-centre of the box: where the object touches the road (used for lines, zones, speed)."""
        b = self.xyxy
        return float((b[0] + b[2]) / 2), float(b[3])

    def velocity(self, window_s: float = 1.0) -> tuple[float, float]:
        """Anchor velocity in pixels/second, measured over the last `window_s` seconds of history."""
        if len(self.history) < 2:
            return 0.0, 0.0
        t1, x1, y1 = self.history[-1]
        t0, x0, y0 = self.history[0]
        for item in reversed(self.history):
            if t1 - item[0] >= window_s:
                t0, x0, y0 = item
                break
        dt = t1 - t0
        return ((x1 - x0) / dt, (y1 - y0) / dt) if dt > 0 else (0.0, 0.0)


class ByteTracker:
    def __init__(
        self,
        fps: float,
        low_thresh: float = 0.1,
        high_thresh: float = 0.35,
        match_thresh: float = 0.8,
        track_buffer_s: float = 1.5,
        min_hits: int = 3,
    ):
        self.kf = KalmanXYAH()
        self.low, self.high, self.match = low_thresh, high_thresh, match_thresh
        self.new_track_thresh = high_thresh + 0.1
        self.max_lost = max(1, round(track_buffer_s * fps))
        self.min_hits = min_hits
        self.tracks: list[Track] = []
        self.frame_id = 0
        self._next_id = 1

    # ----------------------------------------------------------------- association
    def _associate(
        self, tracks: list[Track], boxes: np.ndarray, scores: np.ndarray, thresh: float, fuse_score: bool
    ):
        if not tracks or len(boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(boxes)))
        ious = iou_matrix(np.stack([t.predicted_xyxy for t in tracks]), boxes)
        sim = ious * scores[None, :] if fuse_score else ious
        cost = 1.0 - sim
        rows, cols = linear_sum_assignment(cost)
        matches, used_t, used_d = [], set(), set()
        for r, c in zip(rows, cols, strict=True):
            if cost[r, c] <= thresh:
                matches.append((r, c))
                used_t.add(r)
                used_d.add(c)
        return (
            matches,
            [i for i in range(len(tracks)) if i not in used_t],
            [j for j in range(len(boxes)) if j not in used_d],
        )

    def _apply(self, track: Track, box, score, cls, t: float):
        track.mean, track.cov = self.kf.update(track.mean, track.cov, xyxy_to_xyah(box))
        track.det_box = np.asarray(box, dtype=np.float32).copy()
        track.score = float(score)
        track.class_votes[int(cls)] += 1
        track.last_frame = self.frame_id
        track.hits += 1
        track.state = TrackState.TRACKED
        if not track.confirmed and track.hits >= self.min_hits:
            self._confirm(track)
        track.history.append((t, *track.anchor))

    def _confirm(self, track: Track):
        # IDs are handed out on confirmation, so shown IDs are consecutive (no gaps from noise tracks)
        track.confirmed = True
        track.track_id = self._next_id
        self._next_id += 1

    # ----------------------------------------------------------------- main step
    def update(self, dets: Detections, t: float) -> list[Track]:
        """Advance one frame (`t` = frame time in seconds). Returns confirmed tracks seen in this frame."""
        self.frame_id += 1
        for tr in self.tracks:
            if tr.state != TrackState.TRACKED:
                tr.mean[7] = 0.0  # don't let a lost box keep growing
            tr.mean, tr.cov = self.kf.predict(tr.mean, tr.cov)

        high = dets.conf >= self.high
        low = (dets.conf >= self.low) & ~high
        d_hi, d_lo = dets.select(high), dets.select(low)

        active = [
            t_ for t_ in self.tracks if t_.confirmed and t_.state in (TrackState.TRACKED, TrackState.LOST)
        ]
        unconfirmed = [t_ for t_ in self.tracks if not t_.confirmed and t_.state != TrackState.REMOVED]

        # 1) confident detections vs all confirmed tracks (including recently lost ones)
        m1, um_t1, um_d1 = self._associate(active, d_hi.xyxy, d_hi.conf, self.match, fuse_score=True)
        for ti, di in m1:
            self._apply(active[ti], d_hi.xyxy[di], d_hi.conf[di], d_hi.cls[di], t)

        # 2) low-score detections keep still-visible tracks alive (the "BYTE" step)
        remaining = [active[i] for i in um_t1 if active[i].state == TrackState.TRACKED]
        m2, um_t2, _ = self._associate(remaining, d_lo.xyxy, d_lo.conf, 0.5, fuse_score=False)
        for ti, di in m2:
            self._apply(remaining[ti], d_lo.xyxy[di], d_lo.conf[di], d_lo.cls[di], t)
        for i in um_t2:
            remaining[i].state = TrackState.LOST

        # 3) leftover confident detections vs tentative tracks
        left_hi = np.array(um_d1, dtype=np.int64)
        m3, um_t3, um_d3 = self._associate(unconfirmed, d_hi.xyxy[left_hi], d_hi.conf[left_hi], 0.7, True)
        for ti, di in m3:
            j = left_hi[di]
            self._apply(unconfirmed[ti], d_hi.xyxy[j], d_hi.conf[j], d_hi.cls[j], t)
        for i in um_t3:
            unconfirmed[i].state = TrackState.REMOVED  # a tentative track that misses a frame is noise

        # 4) new tracks from confident, unmatched detections
        for di in um_d3:
            j = left_hi[di]
            if d_hi.conf[j] < self.new_track_thresh:
                continue
            mean, cov = self.kf.initiate(xyxy_to_xyah(d_hi.xyxy[j]))
            tr = Track(
                -1,
                mean,
                cov,
                float(d_hi.conf[j]),
                self.frame_id,
                self.frame_id,
                state=TrackState.TRACKED,
                det_box=d_hi.xyxy[j].copy(),
            )
            tr.class_votes[int(d_hi.cls[j])] += 1
            tr.history.append((t, *tr.anchor))
            if self.min_hits <= 1:
                self._confirm(tr)
            self.tracks.append(tr)

        # 5) forget tracks lost for too long
        for tr in self.tracks:
            if tr.state == TrackState.LOST and self.frame_id - tr.last_frame > self.max_lost:
                tr.state = TrackState.REMOVED
        self.tracks = [t_ for t_ in self.tracks if t_.state != TrackState.REMOVED]

        return [
            t_
            for t_ in self.tracks
            if t_.confirmed and t_.state == TrackState.TRACKED and t_.last_frame == self.frame_id
        ]
