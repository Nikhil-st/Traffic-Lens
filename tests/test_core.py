"""Geometry, detector post-processing, config validation and the tracker."""

import numpy as np
import pytest
from pydantic import ValidationError

from tests.conftest import dets, moving_box
from trafficlens.config import AppConfig
from trafficlens.detector import decode_yolo, letterbox
from trafficlens.geometry import iou_matrix, point_in_polygon, segments_intersect
from trafficlens.tracker import ByteTracker


# --------------------------------------------------------------------------- geometry
def test_segments_intersect():
    assert segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))
    assert not segments_intersect((0, 0), (4, 4), (6, 0), (10, -4))
    assert segments_intersect((5, 0), (5, 5), (0, 5), (10, 5))  # touching the line counts
    assert not segments_intersect((0, 0), (10, 0), (0, 1), (10, 1))  # parallel


def test_point_in_polygon():
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((15, 5), sq)
    assert point_in_polygon((10, 5), sq)  # edge
    concave = np.array([[0, 0], [10, 0], [10, 10], [5, 4], [0, 10]], float)
    assert not point_in_polygon((5, 8), concave)


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)
    assert iou_matrix(a, np.zeros((0, 4), np.float32)).shape == (1, 0)


# --------------------------------------------------------------------------- detector post-processing
def _raw_output(boxes):
    """Build a (1, 84, A) YOLO output from [(cx, cy, w, h, cls, score)] in network pixels."""
    out = np.zeros((1, 84, len(boxes)), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[0, :4, i] = [cx, cy, w, h]
        out[0, 4 + c, i] = s
    return out


def test_letterbox_keeps_aspect_and_pads():
    img = np.zeros((360, 640, 3), np.uint8)
    out, scale, (px, py) = letterbox(img, 640)
    assert out.shape == (640, 640, 3)
    assert scale == 1.0 and px == 0 and py == 140


def test_decode_nms_is_class_aware_and_maps_back_to_frame():
    raw = _raw_output(
        [
            (320, 320, 100, 100, 2, 0.9),  # car
            (322, 321, 100, 100, 2, 0.8),  # duplicate car -> suppressed
            (320, 320, 100, 100, 0, 0.7),  # person, same place -> kept (different class)
            (100, 100, 20, 20, 2, 0.05),  # below threshold
        ]
    )
    # frame 1280x720 letterboxed into 640: scale 0.5, pad_y 140
    d = decode_yolo(raw, 0.1, 0.5, None, scale=0.5, pad=(0, 140), frame_shape=(720, 1280))
    assert sorted(d.cls.tolist()) == [0, 2]
    car = d.xyxy[d.cls == 2][0]
    # network box 270..370 on both axes; undo pad (y - 140) and scale (/ 0.5)
    np.testing.assert_allclose(car, [540, 260, 740, 460], atol=1e-3)


def test_decode_filters_classes():
    raw = _raw_output([(320, 320, 50, 50, 67, 0.95), (100, 100, 50, 50, 2, 0.6)])  # 67 = cell phone
    d = decode_yolo(raw, 0.1, 0.5, np.array([0, 2]), 1.0, (0, 0), (640, 640))
    assert d.cls.tolist() == [2]


# --------------------------------------------------------------------------- config
BASE = {"camera": {"id": "cam-1"}}


def test_config_rejects_pixel_coordinates():
    with pytest.raises(ValidationError, match="normalised"):
        AppConfig.model_validate(
            BASE | {"lines": [{"id": "l", "name": "L", "points": [[10, 300], [600, 300]]}]}
        )


def test_config_rejects_duplicate_ids_and_bad_speed_calibration():
    line = {"id": "l", "name": "L", "points": [[0, 0.5], [1, 0.5]]}
    with pytest.raises(ValidationError, match="duplicate"):
        AppConfig.model_validate(BASE | {"lines": [line, line]})
    with pytest.raises(ValidationError, match="4 image_points"):
        AppConfig.model_validate(BASE | {"speed": {"enabled": True, "image_points": [[0, 0]]}})
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"camera": {"id": "bad id with spaces"}})


def test_shipped_configs_are_valid():
    from tests.conftest import ROOT

    for path in (ROOT / "configs").glob("*.yaml"):
        AppConfig.load(path)


# --------------------------------------------------------------------------- tracker
def _run(tracker, frames):
    ids = []
    for i, d in enumerate(frames):
        ids.append([t.track_id for t in tracker.update(d, i / 10)])
    return ids


def test_tracker_keeps_one_id_for_a_moving_object():
    tr = ByteTracker(fps=10, min_hits=3)
    ids = _run(tr, [dets((*moving_box(i), 0.9, 2)) for i in range(20)])
    assert ids[0] == [] and ids[1] == []  # tentative until min_hits
    assert {i for f in ids[2:] for i in f} == {1}


def test_tracker_survives_a_short_occlusion():
    frames = [dets((*moving_box(i), 0.9, 2)) if not 8 <= i < 13 else dets() for i in range(25)]
    ids = _run(ByteTracker(fps=10, track_buffer_s=1.0), frames)
    assert {i for f in ids for i in f} == {1}
    assert ids[10] == [] and ids[15] == [1]


def test_low_score_boxes_keep_track_alive():
    """The BYTE step: a partly hidden vehicle (score 0.2) keeps its ID instead of being dropped."""
    frames = [dets((*moving_box(i), 0.9 if i < 6 or i > 12 else 0.2, 2)) for i in range(20)]
    tr = ByteTracker(fps=10, low_thresh=0.1, high_thresh=0.5, track_buffer_s=0.3)
    ids = _run(tr, frames)
    assert all(f == [1] for f in ids[2:])


def test_two_crossing_objects_keep_their_ids():
    frames = [
        dets(
            (*moving_box(i, start=(100, 300), velocity=(12, 0)), 0.9, 2),
            (*moving_box(i, start=(340, 300), velocity=(-12, 0)), 0.9, 2),
        )
        for i in range(20)
    ]
    tr = ByteTracker(fps=10)
    for i, d in enumerate(frames):
        tracks = tr.update(d, i / 10)
    by_id = {t.track_id: t.anchor[0] for t in tracks}
    assert set(by_id) == {1, 2}
    assert by_id[1] > by_id[2]  # #1 started left and is now on the right


def test_single_frame_noise_is_never_confirmed_and_ids_have_no_gaps():
    frames = [dets((300, 50, 320, 70, 0.9, 0))] + [dets((*moving_box(i), 0.9, 2)) for i in range(1, 10)]
    ids = _run(ByteTracker(fps=10), frames)
    assert {i for f in ids for i in f} == {1}


def test_class_is_majority_vote():
    frames = [dets((*moving_box(i), 0.9, 7 if i in (3, 4) else 2)) for i in range(12)]
    tr = ByteTracker(fps=10)
    for i, d in enumerate(frames):
        tracks = tr.update(d, i / 10)
    assert tracks[0].cls == 2  # mostly "car", briefly "truck"


def test_velocity_in_pixels_per_second():
    tr = ByteTracker(fps=10)
    for i in range(15):
        tracks = tr.update(dets((*moving_box(i, velocity=(0, -10)), 0.9, 2)), i / 10)
    vx, vy = tracks[0].velocity(1.0)
    assert abs(vx) < 2 and abs(vy + 100) < 8  # 10 px/frame at 10 FPS = 100 px/s upward
