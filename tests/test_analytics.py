"""Line counting, zones (intrusion, parking, wrong-way, congestion) and speed, driven by scripted tracks."""

import pytest

from tests.conftest import NAMES, dets, moving_box
from trafficlens.analytics import AnalyticsEngine, FrameContext
from trafficlens.config import AppConfig
from trafficlens.events import EventBus
from trafficlens.tracker import ByteTracker

W, H, FPS = 640, 480, 10.0


def run(cfg_dict, frames, fps=FPS):
    cfg = AppConfig.model_validate({"camera": {"id": "t"}} | cfg_dict)
    bus = EventBus()
    engine = AnalyticsEngine(cfg, W, H)
    tracker = ByteTracker(fps, min_hits=2)
    ctx = FrameContext(0, 0, W, H, NAMES, "t", bus)
    for i, d in enumerate(frames):
        ctx.t, ctx.frame = i / fps, i
        engine.update(tracker.update(d, ctx.t), ctx)
    engine.finish(ctx.t)
    return engine, bus.events


LINE = {
    "lines": [
        {
            "id": "gate",
            "name": "Gate",
            "points": [[0.0, 0.5], [1.0, 0.5]],
            "in_label": "up",
            "out_label": "down",
        }
    ]
}


def test_line_counts_direction_and_class():
    up = [dets((*moving_box(i, start=(200, 400), velocity=(0, -15)), 0.9, 2)) for i in range(20)]
    engine, events = run(LINE, up)
    assert engine.lines[0].counts["up"] == {"car": 1}
    assert dict(engine.lines[0].counts["down"]) == {}
    down = [dets((*moving_box(i, start=(200, 100), velocity=(0, 15)), 0.9, 0)) for i in range(20)]
    engine, events = run(LINE, down)
    assert engine.lines[0].counts["down"] == {"person": 1}
    assert [e.type for e in events] == ["line_crossing"]
    assert events[0].details["direction"] == "down" and events[0].object_class == "person"


def test_line_counts_once_despite_jitter_on_the_line():
    ys = [260, 250, 245, 238, 242, 236, 244, 239, 241, 230, 220, 210]  # wobbles around y=240
    frames = [dets((180, y - 60, 220, y, 0.9, 2)) for y in ys]
    engine, _ = run(LINE, frames)
    assert engine.lines[0].total == 1


def test_line_class_filter():
    cfg = {"lines": [LINE["lines"][0] | {"classes": ["person"]}]}
    frames = [dets((*moving_box(i, start=(200, 400), velocity=(0, -15)), 0.9, 2)) for i in range(20)]
    engine, _ = run(cfg, frames)
    assert engine.lines[0].total == 0


def test_restricted_zone_intrusion_once_per_object():
    cfg = {
        "zones": [
            {
                "id": "z",
                "name": "Median",
                "kind": "restricted",
                "classes": ["person"],
                "polygon": [[0.4, 0.0], [0.6, 0.0], [0.6, 1.0], [0.4, 1.0]],
            }
        ]
    }
    walk = [
        dets(
            (*moving_box(i, start=(150, 300), velocity=(12, 0)), 0.9, 0),
            (*moving_box(i, start=(150, 450), velocity=(12, 0)), 0.9, 2),
        )
        for i in range(25)
    ]
    _, events = run(cfg, walk)
    intrusions = [e for e in events if e.type == "zone_intrusion"]
    assert len(intrusions) == 1 and intrusions[0].object_class == "person"


def test_illegal_parking_after_dwell_time():
    cfg = {
        "zones": [
            {
                "id": "bb",
                "name": "Bus bay",
                "kind": "no_parking",
                "dwell_s": 3,
                "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            }
        ]
    }
    # drives in for 1 s, then stands still for 5 s
    frames = [dets((*moving_box(min(i, 10), start=(100, 300), velocity=(10, 0)), 0.9, 2)) for i in range(60)]
    _, events = run(cfg, frames)
    parking = [e for e in events if e.type == "illegal_parking"]
    assert len(parking) == 1
    # stops at t=1 s; speed is measured over a 1 s window, so it reads "still" from t~2 s, +3 s dwell
    assert 4.8 <= parking[0].video_time_s <= 5.2
    assert parking[0].details["stopped_s"] == 3.0


def test_moving_vehicle_is_not_flagged_for_parking():
    cfg = {
        "zones": [
            {
                "id": "bb",
                "name": "Bus bay",
                "kind": "no_parking",
                "dwell_s": 1,
                "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            }
        ]
    }
    frames = [dets((*moving_box(i, start=(50, 300), velocity=(10, 0)), 0.9, 2)) for i in range(50)]
    _, events = run(cfg, frames)
    assert not [e for e in events if e.type == "illegal_parking"]


@pytest.mark.parametrize("velocity,expected", [((0, -12), 1), ((0, 12), 0), ((12, 0), 0)])
def test_wrong_way(velocity, expected):
    cfg = {
        "zones": [
            {
                "id": "lane",
                "name": "Lane",
                "allowed_direction": [0, 1],
                "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            }
        ]
    }
    start = (320, 460) if velocity[1] < 0 else (320, 100) if velocity[1] > 0 else (50, 300)
    frames = [dets((*moving_box(i, start=start, velocity=velocity), 0.9, 2)) for i in range(30)]
    _, events = run(cfg, frames)
    assert len([e for e in events if e.type == "wrong_way"]) == expected


def test_pedestrians_never_trigger_wrong_way():
    cfg = {
        "zones": [
            {
                "id": "lane",
                "name": "Lane",
                "allowed_direction": [0, 1],
                "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            }
        ]
    }
    frames = [dets((*moving_box(i, start=(320, 460), velocity=(0, -12)), 0.9, 0)) for i in range(30)]
    _, events = run(cfg, frames)
    assert not events


def test_speed_from_homography_and_overspeed_event():
    # 640 px wide = 64 m, 480 px tall = 48 m  -> 1 px = 0.1 m
    cfg = {
        "speed": {
            "enabled": True,
            "image_points": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "world_points_m": [[0, 0], [64, 0], [64, 48], [0, 48]],
            "limit_kmh": 50,
        }
    }
    # 15 px/frame * 10 FPS = 150 px/s = 15 m/s = 54 km/h
    frames = [dets((*moving_box(i, start=(20, 300), velocity=(15, 0)), 0.9, 2)) for i in range(30)]
    engine, events = run(cfg, frames)
    speed = next(iter(engine.speed.current.values()))
    assert speed == pytest.approx(54, abs=2)
    over = [e for e in events if e.type == "overspeed"]
    assert len(over) == 1 and over[0].details["limit_kmh"] == 50


def test_congestion_level_changes_with_hysteresis():
    cfg = {
        "zones": [
            {
                "id": "a",
                "name": "Approach",
                "capacity": 4,
                "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            }
        ],
        "events": {"congestion_hold_s": 1.0},
    }
    parked = [(60 + 120 * k, 200, 140 + 120 * k, 260, 0.9, 2) for k in range(5)]  # five stationary cars
    frames = [dets(*parked) for _ in range(40)]
    engine, events = run(cfg, frames)
    changes = [e for e in events if e.type == "congestion_change"]
    assert engine.zones[0].level == "jammed"
    assert len(changes) == 1 and changes[0].details["previous"] == "free"
    assert changes[0].video_time_s >= 1.0  # held for the hysteresis time before switching


def test_zone_occupancy_statistics():
    cfg = {"zones": [{"id": "z", "name": "Z", "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]}]}
    frames = [
        dets(
            (*moving_box(i, start=(40, 300), velocity=(10, 0)), 0.9, 2),
            (*moving_box(i, start=(40, 450), velocity=(10, 0)), 0.9, 2),
        )
        for i in range(50)
    ]
    engine, _ = run(cfg, frames)
    st = engine.zones[0].stats
    assert st.visitors == 2 and st.max_occupancy == 2
    assert len(st.dwell_times) == 2 and all(2.0 < d < 3.5 for d in st.dwell_times)
