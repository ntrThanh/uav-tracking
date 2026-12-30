"""Speed from a road-plane homography, and speeding capture in a session."""
from __future__ import annotations

import json
import zipfile

import cv2
import numpy as np
import pytest

from tracking_app.bootstrap import build_settings
from tracking_app.engine.schema import FrameMetadata, Track, TrackingResult
from tracking_app.speed import SpeedCalibration, SpeedEstimator

# A perspective camera looking down a road: world meters (X across, Y along) -> image pixels.
WORLD_TO_IMAGE = np.array([[60.0, -8.0, 300.0], [0.0, 4.0, 120.0], [0.0, -0.025, 1.0]])


def project(points):
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, WORLD_TO_IMAGE).reshape(-1, 2)


def calibration(width=7.0, length=30.0) -> SpeedCalibration:
    corners = project([(0, 0), (width, 0), (width, length), (0, length)])
    return SpeedCalibration(tuple(map(tuple, corners)), width, length)


def track_at(track_id, x, y, t, rng=None):
    u, v = project([(x, y)])[0]
    if rng is not None:
        u, v = u + rng.normal(0, 1.5), v + rng.normal(0, 1.5)
    return Track(track_id, (u - 20, v - 30, u + 20, v), .9, 2, "car", "active", t)


def meta(index, fps=25.0):
    return FrameMetadata("cam", index, index / fps, 1280, 720)


@pytest.mark.parametrize("kmh", [20.0, 50.0, 90.0])
def test_speed_on_a_perspective_road_with_box_jitter(kmh):
    rng = np.random.default_rng(0)
    estimator = SpeedEstimator(calibration())
    readings = []
    for i in range(60):
        y = 2 + kmh / 3.6 * i / 25
        if y > 29:
            break
        reading = estimator.update(meta(i), (track_at(1, 3.5, y, i / 25, rng),)).get(1)
        if reading:
            readings.append(reading.kmh)
    assert len(readings) > 10
    assert readings[-1] == pytest.approx(kmh, rel=0.05)


def test_no_speed_outside_the_zone_and_reading_persists_after_leaving():
    estimator = SpeedEstimator(calibration())
    # Beyond the far edge of the zone: never measured.
    for i in range(30):
        assert estimator.update(meta(i), (track_at(1, 3.5, 40 + i, i / 25),)) == {}
    # Inside, then leaves: the last reading stays available.
    for i in range(40):
        last = estimator.update(meta(100 + i), (track_at(2, 3.5, 10 + i * 0.5, (100 + i) / 25),))
    assert last[2].kmh == pytest.approx(45, rel=0.02)


def test_implausible_jump_is_not_a_speed():
    estimator = SpeedEstimator(calibration())
    for i in range(20):
        y = 5 if i < 10 else 25  # An ID switch teleports the track 20 m in one frame.
        reading = estimator.update(meta(i), (track_at(1, 3.5, y, i / 25),)).get(1)
    assert reading is None or reading.kmh < 1 or reading.max_kmh < 250


def test_calibration_validation_and_round_trip():
    cal = calibration()
    assert SpeedCalibration.from_json(cal.to_json()).width_m == 7.0
    with pytest.raises(ValueError):
        SpeedCalibration(((0, 0), (10, 10), (0, 10), (10, 0)), 3, 3)  # Crossed order.
    with pytest.raises(ValueError):
        build_settings({"speed_calibration": "{not json"})
    assert build_settings({"speed_calibration": cal.to_json()}).speed_calibration == cal.to_json()


def test_speeding_vehicle_is_captured_and_exported(tmp_path):
    from tracking_app.reporting import export_workbook
    from tracking_app.sessions import SessionRunner
    from tracking_app.storage import SessionStore

    video = tmp_path / "road.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (160, 48))
    for _ in range(10):
        writer.write(np.full((48, 160, 3), 90, np.uint8))
    writer.release()
    # No perspective: 10 px per meter across a 16 m x 4.8 m zone.
    zone = SpeedCalibration(((0, 0), (160, 0), (160, 48), (0, 48)), 16.0, 4.8)

    class FakePipeline:
        last_timings = ()
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def process(self, frame):
            # Track 1 moves 10 px (1 m) per 0.2 s frame: 18 km/h. Track 2 stands still.
            i = frame.meta.frame_id
            tracks = (Track(1, (5 + 10 * i, 20, 15 + 10 * i, 40), .9, 2, "car", "active", frame.meta.timestamp),
                      Track(2, (60, 10, 80, 30), .9, 2, "car", "active", frame.meta.timestamp))
            return TrackingResult(frame.meta, tracks, "fake"), ()

    store = SessionStore(tmp_path / "sessions.sqlite3")
    runner = SessionRunner(store, pipeline_factory=lambda settings: FakePipeline())
    settings = build_settings({"ocr_backend": "none", "speed_calibration": zone.to_json(),
                                   "speed_limit_kmh": 10})
    store.start("road", "video", "road.avi", "2026-01-01T00:00:00Z", json.dumps({}))
    runner.run("road", "video", str(video), settings)
    assert runner.snapshot()["status"] == "completed", runner.snapshot()["error"]
    assert runner.snapshot()["stage_timings"]["speed"]["calls"] == 10

    rows = {row["track_id"]: row for row in store.tracks("road")}
    assert rows[1]["speeding"] == 1 and rows[1]["max_speed_kmh"] == pytest.approx(18, rel=0.02)
    assert rows[2]["speeding"] == 0 and rows[2]["max_speed_kmh"] == pytest.approx(0, abs=0.1)
    assert [row["track_id"] for row in store.tracks("road", speeding_only=True)] == [1]
    snapshot = store.evidence("road", 1)["speeding"]
    assert cv2.imread(str(snapshot["path"])).shape[:2] == (48, 160)
    assert "speeding" not in store.evidence("road", 2)

    workbook = export_workbook(store, "road", tmp_path / "road.xlsx")
    assert (tmp_path / "road_evidence/1_speeding.jpg").is_file()
    with zipfile.ZipFile(workbook) as archive:
        assert b"Speeding" in archive.read("xl/workbook.xml")


def test_calibration_keeps_its_frame_size_and_checks_the_source():
    cal = SpeedCalibration(calibration().image_points, 7.0, 30.0, (1280, 720))
    restored = SpeedCalibration.from_json(cal.to_json())
    assert restored.frame_size == (1280, 720)
    assert restored.check_frame_size(1280, 720) == (True, None)
    applies, warning = restored.check_frame_size(640, 360)
    assert not applies and "1280x720" in warning and "640x360" in warning
    # Calibrations saved before the frame size was stored still apply, with a warning.
    legacy = SpeedCalibration.from_json(json.dumps({"points": [list(p) for p in cal.image_points],
                                                    "width_m": 7.0, "length_m": 30.0}))
    applies, warning = legacy.check_frame_size(640, 360)
    assert legacy.frame_size is None and applies and warning
    assert build_settings({"speed_calibration": cal.to_json()}).speed_calibration == cal.to_json()


def test_homography_is_computed_once():
    cal = calibration()
    assert cal.homography is cal.homography
    np.testing.assert_allclose(cal.to_world(cal.image_points), cal.world_points, atol=1e-6)


def test_speed_is_disabled_when_the_source_size_differs_from_the_calibration(tmp_path):
    from tracking_app.sessions import SessionRunner
    from tracking_app.storage import SessionStore

    video = tmp_path / "road.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (160, 48))
    for _ in range(6):
        writer.write(np.full((48, 160, 3), 90, np.uint8))
    writer.release()
    # Calibrated on a 320x96 frame; the source is 160x48.
    zone = SpeedCalibration(((0, 0), (160, 0), (160, 48), (0, 48)), 16.0, 4.8, (320, 96))

    class FakePipeline:
        last_timings = ()
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def process(self, frame):
            i = frame.meta.frame_id
            tracks = (Track(1, (5 + 10 * i, 20, 15 + 10 * i, 40), .9, 2, "car", "active", frame.meta.timestamp),)
            return TrackingResult(frame.meta, tracks, "fake"), ()

    store = SessionStore(tmp_path / "sessions.sqlite3")
    runner = SessionRunner(store, pipeline_factory=lambda settings: FakePipeline())
    settings = build_settings({"ocr_backend": "none", "speed_calibration": zone.to_json(),
                                   "speed_limit_kmh": 10})
    store.start("road", "video", "road.avi", "2026-01-01T00:00:00Z", json.dumps({}))
    runner.run("road", "video", str(video), settings)
    state = runner.snapshot()
    assert state["status"] == "completed", state["error"]
    assert "Speed estimation disabled" in state["warning"]
    assert state["stage_timings"]["speed"]["calls"] == 0
    assert store.tracks("road", speeding_only=True) == []
