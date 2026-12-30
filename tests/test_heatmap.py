"""Heatmaps from stored trajectory points; no model weights required."""
from __future__ import annotations

import zipfile

import cv2
import numpy as np
import pytest

from tracking_app.engine.schema import FrameMetadata, Track
from tracking_app.reporting import (
    HeatmapOptions,
    TrackPoints,
    build_heatmap,
    compute,
    export_workbook,
    render,
    zone_table,
)
from tracking_app.storage import SessionStore

SIZE = (320, 240)


def _points(rows):
    return TrackPoints.from_rows(rows)


def _moving(track, x0, y, x1, n, t0=0.0, dt=0.1, h=40, cls="car"):
    return [(track, t0 + i * dt, x0 + (x1 - x0) * i / (n - 1), y, h, cls) for i in range(n)]


def _parked(track, x, y, n, t0=0.0, dt=0.1, h=40, cls="car"):
    return [(track, t0 + i * dt, x, y, h, cls) for i in range(n)]


def test_occupancy_total_is_vehicle_seconds():
    # One vehicle visible for 2 s at 10 FPS: 20 points of 0.1 s each.
    result = compute(_points(_parked(1, 100, 100, 20)), SIZE, HeatmapOptions(mode="occupancy"))
    assert result.stats["total"] == pytest.approx(2.0)
    assert result.density.sum() == pytest.approx(2.0, rel=0.02)   # blur keeps the total away from borders
    assert result.stats["peak_xy"][0] == pytest.approx(100, abs=4)


def test_occupancy_ignores_gaps_of_lost_tracks():
    rows = _parked(1, 100, 100, 5) + _parked(1, 100, 100, 5, t0=10.0)
    result = compute(_points(rows), SIZE, HeatmapOptions(mode="occupancy"))
    assert result.stats["total"] == pytest.approx(1.0)               # 10 points × 0.1 s, not 10 s


def test_flow_counts_each_vehicle_once_per_place():
    rows = []
    for track in range(1, 6):                                        # 5 cars cross the same lane
        rows += _moving(track, 20, 120, 300, 8)
    rows += _parked(9, 160, 120, 50)                                 # one car waits on the lane
    result = compute(_points(rows), SIZE, HeatmapOptions(mode="flow"))
    lane = result.density[120 // 4, 160 // 4]
    assert lane == pytest.approx(6, abs=0.8)                         # 6 distinct vehicles, not 50+ points
    assert result.density[20 // 4, 160 // 4] == pytest.approx(0, abs=1e-6)


def test_slow_mode_keeps_only_nearly_stationary_vehicles():
    rows = _moving(1, 20, 60, 300, 10) + _parked(2, 160, 200, 30)
    result = compute(_points(rows), SIZE, HeatmapOptions(mode="slow"))
    assert result.stats["total"] == pytest.approx(3.0)               # only the parked car, 30 × 0.1 s
    row, col = result.cell_of(*result.stats["peak_xy"])
    assert abs(row * 4 - 200) <= 8 and abs(col * 4 - 160) <= 8


def test_filters_by_class_and_time():
    rows = _parked(1, 50, 50, 10, cls="car") + _parked(2, 250, 50, 10, cls="motorcycle", t0=5.0)
    only_bikes = compute(_points(rows), SIZE, HeatmapOptions(classes=("Motorcycle",)))
    assert only_bikes.stats["tracks"] == 1 and only_bikes.stats["peak_xy"][0] == pytest.approx(250, abs=4)
    early = compute(_points(rows), SIZE, HeatmapOptions(end_s=2.0))
    assert early.stats["tracks"] == 1 and early.stats["peak_xy"][0] == pytest.approx(50, abs=4)
    with pytest.raises(ValueError):
        HeatmapOptions(start_s=5, end_s=1)
    with pytest.raises(ValueError):
        HeatmapOptions(mode="density")


def test_render_and_zone_table_shapes():
    result = compute(_points(_parked(1, 100, 100, 20)), SIZE, HeatmapOptions())
    background = np.full((SIZE[1], SIZE[0], 3), 120, np.uint8)
    image = render(result, background)
    assert image.shape == (240, 320, 3)
    assert not np.array_equal(image[100, 100], background[100, 100])  # hotspot is colored
    assert np.array_equal(image[5, 5], background[5, 5])              # empty road keeps the frame
    assert render(compute(_points([]), SIZE, HeatmapOptions()), None).shape == (240, 320, 3)
    table = zone_table(result, columns=4, rows=3)
    assert len(table) == 4 and len(table[0]) == 5
    assert sum(v for row in table[1:] for v in row[1:]) == pytest.approx(2.0, abs=0.1)


def test_store_builds_heatmap_and_exports_sheet(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    store.start("road", "video", "road.mp4", "2026-11-29T00:00:00", "{}")
    frame = FrameMetadata("road", 0, 0.0, *SIZE)
    for i in range(20):
        meta = FrameMetadata("road", i, i * 0.1, *SIZE)
        track = Track(1, (80 + i * 5, 80, 120 + i * 5, 120), 0.9, 2, "car", "active", meta.timestamp)
        store.add_points("road", i, meta.timestamp, (track,))
    assert frame.original_width == SIZE[0]
    background, size = store.background("road")
    assert background is None and size == (215, 120)                  # sized from the boxes
    store.save_session_image("road", "background", np.full((SIZE[1], SIZE[0], 3), 90, np.uint8))
    background, size = store.background("road")
    assert size == SIZE
    result, image = build_heatmap(store, "road", HeatmapOptions(mode="flow"))
    assert image.shape[:2] == (SIZE[1], SIZE[0]) and result.stats["tracks"] == 1
    assert store.session_classes("road") == ["car"]
    workbook = export_workbook(store, "road", tmp_path / "road.xlsx")
    for mode in ("occupancy", "flow", "slow"):
        assert cv2.imread(str(tmp_path / f"road_evidence/heatmap_{mode}.jpg")) is not None
    with zipfile.ZipFile(workbook) as archive:
        assert b"Heatmap" in archive.read("xl/workbook.xml")
        assert b"road_evidence/heatmap_flow.jpg" in archive.read("xl/worksheets/sheet4.xml")
