"""Counting, traffic flow, file exports and translations. The Rust module must be built; no model weights needed."""
import ast
import csv
import json
import re
import sqlite3
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from tracking_app import i18n
from tracking_app.bootstrap import build_settings
from tracking_app.catalog import vehicle_classes
from tracking_app.common.native import native_error
from tracking_app.config import APP_DIR, TUNING, Settings
from tracking_app.counting import CountLine
from tracking_app.engine.schema import Track, TrackingResult
from tracking_app.sessions import SessionRunner
from tracking_app.storage import SessionStore

needs_rust = pytest.mark.skipif(native_error() is not None, reason=str(native_error()))
SIZE = (320, 240)
FRAMES = 40
LINE = CountLine(0.0, 0.5, 1.0, 0.5)


def make_video(path: Path, frames: int = FRAMES) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, SIZE)
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((SIZE[1], SIZE[0], 3), 40 + index, np.uint8))
    writer.release()
    return path


class FakePipeline:
    """Track 1 (car) drives down across the middle, track 2 (motorcycle) drives up, track 3 (car) is parked."""
    def __enter__(self): return self
    def __exit__(self, *args): pass

    def process(self, frame):
        i, t = frame.meta.frame_id, frame.meta.timestamp
        boxes = ((1, "car", 40, 30 + 5 * i), (2, "motorcycle", 160, 220 - 5 * i), (3, "car", 260, 60))
        tracks = tuple(Track(n, (x, y - 20, x + 30, y), 0.9, 0, name, "active", t)
                       for n, name, x, y in boxes if y - 20 >= 0)
        return TrackingResult(frame.meta, tracks, "fake"), ()


def run_session(tmp_path: Path, **settings):
    store = SessionStore(tmp_path / "data/sessions.sqlite3")
    runner = SessionRunner(store, pipeline_factory=lambda _settings: FakePipeline())
    video = make_video(tmp_path / "đường phố.avi")
    values = {"ocr_backend": "none", "count_line": LINE.to_json(), **settings}
    session = runner.start("video", str(video), build_settings(values), video.name)
    assert runner.join(30)
    state = runner.snapshot()
    assert state["status"] == "completed", state["error"]
    return store, session, state, video


def read_video(path: Path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    while (item := capture.read())[0]:
        frames.append(item[1])
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return frames, fps


def test_line_is_stored_left_to_right_and_validated():
    line = CountLine(0.9, 0.4, 0.1, 0.6)
    assert (line.x1, line.y1, line.x2, line.y2) == (0.1, 0.6, 0.9, 0.4)
    assert CountLine.from_json(line.to_json()) == line
    assert line.pixels(100, 200) == (10, 120, 90, 80)
    assert CountLine.from_json("") is None
    for bad in ("[0,0,0,0]", "[0,0,2,1]", "[1,2]", "x", "[null,0,1,1]", '{"a":1}'):
        with pytest.raises(ValueError):
            build_settings({"count_line": bad})


@needs_rust
def test_live_counts_match_the_stored_session_and_a_new_line_recounts_it(tmp_path):
    from tracking_app.reporting import summarize_flow
    store, session, state, _video = run_session(tmp_path)
    assert state["directions"] == (1, 1) and state["progress"] == 1.0
    assert state["vehicles"] == {"car": 2, "motorcycle": 1}
    summary = summarize_flow(store, session)
    assert summary.total == (3, 1, 1)
    assert dict((name, tuple(cell)) for name, *cell in summary.totals) == {"car": (2, 1, 0), "motorcycle": (1, 0, 1)}
    assert sum(cell[1] for _start, cell in summary.bins) == 1 and summary.bin_s == 1
    store.set_count_line(session, CountLine(0.0, 0.5, 0.3, 0.5))     # only the car's lane
    assert summarize_flow(store, session).total == (3, 1, 0)
    store.set_count_line(session, None)
    assert summarize_flow(store, session).total == (3, 0, 0)


@needs_rust
@pytest.mark.parametrize("stride", (1, 3))
def test_exports_have_the_expected_content(tmp_path, stride):
    from tracking_app.reporting import FORMATS, export_session
    store, session, _state, _video = run_session(tmp_path, stride=stride)
    seen = []
    folder = tmp_path / "kết quả"
    files = export_session(store, session, folder, FORMATS, progress=seen.append)
    assert sorted(p.name for p in files) == ["flow.csv", "report.xlsx", "tracks.json", "tracks_mot.txt", "video.mp4"]
    assert seen[-1] == 1.0 and seen == sorted(seen)

    frames, fps = read_video(folder / "video.mp4")
    assert len(frames) == FRAMES and fps == pytest.approx(10, abs=0.1)
    assert frames[0].shape == (SIZE[1], SIZE[0], 3)
    assert np.median(frames[30]) == pytest.approx(70, abs=4)         # colors survive encoding

    points = [point for track in store.tracks(session) for point in store.points(session, track["track_id"])]
    mot = [line.split(",") for line in (folder / "tracks_mot.txt").read_text().splitlines()]
    assert len(mot) == len(points) and all(len(line) == 10 for line in mot)
    assert [int(line[0]) for line in mot] == sorted(int(line[0]) for line in mot) and mot[0][0] == "1"
    assert mot[0][1:8] == ["1", "40.00", "10.00", "30.00", "20.00", "0.9000", "2"]      # COCO class 2 = car

    rows = list(csv.DictReader((folder / "flow.csv").open()))
    assert len(rows) == 4 * 2                                         # 4 seconds x 2 classes
    assert {row["class"]: (row["total_1"], row["total_2"]) for row in rows[-2:]} == {
        "car": ("1", "0"), "motorcycle": ("0", "1")}

    data = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))
    assert data["video"] == {"name": "đường phố.avi", "W": SIZE[0], "H": SIZE[1]}
    assert [(c["id"], c["direction"]) for c in data["crossings"]] in ([(1, 1), (2, 2)], [(2, 2), (1, 1)])
    assert [t["id"] for t in data["tracks"]] == [1, 2, 3]
    assert sum(len(t["frames"]) for t in data["tracks"]) == len(points)
    first = data["tracks"][0]
    assert first["boxes"][0] == [40, 10, 30, 20] and first["centers"][0] == [55, 20]
    with zipfile.ZipFile(folder / "report.xlsx") as archive:
        assert 'name="Flow"' in archive.read("xl/workbook.xml").decode()
        assert "Motorbike" in archive.read("xl/worksheets/sheet5.xml").decode()


@needs_rust
def test_failed_or_cancelled_export_leaves_nothing(tmp_path):
    import threading

    from tracking_app.reporting import ExportCancelledError, SourceVideoMissingError, export_session
    store, session, _state, video = run_session(tmp_path)
    folder = tmp_path / "out"
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ExportCancelledError):
        export_session(store, session, folder, ("csv", "mp4"), cancel=cancel)
    assert not folder.exists()
    moved = video.rename(tmp_path / "moved.avi")
    with pytest.raises(SourceVideoMissingError):
        export_session(store, session, folder, ("mp4",))
    export_session(store, session, folder, ("mp4",), source=moved)
    assert len(read_video(folder / "video.mp4")[0]) == FRAMES
    with pytest.raises(FileExistsError):                              # never writes into an existing folder
        export_session(store, session, folder, ("csv",))
    assert (folder / "video.mp4").is_file()
    store.start("empty", "video", "x.mp4", "2026-01-01T00:00:00Z", "{}")
    with pytest.raises(ValueError, match="no vehicles"):
        export_session(store, "empty", tmp_path / "none", ("csv",))


@needs_rust
def test_camera_session_is_recorded_and_exported(tmp_path):
    from tracking_app.engine.sources import FrameSource
    from tracking_app.reporting import export_session, summarize_flow
    video = make_video(tmp_path / "camera.avi")
    class Camera(FrameSource):  # A file that pretends to be a camera with wall clock times.
        def __init__(self, _uri, source_id, kind, **options):
            super().__init__(str(video), source_id, "video", stride=options["stride"])

        frame_count = 0

        def __iter__(self):
            from dataclasses import replace
            for frame in super().__iter__():
                yield replace(frame, meta=replace(frame.meta, timestamp=1.8e9 + frame.meta.frame_id / 10))

    store = SessionStore(tmp_path / "data/sessions.sqlite3")
    session_runner = SessionRunner(store, pipeline_factory=lambda _settings: FakePipeline(),
                                   source_factory=Camera)
    settings = build_settings({"ocr_backend": "none", "count_line": LINE.to_json()})
    session = session_runner.start("rtsp", "rtsp://user:secret@camera/1", settings, "Camera RTSP")
    assert session_runner.join(30) and session_runner.snapshot()["error"] is None
    assert session_runner.snapshot()["progress"] is None
    assert store.session(session)["source_uri"] is None              # the address holds a password
    assert summarize_flow(store, session).bins[0][0] == 0 and len(summarize_flow(store, session).bins) == 4
    export_session(store, session, tmp_path / "out", ("mp4", "csv"))
    frames, _fps = read_video(tmp_path / "out/video.mp4")
    assert len(frames) == FRAMES
    assert not list(tmp_path.rglob("*.part"))


def test_databases_from_older_versions_are_upgraded(tmp_path):
    path = tmp_path / "sessions.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source_kind TEXT NOT NULL, source_label TEXT NOT NULL,"
                   "started_at TEXT NOT NULL, ended_at TEXT, status TEXT NOT NULL, error TEXT,"
                   "settings_json TEXT NOT NULL)")
        db.execute("INSERT INTO sessions VALUES('old','video','a.mp4','2026-01-01',NULL,'completed',NULL,'{}')")
    for _attempt in range(2):
        store = SessionStore(path)
    assert store.session("old")["source_uri"] is None and store.count_line("old") is None


def _literal_texts(path):
    """Texts given to ``_`` in this file."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_" and node.args
                and isinstance(node.args[0], (ast.Constant, ast.IfExp))):
            yield from (item.value for item in ast.walk(node.args[0])
                        if isinstance(item, ast.Constant) and isinstance(item.value, str))


def test_every_interface_text_has_a_translation():
    from tracking_app.i18n.translator import CLASSES
    from tracking_app.reporting import MODE_LABELS
    from tracking_app.ui import (
        evidence_panel,
        export_dialog,
        fields,
        flow_view,
        live_page,
        model_choices,
        results_page,
        settings_page,
        status,
        timing_panel,
        vehicles_view,
    )
    known = i18n.translations("vi")
    pages = (live_page.LivePage, results_page.ResultsPage, settings_page.SettingsPage, flow_view.FlowView,
             vehicles_view.VehiclesView)
    texts = {text for folder in ("ui", "reporting") for path in (APP_DIR / folder).glob("*.py")
             for text in _literal_texts(path)}
    for labels in (status.STATUS_LABELS, export_dialog.LABELS, live_page.SOURCE_KINDS, MODE_LABELS, CLASSES,
                   timing_panel.STAGES, flow_view.COLUMNS, vehicles_view.COLUMNS):
        texts |= set(labels.values())
    texts |= {*timing_panel.COLUMNS, *flow_view.TILES, *(page.title for page in pages),
              *(choice.title for choice in model_choices.MODEL_CHOICES),
              *(text for picture in evidence_panel.PICTURES for text in (picture.title, picture.nothing)),
              *(text for _name, title, options in settings_page.PRESETS for text in (title, *options.values())),
              *(text for group in fields.ADVANCED_GROUPS
                for text in (group.title, *(label for _key, label in group.fields)))}
    assert not {text for text in texts if text not in known}
    for english, vietnamese in known.items():
        assert sorted(re.findall(r"{\w+}", english)) == sorted(re.findall(r"{\w+}", vietnamese)), english


def test_language_switch_and_error_translation():
    try:
        i18n.set_language("vi")
        assert i18n._("3. Start") == "3. Bắt đầu" and i18n.class_label("motor") == "Xe máy"
        assert i18n.error_text("iou must be in the range (0, 1]") == "iou phải lớn hơn 0 và không quá 1"
        assert i18n.error_text("something unknown") == "something unknown"
        i18n.set_language("en")
        assert i18n._("3. Start") == "3. Start" and i18n.error_text("Video file not found") == "Video file not found"
    finally:
        i18n.set_language("en")


def test_chart_ticks_are_whole_numbers_that_cover_the_data():
    from tracking_app.ui.chart import axis_ticks
    from tracking_app.ui.time_text import clock
    for top in (0, 1, 3, 4, 5, 17, 99, 1234):
        ticks = axis_ticks(top)
        assert ticks[0] == 0 and ticks[-1] >= max(1, top) and len(ticks) <= 5
    assert (clock(5), clock(65), clock(3725)) == ("0:05", "1:05", "1:02:05")


def test_scenes_match_the_model_classes():
    for model_id in TUNING.ui.scenes.values():
        build_settings({"vehicle_model": model_id, "vehicle_classes": vehicle_classes(model_id)})
    assert TUNING.ui.scenes["street"] == Settings.vehicle_model
    assert vehicle_classes(Settings.vehicle_model) == Settings.vehicle_classes
