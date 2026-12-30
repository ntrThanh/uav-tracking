"""Traffic flow and file exports of one recorded session. Counting, text files and H.264 encoding run in Rust."""
from __future__ import annotations

import json
import math
import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2

from .config import CATALOG, Settings
from .counting import CountLine, native
from .overlay import draw_count_line, draw_tracks
from .storage import SessionStore

BIN_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 43200, 86400)
FORMATS = ("mp4", "xlsx", "csv", "json", "mot")
FILENAMES = {"mp4": "video.mp4", "xlsx": "report.xlsx", "csv": "flow.csv", "json": "tracks.json",
             "mot": "tracks_mot.txt"}
Cell = tuple[int, int, int]  # vehicles, direction 1, direction 2


class Cancelled(Exception):
    pass


class SourceVideoMissing(Exception):
    """The original video was moved, or the session predates saved paths."""


@dataclass(frozen=True)
class FlowSummary:
    line: CountLine | None
    bin_s: float
    totals: list[tuple[str, int, int, int]]  # class, vehicles, direction 1, direction 2
    bins: list[tuple[float, Cell]]           # start in seconds since the session start, all classes together

    @property
    def total(self) -> Cell:
        return tuple(sum(row[i] for row in self.totals) for i in (1, 2, 3))


def _origin(store: SessionStore, session_id: str) -> float:
    """Video times start at 0; camera times are wall clock, so they are shown from the first detection."""
    if store.session(session_id)["source_kind"] == "video":
        return 0.0
    span = store.time_range(session_id)
    return span[0] if span else 0.0


def _line_pixels(store: SessionStore, session_id: str):
    line = store.count_line(session_id)
    return line.pixels(*store.heatmap_background(session_id)[1]) if line else None


def flow(store: SessionStore, session_id: str, max_bins: int = 24) -> FlowSummary:
    origin, span = _origin(store, session_id), store.time_range(session_id)
    duration = max(0.0, span[1] - origin) if span else 0.0
    bin_s = next((step for step in BIN_STEPS if duration / step < max_bins), math.ceil(duration / max_bins))
    reader = native().Flow(store.session_classes(session_id), _line_pixels(store, session_id), origin, float(bin_s))
    for rows in store.rows(session_id):
        reader.push(rows)
    totals, bins, _crossings = reader.finish()
    cells = [(start, tuple(sum(cell[i] for cell in classes) for i in range(3))) for start, classes in bins]
    return FlowSummary(store.count_line(session_id), bin_s, totals, cells)


def _class_ids(settings: dict) -> dict[str, int]:
    from .engine.models import ModelRegistry
    try:
        model = ModelRegistry.from_json(CATALOG).get(settings.get("vehicle_model", Settings.vehicle_model))
    except KeyError:
        return {}
    return {name: int(index) for index, name in model.classes.items()}


def export_text(store: SessionStore, session_id: str, csv: Path | None = None, mot: Path | None = None,
                trajectories: Path | None = None) -> None:
    origin, session = _origin(store, session_id), store.session(session_id)
    class_ids = _class_ids(json.loads(session["settings_json"]))
    line = _line_pixels(store, session_id)
    reader = native().Flow(store.session_classes(session_id), line, origin, 1.0,
                           str(csv) if csv else None, str(mot) if mot else None, class_ids)
    for rows in store.rows(session_id):
        reader.push(rows)
    _totals, _bins, crossings = reader.finish()
    if trajectories is None:
        return
    width, height = store.heatmap_background(session_id)[1]
    header = {"video": {"name": session["source_label"], "W": width, "H": height}, "line": line,
              "crossings": [{"frame": frame, "time_s": round(time, 3), "id": track, "class": name, "direction": way}
                            for frame, time, track, name, way in crossings]}
    writer = native().TrajectoryJson(str(trajectories), json.dumps(header, ensure_ascii=False),
                                     store.plates(session_id), origin)
    for rows in store.rows(session_id, by_track=True):
        writer.push(rows)
    writer.finish()


def _frames(store: SessionStore, session_id: str) -> Iterator[tuple[int, list[tuple]]]:
    current, group = None, []
    for rows in store.rows(session_id):
        for row in rows:
            if row[0] != current:
                if group:
                    yield current, group
                current, group = row[0], []
            group.append(row)
    if group:
        yield current, group


def export_video(store: SessionStore, session_id: str, target: Path, source: Path | None = None,
                 progress: Callable[[float], None] = lambda _f: None,
                 cancel: threading.Event | None = None) -> None:
    """Replay the original video with everything drawn on it. Camera sessions copy their live recording."""
    session = store.session(session_id)
    if session["source_kind"] != "video":
        recording = store.recording_path(session_id)
        if not recording.is_file():
            raise ValueError("This camera session was not recorded")
        from shutil import copyfile
        copyfile(recording, target)
        return
    source = source or Path(session["source_uri"] or "")
    if not source.is_file():
        raise SourceVideoMissing(session["source_label"])
    capture = cv2.VideoCapture(str(source))
    writer = None
    try:
        width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        background, size = store.heatmap_background(session_id)
        if not capture.isOpened() or (background is not None and size != (width, height)):
            raise ValueError("This is not the video of the selected session")
        settings = json.loads(session["settings_json"])
        stride = int(settings.get("stride", 1))
        fps = capture.get(cv2.CAP_PROP_FPS) or 0
        fps = fps if 1 <= fps <= 240 else 25.0
        total = max(1.0, capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        line = _line_pixels(store, session_id)
        counter, counts = native().LineCounter(line) if line else None, [0, 0]
        plates, trails = store.plates(session_id), defaultdict(lambda: deque(maxlen=60))
        speeding = {row["track_id"] for row in store.tracks(session_id, speeding_only=True)}
        groups = _frames(store, session_id)
        upcoming = next(groups, None)
        # A stopped session covers only the first part of the video.
        last_frame = None
        if session["status"] != "completed":
            with store._db() as db:
                last_frame = db.execute("SELECT MAX(frame_id) FROM points WHERE session_id=?",
                                        (session_id,)).fetchone()[0] or 0
        writer = native().VideoWriter(str(target), width, height, fps)
        boxes: list = []
        index = 0
        while last_frame is None or index <= last_frame:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            ok, frame = capture.read()
            if not ok:
                break
            if upcoming and upcoming[0] == index:
                boxes = [(row[2], row[3:7]) for row in upcoming[1]]
                for track_id, bbox in boxes:
                    trails[track_id].append(((bbox[0] + bbox[2]) / 2, bbox[3]))
                    direction = counter.update(track_id, list(bbox)) if counter else 0
                    if direction:
                        counts[direction - 1] += 1
                upcoming = next(groups, None)
            elif index % stride == 0:
                boxes = []  # Processed, and nothing was there. Skipped frames keep the last boxes.
            draw_tracks(frame, boxes, trails, plates, speeding=speeding)
            if line:
                draw_count_line(frame, line, counts)
            writer.write(frame, index / fps)
            index += 1
            if index % 10 == 0:
                progress(min(1.0, index / total))
        writer.finish()
    finally:
        capture.release()


def export_session(store: SessionStore, session_id: str, folder: Path, formats, source: Path | None = None,
                   progress: Callable[[float], None] = lambda _f: None,
                   cancel: threading.Event | None = None) -> list[Path]:
    """Write the chosen formats into a new folder. A failed export leaves nothing behind."""
    if store.time_range(session_id) is None:
        raise ValueError("This session has no vehicles to export")
    folder.mkdir(parents=True, exist_ok=False)
    paths = {name: folder / FILENAMES[name] for name in FORMATS if name in formats}
    try:
        text = {name: paths.get(name) for name in ("csv", "mot", "json")}
        if any(text.values()):
            export_text(store, session_id, text["csv"], text["mot"], text["json"])
        if "xlsx" in paths:
            store.export_excel(session_id, paths["xlsx"])
        if "mp4" in paths:
            export_video(store, session_id, paths["mp4"], source, progress, cancel)
    except BaseException:
        # The folder was created above, so everything in it belongs to this failed export.
        import shutil
        shutil.rmtree(folder, ignore_errors=True)
        raise
    progress(1.0)
    return list(paths.values())
