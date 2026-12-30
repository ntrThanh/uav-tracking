"""The original video with boxes, plates, trails, the line and running counts drawn on it."""
from __future__ import annotations

import json
import threading
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from tracking_app.common.native import native
from tracking_app.config import TUNING
from tracking_app.counting import DirectionCounter
from tracking_app.rendering import draw_count_line, draw_tracks
from tracking_app.storage import SessionStore

from .flow import line_pixels

_TUNING = TUNING.report


class ExportCancelledError(Exception):
    pass


class SourceVideoMissingError(Exception):
    """The original video was moved, or the session predates saved paths."""


@dataclass
class ExportJob:
    """Where to export and how to talk to whoever is waiting for it."""

    store: SessionStore
    session_id: str
    source: Path | None = None  # Another place of the original video.
    progress: Callable[[float], None] = lambda _fraction: None
    cancel: threading.Event = field(default_factory=threading.Event)


def _frames(store: SessionStore, session_id: str) -> Iterator[tuple[int, list[tuple]]]:
    """Stored rows grouped by frame."""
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


class _Replay:
    """Draws the stored boxes on the frames of the video, in order."""

    def __init__(self, store: SessionStore, session_id: str, stride: int) -> None:
        self._stride = stride
        self._line = line_pixels(store, session_id)
        self._counter = DirectionCounter(self._line) if self._line else None
        self._plates = store.plates(session_id)
        self._speeding = {row["track_id"] for row in store.tracks(session_id, speeding_only=True)}
        self._trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=_TUNING.video_trail_points))
        self._groups = _frames(store, session_id)
        self._upcoming = next(self._groups, None)
        self._boxes: list[tuple[int, tuple]] = []

    def draw(self, frame: np.ndarray, index: int) -> None:
        if self._upcoming and self._upcoming[0] == index:
            self._boxes = [(row[2], row[3:7]) for row in self._upcoming[1]]
            for track_id, box in self._boxes:
                self._trails[track_id].append(((box[0] + box[2]) / 2, box[3]))
                if self._counter:
                    self._counter.update(track_id, box)
            self._upcoming = next(self._groups, None)
        elif index % self._stride == 0:
            self._boxes = []  # Processed, and nothing was there. Skipped frames keep the last boxes.
        draw_tracks(frame, self._boxes, self._trails, self._plates, speeding=self._speeding)
        if self._counter:
            draw_count_line(frame, self._line, self._counter.counts)


def _frame_rate(capture: cv2.VideoCapture) -> float:
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    return fps if _TUNING.min_fps <= fps <= _TUNING.max_fps else _TUNING.fallback_fps


def _copy_recording(job: ExportJob, target: Path) -> None:
    recording = job.store.recording_path(job.session_id)
    if not recording.is_file():
        raise ValueError("This camera session was not recorded")
    copyfile(recording, target)


def write_video(job: ExportJob, target: Path) -> None:
    session = job.store.session(job.session_id)
    if session["source_kind"] != "video":
        _copy_recording(job, target)
        return
    source = job.source or Path(session["source_uri"] or "")
    if not source.is_file():
        raise SourceVideoMissingError(session["source_label"])
    capture = cv2.VideoCapture(str(source))
    try:
        _redraw(job, session, capture, target)
    finally:
        capture.release()


def _redraw(job: ExportJob, session: dict, capture: cv2.VideoCapture, target: Path) -> None:
    width, height = (int(capture.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    background, size = job.store.background(job.session_id)
    if not capture.isOpened() or (background is not None and size != (width, height)):
        raise ValueError("This is not the video of the selected session")
    fps, total = _frame_rate(capture), max(1.0, capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    replay = _Replay(job.store, job.session_id, int(json.loads(session["settings_json"]).get("stride", 1)))
    # A stopped session covers only the first part of the video.
    last_frame = None if session["status"] == "completed" else job.store.last_frame(job.session_id)
    writer, index = native().VideoWriter(str(target), width, height, fps), 0
    try:
        while last_frame is None or index <= last_frame:
            if job.cancel.is_set():
                raise ExportCancelledError
            ok, frame = capture.read()
            if not ok:
                break
            replay.draw(frame, index)
            writer.write(frame, index / fps)
            index += 1
            if index % _TUNING.progress_frames == 0:
                job.progress(min(1.0, index / total))
        writer.finish()
    finally:
        # Close the file now: Windows and NTFS drives cannot delete a failed export while it is open.
        del writer
