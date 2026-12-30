"""Trajectory points, the trails on the preview, and the image of each finished path."""
from __future__ import annotations

from collections import defaultdict, deque

from tracking_app.common.images import crop
from tracking_app.config import TUNING
from tracking_app.engine.schema import Frame, TrackingResult
from tracking_app.rendering import draw_trajectory
from tracking_app.speed import contact_point

from .context import SessionContext
from .evidence import BestShots


class PathRecorder:
    def __init__(self, context: SessionContext) -> None:
        self._context = context
        self._pending: list[tuple] = []
        self._last_seen: dict[int, tuple[Frame, float]] = {}  # The frame and the detection confidence.
        self._vehicle_shots = BestShots()
        self.trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TUNING.session.preview_trail_points))

    def update(self, frame: Frame, tracks: TrackingResult) -> list[int]:
        """Store this frame's boxes and return the tracks that have just left."""
        meta, store = frame.meta, self._context.store
        self._pending.extend(store.point_rows(self._context.session_id, meta.frame_id, meta.timestamp, tracks.tracks))
        if len(self._pending) >= TUNING.session.point_batch:
            self._flush()
        departed = list(self._last_seen.keys() - {track.track_id for track in tracks.tracks})
        if departed:
            self._flush()  # The path image is drawn from the stored points.
        for track_id in departed:
            self._save_path(track_id)
        for track in tracks.tracks:
            # Frames are never drawn on in place, so evidence can share the decoded image.
            self._last_seen[track.track_id] = (frame, track.confidence)
            self.trails[track.track_id].append(tuple(int(value) for value in contact_point(track)))
            self._save_vehicle(frame, track)
        return departed

    def finish(self) -> None:
        self._flush()
        for track_id in list(self._last_seen):
            self._save_path(track_id)

    def _flush(self) -> None:
        self._context.store.add_point_rows(self._pending)
        self._pending.clear()

    def _save_vehicle(self, frame: Frame, track) -> None:
        image = crop(frame.image, track.bbox)
        if image is None:
            return
        quality = track.confidence * image.shape[0] * image.shape[1]
        if self._vehicle_shots.is_better(track.track_id, quality):
            self._context.save_evidence(track.track_id, "vehicle", image, frame.meta, track.confidence)
            self._vehicle_shots.keep(track.track_id, quality)

    def _save_path(self, track_id: int) -> None:
        self._context.writer.submit(self._write_path, track_id, *self._last_seen.pop(track_id))

    def _write_path(self, track_id: int, frame: Frame, confidence: float) -> None:
        store, session_id = self._context.store, self._context.session_id
        points = store.points(session_id, track_id)
        if points:
            store.save_evidence(session_id, track_id, "trajectory", draw_trajectory(frame.image, points, track_id),
                                frame.meta.frame_id, frame.meta.timestamp, confidence)
