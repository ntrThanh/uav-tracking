"""Speed of each vehicle during a session and a snapshot of every vehicle over the limit."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from tracking_app.config import TUNING
from tracking_app.engine.schema import Frame, FrameMetadata, TrackingResult
from tracking_app.rendering import draw_speeding
from tracking_app.speed import SpeedCalibration, SpeedEstimator, SpeedReading

from .context import SessionContext


class SpeedMonitor:
    def __init__(self, context: SessionContext) -> None:
        self._context = context
        saved = context.settings.speed_calibration
        self._calibration = SpeedCalibration.from_json(saved) if saved else None
        self._estimator: SpeedEstimator | None = None
        self._checked = False
        self._readings: dict[int, tuple[SpeedReading, FrameMetadata]] = {}
        self.speeding: set[int] = set()

    @property
    def zone(self) -> tuple[tuple[float, float], ...] | None:
        return self._calibration.image_points if self._calibration else None

    @property
    def speeds(self) -> dict[int, float]:
        return {track_id: reading.kmh for track_id, (reading, _frame) in self._readings.items()}

    def is_active(self, frame: FrameMetadata) -> bool:
        """The calibration is in pixels of the frame it was clicked on, so it is checked against the first frame."""
        if not self._checked and self._calibration is not None:
            applies, warning = self._calibration.check_frame_size(frame.original_width, frame.original_height)
            if warning:
                self._context.warn(warning)
            if applies:
                self._estimator = SpeedEstimator(self._calibration)
            else:
                self._calibration = None
        self._checked = True
        return self._estimator is not None

    def measure(self, frame: FrameMetadata, tracks: TrackingResult) -> None:
        for track_id, reading in self._estimator.update(frame, tracks.tracks).items():
            self._readings[track_id] = (reading, frame)

    def flag(self, frame: Frame, tracks: TrackingResult, plates: Mapping[int, str]) -> None:
        """Save one snapshot of every vehicle that has just been found speeding."""
        limit = self._context.settings.speed_limit_kmh
        for track in tracks.tracks:
            reading, measured = self._readings.get(track.track_id, (None, None))
            if (reading is None or track.track_id in self.speeding or measured.frame_id != frame.meta.frame_id
                    or reading.span_s < TUNING.speed.flag_min_span_s
                    or reading.samples < TUNING.speed.flag_min_samples or reading.kmh <= limit):
                continue
            self.speeding.add(track.track_id)
            snapshot = draw_speeding(frame.image, tracks.tracks, track, reading.kmh, limit,
                                     plates.get(track.track_id, ""), self.zone, frame.meta.timestamp)
            self._context.save_evidence(track.track_id, "speeding", snapshot, frame.meta, track.confidence)
            self.save([track.track_id])

    def save(self, track_ids: Iterable[int]) -> None:
        for track_id in track_ids:
            if track_id in self._readings:
                reading, frame = self._readings[track_id]
                self._context.store.set_speed(self._context.session_id, track_id, reading.kmh, reading.max_kmh,
                                              self._context.settings.speed_limit_kmh, track_id in self.speeding,
                                              frame.frame_id, frame.timestamp)

    def finish(self) -> None:
        self.save(self._readings)
