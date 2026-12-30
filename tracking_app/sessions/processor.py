"""Everything a session does with one frame. Each part has its own class; this one only fixes their order."""
from __future__ import annotations

from time import perf_counter

import cv2
import numpy as np

from tracking_app.common.images import encode_jpeg
from tracking_app.config import TUNING
from tracking_app.counting import CountLine, DirectionCounter
from tracking_app.engine.schema import Frame, TrackingResult
from tracking_app.pipeline import InferencePipeline
from tracking_app.rendering import draw_count_line, draw_tracks

from .context import SessionContext
from .paths import PathRecorder
from .plates import PlateBook
from .recorder import CameraRecorder
from .speed import SpeedMonitor
from .statistics import SessionStatistics


class SessionProcessor:
    def __init__(self, context: SessionContext, pipeline: InferencePipeline, statistics: SessionStatistics,
                 line: CountLine | None = None, recorder: CameraRecorder | None = None) -> None:
        self._context = context
        self._pipeline = pipeline
        self._statistics = statistics
        self._line, self._counter = line, None
        self._recorder = recorder
        self._paths = PathRecorder(context)
        self._plates = PlateBook(context)
        self._speed = SpeedMonitor(context)
        self._has_background = False

    def process(self, frame: Frame) -> bytes:
        """Analyze one frame and return the preview image."""
        if not self._has_background:
            # Clean full frame for session-level views such as heatmaps.
            self._context.writer.submit(self._context.store.save_session_image, self._context.session_id,
                                        "background", frame.image)
            self._has_background = True
        started = perf_counter()
        tracks, reads = self._pipeline.process(frame)
        inference_ms = (perf_counter() - started) * 1000
        timings = list(getattr(self._pipeline, "last_timings", ()))
        if self._speed.is_active(frame.meta):
            started = perf_counter()
            self._speed.measure(frame.meta, tracks)
            timings.append(("speed", (perf_counter() - started) * 1000))
            inference_ms += timings[-1][1]
        self._count(frame, tracks)
        self._speed.save(self._paths.update(frame, tracks))
        self._plates.update(frame, reads)
        self._speed.flag(frame, tracks, self._plates.texts)
        self._record(frame, tracks)
        preview = encode_jpeg(self._draw(frame.image, tracks, self._context.settings.preview_width),
                              TUNING.session.preview_quality)
        self._statistics.add_frame(frame.meta.frame_id, tracks.tracks, len(self._plates.texts), self._counts(),
                                   inference_ms, timings)
        return preview

    def finish(self) -> None:
        """Save what is still in memory. Images may still be waiting in the background writer."""
        self._paths.finish()
        self._speed.finish()
        if self._recorder is not None:
            self._recorder.finish()

    def _count(self, frame: Frame, tracks: TrackingResult) -> None:
        if self._line is None:
            return
        if self._counter is None:  # The line is a fraction of the frame, whose size is known only now.
            self._counter = DirectionCounter(self._line.pixels(frame.meta.original_width, frame.meta.original_height))
        for track in tracks.tracks:
            self._counter.update(track.track_id, track.bbox)

    def _counts(self) -> list[int]:
        return self._counter.counts if self._counter else [0, 0]

    def _record(self, frame: Frame, tracks: TrackingResult) -> None:
        if self._recorder is None:
            return
        if self._recorder.disk_is_full():
            self._recorder.finish()
            self._recorder = None
            self._context.warn("The disk is almost full, so video recording stopped")
            return
        self._recorder.write(self._draw(frame.image, tracks, frame.image.shape[1]), frame.meta.timestamp)

    def _draw(self, image: np.ndarray, tracks: TrackingResult, width: int) -> np.ndarray:
        # Shrink first: drawing and JPEG encoding then touch only preview-sized pixels.
        scale = min(1.0, width / image.shape[1])
        canvas = (cv2.resize(image, (width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                  if scale < 1 else image.copy())
        draw_tracks(canvas, [(track.track_id, track.bbox) for track in tracks.tracks], self._paths.trails,
                    self._plates.texts, scale, self._speed.speeds, self._speed.speeding, self._speed.zone)
        if self._line is not None:
            draw_count_line(canvas, self._line.pixels(canvas.shape[1], canvas.shape[0]), self._counts())
        return canvas
