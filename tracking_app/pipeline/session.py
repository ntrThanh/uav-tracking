"""Compose vehicle detection, tracking, plate detection and OCR per frame."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter

from tracking_app.engine.schema import Frame, TrackingResult

from tracking_app.config import Settings
from tracking_app.ocr import PlateReader, create_reader
from tracking_app.plate import PlateDetector, create_detector as create_plate_detector
from tracking_app.tracking import VehicleTracker, create_tracker
from tracking_app.vehicle import VehicleDetector, create_detector as create_vehicle_detector


@dataclass(frozen=True)
class PlateRead:
    track_id: int
    text: str
    confidence: float
    bbox: tuple[int, int, int, int] | None = field(default=None, compare=False)
    detection_confidence: float = field(default=0.0, compare=False)


class InferencePipeline:
    """Vehicle detection and tracking every frame; plate detection and OCR on a budget.

    A plate pass runs every ``plate_interval`` processed frames. It skips vehicles smaller
    than ``plate_min_vehicle_size`` pixels and vehicles whose last ``plate_settle_reads``
    reads agreed, then visits at most ``plate_max_per_frame`` vehicles, least recently
    visited first, so every vehicle gets a turn when the scene is crowded.
    """

    def __init__(self, vehicle: VehicleDetector, tracker: VehicleTracker,
                 plate: PlateDetector | None, reader: PlateReader | None, plate_interval: int,
                 plate_max_per_frame: int = 0, plate_min_vehicle_size: int = 0,
                 plate_settle_reads: int = 0, plate_margin: float = 0.0) -> None:
        if plate_interval < 0 or (plate_interval and (plate is None or reader is None)):
            raise ValueError("A positive plate interval requires a plate detector and OCR reader")
        self.vehicle = vehicle
        self.tracker = tracker
        self.plate = plate
        self.reader = reader
        self.plate_interval = plate_interval
        self.plate_max_per_frame = plate_max_per_frame
        self.plate_min_vehicle_size = plate_min_vehicle_size
        self.plate_settle_reads = plate_settle_reads
        self.plate_margin = plate_margin
        self.last_timings: tuple[tuple[str, float], ...] = ()
        self._processed = 0
        self._last_visit: dict[int, int] = {}
        self._streak: dict[int, tuple[str, int]] = {}

    def _plate_candidates(self, tracks: TrackingResult) -> TrackingResult:
        selected = []
        for track in tracks.tracks:
            x1, y1, x2, y2 = track.bbox
            if min(x2 - x1, y2 - y1) < self.plate_min_vehicle_size:
                continue
            if self.plate_settle_reads and self._streak.get(track.track_id, ("", 0))[1] >= self.plate_settle_reads:
                continue
            selected.append(track)
        if self.plate_max_per_frame and len(selected) > self.plate_max_per_frame:
            # Least recently visited first; larger vehicles break ties because their plates read better.
            selected.sort(key=lambda t: (self._last_visit.get(t.track_id, -1),
                                         -(t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1])))
            selected = selected[:self.plate_max_per_frame]
        for track in selected:
            self._last_visit[track.track_id] = self._processed
        return replace(tracks, tracks=tuple(selected))

    def _remember(self, track_id: int, text: str, valid: bool = True) -> None:
        # Only reads that passed the plate format count toward settling: repeated invalid
        # fallback reads must not stop the search for a valid plate.
        if not text or not valid:
            return
        previous, count = self._streak.get(track_id, ("", 0))
        self._streak[track_id] = (text, count + 1 if text == previous else 1)

    def _forget_departed(self, tracks: TrackingResult) -> None:
        if len(self._last_visit) + len(self._streak) < 2048:
            return
        current = {track.track_id for track in tracks.tracks}
        self._last_visit = {k: v for k, v in self._last_visit.items() if k in current}
        self._streak = {k: v for k, v in self._streak.items() if k in current}

    def process(self, frame: Frame) -> tuple[TrackingResult, tuple[PlateRead, ...]]:
        timings: list[tuple[str, float]] = []
        started = perf_counter()
        detections = self.vehicle.detect(frame)
        timings.append(("vehicle_detection", (perf_counter() - started) * 1000))
        started = perf_counter()
        tracks = self.tracker.update(frame, detections)
        timings.append(("tracking", (perf_counter() - started) * 1000))
        reads: list[PlateRead] = []
        plate_turn = self.plate_interval > 0 and self._processed % self.plate_interval == 0
        self._processed += 1
        candidates = self._plate_candidates(tracks) if tracks.tracks and plate_turn else None
        if candidates is not None and candidates.tracks:
            assert self.plate is not None and self.reader is not None
            started = perf_counter()
            regions = self.plate.detect(frame, candidates).detections
            timings.append(("plate_detection", (perf_counter() - started) * 1000))
            width, height = frame.meta.original_width, frame.meta.original_height
            for region in regions:
                track_id = region.metadata.get("parent_track_id")
                if track_id is None:
                    continue
                x1, y1, x2, y2 = region.bbox
                pad_x, pad_y = (x2 - x1) * self.plate_margin, (y2 - y1) * self.plate_margin
                x1, y1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
                x2, y2 = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
                if x2 <= x1 or y2 <= y1:
                    continue
                started = perf_counter()
                result = self.reader.read(frame.image[y1:y2, x1:x2])
                timings.append(("ocr", (perf_counter() - started) * 1000))
                if result:
                    self._remember(int(track_id), result[0], getattr(result, "valid", True))
                reads.append(PlateRead(int(track_id), result[0] if result else "",
                                       result[1] if result else 0.0, (x1, y1, x2, y2),
                                       region.confidence))
        self._forget_departed(tracks)
        self.last_timings = tuple(timings)
        return tracks, tuple(reads)

    def close(self) -> None:
        first_error = None
        for component in (self.plate, self.tracker, self.vehicle):
            if component is None:
                continue
            try:
                component.close()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error:
            raise first_error

    def __enter__(self) -> "InferencePipeline":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def create_pipeline(settings: Settings) -> InferencePipeline:
    # Construct in dependency order and release partial construction on failure.
    from tracking_app.plugins import load_plugins
    load_plugins()
    reader = create_reader(settings) if settings.plate_interval else None
    vehicle = tracker = plate = None
    try:
        vehicle = create_vehicle_detector(settings)
        tracker = create_tracker(settings)
        if settings.plate_interval:
            plate = create_plate_detector(settings)
        return InferencePipeline(vehicle, tracker, plate, reader, settings.plate_interval,
                                 plate_max_per_frame=settings.plate_max_per_frame,
                                 plate_min_vehicle_size=settings.plate_min_vehicle_size,
                                 plate_settle_reads=settings.plate_settle_reads,
                                 plate_margin=settings.plate_margin)
    except Exception:
        for component in (plate, tracker, vehicle):
            if component is not None:
                component.close()
        raise
