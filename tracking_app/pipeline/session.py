"""Vehicle detection and tracking on every frame, plate reading when the schedule asks for it."""
from __future__ import annotations

from tracking_app.engine.schema import Frame, TrackingResult
from tracking_app.tracking import VehicleTracker
from tracking_app.vehicle import VehicleDetector

from .plates import PlateRead, PlateStage, StageTimer
from .schedule import PlateSchedule


class InferencePipeline:
    def __init__(self, vehicle: VehicleDetector, tracker: VehicleTracker, plates: PlateStage,
                 schedule: PlateSchedule) -> None:
        self.vehicle = vehicle
        self.tracker = tracker
        self.plates = plates
        self.schedule = schedule
        self.last_timings: tuple[tuple[str, float], ...] = ()

    def process(self, frame: Frame) -> tuple[TrackingResult, tuple[PlateRead, ...]]:
        timer, reads = StageTimer(), []
        with timer.measure("vehicle_detection"):
            detections = self.vehicle.detect(frame)
        with timer.measure("tracking"):
            tracks = self.tracker.update(frame, detections)
        candidates = self.schedule.select(tracks)
        if candidates.tracks:
            reads = self.plates.read(frame, candidates, timer)
            self.schedule.remember(reads)
        self.last_timings = tuple(timer)
        return tracks, tuple(reads)

    def close(self) -> None:
        close_all(self.plates, self.tracker, self.vehicle)

    def __enter__(self) -> InferencePipeline:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def close_all(*components) -> None:
    """Close every component even when one fails, then report the first failure."""
    errors = []
    for component in components:
        try:
            component.close()
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise errors[0]
