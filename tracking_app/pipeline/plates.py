"""Find and read the plates of chosen vehicles. The remote module has another implementation of the same stage."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Protocol

from tracking_app.common.images import Box, padded_box
from tracking_app.engine.schema import Frame, TrackingResult
from tracking_app.ocr import PlateReader
from tracking_app.plate import PlateDetector

# Stages a session reports, in the order they are shown. "speed" and "other" are added by the session.
TIMING_STAGES = ("vehicle_detection", "tracking", "plate_detection", "ocr", "speed", "other")


class StageTimer(list):
    """The time spent in each stage of one frame, as (stage, milliseconds)."""

    def add(self, stage: str, milliseconds: float) -> None:
        self.append((stage, milliseconds))

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        started = perf_counter()
        yield
        self.add(stage, (perf_counter() - started) * 1000)


@dataclass(frozen=True)
class PlateRead:
    track_id: int
    text: str
    confidence: float
    bbox: Box | None = field(default=None, compare=False)
    detection_confidence: float = field(default=0.0, compare=False)
    valid: bool = field(default=True, compare=False)  # Passed the plate format.


class PlateStage(Protocol):
    def read(self, frame: Frame, vehicles: TrackingResult, timer: StageTimer) -> list[PlateRead]: ...
    def close(self) -> None: ...


class LocalPlateStage:
    def __init__(self, detector: PlateDetector, reader: PlateReader, margin: float = 0.0) -> None:
        self.detector = detector
        self.reader = reader
        self.margin = margin

    def read(self, frame: Frame, vehicles: TrackingResult, timer: StageTimer) -> list[PlateRead]:
        with timer.measure("plate_detection"):
            regions = self.detector.detect(frame, vehicles).detections
        reads = []
        for region in regions:
            track_id = region.metadata.get("parent_track_id")
            box = padded_box(region.bbox, self.margin, frame.meta.original_width, frame.meta.original_height)
            if track_id is None or box is None:
                continue
            x1, y1, x2, y2 = box
            with timer.measure("ocr"):
                result = self.reader.read(frame.image[y1:y2, x1:x2])
            text, confidence = result or ("", 0.0)
            reads.append(PlateRead(int(track_id), text, confidence, box, region.confidence,
                                   getattr(result, "valid", True)))
        return reads

    def close(self) -> None:
        self.detector.close()
