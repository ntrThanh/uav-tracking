"""Tracker adapter factory backed by the app's local tracker registry."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from tracking_app.catalog import registry
from tracking_app.common.registry import Registry
from tracking_app.config import TUNING, Settings
from tracking_app.engine.schema import DetectionResult, Frame, TrackingResult
from tracking_app.engine.tracking import TrackerAdapter


class VehicleTracker(Protocol):
    def update(self, frame: Frame, detections: DetectionResult) -> TrackingResult: ...
    def close(self) -> None: ...


_BACKENDS: Registry[Callable[[Settings], VehicleTracker]] = Registry("tracker_backend")
register_backend = _BACKENDS.register
available_backends = _BACKENDS.names


def create_tracker(settings: Settings) -> VehicleTracker:
    return _BACKENDS.get(settings.tracker_backend)(settings)


def _engine(settings: Settings) -> VehicleTracker:
    classes = registry().get(settings.vehicle_model).classes
    # 0 means automatic; a session replaces it with the rate of its source, other callers get the usual rate.
    frame_rate = settings.frame_rate or TUNING.tracking.default_frame_rate
    return TrackerAdapter(settings.tracker, classes, frame_rate=frame_rate, det_thresh=settings.track_threshold)


register_backend("engine", _engine)
