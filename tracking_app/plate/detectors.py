"""Plate regions are detected inside tracked vehicle boxes."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from tracking_app.catalog import configured_registry
from tracking_app.common.registry import Registry
from tracking_app.config import Settings
from tracking_app.engine.detectors import build_detector
from tracking_app.engine.roi import TrackROIDetector
from tracking_app.engine.schema import DetectionResult, Frame, TrackingResult


class PlateDetector(Protocol):
    def detect(self, frame: Frame, tracks: TrackingResult) -> DetectionResult: ...
    def close(self) -> None: ...


_BACKENDS: Registry[Callable[[Settings], PlateDetector]] = Registry("plate_backend")
register_backend = _BACKENDS.register
available_backends = _BACKENDS.names


def create_detector(settings: Settings) -> PlateDetector:
    return _BACKENDS.get(settings.plate_backend)(settings)


def _engine(settings: Settings) -> PlateDetector:
    models = configured_registry(settings.plate_model, conf=settings.plate_confidence, iou=settings.plate_iou)
    return TrackROIDetector(build_detector(settings.plate_model, models, settings.device))


register_backend("engine", _engine)
