"""Vehicle detection depends on a contract, not one model architecture."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Protocol

from tracking_app.catalog import configured_registry, registry
from tracking_app.common.registry import Registry
from tracking_app.config import Settings
from tracking_app.engine.detectors import build_detector
from tracking_app.engine.schema import DetectionResult, Frame


class VehicleDetector(Protocol):
    def detect(self, frame: Frame) -> DetectionResult: ...
    def close(self) -> None: ...


class FilteredVehicleDetector:
    def __init__(self, detector: VehicleDetector, names: set[str]) -> None:
        self.detector = detector
        self.names = names

    def detect(self, frame: Frame) -> DetectionResult:
        result = self.detector.detect(frame)
        return replace(result, detections=tuple(d for d in result.detections
                                                if d.class_name.lower() in self.names))

    def close(self) -> None:
        self.detector.close()


_BACKENDS: Registry[Callable[[Settings], VehicleDetector]] = Registry("vehicle_backend")
register_backend = _BACKENDS.register
available_backends = _BACKENDS.names


def create_detector(settings: Settings) -> VehicleDetector:
    return _BACKENDS.get(settings.vehicle_backend)(settings)


def class_names(text: str) -> set[str]:
    """The comma-separated setting as a set of lower-case names."""
    return {name.strip().lower() for name in text.split(",") if name.strip()}


def _engine(settings: Settings) -> VehicleDetector:
    names = class_names(settings.vehicle_classes)
    classes = registry().get(settings.vehicle_model).classes
    keep = sorted(class_id for class_id, name in classes.items() if name.lower() in names)
    models = configured_registry(settings.vehicle_model, keep_classes=keep, conf=settings.confidence, iou=settings.iou)
    return FilteredVehicleDetector(build_detector(settings.vehicle_model, models, settings.device), names)


register_backend("engine", _engine)
