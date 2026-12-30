"""The models behind the server, independent from HTTP."""
from __future__ import annotations

import json
import threading
from time import perf_counter

import numpy as np

from tracking_app.bootstrap import build_settings
from tracking_app.catalog import ocr_files, ocr_models
from tracking_app.engine.schema import Frame, FrameMetadata, Track, TrackingResult
from tracking_app.ocr import create_reader
from tracking_app.pipeline import LocalPlateStage, StageTimer
from tracking_app.plate import create_detector as create_plate_detector
from tracking_app.vehicle import create_detector as create_vehicle_detector

from .protocol import SETTINGS, pack, unpack

WARM_UP_SHAPE = (360, 640, 3)


def _frame(image: np.ndarray) -> Frame:
    height, width = image.shape[:2]
    return Frame(image, FrameMetadata("remote", 0, 0.0, width, height))


def _with_own_files(values: dict) -> dict:
    """Clients name a plate reader; the folder always comes from this computer."""
    backend, name = values.get("ocr_backend"), values.pop("ocr_model_name", "")
    if not ocr_files(backend):
        return values
    for model in ocr_models():
        if model.backend == backend and model.settings["ocr_model_name"] == name:
            return {**values, **model.settings}
    raise ValueError(f"The server does not have this model: {name}")


class LoadedModels:
    """The models for one set of settings."""

    def __init__(self, values: dict, device: str) -> None:
        values = _with_own_files({key: values[key] for key in SETTINGS if key in values})
        settings = build_settings({**values, "device": device})
        reader = create_reader(settings)
        self._vehicle = create_vehicle_detector(settings)
        self._plates = LocalPlateStage(create_plate_detector(settings), reader, settings.plate_margin)
        blank = np.zeros(WARM_UP_SHAPE, np.uint8)
        self.vehicles(blank)  # The first run on a GPU is slow, so do it before the video starts.
        self.plates([(blank, (0, 0, blank.shape[1], blank.shape[0]))])
        reader.read(blank[:60, :160])

    @property
    def device(self) -> str:
        choice = getattr(getattr(self._vehicle, "detector", None), "runtime_choice", None)
        return choice.device if choice else "unknown"

    def vehicles(self, image: np.ndarray) -> list[tuple]:
        return [(*d.bbox, d.confidence, d.class_id, d.class_name)
                for d in self._vehicle.detect(_frame(image)).detections]

    def plates(self, crops: list[tuple[np.ndarray, tuple]]) -> tuple[list[list[tuple]], float]:
        """Plate boxes with their text per crop, and the time spent reading. The given box marks the vehicle."""
        found, timer = [], StageTimer()
        for image, box in crops:
            frame, track = _frame(image), Track(1, tuple(box), 1.0, 0, "vehicle", "tracked", 0.0)
            reads = self._plates.read(frame, TrackingResult(frame.meta, (track,), "remote"), timer)
            found.append([(read.bbox, read.detection_confidence, read.text, read.confidence, read.valid)
                          for read in reads])
        return found, sum(milliseconds for stage, milliseconds in timer if stage == "ocr")

    def close(self) -> None:
        self._vehicle.close()
        self._plates.close()


class ModelService:
    def __init__(self, device: str) -> None:
        self._device = device
        self._lock = threading.Lock()  # The models hold per-image state, and one GPU gains nothing from overlap.
        self._key, self._models = "", None
        self._actions = {"/start": self._start, "/vehicles": self._find_vehicles, "/plates": self._read_plates}

    def handle(self, path: str, body: bytes) -> bytes:
        header, images = unpack(body)
        action = self._actions.get(path)
        if action is None:
            raise ValueError("Unknown request")
        with self._lock:
            self._load(header["settings"])
            started = perf_counter()
            result = action(header, images)
            return pack({**result, "ms": (perf_counter() - started) * 1000})

    def _load(self, settings: dict) -> None:
        key = json.dumps(settings, sort_keys=True)
        if key == self._key:
            return
        if self._models:
            self._models.close()
        self._key, self._models = "", None
        self._models = LoadedModels(settings, self._device)
        self._key = key

    def _start(self, _header: dict, _images: list) -> dict:
        return {"ready": True, "device": self._models.device}

    def _find_vehicles(self, _header: dict, images: list) -> dict:
        return {"boxes": self._models.vehicles(images[0])}

    def _read_plates(self, header: dict, images: list) -> dict:
        plates, read_ms = self._models.plates(list(zip(images, header["boxes"], strict=True)))
        return {"plates": plates, "read_ms": read_ms}
