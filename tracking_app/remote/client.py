"""Pipeline parts that ask a GPU server for boxes and plates; everything else is the normal pipeline."""
from __future__ import annotations

from time import perf_counter

import cv2

from tracking_app.catalog import registry
from tracking_app.common.images import encode_jpeg, padded_box
from tracking_app.config import TUNING, Settings
from tracking_app.engine.schema import Detection, DetectionResult, Frame, TrackingResult
from tracking_app.pipeline import InferencePipeline, PlateRead, PlateSchedule, StageTimer
from tracking_app.tracking import create_tracker

from .connection import Connection


class RemoteVehicleDetector:
    """Sends the picture already reduced to the model size, so little data travels."""

    def __init__(self, connection: Connection, model_id: str) -> None:
        self._connection, self._model_id = connection, model_id
        self._size = max(registry().get(model_id).input_size)

    def detect(self, frame: Frame) -> DetectionResult:
        height, width = frame.image.shape[:2]
        scale = self._size / max(width, height)
        small = cv2.resize(frame.image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
        answer = self._connection.ask("/vehicles", images=[encode_jpeg(small, TUNING.remote.vehicle_quality)])
        sx, sy = width / small.shape[1], height / small.shape[0]
        return DetectionResult(frame.meta, tuple(
            Detection((x1 * sx, y1 * sy, x2 * sx, y2 * sy), score, class_id, name, self._model_id)
            for x1, y1, x2, y2, score, class_id, name in answer["boxes"]), self._model_id)

    def close(self) -> None:
        self._connection.close()


class RemotePlateStage:
    """Sends the picture of each vehicle; plates are found and read in one request."""

    def __init__(self, connection: Connection, margin: float) -> None:
        self._connection, self._margin = connection, margin

    def read(self, frame: Frame, vehicles: TrackingResult, timer: StageTimer) -> list[PlateRead]:
        started = perf_counter()
        height, width = frame.image.shape[:2]
        ids, origins, boxes, images = [], [], [], []
        for track in vehicles.tracks:
            vehicle = padded_box(track.bbox, 0, width, height)
            if vehicle is None:
                continue
            # Room around the vehicle, because the server also grows the plate box.
            left, top, right, bottom = padded_box(vehicle, self._margin, width, height)
            ids.append(track.track_id)
            origins.append((left, top))
            boxes.append((vehicle[0] - left, vehicle[1] - top, vehicle[2] - left, vehicle[3] - top))
            images.append(encode_jpeg(frame.image[top:bottom, left:right], TUNING.remote.plate_quality))
        if not ids:
            return []
        answer = self._connection.ask("/plates", {"boxes": boxes}, images)
        reads = [PlateRead(track_id, text, confidence, (x1 + left, y1 + top, x2 + left, y2 + top), found, valid)
                 for track_id, (left, top), rows in zip(ids, origins, answer["plates"])
                 for (x1, y1, x2, y2), found, text, confidence, valid in rows]
        timer.add("plate_detection", (perf_counter() - started) * 1000 - answer["read_ms"])
        if reads:
            timer.add("ocr", answer["read_ms"])
        return reads

    def close(self) -> None:
        self._connection.close()


def create_remote_pipeline(settings: Settings, address: str, token: str) -> InferencePipeline:
    connection = Connection(address, token, settings)
    connection.start()
    return InferencePipeline(RemoteVehicleDetector(connection, settings.vehicle_model), create_tracker(settings),
                             RemotePlateStage(connection, settings.plate_margin), PlateSchedule.from_settings(settings))
