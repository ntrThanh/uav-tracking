"""Build the pipeline that runs every model on this computer."""
from __future__ import annotations

from tracking_app.config import Settings
from tracking_app.ocr import create_reader
from tracking_app.plate import create_detector as create_plate_detector
from tracking_app.tracking import create_tracker
from tracking_app.vehicle import create_detector as create_vehicle_detector

from .plates import LocalPlateStage
from .schedule import PlateSchedule
from .session import InferencePipeline, close_all


def create_pipeline(settings: Settings) -> InferencePipeline:
    reader, opened = create_reader(settings), []
    try:
        for create in (create_vehicle_detector, create_tracker, create_plate_detector):
            opened.append(create(settings))
        vehicle, tracker, plate = opened
        return InferencePipeline(vehicle, tracker, LocalPlateStage(plate, reader, settings.plate_margin),
                                 PlateSchedule.from_settings(settings))
    except Exception:
        close_all(*reversed(opened))
        raise
