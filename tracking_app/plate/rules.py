"""Rules for the plate detection settings."""
from __future__ import annotations

from tracking_app.catalog import PLATE, detector_choices, detector_metadata
from tracking_app.config import Settings, SettingsRules

from .detectors import available_backends


def _validate(values: dict) -> None:
    if values["plate_backend"] not in available_backends():
        raise ValueError("Unsupported plate_backend")
    if values["plate_backend"] == "engine":
        detector_metadata(values["plate_model"], PLATE, "plate_model")


def _repair(values: dict) -> None:
    if values["plate_backend"] == "engine" and values["plate_model"] not in detector_choices(PLATE).values():
        values["plate_model"] = Settings.plate_model


SETTINGS_RULES = SettingsRules(_validate, _repair)
