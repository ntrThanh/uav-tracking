"""Rules for the vehicle settings."""
from __future__ import annotations

from tracking_app.catalog import VEHICLE, detector_choices, detector_metadata
from tracking_app.config import Settings, SettingsRules

from .detectors import available_backends, class_names


def _validate(values: dict) -> None:
    if values["vehicle_backend"] not in available_backends():
        raise ValueError("Unsupported vehicle_backend")
    if not values["vehicle_classes"]:
        raise ValueError("Select at least one vehicle class")
    if values["vehicle_backend"] != "engine":
        return
    model = detector_metadata(values["vehicle_model"], VEHICLE, "vehicle_model")
    unknown = class_names(values["vehicle_classes"]) - {name.lower() for name in model.classes.values()}
    if unknown:
        raise ValueError(f"Vehicle classes not found in the model: {', '.join(sorted(unknown))}")


def _repair(values: dict) -> None:
    """A model added by the user may have been moved or deleted since."""
    if values["vehicle_backend"] == "engine" and values["vehicle_model"] not in detector_choices(VEHICLE).values():
        values.update(vehicle_model=Settings.vehicle_model, vehicle_classes=Settings.vehicle_classes)


SETTINGS_RULES = SettingsRules(_validate, _repair)
