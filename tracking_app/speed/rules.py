"""Rules for the speed settings."""
from __future__ import annotations

from tracking_app.config import SettingsRules

from .calibration import SpeedCalibration


def _validate(values: dict) -> None:
    if values["speed_calibration"]:
        values["speed_calibration"] = SpeedCalibration.from_json(values["speed_calibration"]).to_json()


SETTINGS_RULES = SettingsRules(_validate)
