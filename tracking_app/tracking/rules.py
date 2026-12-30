"""Rules for the tracker settings."""
from __future__ import annotations

from tracking_app.config import SettingsRules
from tracking_app.engine.trackers import available_trackers
from tracking_app.engine.trackers.registry import is_installed

from .trackers import available_backends


def _validate(values: dict) -> None:
    if values["tracker_backend"] not in available_backends():
        raise ValueError("Unsupported tracker_backend")
    if values["tracker_backend"] == "engine" and values["tracker"] not in available_trackers():
        raise ValueError("Unsupported tracker")


def _repair(values: dict) -> None:
    if values["tracker_backend"] == "engine" and not is_installed(values["tracker"]):
        values["tracker"] = values["tracker"].removesuffix("_lib")  # Same algorithm, built into the app.


SETTINGS_RULES = SettingsRules(_validate, _repair)
