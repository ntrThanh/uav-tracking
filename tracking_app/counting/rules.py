"""Rules for the counting line setting."""
from __future__ import annotations

from tracking_app.config import SettingsRules

from .line import CountLine


def _validate(values: dict) -> None:
    line = CountLine.from_json(values["count_line"])
    values["count_line"] = line.to_json() if line else ""


SETTINGS_RULES = SettingsRules(_validate)
