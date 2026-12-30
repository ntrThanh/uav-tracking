"""The saved settings file, including files written by older versions."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict

from tracking_app.common.files import read_json, write_json

from . import paths
from .settings import Settings, SettingsRules, Values, parse_settings


def _migrate(values: Values) -> Values:
    if "plate_iou" not in values and "iou" in values:  # Both thresholds used to be one setting.
        values = {**values, "plate_iou": values["iou"]}
    renamed = read_json(paths.DEFAULTS / "migrations.json")
    return {key: renamed.get(key, {}).get(value, value) if isinstance(value, str) else value
            for key, value in values.items()}


def load_settings(rules: Iterable[SettingsRules] = ()) -> Settings:
    path, rules = paths.settings_file(), tuple(rules)
    if not path.exists():
        return parse_settings({}, rules)
    values = {**asdict(Settings()), **_migrate(read_json(path))}
    for rule in rules:
        rule.repair(values)
    return parse_settings(values, rules)


def save_settings(settings: Settings) -> None:
    write_json(paths.settings_file(), asdict(settings))
