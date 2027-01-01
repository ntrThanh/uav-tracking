"""Composition root: the only place that knows every module and connects them.

Feature modules never import this file. The window, the model server and the self-test are built on top of it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from tracking_app import catalog, config, counting, ocr, plate, speed, tracking, vehicle
from tracking_app.config import Settings, paths
from tracking_app.plugins import load_plugins
from tracking_app.sessions import SessionRunner
from tracking_app.storage import SessionStore
from tracking_app.updates import ReleaseFeed, Updater, current_installation

SETTINGS_RULES = (vehicle.SETTINGS_RULES, plate.SETTINGS_RULES, tracking.SETTINGS_RULES, ocr.SETTINGS_RULES,
                  speed.SETTINGS_RULES, counting.SETTINGS_RULES)
_PROBE_SHAPE = (60, 160, 3)


def build_settings(values: dict) -> Settings:
    """Settings checked by every module that uses them. Missing fields get their default."""
    load_plugins()
    return config.parse_settings(values, SETTINGS_RULES)


def load_settings() -> Settings:
    load_plugins()
    return config.load_settings(SETTINGS_RULES)


def add_plate_reader(path: str | Path) -> catalog.OcrModel:
    """Register a plate reading model after running it once."""
    def probe(model: catalog.OcrModel) -> None:
        reader = ocr.create_reader(replace(Settings(), **model.settings, device="cpu", ocr_preprocess_mode="none"))
        reader.read(np.full(_PROBE_SHAPE, 200, np.uint8))

    return catalog.add_ocr(path, ocr.available_backends(), probe)


@dataclass(frozen=True)
class Services:
    """What the interface works with."""

    store: SessionStore
    runner: SessionRunner
    updater: Updater


def create_services() -> Services:
    store = SessionStore(paths.sessions_file())
    return Services(store, SessionRunner(store), Updater(ReleaseFeed(), current_installation()))
