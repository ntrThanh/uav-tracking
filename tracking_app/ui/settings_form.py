"""The settings as text fields. No widgets, so it can be tested without a window."""
from __future__ import annotations

import tkinter as tk
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict

from tracking_app.bootstrap import build_settings
from tracking_app.catalog import vehicle_classes
from tracking_app.config import TUNING, Settings, save_settings

SCENE, PROCESSING = "scene", "processing"


class SettingsForm:
    """``saved`` is what the app uses; ``vars`` is what the user is typing."""

    def __init__(self, saved: Settings, variable: Callable[..., tk.Variable] = tk.StringVar,
                 save: Callable[[Settings], None] = save_settings) -> None:
        self.saved = saved
        self.vars = {key: variable(value=str(value)) for key, value in asdict(saved).items()}
        self._save = save
        self._listeners: list[Callable[[], None]] = []

    def on_saved(self, listener: Callable[[], None]) -> None:
        self._listeners.append(listener)

    def get(self, key: str) -> str:
        return self.vars[key].get()

    def fill(self, values: Mapping[str, object]) -> None:
        for key, value in values.items():
            self.vars[key].set(str(value))
        if "vehicle_model" in values:  # Each model has its own class names.
            self.vars["vehicle_classes"].set(vehicle_classes(self.get("vehicle_model")))

    def typed(self) -> Settings:
        """Everything in the form, checked but not saved."""
        return build_settings({key: variable.get() for key, variable in self.vars.items()})

    def save(self, keys: Iterable[str]) -> None:
        """Save these fields only; unsaved edits elsewhere stay unsaved."""
        self.store({key: self.get(key) for key in keys})

    def save_all(self) -> Settings:
        self.store({key: self.get(key) for key in self.vars})
        return self.saved

    def store(self, changes: Mapping[str, object]) -> None:
        settings = build_settings({**asdict(self.saved), **changes})
        self._save(settings)
        self.saved = settings
        for key in changes:
            self.vars[key].set(str(getattr(settings, key)))
        for listener in self._listeners:
            listener()

    def reset(self, keys: Iterable[str]) -> None:
        defaults = Settings()
        for key in keys:
            self.vars[key].set(vehicle_classes(self.saved.vehicle_model) if key == "vehicle_classes"
                               else str(getattr(defaults, key)))

    # ---------------------------------------------------------------- simple choices
    @staticmethod
    def _presets(name: str) -> tuple[str, dict]:
        """The setting behind a simple choice, and the value of each option."""
        return ("vehicle_model", TUNING.ui.scenes) if name == SCENE else ("stride", TUNING.ui.strides)

    def preset(self, name: str) -> str:
        """The simple choice that matches the current values, or "" when advanced settings differ from all."""
        key, options = self._presets(name)
        return next((option for option, value in options.items() if self.get(key) == str(value)), "")

    def choose_preset(self, name: str, option: str) -> None:
        key, options = self._presets(name)
        self.fill({key: options[option]})
