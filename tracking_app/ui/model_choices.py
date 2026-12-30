"""The model lists on the Settings page: what can be chosen and which settings each choice stands for."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tracking_app import catalog
from tracking_app.bootstrap import add_plate_reader
from tracking_app.engine.trackers import available_trackers
from tracking_app.i18n import _

from .settings_form import SettingsForm

Options = dict[str, dict[str, str]]  # Shown name -> settings


@dataclass(frozen=True)
class ModelChoice:
    name: str
    title: str
    options: Callable[[SettingsForm], Options]
    add: Callable[[str], dict[str, str]] | None = None  # Register a file and return its settings.

    def current(self, form: SettingsForm) -> str:
        """The shown name of the values in the form, or ""."""
        return next((label for label, values in self.options(form).items()
                     if all(form.get(key) == value for key, value in values.items())), "")


def _detector(name: str, title: str, task: str, key: str) -> ModelChoice:
    return ModelChoice(name, title,
                       lambda _form: {_(label): {key: model}
                                      for label, model in catalog.detector_choices(task).items()},
                       lambda path: {key: catalog.add_detector(path, task)})


def _plate_readers(_form: SettingsForm) -> Options:
    return {**{_(model.label): model.settings for model in catalog.ocr_models()},
            _("Do not read plates"): {"ocr_backend": "none"}}


def _trackers(form: SettingsForm) -> Options:
    labels, current = catalog.tracker_labels(), form.get("tracker")
    return {labels.get(name, name): {"tracker": name} for name in available_trackers()
            if name in labels or name == current}


MODEL_CHOICES = (
    _detector("vehicle", "Find vehicles", catalog.VEHICLE, "vehicle_model"),
    _detector("plate", "Find plates", catalog.PLATE, "plate_model"),
    ModelChoice("ocr", "Read plates", _plate_readers, lambda path: add_plate_reader(path).settings),
    ModelChoice("tracker", "Tracking", _trackers),
)
