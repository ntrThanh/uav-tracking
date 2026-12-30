"""Look up models and describe them for the interface."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from tracking_app.common.files import read_json
from tracking_app.config import paths
from tracking_app.engine.models import ModelRegistry
from tracking_app.engine.schema import ModelMetadata

from . import user_models

VEHICLE, PLATE = "object_detection", "license_plate_detection"


@dataclass(frozen=True)
class OcrModel:
    label: str
    backend: str
    folder: str

    @property
    def settings(self) -> dict[str, str]:
        return {"ocr_backend": self.backend, "ocr_model_name": Path(self.folder).name, "ocr_model_dir": self.folder}

    @property
    def is_complete(self) -> bool:
        return all((Path(self.folder) / name).is_file() for name in ocr_files(self.backend))


@lru_cache(maxsize=1)
def _bundled() -> dict:
    return read_json(paths.CATALOG)


def registry() -> ModelRegistry:
    """Bundled detectors plus the ones added by the user."""
    models = ModelRegistry.from_json(paths.CATALOG)
    for item in user_models.read()["models"]:
        try:
            models.register(ModelMetadata(**{**item, "classes": {int(k): str(v) for k, v in item["classes"].items()},
                                             "input_size": tuple(item["input_size"])}))
        except (KeyError, TypeError, ValueError, AttributeError):  # A damaged entry must not hide the others.
            continue
    return models


def configured_registry(model_id: str, **postprocess) -> ModelRegistry:
    """A registry with one detector whose thresholds come from the settings."""
    models = registry()
    model = models.get(model_id)
    configured = ModelRegistry(models.base_dir)
    configured.register(replace(model, postprocess={**model.postprocess, **postprocess}))
    return configured


def detector_metadata(model_id: str, task: str, field: str) -> ModelMetadata:
    """The chosen detector, or ValueError when it cannot do this task. ``field`` names the setting in the message."""
    try:
        model = registry().get(model_id)
    except KeyError as exc:
        raise ValueError(f"Model not found: {model_id}") from exc
    if model.task != task or model.runtime != "onnxruntime" or not model.weights.endswith(".onnx"):
        raise ValueError(f"{field} must be an ONNX model for the selected task")
    return model


def detector_choices(task: str) -> dict[str, str]:
    """Label -> model ID, only for files that are really there."""
    models = registry()
    return {model.label or model.model_id: model.model_id for model in models.models()
            if model.task == task and (models.base_dir / model.weights).is_file()}


def vehicle_classes(model_id: str) -> str:
    """The road vehicles a model knows; every class when none of the names is familiar."""
    familiar = set(_bundled()["vehicle_class_names"])
    names = list(registry().get(model_id).classes.values())
    return ",".join([name for name in names if name.lower() in familiar] or names)


def ocr_files(backend: str) -> tuple[str, ...]:
    """Files a plate reader needs in its folder; none for readers added by a plugin."""
    return tuple(_bundled()["ocr_backends"].get(backend, ()))


def ocr_models() -> list[OcrModel]:
    models = [OcrModel(item["label"], item["backend"], str(paths.APP_DIR / item["folder"]))
              for item in _bundled()["ocr"]]
    for item in user_models.read()["ocr"]:
        try:
            models.append(OcrModel(str(item["label"]), str(item["backend"]), str(item["folder"])))
        except (KeyError, TypeError):
            continue
    return [model for model in models if model.is_complete]


def tracker_labels() -> dict[str, str]:
    return dict(_bundled()["trackers"])
