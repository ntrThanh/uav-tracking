"""Rules for the plate reading settings."""
from __future__ import annotations

import re
from pathlib import Path

from tracking_app.catalog import ocr_files
from tracking_app.config import OCR_MODELS, Settings, SettingsRules

from .plate_format import available_formats
from .preprocess import available_preprocessors
from .readers import available_backends

READER_FOLDER, TEXT_FINDER_FOLDER = "ocr_model_dir", "ocr_detection_dir"
_TWO_STEP_BACKENDS = ("paddleocr_onnx", "paddle_onnx_direct")  # They find text lines first, with a second model.


def _validate(values: dict) -> None:
    backend = values["ocr_backend"]
    if backend not in available_backends():
        raise ValueError("Unsupported ocr_backend")
    if values["ocr_preprocess_mode"] not in available_preprocessors():
        raise ValueError("Unsupported OCR preprocessing mode")
    if values["plate_format"] not in available_formats():
        raise ValueError("Unsupported plate format")
    two_steps = backend in _TWO_STEP_BACKENDS
    if two_steps and not (values["ocr_model_name"] and values["ocr_detection_model_name"]):
        raise ValueError("PaddleOCR text detection and recognition model names are required")
    for key in (READER_FOLDER, TEXT_FINDER_FOLDER):
        folder = values[key]
        if folder and not Path(folder).is_dir():
            raise ValueError(f"Directory not found: {key}")
        if not folder or (key == TEXT_FINDER_FOLDER and not two_steps):
            continue
        for name in ocr_files(backend):
            if not (Path(folder) / name).is_file():
                raise ValueError(f"Missing {name} in {key}")


def _repair(values: dict) -> None:
    """Absolute paths go stale when the program folder is moved or renamed."""
    for key in (READER_FOLDER, TEXT_FINDER_FOLDER):
        saved = str(values[key] or "")
        if saved and Path(saved).is_dir():
            continue
        name = re.split(r"[\\/]", saved.rstrip("\\/"))[-1]
        if name and (OCR_MODELS / name).is_dir():
            values[key] = str(OCR_MODELS / name)
            continue
        values[key] = getattr(Settings, key)
        backend = values["ocr_backend"]
        if key == READER_FOLDER and backend not in _TWO_STEP_BACKENDS and ocr_files(backend):
            # The reader is gone, so return to the default one instead of giving it files it cannot read.
            values.update(ocr_backend=Settings.ocr_backend, ocr_model_name=Settings.ocr_model_name)


SETTINGS_RULES = SettingsRules(_validate, _repair)
