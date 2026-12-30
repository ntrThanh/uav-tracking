"""Replaceable image preparation before plate OCR."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from typing import Protocol

import cv2
import numpy as np

from tracking_app.common.registry import Registry
from tracking_app.config import TUNING, Settings

MODES = ("none", "clahe", "auto")


class PlatePreprocessor(Protocol):
    def variants(self, image: np.ndarray) -> Iterable[np.ndarray]: ...


@dataclass(frozen=True)
class PreprocessStage:
    label: str
    image: np.ndarray
    ocr_attempt: int | None = None


class StandardPlatePreprocessor:
    def __init__(self, mode: str, settings: Settings) -> None:
        self.settings = settings
        self.mode = mode

    def stages(self, image: np.ndarray) -> Iterable[PreprocessStage]:
        steps = [PreprocessStage("Original crop", image)]
        height, width = image.shape[:2]
        scale = min(self.settings.ocr_upscale, TUNING.ocr.max_upscaled_side / max(width, height))
        if scale > 1:
            image = cv2.resize(image, (round(width * scale), round(height * scale)),
                               interpolation=cv2.INTER_CUBIC)
            steps.append(PreprocessStage(f"Resize x{scale:.2f}", image))
        if self.settings.ocr_sharpen:
            blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
            amount = self.settings.ocr_sharpen
            image = cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)
            steps.append(PreprocessStage(f"Sharpen {amount:g}", image))
        if self.mode in ("none", "auto"):
            steps[-1] = replace(steps[-1], ocr_attempt=1)
        yield from steps
        if self.mode in ("clahe", "auto"):
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            light, a, b = cv2.split(lab)
            light = cv2.createCLAHE(clipLimit=self.settings.ocr_clahe_clip,
                                    tileGridSize=(TUNING.ocr.clahe_grid,) * 2).apply(light)
            yield PreprocessStage(f"CLAHE {self.settings.ocr_clahe_clip:g}",
                                  cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR),
                                  2 if self.mode == "auto" else 1)

    def variants(self, image: np.ndarray) -> Iterable[np.ndarray]:
        for stage in self.stages(image):
            if stage.ocr_attempt is not None:
                yield stage.image


_PREPROCESSORS: Registry[Callable[[Settings], PlatePreprocessor]] = Registry("OCR preprocessor")
register_preprocessor = _PREPROCESSORS.register
available_preprocessors = _PREPROCESSORS.names


def create_preprocessor(settings: Settings) -> PlatePreprocessor:
    return _PREPROCESSORS.get(settings.ocr_preprocess_mode)(settings)


def preprocessing_stages(settings: Settings, image: np.ndarray) -> list[PreprocessStage]:
    """Every step from the plate crop to the images given to the reader, for showing them to the user."""
    processor = create_preprocessor(settings)
    if isinstance(processor, StandardPlatePreprocessor):
        return list(processor.stages(image))
    return [PreprocessStage("Original crop", image),
            *(PreprocessStage(f"OCR input {index}", variant, index)
              for index, variant in enumerate(processor.variants(image), 1))]


for _mode in MODES:
    register_preprocessor(_mode, partial(StandardPlatePreprocessor, _mode))
