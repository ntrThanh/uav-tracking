"""The plate reader contract and its registry. Add a reader without changing the code that uses it."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from tracking_app.common.registry import Registry
from tracking_app.config import TUNING, Settings

from .fast_plate import FastPlateReader
from .onnx_direct import PaddleONNXReader
from .paddle_sdk import PaddleOCRReader
from .plate_format import Formatter, get_format
from .preprocess import PlatePreprocessor, create_preprocessor

NO_READER = "none"


class PlateReader(Protocol):
    def read(self, crop: np.ndarray) -> tuple[str, float] | None: ...


class FormattedRead(tuple):
    """A ``(text, confidence)`` read that also records whether the text passed the plate
    format. It unpacks and compares like a plain 2-tuple, so callers that ignore ``valid``
    keep working."""

    valid: bool

    def __new__(cls, text: str, confidence: float, valid: bool) -> FormattedRead:
        read = super().__new__(cls, (text, confidence))
        read.valid = valid
        return read


class PreprocessedReader:
    """Apply a replaceable preprocessor before any OCR backend.

    With a plate format, a read that breaks the plate syntax does not stop the search:
    the next variant is tried, and the invalid read is kept, at a lower confidence,
    only when no variant yields a valid plate.
    """

    def __init__(self, reader: PlateReader, preprocessor: PlatePreprocessor, formatter: Formatter | None = None,
                 invalid_penalty: float = TUNING.ocr.invalid_format_penalty) -> None:
        self.reader = reader
        self.preprocessor = preprocessor
        self.formatter = formatter
        self.invalid_penalty = invalid_penalty

    def read(self, crop: np.ndarray) -> tuple[str, float] | None:
        if crop.size == 0:
            return None
        fallback = None
        for variant in self.preprocessor.variants(crop):
            result = self.reader.read(variant)
            if not result:
                continue
            if self.formatter is None:
                return result
            text, valid = self.formatter(result[0])
            if valid:
                return FormattedRead(text, result[1], True)
            if fallback is None:
                fallback = FormattedRead(text, result[1] * self.invalid_penalty, False)
        return fallback


class NoOCR:
    def read(self, crop: np.ndarray) -> tuple[str, float] | None:
        return None


_BACKENDS: Registry[Callable[[Settings], PlateReader]] = Registry("ocr_backend")
register_backend = _BACKENDS.register
available_backends = _BACKENDS.names


def create_reader(settings: Settings) -> PlateReader:
    reader = _BACKENDS.get(settings.ocr_backend)(settings)
    if settings.ocr_backend == NO_READER:
        return reader
    return PreprocessedReader(reader, create_preprocessor(settings), get_format(settings.plate_format))


register_backend(NO_READER, lambda settings: NoOCR())
register_backend("paddleocr_onnx", PaddleOCRReader)
register_backend("paddle_onnx_direct", PaddleONNXReader)
register_backend("fast_plate_ocr", FastPlateReader)
