"""OCR extension point. Add a reader without changing the session runner."""
from __future__ import annotations

import re
from typing import Callable, Protocol

import numpy as np

from tracking_app.config import Settings


class PlateReader(Protocol):
    def read(self, crop: np.ndarray) -> tuple[str, float] | None: ...


class FormattedRead(tuple):
    """A ``(text, confidence)`` read that also records whether the text passed the plate
    format. It unpacks and compares like a plain 2-tuple, so callers that ignore ``valid``
    keep working."""

    valid: bool

    def __new__(cls, text: str, confidence: float, valid: bool) -> "FormattedRead":
        read = super().__new__(cls, (text, confidence))
        read.valid = valid
        return read


class PreprocessedReader:
    """Apply a replaceable preprocessor before any OCR backend.

    With a plate format, a read that breaks the plate syntax does not stop the search:
    the next variant is tried, and the invalid read is kept, at a lower confidence,
    only when no variant yields a valid plate.
    """

    INVALID_FORMAT_PENALTY = 0.5

    def __init__(self, reader: PlateReader, preprocessor, formatter=None) -> None:
        self.reader = reader
        self.preprocessor = preprocessor
        self.formatter = formatter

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
                fallback = FormattedRead(text, result[1] * self.INVALID_FORMAT_PENALTY, False)
        return fallback


def normalize_plate(value: str) -> str:
    # Vietnamese plates print Đ (MĐ, TĐ series); keep it as D instead of dropping it.
    return re.sub(r"[^A-Z0-9]", "", value.upper().replace("Đ", "D"))


def reading_order(boxes) -> list[int]:
    """Indices of xyxy boxes in reading order: lines top to bottom, then left to right.

    Two-line plates put several boxes on one line whose top edges differ by a few pixels;
    sorting by (y1, x1) alone can then read the right box before the left one.
    """
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2)
    lines: list[list[int]] = []
    for index in order:
        y1, y2 = boxes[index][1], boxes[index][3]
        if lines:
            line = lines[-1]
            top = min(boxes[i][1] for i in line)
            bottom = max(boxes[i][3] for i in line)
            overlap = min(y2, bottom) - max(y1, top)
            if overlap >= 0.5 * min(y2 - y1, bottom - top):
                line.append(index)
                continue
        lines.append([index])
    return [index for line in lines for index in sorted(line, key=lambda i: boxes[i][0])]


class NoOCR:
    def read(self, crop: np.ndarray) -> tuple[str, float] | None:
        return None


class PaddleOCRReader:
    """PaddleOCR text detection + recognition, both run by ONNX Runtime."""

    def __init__(self, settings: Settings) -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise RuntimeError("PaddleOCR is missing. Install the app requirements to read license plates.") from exc
        options = {
            "engine": "onnxruntime",
            "text_detection_model_name": settings.ocr_detection_model_name,
            "text_recognition_model_name": settings.ocr_model_name,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if settings.device != "auto":
            options["device"] = "gpu" if settings.device == "cuda" else "cpu"
        if settings.ocr_model_dir:
            options["text_recognition_model_dir"] = settings.ocr_model_dir
        if settings.ocr_detection_dir:
            options["text_detection_model_dir"] = settings.ocr_detection_dir
        self.reader = PaddleOCR(**options)
        self.minimum = settings.ocr_confidence

    def read(self, crop: np.ndarray) -> tuple[str, float] | None:
        if crop.size == 0:
            return None
        results = self.reader.predict(crop)
        candidates = []
        for result in results:
            payload = result.json.get("res", result.json)
            boxes = payload.get("rec_boxes", [])
            for index, (text, score) in enumerate(zip(payload.get("rec_texts", []), payload.get("rec_scores", []))):
                score = float(score)
                if score < self.minimum:
                    continue
                box = boxes[index] if index < len(boxes) else (0, index, 1, index + 1)
                candidates.append((tuple(float(v) for v in box[:4]), normalize_plate(text), score))
        candidates = [candidates[i] for i in reading_order([item[0] for item in candidates])]
        text = "".join(item[1] for item in candidates)
        if not 5 <= len(text) <= 12:
            return None
        return text, min(item[2] for item in candidates)


Factory = Callable[[Settings], PlateReader]
_BACKENDS: dict[str, Factory] = {}


def register_backend(name: str, factory: Factory) -> None:
    if name in _BACKENDS:
        raise ValueError(f"OCR backend already registered: {name}")
    _BACKENDS[name] = factory


def available_backends() -> tuple[str, ...]:
    return tuple(sorted(_BACKENDS))


def create_reader(settings: Settings) -> PlateReader:
    try:
        reader = _BACKENDS[settings.ocr_backend](settings)
    except KeyError as exc:
        raise ValueError(f"Unsupported OCR backend: {settings.ocr_backend}") from exc
    if settings.ocr_backend == "none":
        return reader
    from .plate_format import get_format
    from .preprocess import create_preprocessor
    return PreprocessedReader(reader, create_preprocessor(settings), get_format(settings.plate_format))


register_backend("none", lambda settings: NoOCR())
register_backend("paddleocr_onnx", PaddleOCRReader)
from .onnx_direct import PaddleONNXReader  # noqa: E402
register_backend("paddle_onnx_direct", PaddleONNXReader)
