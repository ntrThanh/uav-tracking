"""Local ONNX Runtime adapter for exported PaddleOCR DB/CTC models.

This keeps the desktop app usable when the PaddleOCR Python package is absent.
The official PaddleOCR adapter remains available as ``paddleocr_onnx``.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

from tracking_app.config import TUNING, Settings
from tracking_app.engine.runtime import providers_for, session_options

from .text import is_plate_length, normalize_plate, reading_order

DETECTOR_STEP = 32  # The detector halves the image five times, so its sides must be multiples of 32.
MIN_BLOB_SIDE = 3


def _ordered_corners(box: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left of the text line."""
    box = box[np.argsort(box[:, 0], kind="stable")]
    left, right = box[:2][np.argsort(box[:2, 1])], box[2:][np.argsort(box[2:, 1])]
    return np.float32([left[0], right[0], right[1], left[1]])


def _sort_lines(lines: list[np.ndarray]) -> list[np.ndarray]:
    """Reading order measured along the longest line, so a tilted plate keeps its top line first."""
    if len(lines) < 2:
        return lines
    direction = max((box[1] - box[0] for box in lines), key=np.linalg.norm)
    angle = np.arctan2(direction[1], direction[0])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    level = [box @ turn for box in lines]
    return [lines[i] for i in reading_order([(*box.min(axis=0), *box.max(axis=0)) for box in level])]


def _straighten(image: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    """Cut a tilted text line out of the image and turn it level."""
    top_left, top_right, bottom_right, bottom_left = box
    width = int(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    height = int(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))
    if width < 2 or height < 2:
        return None
    level = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    line = cv2.warpPerspective(image, cv2.getPerspectiveTransform(box, level), (width, height),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.rotate(line, cv2.ROTATE_90_COUNTERCLOCKWISE) if height >= 1.5 * width else line


def _read_description(folder: Path) -> dict:
    return yaml.safe_load((folder / "inference.yml").read_text(encoding="utf-8"))


def _preprocessing(description: dict) -> dict[str, dict]:
    """Image preparation the model was exported with: operation name -> its options."""
    return {name: options or {} for step in description["PreProcess"]["transform_ops"]
            for name, options in step.items()}


class PaddleONNXReader:
    def __init__(self, settings: Settings) -> None:
        detector_dir, recognizer_dir = Path(settings.ocr_detection_dir), Path(settings.ocr_model_dir)
        providers, options = providers_for(settings.device), session_options()
        self.detector = ort.InferenceSession(str(detector_dir / "inference.onnx"), options, providers=providers)
        self.recognizer = ort.InferenceSession(str(recognizer_dir / "inference.onnx"), options, providers=providers)
        self.detector_input = self.detector.get_inputs()[0].name
        self.recognizer_input = self.recognizer.get_inputs()[0].name
        steps = _preprocessing(_read_description(detector_dir))
        self.longest_side = int(steps["DetResizeForTest"]["resize_long"])
        self.mean, self.std = (np.array(steps["NormalizeImage"][key], np.float32) for key in ("mean", "std"))
        description = _read_description(recognizer_dir)
        _channels, self.line_height, self.line_width = _preprocessing(description)["RecResizeImg"]["image_shape"]
        self.characters = ["", *description["PostProcess"]["character_dict"], " "]
        self.minimum = settings.ocr_confidence
        self.text_threshold = settings.ocr_text_threshold
        self.box_threshold = settings.ocr_box_threshold
        self.unclip_ratio = settings.ocr_unclip_ratio

    def _prepare_detection(self, image: np.ndarray) -> tuple[np.ndarray, float, float]:
        height, width = image.shape[:2]
        scale = min(1.0, self.longest_side / max(height, width))
        resized_width, resized_height = (
            max(DETECTOR_STEP, int(round(side * scale / DETECTOR_STEP)) * DETECTOR_STEP) for side in (width, height))
        resized = cv2.resize(image, (resized_width, resized_height)).astype(np.float32) / 255.0
        tensor = ((resized - self.mean) / self.std).transpose(2, 0, 1)[None]
        return np.ascontiguousarray(tensor), width / resized_width, height / resized_height

    def _lines(self, image: np.ndarray) -> list[np.ndarray]:
        """Text lines in reading order, each as a tilted box that follows the line.

        Same steps as PaddleOCR's DBPostProcess: the smallest rotated rectangle around a text blob, scored only
        inside that rectangle, then grown by area * ratio / perimeter on every side.
        """
        tensor, sx, sy = self._prepare_detection(image)
        output = self.detector.run(None, {self.detector_input: tensor})[0]
        probability = np.asarray(output)[0, 0]
        blobs, _ = cv2.findContours((probability > self.text_threshold).astype(np.uint8), cv2.RETR_LIST,
                                    cv2.CHAIN_APPROX_SIMPLE)
        height, width = image.shape[:2]
        lines = []
        for blob in blobs:
            center, (w, h), angle = cv2.minAreaRect(blob)
            if min(w, h) < MIN_BLOB_SIDE:
                continue
            inside = np.zeros(probability.shape, np.uint8)
            cv2.fillPoly(inside, [cv2.boxPoints((center, (w, h), angle)).astype(np.int32)], 1)
            if cv2.mean(probability, inside)[0] < self.box_threshold:
                continue
            grow = 2 * w * h * self.unclip_ratio / (2 * (w + h))
            box = cv2.boxPoints((center, (w + grow, h + grow), angle)) * [sx, sy]
            box = np.clip(np.round(box), 0, [width, height]).astype(np.int32)
            lines.append(_ordered_corners(cv2.boxPoints(cv2.minAreaRect(box))))
        return _sort_lines(lines)[:TUNING.ocr.max_text_lines]

    def _recognize(self, crop: np.ndarray) -> tuple[str, float] | None:
        height, width = crop.shape[:2]
        target_width = min(self.line_width, max(1, int(np.ceil(self.line_height * width / height))))
        resized = cv2.resize(crop, (target_width, self.line_height)).astype(np.float32) / 255.0
        tensor = np.zeros((self.line_height, self.line_width, 3), np.float32)
        tensor[:, :target_width] = (resized - .5) / .5
        tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
        scores = np.asarray(self.recognizer.run(None, {self.recognizer_input: tensor})[0])[0]
        indices = scores.argmax(axis=1)
        confidence = scores.max(axis=1)
        chars, values = [], []
        previous = -1
        for index, score in zip(indices, confidence):
            index = int(index)
            if index != 0 and index != previous and index < len(self.characters):
                chars.append(self.characters[index])
                values.append(float(score))
            previous = index
        value = normalize_plate("".join(chars))
        if not value or not values:
            return None
        return value, float(np.mean(values))

    def read(self, crop: np.ndarray) -> tuple[str, float] | None:
        if crop.size == 0:
            return None
        candidates = []
        for box in self._lines(crop):
            line = _straighten(crop, box)
            result = self._recognize(line) if line is not None else None
            if result and result[1] >= self.minimum:
                candidates.append(result)
        if not candidates:
            fallback = self._recognize(crop)
            if fallback and fallback[1] >= self.minimum:
                candidates.append(fallback)
        text = "".join(item[0] for item in candidates)
        if not is_plate_length(text):
            return None
        return text, min(item[1] for item in candidates)
