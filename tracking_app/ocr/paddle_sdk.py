"""The official PaddleOCR package: text detection and recognition, both run by ONNX Runtime."""
from __future__ import annotations

import numpy as np

from tracking_app.config import Settings

from .text import is_plate_length, normalize_plate, reading_order


class PaddleOCRReader:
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
        candidates = []
        for result in self.reader.predict(crop):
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
        return (text, min(item[2] for item in candidates)) if is_plate_length(text) else None
