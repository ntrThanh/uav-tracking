"""fast-plate-ocr models: one network reads the whole plate, so no text lines have to be found first."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import yaml

from tracking_app.config import Settings
from tracking_app.engine.runtime import providers_for, session_options

from .text import is_plate_length, normalize_plate

CONFIG = "plate_config.yaml"


class FastPlateReader:
    def __init__(self, settings: Settings) -> None:
        folder = Path(settings.ocr_model_dir)
        config = yaml.safe_load((folder / CONFIG).read_text(encoding="utf-8"))
        self.alphabet, self.pad = config["alphabet"], config["pad_char"]
        self.size = int(config["img_width"]), int(config["img_height"])
        self.gray = config.get("image_color_mode", "grayscale") == "grayscale"
        if config.get("keep_aspect_ratio"):
            raise ValueError("This plate model needs a fixed image shape")
        self.session = ort.InferenceSession(str(folder / "inference.onnx"), session_options(),
                                            providers=providers_for(settings.device))
        self.input_name = self.session.get_inputs()[0].name
        # Newer models also return the country in a second output.
        self.output_name = self.session.get_outputs()[0].name
        self.minimum = settings.ocr_confidence

    def read(self, crop: np.ndarray) -> tuple[str, float] | None:
        if crop.size == 0:
            return None
        image = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY if self.gray else cv2.COLOR_BGR2RGB)
        # Averaging keeps thin strokes when an enlarged crop is made smaller again.
        shrinks = image.shape[1] > self.size[0] and image.shape[0] > self.size[1]
        image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR)
        image = image.reshape(1, *self.size[::-1], -1)
        scores = self.session.run([self.output_name], {self.input_name: image.astype(np.uint8)})[0]
        scores = np.asarray(scores).reshape(-1, len(self.alphabet))
        letters = [(self.alphabet[index], float(row[index])) for row, index in zip(scores, scores.argmax(axis=1))
                   if self.alphabet[index] != self.pad]
        text = normalize_plate("".join(letter for letter, _score in letters))
        if not is_plate_length(text):
            return None
        confidence = float(np.mean([score for _letter, score in letters]))
        return (text, confidence) if confidence >= self.minimum else None
