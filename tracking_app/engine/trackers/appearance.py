"""OSNet appearance embeddings for the desktop trackers."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..runtime import open_onnx

ROOT = Path(__file__).resolve().parents[2]


class OnnxOsnetEncoder:
    """OSNet x0.25 MSMT17 with ImageNet-normalized RGB crops and cosine descriptors."""

    def __init__(self, weights: str, device: str = "auto"):
        path = ROOT / weights
        if not path.is_file():
            raise FileNotFoundError(f"ReID weights not found: {path}")
        self.session, _ = open_onnx(str(path), device)
        self.input_name = self.session.get_inputs()[0].name
        self.mean = np.array([.485, .456, .406], np.float32).reshape(1, 3, 1, 1)
        self.std = np.array([.229, .224, .225], np.float32).reshape(1, 3, 1, 1)

    def encode(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        features = np.empty((len(boxes), 512), np.float32)
        height, width = frame.shape[:2]
        for start in range(0, len(boxes), 32):
            crops = []
            for x1, y1, x2, y2 in boxes[start:start + 32]:
                left, top = max(0, int(x1)), max(0, int(y1))
                right, bottom = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
                if right <= left or bottom <= top:
                    raise ValueError("ReID box is outside the image")
                crops.append(frame[top:bottom, left:right])
            batch = cv2.dnn.blobFromImages(crops, 1 / 255., (128, 256), swapRB=True)
            batch -= self.mean
            batch /= self.std
            embeddings = self.session.run(None, {self.input_name: batch})[0]
            if embeddings.shape != (len(crops), 512) or not np.isfinite(embeddings).all():
                raise ValueError("Invalid OSNet embeddings")
            features[start:start + len(crops)] = embeddings
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


class OsnetEncoder:
    def __init__(self, weights: str, device: str | None = None):
        import torch
        from boxmot import ReIDConfig
        from boxmot.reid.factory import create_reid_encoder

        path = Path(weights) if Path(weights).is_absolute() else ROOT / weights
        if not path.is_file():
            raise FileNotFoundError(f"ReID weights not found: {path}")
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._encoder = create_reid_encoder(ReIDConfig(path, device=device, allow_download=False))

    def encode(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        import torch
        from boxmot.structures import Boxes, Detections, Frame

        n = len(boxes)
        rgb_chw = np.ascontiguousarray(frame.transpose(2, 0, 1)[::-1])
        image = Frame(image=torch.from_numpy(rgb_chw), sample_id="frame")
        crops = Detections(geometry=Boxes(torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32))),
                           scores=torch.ones(n), class_ids=torch.zeros(n, dtype=torch.int64), sample_id="frame")
        features = self._encoder.encode((image,), (crops,))[0].numpy()
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        return features / np.maximum(norms, 1e-12)
