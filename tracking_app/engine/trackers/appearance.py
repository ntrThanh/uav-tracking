"""OSNet appearance encoder on ONNX Runtime, shared by DeepSORT and BoT-SORT.

The network is osnet_x0_25 trained on MSMT17, exported from the boxmot checkpoint. Cropping and preprocessing follow
boxmot, so features match the PyTorch version. The algorithms depend on the AppearanceEncoder protocol, not on this
class.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..runtime import open_onnx

ROOT = Path(__file__).resolve().parents[2]
INPUT_HW = (256, 128)
BATCH_SIZE = 64
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class OsnetEncoder:
    def __init__(self, weights: str, device: str = "auto"):
        path = Path(weights) if Path(weights).is_absolute() else ROOT / weights
        if not path.is_file():
            raise FileNotFoundError(f"ReID weights not found: {path}")
        self._session, _ = open_onnx(str(path), device)
        self._input = self._session.get_inputs()[0].name

    def encode(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """BGR frame and (N, 4) xyxy boxes -> (N, D) L2-normalized features."""
        crops = [self._crop(frame, box) for box in np.asarray(boxes, dtype=np.float32)]
        parts = [self._session.run(None, {self._input: np.stack(crops[i:i + BATCH_SIZE])})[0]
                 for i in range(0, len(crops), BATCH_SIZE)]
        if not parts:
            return np.zeros((0, 0), dtype=np.float32)
        features = np.concatenate(parts)
        return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)

    @staticmethod
    def _crop(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = box.round().astype(int)
        crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] if x2 > 0 and y2 > 0 else frame[:0]
        if crop.size == 0:
            crop = np.zeros((*INPUT_HW, 3), dtype=np.uint8)
        resized = cv2.resize(crop, INPUT_HW[::-1], interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        return ((rgb - MEAN) / STD).transpose(2, 0, 1)
