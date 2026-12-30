"""Image and box helpers."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

Box = tuple[int, int, int, int]


def read_image(path: str | Path) -> np.ndarray | None:
    """cv2.imread cannot open paths with Vietnamese characters on Windows, so read the bytes first."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def encode_jpeg(image: np.ndarray, quality: int) -> bytes:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode the image")
    return data.tobytes()


def padded_box(box: Sequence[float], margin: float, width: int, height: int) -> Box | None:
    """The box grown by a fraction of its size on every side and kept inside the image, or None when nothing is left."""
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * margin, (y2 - y1) * margin
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    right, bottom = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
    return (left, top, right, bottom) if right > left and bottom > top else None


def crop(image: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
    inside = padded_box(box, 0, image.shape[1], image.shape[0])
    if inside is None:
        return None
    x1, y1, x2, y2 = inside
    return image[y1:y2, x1:x2]
