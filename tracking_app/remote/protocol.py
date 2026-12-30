"""One message: header length, JSON header, then the JPEG images whose sizes are listed in the header."""
from __future__ import annotations

import json
import struct

import cv2
import numpy as np

# Only these settings travel. File paths never do: the server uses its own copies of the models.
SETTINGS = ("vehicle_model", "vehicle_classes", "plate_model", "confidence", "iou", "plate_confidence", "plate_iou",
            "plate_margin", "plate_format", "ocr_backend", "ocr_model_name", "ocr_confidence", "ocr_upscale",
            "ocr_preprocess_mode", "ocr_clahe_clip", "ocr_sharpen", "ocr_text_threshold", "ocr_box_threshold",
            "ocr_unclip_ratio")


def pack(header: dict, images: list[bytes] = ()) -> bytes:
    text = json.dumps({**header, "sizes": [len(image) for image in images]}).encode()
    return b"".join((struct.pack("!I", len(text)), text, *images))


def unpack(body: bytes) -> tuple[dict, list[np.ndarray]]:
    if len(body) < 4:
        raise ValueError("Message is too short")
    end = 4 + struct.unpack("!I", body[:4])[0]
    if end > len(body):
        raise ValueError("Message is cut off")
    header = json.loads(body[4:end])
    images = []
    for size in header["sizes"]:
        if not isinstance(size, int) or size <= 0 or end + size > len(body):
            raise ValueError("Message is cut off")
        image = cv2.imdecode(np.frombuffer(body, np.uint8, size, end), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not read an image")
        images.append(image)
        end += size
    return header, images
