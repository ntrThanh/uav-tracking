"""Text helpers shared by the plate readers."""
from __future__ import annotations

import re
from collections.abc import Sequence

from tracking_app.config import TUNING


def normalize_plate(value: str) -> str:
    # Vietnamese plates print Đ (MĐ, TĐ series); keep it as D instead of dropping it.
    return re.sub(r"[^A-Z0-9]", "", value.upper().replace("Đ", "D"))


def is_plate_length(text: str) -> bool:
    return TUNING.ocr.min_plate_length <= len(text) <= TUNING.ocr.max_plate_length


def reading_order(boxes: Sequence[Sequence[float]]) -> list[int]:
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
