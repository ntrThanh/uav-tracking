"""Draw boxes, trails and the counting line on a frame, for the live preview and exported videos."""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import palette

REFERENCE_SIDE = 540  # Lines and text have their base size on a frame with this short side.


def draw_tracks(canvas: np.ndarray, boxes, trails: dict, plates: dict, scale: float = 1.0, speeds=None,
                speeding=frozenset(), zone=None) -> None:
    """boxes: (track_id, (x1, y1, x2, y2)) in source pixels; canvas is the source resized by `scale`."""
    unit = max(1.0, min(canvas.shape[:2]) / REFERENCE_SIDE)
    thick, font = max(1, round(unit)), 0.5 * unit
    if zone:
        points = np.array([(x * scale, y * scale) for x, y in zone], np.int32)
        cv2.polylines(canvas, [points], True, palette.ZONE, thick, cv2.LINE_AA)
    for track_id, bbox in boxes:
        color = palette.SPEEDING if track_id in speeding else palette.VEHICLE
        x1, y1, x2, y2 = (int(v * scale) for v in bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick + 1)
        label = f"#{track_id} {plates.get(track_id, '')}".strip()
        if speeds and track_id in speeds:
            label += f" {speeds[track_id]:.0f} km/h"
        cv2.putText(canvas, label, (x1, max(round(16 * unit), y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, font, color, thick,
                    cv2.LINE_AA)
        trail = trails.get(track_id, ())
        if len(trail) > 1:
            points = np.array([(x * scale, y * scale) for x, y in trail], np.int32)
            cv2.polylines(canvas, [points], False, palette.TRAIL, thick + 1, cv2.LINE_AA)


def draw_count_line(canvas: np.ndarray, line: tuple[float, float, float, float], counts=None) -> None:
    """`line` is in canvas pixels. Each number stands on the side that its direction leads to."""
    unit = max(1.0, min(canvas.shape[:2]) / REFERENCE_SIDE)
    x1, y1, x2, y2 = line
    a, b = (round(x1), round(y1)), (round(x2), round(y2))
    cv2.line(canvas, a, b, palette.PANEL, round(6 * unit), cv2.LINE_AA)
    cv2.line(canvas, a, b, palette.WHITE, round(3 * unit), cv2.LINE_AA)
    length = math.hypot(x2 - x1, y2 - y1) or 1
    normal = (-(y2 - y1) / length, (x2 - x1) / length)
    font, thick = 0.7 * unit, max(1, round(1.6 * unit))
    for direction, sign in ((1, 1), (2, -1)):
        text = str(direction) if counts is None else f"{direction}: {counts[direction - 1]}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        pad = round(7 * unit)
        reach = abs(normal[0]) * (tw / 2 + pad) + abs(normal[1]) * (th / 2 + pad) + 8 * unit
        cx = (x1 + x2) / 2 + sign * normal[0] * reach
        cy = (y1 + y2) / 2 + sign * normal[1] * reach
        height, width = canvas.shape[:2]
        left = round(min(max(cx - tw / 2, pad), max(pad, width - tw - pad)))
        base = round(min(max(cy + th / 2, th + pad), height - pad))
        cv2.rectangle(canvas, (left - pad, base - th - pad), (left + tw + pad, base + pad),
                      palette.DIRECTIONS[direction], -1)
        cv2.putText(canvas, text, (left, base), cv2.FONT_HERSHEY_SIMPLEX, font, palette.WHITE, thick, cv2.LINE_AA)
