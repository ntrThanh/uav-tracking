"""Draw a track in original-frame coordinates for visual evidence."""
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def draw_trajectory(image: np.ndarray, points: Sequence[dict], track_id: int) -> np.ndarray:
    canvas = image.copy()
    if not points:
        return canvas
    height, width = canvas.shape[:2]
    thickness = max(2, round(min(width, height) / 320))
    radius = max(5, thickness * 2)
    step = max(1, len(points) // 2000)
    visible = list(points[::step])
    if visible[-1] is not points[-1]:
        visible.append(points[-1])
    path = np.asarray([(round(point["x"]), round(point["y"])) for point in visible], dtype=np.int32)
    if len(path) > 1:
        cv2.polylines(canvas, [path], False, (75, 165, 30), thickness, cv2.LINE_AA)
    first = (round(points[0]["x"]), round(points[0]["y"]))
    last = (round(points[-1]["x"]), round(points[-1]["y"]))
    cv2.circle(canvas, first, radius, (0, 165, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, last, radius, (60, 190, 40), -1, cv2.LINE_AA)
    x1, y1, x2, y2 = (round(points[-1][key]) for key in ("x1", "y1", "x2", "y2"))
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 190, 40), thickness, cv2.LINE_AA)
    label = f"Track #{track_id} | last seen {points[-1]['video_time']:.1f}s"
    cv2.putText(canvas, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)
    return canvas


def draw_speeding(image: np.ndarray, tracks, offender, speed_kmh: float, limit_kmh: float, plate: str,
                  zone: Sequence[tuple[float, float]], video_time: float) -> np.ndarray:
    """Full-frame snapshot of a speeding vehicle: zone, other vehicles, and the offender in red."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, round(min(width, height) / 320))
    cv2.polylines(canvas, [np.asarray(zone, np.int32)], True, (0, 215, 255), thickness, cv2.LINE_AA)
    for track in tracks:
        if track.track_id != offender.track_id:
            x1, y1, x2, y2 = (round(v) for v in track.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (34, 197, 94), max(1, thickness // 2), cv2.LINE_AA)
    x1, y1, x2, y2 = (round(v) for v in offender.bbox)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 40, 230), thickness * 2, cv2.LINE_AA)
    tag = f"#{offender.track_id} {plate} {speed_kmh:.1f} km/h".replace("  ", " ")
    scale = max(0.6, min(width, height) / 900)
    (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    ty = y1 - 8 if y1 - th - base - 8 > 0 else y2 + th + 8
    cv2.rectangle(canvas, (x1, ty - th - base), (x1 + tw + 8, ty + base), (40, 40, 230), -1)
    cv2.putText(canvas, tag, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    # One decimal: a vehicle just over the limit must not read "30 km/h > limit 30 km/h".
    header = f"SPEEDING {speed_kmh:.1f} km/h > limit {limit_kmh:g} km/h | t = {video_time:.2f} s"
    (hw, hh), hb = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(canvas, (0, 0), (hw + 24, hh + hb + 24), (20, 20, 20), -1)
    cv2.putText(canvas, header, (12, hh + 12), cv2.FONT_HERSHEY_SIMPLEX, scale, (80, 80, 255), thickness, cv2.LINE_AA)
    return canvas
