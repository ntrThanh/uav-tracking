"""Single frames of a source, for dialogs that draw on a picture."""
from __future__ import annotations

import cv2
import numpy as np

from tracking_app.config import TUNING
from tracking_app.engine.sources import open_rtsp_capture
from tracking_app.i18n import _

VIDEO_PATTERNS = "*.mp4 *.avi *.mov *.mkv *.webm"


def video_duration(uri: str) -> float:
    """Length of a video file in seconds, or 0 when it cannot be read."""
    cap = cv2.VideoCapture(uri)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or TUNING.report.fallback_fps
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return max(0.0, frames / fps) if cap.isOpened() else 0.0
    finally:
        cap.release()


def grab_frame(kind: str, uri: str, seconds: float = 1.0) -> np.ndarray:
    """One frame from the selected source; for a video, the frame at `seconds` (default one second in)."""
    if kind == "video":
        cap = cv2.VideoCapture(uri)
        fps = cap.get(cv2.CAP_PROP_FPS) or TUNING.report.fallback_fps
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        index = max(0, round(seconds * fps))
        if total > 0:
            index = min(index, total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    elif kind == "usb":
        cap = cv2.VideoCapture(int(uri))
    else:
        # Same open/read timeouts as a session, so a dead camera cannot freeze the UI for long.
        cap = open_rtsp_capture(uri)
    try:
        if not cap.isOpened():
            raise OSError("Could not open the selected source")
        ok, image = cap.read()
        if not ok or image is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = cap.read()
        if not ok or image is None:
            raise OSError("Could not read a frame from the selected source")
        return image
    finally:
        cap.release()


def video_file_types() -> list[tuple[str, str]]:
    """Filters of the file dialog."""
    return [(_("Video"), VIDEO_PATTERNS), (_("All files"), "*.*")]
