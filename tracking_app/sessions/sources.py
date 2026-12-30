"""Check what the user typed as a video source."""
from __future__ import annotations

from pathlib import Path

from tracking_app.config import TUNING

VIDEO, RTSP, USB = "video", "rtsp", "usb"


def check_source(kind: str, uri: str) -> None:
    if kind not in (VIDEO, RTSP, USB):
        raise ValueError("Source must be a video, RTSP stream, or USB camera")
    if kind == RTSP and not uri.lower().startswith("rtsp://"):
        raise ValueError("RTSP URL must start with rtsp://")
    last = TUNING.session.max_usb_index
    if kind == USB and (not uri.isdigit() or int(uri) > last):
        raise ValueError(f"USB camera index must be between 0 and {last}")
    if kind == VIDEO and not Path(uri).is_file():
        raise ValueError("Video file not found")
