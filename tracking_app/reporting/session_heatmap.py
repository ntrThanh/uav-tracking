"""The heatmap of one stored session."""
from __future__ import annotations

import numpy as np

from tracking_app.storage import SessionStore

from .heatmap import HeatmapOptions, HeatmapResult, TrackPoints, compute, render


def build_heatmap(store: SessionStore, session_id: str, options: HeatmapOptions,
                  legend: bool = True) -> tuple[HeatmapResult, np.ndarray]:
    """The computed map and its picture (BGR)."""
    background, size = store.background(session_id)
    points = TrackPoints.from_rows(store.contact_rows(session_id))
    # Without a background the frame size is only estimated from the boxes, so no box is known to be cut off.
    result = compute(points, size, options, drop_bottom_edge=background is not None)
    return result, render(result, background, legend)
