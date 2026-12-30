"""Count vehicles per direction. The geometry runs in Rust."""
from __future__ import annotations

from collections.abc import Sequence

from tracking_app.common.native import native


class DirectionCounter:
    def __init__(self, line_pixels: tuple[float, float, float, float]) -> None:
        self._line = native().LineCounter(line_pixels)
        self.counts = [0, 0]

    def update(self, track_id: int, box: Sequence[float]) -> None:
        direction = self._line.update(track_id, list(box))
        if direction:
            self.counts[direction - 1] += 1
