"""The counting line and access to the Rust module that counts and exports."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

try:
    from . import traffic_core
except ImportError as exc:  # Not built yet, or built for another system.
    traffic_core = None
    _reason = str(exc)


def native_error() -> str | None:
    if traffic_core is None:
        return f"The Rust module is not built. Run: python -m tracking_app.build_native ({_reason})"
    return None


def native():
    if traffic_core is None:
        raise RuntimeError(native_error())
    return traffic_core


@dataclass(frozen=True)
class CountLine:
    """Two points as fractions of the frame, so the line fits the same view at any resolution.

    The left point comes first (the top one for a vertical line). Direction 1 then runs down the image, or to the
    left for a vertical line, however the line was drawn."""
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        values = (self.x1, self.y1, self.x2, self.y2)
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError("Invalid counting line")
        if math.hypot(self.x2 - self.x1, self.y2 - self.y1) < 0.02:
            raise ValueError("The counting line is too short")
        if (self.x2, self.y2) < (self.x1, self.y1):
            for name, value in zip(("x1", "y1", "x2", "y2"), (self.x2, self.y2, self.x1, self.y1)):
                object.__setattr__(self, name, value)

    @classmethod
    def from_json(cls, text: str) -> "CountLine | None":
        if not text:
            return None
        try:
            values = [float(v) for v in json.loads(text)]
            return cls(*values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid counting line: {exc}") from exc

    def to_json(self) -> str:
        return json.dumps([round(v, 5) for v in (self.x1, self.y1, self.x2, self.y2)])

    def pixels(self, width: int, height: int) -> tuple[float, float, float, float]:
        return self.x1 * width, self.y1 * height, self.x2 * width, self.y2 * height
