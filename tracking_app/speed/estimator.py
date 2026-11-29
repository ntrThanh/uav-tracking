"""Vehicle speed from image tracks through a road-plane homography.

Calibration maps four image points, the corners of a rectangle on the road, to a metric
plane: point 1 -> (0, 0), point 2 -> (width, 0), point 3 -> (width, length), point 4 ->
(0, length). The same quadrilateral is the measurement zone: a vehicle is measured only
while the bottom center of its box, its road contact point, lies inside it, because the
homography is exact on the road plane and degrades when extrapolated far from the
reference markings.

Speed is the slope of a least-squares line through all metric positions inside the zone,
which averages out box jitter; a longer zone gives a longer baseline and a better speed.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from functools import cached_property

import cv2
import numpy as np

from tracking_app.engine.schema import FrameMetadata, Track


@dataclass(frozen=True)
class SpeedCalibration:
    image_points: tuple[tuple[float, float], ...]
    width_m: float
    length_m: float
    # (width, height) of the frame the points were clicked on; None for old calibrations.
    frame_size: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if len(self.image_points) != 4 or any(len(p) != 2 for p in self.image_points):
            raise ValueError("Speed calibration needs exactly 4 image points")
        if not (0 < self.width_m < 1000 and 0 < self.length_m < 1000):
            raise ValueError("Calibration width and length must be positive distances in meters")
        polygon = self.polygon
        if abs(cv2.contourArea(polygon)) < 100 or not cv2.isContourConvex(polygon):
            raise ValueError("Calibration points must form a convex quadrilateral, clicked in order around it")
        if self.frame_size is not None and (len(self.frame_size) != 2 or min(self.frame_size) <= 0):
            raise ValueError("Calibration frame size must be a positive (width, height)")

    @property
    def polygon(self) -> np.ndarray:
        return np.asarray(self.image_points, np.float32).reshape(-1, 1, 2)

    @property
    def world_points(self) -> np.ndarray:
        w, l = self.width_m, self.length_m
        return np.array([(0, 0), (w, 0), (w, l), (0, l)], np.float32)

    @cached_property
    def homography(self) -> np.ndarray:
        # Computed once: the dataclass is frozen, and to_world runs every frame.
        matrix = cv2.getPerspectiveTransform(np.asarray(self.image_points, np.float32), self.world_points)
        matrix.setflags(write=False)
        return matrix

    @cached_property
    def _homography64(self) -> np.ndarray:
        return self.homography.astype(np.float64)

    def to_world(self, points: np.ndarray) -> np.ndarray:
        """(N, 2) image pixels -> (N, 2) meters on the road plane."""
        pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._homography64).reshape(-1, 2)

    def contains(self, point: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), False) >= 0

    def to_json(self) -> str:
        data = {"points": [[round(x, 1), round(y, 1)] for x, y in self.image_points],
                "width_m": self.width_m, "length_m": self.length_m}
        if self.frame_size is not None:
            data["frame_size"] = [int(v) for v in self.frame_size]
        return json.dumps(data, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "SpeedCalibration":
        try:
            data = json.loads(text)
            points = tuple((float(x), float(y)) for x, y in data["points"])
            size = data.get("frame_size")
            frame_size = (int(size[0]), int(size[1])) if size is not None else None
            return cls(points, float(data["width_m"]), float(data["length_m"]), frame_size)
        except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid speed calibration: {exc}") from exc

    def check_frame_size(self, width: int, height: int) -> tuple[bool, str | None]:
        """Whether this calibration applies to frames of this size, and a warning if any.

        Image points are pixels of the calibration frame, so a different resolution would
        put the zone and the homography in the wrong place. Old calibrations saved without
        a frame size still apply, with a warning that they cannot be checked.
        """
        if self.frame_size is None:
            return True, ("Speed calibration has no saved frame size and cannot be checked against this "
                          f"{width}x{height} source; recalibrate if the camera or resolution changed.")
        if tuple(self.frame_size) != (int(width), int(height)):
            w, h = self.frame_size
            return False, (f"Speed estimation disabled: calibrated on {w}x{h} frames but this source is "
                           f"{width}x{height}. Recalibrate speed for this source.")
        return True, None


def contact_point(track: Track) -> tuple[float, float]:
    """Bottom center of the box: where the vehicle touches the road."""
    x1, _, x2, y2 = track.bbox
    return (x1 + x2) / 2, y2


@dataclass
class _TrackState:
    samples: deque = field(default_factory=lambda: deque(maxlen=512))  # (t, X, Y) inside the zone
    kmh: float | None = None
    max_kmh: float = 0.0
    last_seen: float = 0.0


@dataclass(frozen=True)
class SpeedReading:
    kmh: float        # mean speed over the vehicle's path inside the zone so far
    max_kmh: float    # highest reading so far for this track
    span_s: float     # time covered by the measurement
    samples: int      # positions behind the measurement


def _fit_speed(samples) -> float | None:
    """Least-squares velocity through (t, X, Y) samples, in km/h."""
    t, x, y = (np.array(column) for column in zip(*samples))
    t = t - t.mean()
    denominator = float((t * t).sum())
    if denominator <= 0:
        return None
    vx = float((t * (x - x.mean())).sum()) / denominator
    vy = float((t * (y - y.mean())).sum()) / denominator
    return math.hypot(vx, vy) * 3.6


class SpeedEstimator:
    """Speed is the slope of a least-squares line through every position the vehicle had
    inside the zone, so the baseline grows as it crosses and a single bad box has little
    weight. This is the mean speed through the zone, as section speed cameras measure it."""

    def __init__(self, calibration: SpeedCalibration, min_span_s: float = 0.3, min_samples: int = 4,
                 max_kmh: float = 250.0, forget_after_s: float = 10.0) -> None:
        self.calibration = calibration
        self.min_span_s = min_span_s
        self.min_samples = min_samples
        self.max_kmh = max_kmh
        self.forget_after_s = forget_after_s
        self._tracks: dict[int, _TrackState] = {}

    def update(self, frame: FrameMetadata, tracks: tuple[Track, ...]) -> dict[int, SpeedReading]:
        """Add this frame's positions; return a reading for every visible track that has one."""
        now = frame.timestamp
        inside = [(t, contact_point(t)) for t in tracks]
        inside = [(t, p) for t, p in inside if self.calibration.contains(p)]
        if inside:
            world = self.calibration.to_world(np.array([p for _, p in inside]))
            for (track, _), (x, y) in zip(inside, world):
                state = self._tracks.setdefault(track.track_id, _TrackState())
                if state.samples and now <= state.samples[-1][0]:
                    continue  # Same or older timestamp: no time has passed.
                state.samples.append((now, float(x), float(y)))
                self._estimate(state)
        readings = {}
        for track in tracks:
            state = self._tracks.get(track.track_id)
            if state is None:
                continue
            state.last_seen = now
            if state.kmh is not None:
                readings[track.track_id] = SpeedReading(state.kmh, state.max_kmh,
                                                        state.samples[-1][0] - state.samples[0][0],
                                                        len(state.samples))
        self._tracks = {k: s for k, s in self._tracks.items() if now - s.last_seen <= self.forget_after_s}
        return readings

    def _estimate(self, state: _TrackState) -> None:
        samples = state.samples
        if len(samples) < self.min_samples or samples[-1][0] - samples[0][0] < self.min_span_s:
            return
        kmh = _fit_speed(samples)
        if kmh is None:
            return
        if kmh > self.max_kmh:
            # Physically implausible: the tracker swapped IDs or a box jumped. Restart from here.
            latest = samples[-1]
            samples.clear()
            samples.append(latest)
            state.kmh = None
            return
        state.kmh = kmh
        state.max_kmh = max(state.max_kmh, kmh)
