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

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from tracking_app.config import TUNING
from tracking_app.config.tuning import SpeedTuning
from tracking_app.engine.schema import FrameMetadata, Track

from .calibration import SpeedCalibration

MS_TO_KMH = 3.6


def contact_point(track: Track) -> tuple[float, float]:
    """Bottom center of the box: where the vehicle touches the road."""
    x1, _, x2, y2 = track.bbox
    return (x1 + x2) / 2, y2


@dataclass
class _TrackState:
    samples: deque  # (t, X, Y) inside the zone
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
    return math.hypot(vx, vy) * MS_TO_KMH


class SpeedEstimator:
    """Speed is the slope of a least-squares line through every position the vehicle had
    inside the zone, so the baseline grows as it crosses and a single bad box has little
    weight. This is the mean speed through the zone, as section speed cameras measure it."""

    def __init__(self, calibration: SpeedCalibration, tuning: SpeedTuning = TUNING.speed) -> None:
        self.calibration = calibration
        self._tuning = tuning
        self._tracks: dict[int, _TrackState] = {}

    def update(self, frame: FrameMetadata, tracks: tuple[Track, ...]) -> dict[int, SpeedReading]:
        """Add this frame's positions; return a reading for every visible track that has one."""
        now = frame.timestamp
        inside = [(t, contact_point(t)) for t in tracks]
        inside = [(t, p) for t, p in inside if self.calibration.contains(p)]
        if inside:
            world = self.calibration.to_world(np.array([p for _, p in inside]))
            for (track, _), (x, y) in zip(inside, world):
                state = self._tracks.setdefault(track.track_id, _TrackState(deque(maxlen=self._tuning.window)))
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
        self._tracks = {k: s for k, s in self._tracks.items() if now - s.last_seen <= self._tuning.forget_after_s}
        return readings

    def _estimate(self, state: _TrackState) -> None:
        samples = state.samples
        if len(samples) < self._tuning.min_samples or samples[-1][0] - samples[0][0] < self._tuning.min_span_s:
            return
        kmh = _fit_speed(samples)
        if kmh is None:
            return
        if kmh > self._tuning.max_kmh:
            # Physically implausible: the tracker swapped IDs or a box jumped. Restart from here.
            latest = samples[-1]
            samples.clear()
            samples.append(latest)
            state.kmh = None
            return
        state.kmh = kmh
        state.max_kmh = max(state.max_kmh, kmh)
