"""Four road points with known distances: the measurement zone and the map from pixels to meters."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np

MAX_DISTANCE_M = 1000
MIN_ZONE_AREA_PX = 100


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
        if not (0 < self.width_m < MAX_DISTANCE_M and 0 < self.length_m < MAX_DISTANCE_M):
            raise ValueError("Calibration width and length must be positive distances in meters")
        polygon = self.polygon
        if abs(cv2.contourArea(polygon)) < MIN_ZONE_AREA_PX or not cv2.isContourConvex(polygon):
            raise ValueError("Calibration points must form a convex quadrilateral, clicked in order around it")
        if self.frame_size is not None and (len(self.frame_size) != 2 or min(self.frame_size) <= 0):
            raise ValueError("Calibration frame size must be a positive (width, height)")

    @property
    def polygon(self) -> np.ndarray:
        return np.asarray(self.image_points, np.float32).reshape(-1, 1, 2)

    @property
    def world_points(self) -> np.ndarray:
        width, length = self.width_m, self.length_m
        return np.array([(0, 0), (width, 0), (width, length), (0, length)], np.float32)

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
    def from_json(cls, text: str) -> SpeedCalibration:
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
