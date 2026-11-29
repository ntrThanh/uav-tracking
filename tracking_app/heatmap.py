"""Traffic heatmaps built from the stored trajectory points of a session.

Every point is a vehicle's road contact point (bottom center of its box) in original-frame
pixels, so the maps show where vehicles are on the road, not where their boxes cover.
Three analyses share one pipeline (accumulate on a coarse grid, blur, colorize, blend):

  occupancy  vehicle-seconds spent in each place: each point weighs the time until the
             track's next point (capped), so busy and congested areas glow
  flow       number of distinct vehicles that passed through each place: each track's
             path is drawn once as a polyline, so stride gaps are filled and a vehicle
             waiting in one spot still counts once
  slow       vehicle-seconds spent nearly stationary: like occupancy but only while the
             contact point moves less than ``slow_speed`` box heights per second, which
             is independent of the distance to the camera; queues and parking show up

Maps are computed on demand from SQLite, so sessions recorded before this module existed
can be analysed too.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

MODES = ("occupancy", "flow", "slow")
MODE_LABELS = {"occupancy": "Occupancy (vehicle-seconds)",
               "flow": "Traffic flow (vehicles)",
               "slow": "Slow / stopped (vehicle-seconds)"}
UNITS = {"occupancy": "vehicle-seconds", "flow": "vehicles", "slow": "vehicle-seconds"}
AREA_PX = 40             # occupancy and slow maps are reported per AREA_PX x AREA_PX pixels
SCALE_LABELS = {"occupancy": f"veh-s per {AREA_PX}x{AREA_PX} px", "flow": "vehicles",
                "slow": f"veh-s per {AREA_PX}x{AREA_PX} px"}
EDGE_FRACTION = 0.01     # a box ending this close to the bottom edge is cut off: contact point unknown
MAX_GAP_S = 1.0          # a longer gap between two points of a track is a lost track, not presence
COLORMAP = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)


@dataclass(frozen=True)
class HeatmapOptions:
    mode: str = "occupancy"
    classes: tuple[str, ...] = ()            # empty = every vehicle class
    start_s: float | None = None             # video time window, seconds
    end_s: float | None = None
    cell_px: int = 4                         # grid cell size in original pixels
    blur_px: float = 0.0                     # Gaussian sigma in original pixels; 0 = automatic
    slow_speed: float = 0.3                  # box heights per second below which a vehicle is slow
    opacity: float = 0.65

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown heatmap mode: {self.mode}")
        if self.cell_px < 1 or not 0 <= self.opacity <= 1 or self.slow_speed <= 0 or self.blur_px < 0:
            raise ValueError("Invalid heatmap options")
        if self.start_s is not None and self.end_s is not None and self.end_s < self.start_s:
            raise ValueError("Heatmap end time is before start time")


@dataclass
class TrackPoints:
    """Points of one session as parallel arrays, sorted by track then frame."""
    track_id: np.ndarray
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    height: np.ndarray
    class_name: np.ndarray

    @classmethod
    def from_rows(cls, rows) -> "TrackPoints":
        """rows: (track_id, video_time, x, y, box_height, class_name) in any order."""
        rows = sorted(rows, key=lambda r: (r[0], r[1]))
        if not rows:
            empty = np.zeros(0)
            return cls(empty.astype(int), empty, empty, empty, empty, np.zeros(0, dtype=object))
        track, time, x, y, height, name = zip(*rows)
        return cls(np.asarray(track, int), np.asarray(time, float), np.asarray(x, float),
                   np.asarray(y, float), np.asarray(height, float), np.asarray(name, dtype=object))

    def select(self, mask: np.ndarray) -> "TrackPoints":
        return TrackPoints(self.track_id[mask], self.time[mask], self.x[mask], self.y[mask],
                           self.height[mask], self.class_name[mask])

    def __len__(self) -> int:
        return len(self.track_id)


@dataclass
class HeatmapResult:
    density: np.ndarray                      # (rows, cols) float, in the mode's unit per cell
    frame_size: tuple[int, int]              # (width, height) of the original frame
    options: HeatmapOptions
    stats: dict = field(default_factory=dict)

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        c = self.options.cell_px
        return int(y // c), int(x // c)


def _durations(points: TrackPoints) -> np.ndarray:
    """Time each point represents: until the same track's next point, capped at MAX_GAP_S.

    The last point of a track, and the last point before a gap, get the typical step of the
    session, so a short or interrupted track still counts for the time it was seen.
    """
    dt = np.zeros(len(points))
    if not len(points):
        return dt
    same = points.track_id[1:] == points.track_id[:-1]
    step = np.diff(points.time)
    valid = same & (step > 0) & (step <= MAX_GAP_S)
    typical = float(np.median(step[valid])) if valid.any() else 0.1
    dt[:-1] = np.where(valid, step, typical)
    dt[-1] = typical
    return dt


def _relative_speed(points: TrackPoints) -> np.ndarray:
    """Contact point speed in box heights per second, from the previous point of the same track."""
    speed = np.full(len(points), np.inf)
    if len(points) < 2:
        return speed
    same = points.track_id[1:] == points.track_id[:-1]
    step = np.diff(points.time)
    distance = np.hypot(np.diff(points.x), np.diff(points.y))
    scale = np.maximum(points.height[1:], 1.0)
    valid = same & (step > 0) & (step <= MAX_GAP_S)
    speed[1:][valid] = distance[valid] / scale[valid] / step[valid]
    # A track's first point takes its successor's speed.
    first = np.r_[True, ~same]
    following = np.r_[speed[1:], np.inf]
    speed[first] = following[first]
    return speed


def filter_points(points: TrackPoints, options: HeatmapOptions) -> TrackPoints:
    mask = np.ones(len(points), bool)
    if options.classes:
        wanted = {name.lower() for name in options.classes}
        mask &= np.array([str(name).lower() in wanted for name in points.class_name], bool)
    if options.start_s is not None:
        mask &= points.time >= options.start_s
    if options.end_s is not None:
        mask &= points.time <= options.end_s
    return points.select(mask)


def compute(points: TrackPoints, frame_size: tuple[int, int], options: HeatmapOptions,
            drop_bottom_edge: bool = True) -> HeatmapResult:
    """Accumulate the selected analysis on a grid of ``cell_px`` pixels and blur it.

    Points of boxes touching the bottom edge are dropped: the vehicle is cut off there, so the
    box bottom is the frame border, not the road contact point, and would paint a false band.
    Pass ``drop_bottom_edge=False`` when ``frame_size`` was only estimated from the boxes."""
    width, height = frame_size
    cell = options.cell_px
    cols, rows = max(1, -(-width // cell)), max(1, -(-height // cell))
    grid = np.zeros((rows, cols), np.float64)
    points = filter_points(points, options)
    dropped = 0
    if drop_bottom_edge and len(points):
        inside = points.y < height - max(2.0, EDGE_FRACTION * height)
        dropped = int((~inside).sum())
        points = points.select(inside)
    gx = np.clip((points.x // cell).astype(int), 0, cols - 1)
    gy = np.clip((points.y // cell).astype(int), 0, rows - 1)

    if options.mode in ("occupancy", "slow"):
        weight = _durations(points)
        if options.mode == "slow":
            weight = np.where(_relative_speed(points) < options.slow_speed, weight, 0.0)
        np.add.at(grid, (gy, gx), weight)
    else:
        thickness = max(1, round(6 / cell))
        for track in np.unique(points.track_id):
            index = np.flatnonzero(points.track_id == track)
            xs, ys = gx[index], gy[index]
            x0, y0 = max(0, xs.min() - thickness), max(0, ys.min() - thickness)
            x1, y1 = min(cols, xs.max() + thickness + 1), min(rows, ys.max() + thickness + 1)
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            path = np.stack([xs - x0, ys - y0], axis=1).astype(np.int32)
            if len(np.unique(path, axis=0)) == 1:
                cv2.circle(mask, tuple(int(v) for v in path[0]), thickness, 1, -1)
            else:
                cv2.polylines(mask, [path], False, 1, thickness)
            grid[y0:y1, x0:x1] += mask

    if options.mode == "flow" and not options.blur_px:
        # Paths are already drawn with a width; blurring would dilute the vehicle counts.
        sigma = 0.0
    else:
        sigma = (options.blur_px or max(8.0, min(width, height) / 90)) / cell
    if sigma >= 0.5:
        # Blurring preserves the total, so the map stays in its unit per cell.
        grid = cv2.GaussianBlur(grid, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)

    stats = {"mode": options.mode, "unit": UNITS[options.mode], "points": int(len(points)),
             "tracks": int(len(np.unique(points.track_id))), "edge_points_dropped": dropped,
             "time_range": (float(points.time.min()), float(points.time.max())) if len(points) else None}
    if options.mode in ("occupancy", "slow"):
        stats["total"] = float(weight.sum()) if len(points) else 0.0
    if grid.max() > 0:
        row, col = np.unravel_index(int(grid.argmax()), grid.shape)
        stats["peak_xy"] = (int((col + .5) * cell), int((row + .5) * cell))
        stats["peak_value"] = float(grid.max()) * _area_factor(options)
        stats["peak_label"] = SCALE_LABELS[options.mode]
    return HeatmapResult(grid.astype(np.float32), (int(width), int(height)), options, stats)


def _area_factor(options: HeatmapOptions) -> float:
    return 1.0 if options.mode == "flow" else (AREA_PX / options.cell_px) ** 2


def display_density(result: HeatmapResult) -> np.ndarray:
    """Density in the legend's unit. Flow keeps exact counts in ``result.density`` and is only
    smoothed here, so single paths do not show as hairlines."""
    if result.options.mode == "flow":
        return cv2.GaussianBlur(result.density, (0, 0), 1.5)
    return result.density * _area_factor(result.options)


def _scale_value(density: np.ndarray) -> float:
    """Value mapped to the top of the color scale: a high percentile, so one hotspot
    does not wash out the rest of the map."""
    positive = density[density > density.max() * 1e-3]
    return float(np.percentile(positive, 99)) if positive.size else 0.0


def render(result: HeatmapResult, background: np.ndarray | None, legend: bool = True) -> np.ndarray:
    """Blend the colorized density over a BGR background of the original frame size."""
    width, height = result.frame_size
    if background is None:
        canvas = np.full((height, width, 3), 32, np.uint8)
    else:
        canvas = background if background.shape[:2] == (height, width) else cv2.resize(background, (width, height))
        canvas = cv2.cvtColor(cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)  # color goes to the data
    shown = display_density(result)
    top = _scale_value(shown)
    density = cv2.resize(shown, (width, height), interpolation=cv2.INTER_LINEAR)
    level = np.clip(density / top, 0, 1) if top > 0 else np.zeros_like(density)
    colors = cv2.applyColorMap((level * 255).astype(np.uint8), COLORMAP)
    alpha = (result.options.opacity * np.sqrt(level))[..., None]          # faint areas stay see-through
    output = (canvas.astype(np.float32) * (1 - alpha) + colors.astype(np.float32) * alpha).astype(np.uint8)
    if legend:
        _draw_legend(output, result, top)
    return output


def _draw_legend(image: np.ndarray, result: HeatmapResult, top: float) -> None:
    height, width = image.shape[:2]
    if width < 160 or height < 80:
        return                                   # too small for a readable legend
    title = MODE_LABELS[result.options.mode]
    if result.options.classes:
        title += " | " + ", ".join(result.options.classes)
    window = result.stats.get("time_range")
    if window:
        title += f" | {window[0]:.0f}-{window[1]:.0f} s | {result.stats['tracks']} tracks"
    scale = max(0.45, min(width, height) / 1400)
    while True:                                  # shrink the text until the legend fits the frame
        thick = max(1, round(scale * 2))
        pad = max(4, round(10 * scale / 0.45))
        (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        if tw + 4 * pad <= width or scale <= 0.3:
            break
        scale *= 0.85
    bar_w = min(max(120, width // 5), width - 4 * pad)
    bar_h = max(8, height // 60)
    box_w = min(max(tw, bar_w) + 2 * pad, width - 2 * pad)
    box_h = th + bar_h + 3 * pad + th
    x0, y0 = width - box_w - pad, height - box_h - pad
    overlay = image.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, dst=image)
    cv2.putText(image, title, (x0 + pad, y0 + pad + th), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thick, cv2.LINE_AA)
    ramp = cv2.applyColorMap(np.tile(np.linspace(0, 255, bar_w).astype(np.uint8), (bar_h, 1)), COLORMAP)
    by = y0 + 2 * pad + th
    image[by:by + bar_h, x0 + pad:x0 + pad + bar_w] = ramp
    unit = SCALE_LABELS[result.options.mode]          # ASCII only: cv2.putText has no Unicode
    low, high = "0", (f">= {top:.1f} {unit}" if top < 10 else f">= {top:.0f} {unit}")
    ty = by + bar_h + pad + th
    cv2.putText(image, low, (x0 + pad, ty), cv2.FONT_HERSHEY_SIMPLEX, scale * .9, (230, 230, 230), thick, cv2.LINE_AA)
    (hw, _), _ = cv2.getTextSize(high, cv2.FONT_HERSHEY_SIMPLEX, scale * .9, thick)
    cv2.putText(image, high, (x0 + pad + bar_w - hw, ty), cv2.FONT_HERSHEY_SIMPLEX, scale * .9,
                (230, 230, 230), thick, cv2.LINE_AA)


def zone_table(result: HeatmapResult, columns: int = 8, rows: int = 6) -> list[list]:
    """The density summed over a coarse ``columns`` x ``rows`` grid of the frame, for
    spreadsheets: a header row of x ranges, then one row per y range. Occupancy and slow
    zones hold vehicle-seconds; flow zones hold the largest vehicle count in the zone."""
    width, height = result.frame_size
    density = result.density
    edges_y = np.linspace(0, density.shape[0], rows + 1).round().astype(int)
    edges_x = np.linspace(0, density.shape[1], columns + 1).round().astype(int)
    cell = result.options.cell_px
    header = ["y \\ x (px)"] + [f"{edges_x[i] * cell}-{min(width, edges_x[i + 1] * cell)}" for i in range(columns)]
    table = [header]
    for r in range(rows):
        row = [f"{edges_y[r] * cell}-{min(height, edges_y[r + 1] * cell)}"]
        for c in range(columns):
            block = density[edges_y[r]:edges_y[r + 1], edges_x[c]:edges_x[c + 1]]
            if not block.size:
                row.append(0)
            elif result.options.mode == "flow":
                row.append(round(float(block.max()), 1))
            else:
                row.append(round(float(block.sum()), 1))
        table.append(row)
    return table
