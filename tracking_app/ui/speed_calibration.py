"""Click four road points on a source frame to calibrate speed measurement."""
from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk

from tracking_app.engine.sources import open_rtsp_capture
from tracking_app.speed import SpeedCalibration

POINT_COLORS = ("#E5484D", "#F5A524", "#30A46C", "#3E63DD")


def video_duration(uri: str) -> float:
    """Length of a video file in seconds, or 0 when it cannot be read."""
    cap = cv2.VideoCapture(uri)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return max(0.0, frames / fps) if cap.isOpened() else 0.0
    finally:
        cap.release()


def grab_frame(kind: str, uri: str, seconds: float = 1.0) -> np.ndarray:
    """One frame from the selected source; for a video, the frame at `seconds` (default one second in)."""
    if kind == "video":
        cap = cv2.VideoCapture(uri)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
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


class SpeedCalibrationDialog:
    """Point order: 1 -> 2 spans the road width, 2 -> 3 runs along the direction of travel."""

    def __init__(self, root: tk.Tk, image: np.ndarray, current: str,
                 on_save: Callable[[SpeedCalibration], None],
                 source: tuple[str, str] | None = None) -> None:
        self.image = image
        self.on_save = on_save
        self.source = source
        self.points: list[tuple[float, float]] = []
        self.width_m = tk.StringVar(value="7.0")
        self.length_m = tk.StringVar(value="12.0")
        if current:
            try:
                calibration = SpeedCalibration.from_json(current)
                h, w = image.shape[:2]
                if all(0 <= x <= w and 0 <= y <= h for x, y in calibration.image_points):
                    self.points = list(calibration.image_points)
                self.width_m.set(f"{calibration.width_m:g}")
                self.length_m.set(f"{calibration.length_m:g}")
            except ValueError:
                pass

        self.window = tk.Toplevel(root)
        self.window.title("Speed calibration")
        self.window.geometry("1180x820")
        self.window.minsize(760, 560)
        self.window.transient(root)
        heading = ttk.Frame(self.window, padding=(20, 16, 20, 8))
        heading.pack(fill="x")
        ttk.Label(heading, text="Speed calibration", style="Section.TLabel").pack(anchor="w")
        for line in ("Click the 4 corners of a rectangle on the road surface, in order around it: "
                     "1 → 2 across the road, 2 → 3 along the direction of travel.",
                     "Use markings whose real size you know: lane width, stop lines, dashed lane lines, crosswalks. "
                     "Speeds are measured only while a vehicle's bottom edge is inside this area.",
                     "Right-click removes the last point. Check the top view: markings should look straight "
                     "and keep their real proportions."):
            ttk.Label(heading, text=line, style="Muted.TLabel", wraplength=1100).pack(anchor="w", pady=(4, 0))

        form = ttk.Frame(self.window, padding=(20, 4))
        form.pack(fill="x")
        ttk.Label(form, text="Width 1 → 2 (m)").pack(side="left")
        ttk.Entry(form, textvariable=self.width_m, width=8).pack(side="left", padx=(8, 18))
        ttk.Label(form, text="Length 2 → 3 (m)").pack(side="left")
        ttk.Entry(form, textvariable=self.length_m, width=8).pack(side="left", padx=(8, 18))
        ttk.Button(form, text="Clear points", command=self._clear).pack(side="left")
        ttk.Button(form, text="Top view", command=self._top_view).pack(side="left", padx=(8, 0))
        ttk.Button(form, text="Save", style="Primary.TButton", command=self._save).pack(side="right")
        ttk.Button(form, text="Cancel", command=self.window.destroy).pack(side="right", padx=(0, 8))
        self._build_frame_picker()

        self.canvas = tk.Canvas(self.window, bg="#101C18", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=20, pady=(8, 20))
        self.canvas.bind("<Configure>", lambda _e: self._draw())
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Button-3>", self._undo)
        self._photo = None
        self._top_photo = None
        self._scale, self._offset = 1.0, (0, 0)
        self.window.focus_set()

    def _build_frame_picker(self) -> None:
        """Pick which source frame to click on: a time slider for videos, a refresh for live sources."""
        if self.source is None:
            return
        kind, uri = self.source
        row = ttk.Frame(self.window, padding=(20, 6, 20, 0))
        row.pack(fill="x")
        if kind != "video":
            ttk.Button(row, text="Grab new frame", command=lambda: self._load_frame(0.0)).pack(side="left")
            ttk.Label(row, text="Take a fresh frame, e.g. when the road is empty and markings are visible.",
                      style="Muted.TLabel").pack(side="left", padx=(10, 0))
            return
        duration = video_duration(uri)
        if duration <= 0:
            return
        self.frame_time = tk.DoubleVar(value=min(1.0, duration))
        self.frame_label = tk.StringVar()
        ttk.Label(row, text="Frame at").pack(side="left")
        ttk.Button(row, text="◀ 1 s", width=6,
                   command=lambda: self._step_frame(-1.0, duration)).pack(side="left", padx=(8, 4))
        scale = ttk.Scale(row, from_=0.0, to=duration, variable=self.frame_time,
                          command=lambda _v: self._update_frame_label(duration))
        scale.pack(side="left", fill="x", expand=True, padx=4)
        scale.bind("<ButtonRelease-1>", lambda _e: self._load_frame(self.frame_time.get()))
        ttk.Button(row, text="1 s ▶", width=6,
                   command=lambda: self._step_frame(1.0, duration)).pack(side="left", padx=(4, 8))
        ttk.Label(row, textvariable=self.frame_label, width=16).pack(side="left")
        self._update_frame_label(duration)

    def _update_frame_label(self, duration: float) -> None:
        self.frame_label.set(f"{self.frame_time.get():.1f} s / {duration:.1f} s")

    def _step_frame(self, delta: float, duration: float) -> None:
        self.frame_time.set(min(max(0.0, self.frame_time.get() + delta), duration))
        self._update_frame_label(duration)
        self._load_frame(self.frame_time.get())

    def _load_frame(self, seconds: float) -> None:
        kind, uri = self.source
        try:
            image = grab_frame(kind, uri, seconds)
        except Exception as exc:
            messagebox.showerror("Speed calibration", str(exc), parent=self.window)
            return
        # Points are pixels, so they stay valid on another frame of the same size.
        if image.shape[:2] != self.image.shape[:2]:
            self.points.clear()
        self.image = image
        self._draw()

    def _draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        cw, ch = max(canvas.winfo_width(), 1), max(canvas.winfo_height(), 1)
        h, w = self.image.shape[:2]
        self._scale = min(cw / w, ch / h)
        dw, dh = max(1, round(w * self._scale)), max(1, round(h * self._scale))
        self._offset = ((cw - dw) // 2, (ch - dh) // 2)
        rgb = cv2.cvtColor(cv2.resize(self.image, (dw, dh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb), master=self.window)
        canvas.create_image(*self._offset, image=self._photo, anchor="nw")
        view = [self._to_view(p) for p in self.points]
        if len(view) >= 2:
            canvas.create_line(*[c for p in view + ([view[0]] if len(view) == 4 else []) for c in p],
                               fill="#FFD23F", width=2)
        for index, (x, y) in enumerate(view):
            color = POINT_COLORS[index]
            canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill=color, outline="white", width=2)
            canvas.create_text(x + 14, y - 14, text=str(index + 1), fill="white", font=("TkDefaultFont", 13, "bold"))

    def _to_view(self, point):
        return point[0] * self._scale + self._offset[0], point[1] * self._scale + self._offset[1]

    def _click(self, event) -> None:
        if len(self.points) >= 4:
            return
        x, y = (event.x - self._offset[0]) / self._scale, (event.y - self._offset[1]) / self._scale
        h, w = self.image.shape[:2]
        if 0 <= x <= w and 0 <= y <= h:
            self.points.append((x, y))
            self._draw()

    def _undo(self, _event=None) -> None:
        if self.points:
            self.points.pop()
            self._draw()

    def _clear(self) -> None:
        self.points.clear()
        self._draw()

    def _calibration(self) -> SpeedCalibration:
        if len(self.points) != 4:
            raise ValueError("Click all 4 points first")
        try:
            width, length = float(self.width_m.get()), float(self.length_m.get())
        except ValueError as exc:
            raise ValueError("Width and length must be numbers in meters") from exc
        h, w = self.image.shape[:2]
        # The points are pixels of this frame; the runner refuses sources of another size.
        return SpeedCalibration(tuple(self.points), width, length, (w, h))

    def _top_view(self) -> None:
        try:
            calibration = self._calibration()
        except ValueError as exc:
            messagebox.showerror("Speed calibration", str(exc), parent=self.window)
            return
        # Rectify the zone plus a margin at 40 px per meter, so markings can be checked by eye.
        margin, ppm = 2.0, 40.0
        w, l = calibration.width_m, calibration.length_m
        scale = min(ppm, 900 / (w + 2 * margin), 700 / (l + 2 * margin))
        to_pixels = np.array([[scale, 0, margin * scale], [0, scale, margin * scale], [0, 0, 1]])
        size = (round((w + 2 * margin) * scale), round((l + 2 * margin) * scale))
        top = cv2.warpPerspective(self.image, to_pixels @ calibration.homography, size)
        corners = (np.array([[0, 0], [w, 0], [w, l], [0, l]]) + margin) * scale
        cv2.polylines(top, [corners.astype(np.int32)], True, (63, 210, 255), 2, cv2.LINE_AA)
        window = tk.Toplevel(self.window)
        window.title(f"Top view — {w:g} m × {l:g} m")
        self._top_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(top, cv2.COLOR_BGR2RGB)), master=window)
        tk.Label(window, image=self._top_photo).pack(padx=10, pady=10)
        ttk.Label(window, text="Yellow outline: the measurement zone, with 2 m of road around it. Lane lines "
                               "should look parallel and keep their real spacing.",
                  style="Muted.TLabel").pack(pady=(0, 10))

    def _save(self) -> None:
        try:
            self.on_save(self._calibration())
            self.window.destroy()
        except ValueError as exc:
            messagebox.showerror("Speed calibration", str(exc), parent=self.window)
