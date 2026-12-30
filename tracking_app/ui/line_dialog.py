"""Drag one line across the road to count vehicles in both directions."""
from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from tracking_app.counting import CountLine
from tracking_app.i18n import _, error_text
from tracking_app.rendering import draw_count_line

from . import theme


class LineDialog:
    def __init__(self, root: tk.Tk, image: np.ndarray, current: CountLine | None,
                 on_save: Callable[[CountLine | None], None]) -> None:
        self.image, self.line, self.on_save = image, current, on_save
        self.start: tuple[float, float] | None = None
        self._photo = None
        self._box = (0, 0, 1, 1)
        self.window = tk.Toplevel(root)
        self.window.title(_("Counting line"))
        self.window.geometry(f"{min(1180, root.winfo_screenwidth() - 80)}x{min(780, root.winfo_screenheight() - 120)}")
        self.window.minsize(640, 460)
        self.window.transient(root)
        bar = ttk.Frame(self.window, padding=16)
        bar.pack(fill="x")
        ttk.Label(bar, text=_("Drag across the road"), style="Section.TLabel").pack(side="left")
        ttk.Button(bar, text=_("Save"), style="Primary.TButton", command=self._save).pack(side="right")
        ttk.Button(bar, text=_("Remove"), command=self._remove).pack(side="right", padx=8)
        self.canvas = tk.Canvas(self.window, bg=theme.VIDEO_BG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self._draw())
        self.canvas.bind("<Button-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.window.focus_set()

    def _point(self, event) -> tuple[float, float]:
        x0, y0, width, height = self._box
        return min(max((event.x - x0) / width, 0.0), 1.0), min(max((event.y - y0) / height, 0.0), 1.0)

    def _press(self, event) -> None:
        self.start = self._point(event)

    def _drag(self, event) -> None:
        if self.start is None:
            return
        try:
            self.line = CountLine(*self.start, *self._point(event))
        except ValueError:  # Still too short.
            return
        self._draw()

    def _draw(self) -> None:
        canvas = self.canvas
        height, width = self.image.shape[:2]
        scale = min(canvas.winfo_width() / width, canvas.winfo_height() / height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        self._box = ((canvas.winfo_width() - size[0]) // 2, (canvas.winfo_height() - size[1]) // 2, *size)
        shown = cv2.resize(self.image, size, interpolation=cv2.INTER_AREA)
        if self.line:
            draw_count_line(shown, self.line.pixels(*size))
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)), master=self.window)
        canvas.delete("all")
        canvas.create_image(self._box[0], self._box[1], image=self._photo, anchor="nw")

    def _remove(self) -> None:
        self.line = None
        self._draw()

    def _save(self) -> None:
        try:
            self.on_save(self.line)
        except Exception as exc:
            messagebox.showerror(_("Counting line"), error_text(str(exc)), parent=self.window)
            return
        self.window.destroy()
