"""The table of time spent in each step, shown over the video."""
from __future__ import annotations

import tkinter as tk

from tracking_app.i18n import _

from . import theme
from .widgets import text

STAGES = {"vehicle_detection": "Vehicle detection", "tracking": "Tracking", "plate_detection": "Plate detection",
          "ocr": "Read plates", "speed": "Speed", "other": "Other"}
COLUMNS = ("Step", "Last frame", "Average", "Calls")


class TimingPanel:
    def __init__(self) -> None:
        self._values = {name: [tk.StringVar(value=value) for value in ("-", "-", "0")] for name in STAGES}
        self._visible = False
        self._panel: tk.Frame | None = None

    def build(self, parent: tk.Misc) -> None:
        self._panel = tk.Frame(parent, bg=theme.WHITE, padx=12, pady=8, highlightbackground=theme.LINE,
                               highlightthickness=1)
        for column, title in enumerate(COLUMNS):
            text(self._panel, _(title), size=10, weight="bold", color=theme.MUTED).grid(
                row=0, column=column, sticky="w", padx=(0, 12))
        for row, (name, title) in enumerate(STAGES.items(), 1):
            for column, value in enumerate((_(title), *self._values[name])):
                text(self._panel, value, size=10).grid(row=row, column=column, sticky="w", padx=(0, 12))
        self._place()

    def toggle(self) -> None:
        self._visible = not self._visible
        self._place()

    def _place(self) -> None:
        if self._visible:
            self._panel.place(relx=1, x=-12, y=12, anchor="ne")
            self._panel.lift()
        else:
            self._panel.place_forget()

    def update(self, timings: dict[str, dict]) -> None:
        for name, (last, average, calls) in self._values.items():
            timing = timings[name]
            last.set(f"{timing['last_ms']:.1f} ms" if timing["last_calls"] else "-")
            average.set(f"{timing['avg_ms']:.1f} ms" if timing["calls"] else "-")
            calls.set(str(timing["calls"]))
