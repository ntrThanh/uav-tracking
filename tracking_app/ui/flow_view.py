"""Vehicles over time, per direction and per type."""
from __future__ import annotations

import tkinter as tk
from time import monotonic
from tkinter import ttk

import numpy as np

from tracking_app.common.native import native_error
from tracking_app.config import TUNING
from tracking_app.counting import CountLine
from tracking_app.i18n import _, class_label, error_text
from tracking_app.reporting import FlowSummary, summarize_flow

from . import theme
from .chart import FlowChart
from .context import AppContext
from .line_dialog import LineDialog
from .widgets import figure

COLUMNS = {"class": "Vehicle type", "vehicles": "Vehicles", "first": "Direction 1", "second": "Direction 2"}
TILES = ("Vehicles", "Direction 1", "Direction 2")
BLANK_SHADE = 60  # Gray level of the picture for sessions without one.


class FlowView:
    title = "Traffic flow"

    def __init__(self, context: AppContext) -> None:
        self._context = context
        self._values = [tk.StringVar(value="-") for _title in TILES]
        self._session_id: str | None = None
        self._shown: tuple | None = None

    def build(self, view: tk.Misc) -> None:
        self._shown = None
        view.columnconfigure(0, weight=1)
        view.rowconfigure(1, weight=1)
        tiles = tk.Frame(view, bg=theme.WHITE)
        tiles.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        for column, title in enumerate(TILES):
            tiles.columnconfigure(column, weight=1, uniform="tiles")
            figure(tiles, _(title), self._values[column], theme.DIRECTIONS.get(column)).grid(
                row=0, column=column, sticky="ew", padx=(0, 10))
        self._line_button = ttk.Button(tiles, text=_("Draw line"), command=self.edit_line)
        self._line_button.grid(row=0, column=3, sticky="ns")
        self._chart = FlowChart(view)
        self._chart.canvas.grid(row=1, column=0, sticky="nsew")
        self._table = ttk.Treeview(view, columns=tuple(COLUMNS), show="headings", selectmode="none",
                                   height=5 if theme.is_roomy(view) else 3)
        for key, title in COLUMNS.items():
            anchor = "w" if key == "class" else "e"
            self._table.heading(key, text=_(title), anchor=anchor)
            self._table.column(key, width=120, anchor=anchor)
        self._table.grid(row=2, column=0, sticky="nsew", pady=(12, 0))

    def show(self, session_id: str) -> None:
        self._session_id = session_id
        if native_error():
            return
        store = self._context.store
        # A live session is recounted from all its points, so only now and then.
        period = TUNING.ui.live_flow_ticks * TUNING.ui.poll_ms / 1000
        turn = int(monotonic() / period) if self._context.runner.is_running(session_id) else -1
        key = (session_id, store.session(session_id)["status"], store.count_line(session_id), turn)
        if key == self._shown:
            return
        self._shown = key
        try:
            self._fill(summarize_flow(store, session_id))
        except Exception as exc:
            self._context.say(error_text(str(exc)))

    def _fill(self, summary: FlowSummary) -> None:
        def cells(cell) -> tuple:
            return (cell[0], *(cell[1:3] if summary.line else ("-", "-")))

        for variable, value in zip(self._values, cells(summary.total)):
            variable.set(str(value))
        self._line_button.configure(text=_("Edit line") if summary.line else _("Draw line"))
        self._table.delete(*self._table.get_children())
        for name, *cell in sorted(summary.totals, key=lambda row: -row[1]):
            self._table.insert("", "end", values=(class_label(name), *cells(cell)))
        self._chart.show(summary)

    def edit_line(self) -> None:
        """Recount a finished session with another line, without running the video again."""
        session_id, store = self._session_id, self._context.store
        if not session_id:
            return
        if self._context.runner.is_running(session_id):
            self._context.say(_("Stop the session first"))
            return
        image, (width, height) = store.background(session_id)
        if image is None:
            image = np.full((height, width, 3), BLANK_SHADE, np.uint8)

        def save(line: CountLine | None) -> None:
            store.set_count_line(session_id, line)
            if session_id == self._session_id:
                self.show(session_id)

        LineDialog(self._context.root, image, store.count_line(session_id), save)
