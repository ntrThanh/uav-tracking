"""The Results page: choose a stored session, look at it, and export it."""
from __future__ import annotations

import tkinter as tk
from datetime import datetime
from tkinter import ttk

from tracking_app.common.native import native_error
from tracking_app.i18n import _

from . import theme
from .context import AppContext
from .export_dialog import ExportDialog
from .flow_view import FlowView
from .heatmap_window import HeatmapWindow
from .status import status_text
from .vehicles_view import VehiclesView
from .widgets import QUIET, Segments, card


def session_title(row: dict) -> str:
    started = datetime.fromisoformat(row["started_at"].replace("Z", "+00:00")).astimezone()
    return f"{row['source_label']}   {started:%d/%m/%Y %H:%M}   {status_text(row['status'])}"


class ResultsPage:
    title = "Results"

    def __init__(self, context: AppContext) -> None:
        self._context = context
        self._views = {"flow": FlowView(context), "vehicles": VehiclesView(context)}
        self._view = "flow"
        self._visible = False
        self._session_ids: list[str] = []
        self._selected: str | None = None
        self._export_dialog: ExportDialog | None = None

    def build(self, page: tk.Frame) -> None:
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        top = card(page, 16)
        top.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        top.columnconfigure(0, weight=1)
        self._session_box = ttk.Combobox(top, state="readonly", font=theme.font())
        self._session_box.grid(row=0, column=0, columnspan=2, sticky="ew", padx=(0, 12))
        self._session_box.bind("<<ComboboxSelected>>", lambda _event: self._session_changed())
        self._export_button = ttk.Button(top, text=_("Export files"), style="Primary.TButton", command=self.export)
        self._export_button.grid(row=0, column=2)
        self._view_buttons = Segments(top, {name: _(view.title) for name, view in self._views.items()}, self._view,
                                      self.choose_view, QUIET)
        self._view_buttons.grid(row=1, column=0, sticky="w", pady=(12, 0))
        ttk.Button(top, text=_("Heatmap"), command=self.show_heatmap).grid(row=1, column=2, sticky="ew", pady=(12, 0))
        self._frames = {}
        for name, view in self._views.items():
            self._frames[name] = frame = card(page, 18)
            frame.grid(row=1, column=0, sticky="nsew")
            view.build(frame)
        self.refresh_sessions()
        self.choose_view(self._view)

    def on_show(self) -> None:
        self._visible = True
        self.refresh()

    def on_hide(self) -> None:
        self._visible = False

    @property
    def has_sessions(self) -> bool:
        return bool(self._session_ids)

    @property
    def session_id(self) -> str | None:
        index = self._session_box.current()
        return self._session_ids[index] if 0 <= index < len(self._session_ids) else None

    def select(self, session_id: str) -> None:
        self._selected = session_id
        self.refresh_sessions()

    def refresh_sessions(self) -> None:
        rows = self._context.store.sessions()
        self._session_ids = [row["id"] for row in rows]
        self._session_box.configure(values=[session_title(row) for row in rows])
        if rows:
            if self._selected not in self._session_ids:
                self._selected = self._session_ids[0]
            self._session_box.current(self._session_ids.index(self._selected))
        self.refresh()

    def refresh(self) -> None:
        if not self._visible:
            return
        session_id = self.session_id
        self._export_button.configure(state="normal" if session_id else "disabled")
        if session_id:
            self._views[self._view].show(session_id)

    def choose_view(self, name: str) -> None:
        self._view = name
        self._view_buttons.select(name)
        self._frames[name].tkraise()
        self.refresh()

    def _session_changed(self) -> None:
        self._selected = self.session_id
        self.refresh()

    def _finished_session(self) -> str | None:
        """The chosen session, or None after telling the user why it cannot be exported yet."""
        session_id = self.session_id
        if not session_id:
            self._context.say(_("No results yet"))
        elif self._context.runner.is_running(session_id):
            self._context.say(_("Stop the session first"))
        else:
            return session_id
        return None

    def export(self) -> None:
        session_id = self._finished_session()
        if not session_id:
            return
        if native_error():
            self._context.show_error(_("Export files"), native_error())
        elif self._export_dialog is not None and self._export_dialog.is_open:
            self._export_dialog.window.lift()
        else:
            self._export_dialog = ExportDialog(self._context.root, self._context.store, session_id)

    def show_heatmap(self) -> None:
        session_id = self.session_id
        if session_id:
            HeatmapWindow(self._context.root, self._context.store, session_id, self._session_box.get())
        else:
            self._context.say(_("No results yet"))

    def close(self) -> None:
        if self._export_dialog is not None:
            self._export_dialog.stop()
