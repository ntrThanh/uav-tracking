"""The list of vehicles of a session, with the evidence of the chosen one."""
from __future__ import annotations

import tkinter as tk
from dataclasses import replace
from tkinter import ttk

import numpy as np

from tracking_app.common.images import read_image
from tracking_app.config import Settings
from tracking_app.i18n import _, class_label
from tracking_app.ocr import create_reader, preprocessing_stages

from . import theme
from .context import AppContext
from .evidence_panel import EvidencePanel
from .plate_preprocessing import show_plate_preprocessing
from .time_text import time_span
from .widgets import text

COLUMNS = {"track": "Number", "plate": "Plate", "class": "Vehicle type", "speed": "Speed", "time": "Time"}
PREPROCESSING_KEYS = ("ocr_upscale", "ocr_preprocess_mode", "ocr_clahe_clip", "ocr_sharpen")


class VehiclesView:
    title = "Vehicle list"

    def __init__(self, context: AppContext) -> None:
        self._context = context
        self._session_id: str | None = None
        self._search = tk.StringVar()
        self._speeding_only = tk.BooleanVar(value=False)
        self._evidence = EvidencePanel(context, on_plate_click=self.show_preprocessing)
        self._rebuilding = False
        self._search.trace_add("write", lambda *_args: self._refresh())

    def build(self, view: tk.Misc) -> None:
        view.columnconfigure(0, weight=1)
        view.rowconfigure(1, weight=1)
        filters = tk.Frame(view, bg=theme.WHITE)
        filters.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        text(filters, _("Find a plate")).pack(side="left", padx=(0, 8))
        ttk.Entry(filters, textvariable=self._search, width=16).pack(side="left", padx=(0, 16))
        ttk.Checkbutton(filters, text=_("Speeding only"), variable=self._speeding_only,
                        command=self._refresh).pack(side="left")
        ttk.Button(filters, text=_("Read plate again"), command=self.read_plate_again).pack(side="right")
        holder = tk.Frame(view, bg=theme.WHITE)
        holder.grid(row=1, column=0, sticky="nsew")
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(holder, columns=tuple(COLUMNS), show="headings", height=5)
        for key, title in COLUMNS.items():
            self.table.heading(key, text=_(title), anchor="w")
            self.table.column(key, width=130, anchor="w")
        self.table.tag_configure("speeding", foreground=theme.SPEEDING_TEXT)
        self.table.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(holder, orient="vertical", command=self.table.yview)
        bar.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=bar.set)
        self.table.bind("<<TreeviewSelect>>", lambda _event: self._track_selected())
        details = tk.Frame(view, bg=theme.WHITE)
        details.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        self._evidence.build(details)

    def show(self, session_id: str) -> None:
        same = session_id == self._session_id
        self._session_id = session_id
        self._refresh(keep_selection=same)

    @property
    def _track_id(self) -> int | None:
        selected = self.table.selection()
        return int(selected[0]) if selected else None

    def _refresh(self, keep_selection: bool = True) -> None:
        if not self._session_id:
            return
        selected = self.table.selection() if keep_selection else ()
        rows = self._context.store.tracks(self._session_id, self._search.get().upper().strip(),
                                          self._speeding_only.get())
        self._rebuilding = True
        try:
            self.table.delete(*self.table.get_children())
            for row in rows:
                speed = f"{row['max_speed_kmh']:.0f} km/h" if row["max_speed_kmh"] is not None else "-"
                self.table.insert("", "end", iid=str(row["track_id"]), tags=("speeding",) if row["speeding"] else (),
                                  values=(f"#{row['track_id']}", row["plate"] or "-", class_label(row["class_name"]),
                                          speed, time_span(row["first_time"], row["last_time"])))
            if selected and self.table.exists(selected[0]):
                self.table.selection_set(selected[0])
        finally:
            self._rebuilding = False
        self._track_selected()

    def _track_selected(self) -> None:
        if self._rebuilding:
            return
        if self._track_id is None:
            self._evidence.clear()
        else:
            self._evidence.show(self._session_id, self._track_id)

    def _plate_evidence(self) -> dict | None:
        """The saved plate image of the chosen vehicle, or None after telling the user what is missing."""
        if self._track_id is None:
            self._context.say(_("Select a vehicle"))
            return None
        record = self._context.store.evidence(self._session_id, self._track_id).get("plate")
        if not record or not record["path"].is_file():
            self._context.say(_("This vehicle has no plate image"))
            return None
        return record

    @staticmethod
    def _read_image(record: dict) -> np.ndarray:
        image = read_image(record["path"])
        if image is None:
            raise ValueError("Could not open the saved plate image")
        return image

    def show_preprocessing(self) -> None:
        record = self._plate_evidence()
        if record is None:
            return
        try:
            saved = self._context.store.session_settings(self._session_id) or {}
            settings = replace(Settings(), **{key: saved[key] for key in PREPROCESSING_KEYS if key in saved})
            stages = preprocessing_stages(settings, self._read_image(record))
            show_plate_preprocessing(self._context.root, stages, self._track_id)
        except Exception as exc:
            self._context.show_error(_("Error"), exc)

    def read_plate_again(self) -> None:
        if self._session_id and self._context.runner.is_running(self._session_id):
            self._context.say(_("Stop the session first"))
            return
        record = self._plate_evidence()
        if record is None:
            return
        try:
            result = create_reader(self._context.form.typed()).read(self._read_image(record))
            if not result:
                self._context.say(_("Could not read the plate"))
                return
            self._context.store.set_plate(self._session_id, self._track_id, *result, record["frame_id"])
            self._refresh()
            self._context.say(_("Plate: {plate}", plate=result[0]))
        except Exception as exc:
            self._context.show_error(_("Read plate again"), exc)
