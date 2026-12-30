"""Choose file types, pick a folder, and export in the background."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from tracking_app.i18n import _, error_text
from tracking_app.reporting import FORMATS, ExportCancelledError, SourceVideoMissingError, export_session

from .source_frames import video_file_types

LABELS = {"mp4": "Annotated video (MP4)", "xlsx": "Excel report", "csv": "Flow table (CSV)",
          "json": "Vehicle paths (JSON)", "mot": "Tracking data (MOT .txt)"}


def open_folder(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def new_folder(parent: Path, label: str) -> Path:
    """A folder name that is valid on Windows and not used yet."""
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", Path(label).stem).strip(" .") or "video"
    base = f"{_('results')}_{stem[:60]}_{datetime.now():%Y%m%d_%H%M%S}"
    folder, number = parent / base, 2
    while folder.exists():
        folder, number = parent / f"{base}_{number}", number + 1
    return folder


class ExportDialog:
    def __init__(self, root: tk.Tk, store, session_id: str) -> None:
        self.store, self.session_id = store, session_id
        self.thread: threading.Thread | None = None
        self.cancel = threading.Event()
        self._timer: str | None = None
        self.fraction = 0.0
        self.error: BaseException | None = None
        self.folder: Path | None = None
        self.window = window = tk.Toplevel(root)
        window.title(_("Export files"))
        window.transient(root)
        window.resizable(False, False)
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.body = ttk.Frame(window, padding=24)
        self.body.pack(fill="both", expand=True)
        self.formats = {name: tk.BooleanVar(window, value=True) for name in FORMATS}
        self.checks = []
        for name, variable in self.formats.items():
            check = ttk.Checkbutton(self.body, text=_(LABELS[name]), variable=variable)
            check.pack(anchor="w", pady=5)
            self.checks.append(check)
        self.bar = ttk.Progressbar(self.body, maximum=1.0, length=360)
        self.bar.pack(fill="x", pady=(16, 8))
        self.info = tk.StringVar(window)
        ttk.Label(self.body, textvariable=self.info, wraplength=360).pack(anchor="w", pady=(0, 12))
        self.button = ttk.Button(self.body, text=_("Choose folder and export"), style="Primary.TButton",
                                 command=self._choose)
        self.button.pack(fill="x")

    def _choose(self) -> None:
        formats = [name for name, variable in self.formats.items() if variable.get()]
        if not formats:
            self.info.set(_("Select at least one file"))
            return
        source = None
        session = self.store.session(self.session_id)
        if ("mp4" in formats and session["source_kind"] == "video"
                and not Path(session["source_uri"] or "").is_file()):
            title = _("Find the original video: {name}", name=session["source_label"])
            self.info.set(title)
            chosen = filedialog.askopenfilename(parent=self.window, title=title,
                                                filetypes=video_file_types())
            if not chosen:
                return
            source = Path(chosen)
        parent = filedialog.askdirectory(parent=self.window, title=_("Choose a folder"))
        if parent:
            self.start(formats, new_folder(Path(parent), session["source_label"]), source)

    def start(self, formats: list[str], folder: Path, source: Path | None = None) -> None:
        self.folder, self.error, self.fraction = folder, None, 0.0
        self.cancel.clear()
        for widget in (*self.checks, self.button):
            widget.configure(state="disabled")
        self.info.set(_("Exporting..."))

        def work() -> None:
            try:
                export_session(self.store, self.session_id, folder, formats, source,
                               lambda fraction: setattr(self, "fraction", fraction), self.cancel)
            except BaseException as exc:
                self.error = exc

        self.thread = threading.Thread(target=work, daemon=True, name="export")
        self.thread.start()
        self._poll()

    def _poll(self) -> None:
        self.bar["value"] = self.fraction
        if self.thread.is_alive():
            self._timer = self.window.after(150, self._poll)
            return
        if isinstance(self.error, ExportCancelledError):
            return
        for widget in (*self.checks, self.button):
            widget.configure(state="normal")
        if self.error is None:
            self.bar["value"] = 1.0
            self.info.set(f"{_('Saved')}: {self.folder}")
            self.button.configure(text=_("Open folder"), command=lambda: open_folder(self.folder))
            return
        self.bar["value"] = 0
        self.info.set("")
        text = (_("Find the original video: {name}", name=self.error) if isinstance(self.error, SourceVideoMissingError)
                else error_text(str(self.error)))
        messagebox.showerror(_("Export files"), text, parent=self.window)

    @property
    def is_open(self) -> bool:
        return bool(self.window.winfo_exists())

    def close(self) -> None:
        self.stop()
        if self._timer:
            self.window.after_cancel(self._timer)
        self.window.destroy()

    def stop(self, timeout: float = 5.0) -> None:
        """Cancel a running export; it removes its unfinished folder."""
        self.cancel.set()
        if self.thread is not None:
            self.thread.join(timeout)
