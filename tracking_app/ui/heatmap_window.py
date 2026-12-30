"""Heatmap analysis window for one recorded session."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from tracking_app.config import TUNING
from tracking_app.i18n import _, class_label, error_text
from tracking_app.reporting import COLORMAP, MODE_LABELS, MODES, HeatmapOptions, build_heatmap

from . import theme


class HeatmapWindow:
    def __init__(self, root: tk.Tk, store, session_id: str, title: str) -> None:
        self.store = store
        self.session_id = session_id
        self.image = None
        self._photo = None
        self.window = tk.Toplevel(root)
        self.window.title(f"{_('Heatmap')}: {title}")
        self.window.geometry(f"{min(1180, root.winfo_screenwidth() - 80)}x{min(800, root.winfo_screenheight() - 120)}")
        self.window.minsize(760, 520)

        controls = ttk.Frame(self.window, padding=12)
        controls.pack(fill="x")
        self.modes = {_(MODE_LABELS[mode]): mode for mode in MODES}
        self.classes = {_("All vehicles"): None,
                        **{class_label(name): name for name in store.session_classes(session_id)}}
        self.mode = tk.StringVar(value=next(iter(self.modes)))
        self.vehicle_class = tk.StringVar(value=next(iter(self.classes)))
        self.start = tk.StringVar()
        self.end = tk.StringVar()
        self.opacity = tk.DoubleVar(value=TUNING.heatmap.opacity)
        self.slow_speed = tk.StringVar(value=str(TUNING.heatmap.slow_speed))
        slow_field = ttk.Entry(controls, textvariable=self.slow_speed, width=6)
        fields = (
            (_("Show"), ttk.Combobox(controls, textvariable=self.mode, state="readonly", width=30,
                                      values=list(self.modes))),
            (_("Vehicle type"), ttk.Combobox(controls, textvariable=self.vehicle_class, state="readonly", width=14,
                                           values=list(self.classes))),
            (_("From (s)"), ttk.Entry(controls, textvariable=self.start, width=8)),
            (_("To (s)"), ttk.Entry(controls, textvariable=self.end, width=8)),
            (_("Slower than"), slow_field),
            (_("Opacity"), ttk.Scale(controls, variable=self.opacity, from_=0.2, to=1.0, length=110,
                                  command=lambda _v: self._schedule())),
        )
        for column, (label, widget) in enumerate(fields):
            ttk.Label(controls, text=label, style="Muted.TLabel").grid(row=0, column=column, sticky="w", padx=(0, 10))
            widget.grid(row=1, column=column, sticky="w", padx=(0, 10))
            if widget is slow_field:
                self._slow_widgets = (controls.grid_slaves(row=0, column=column)[0], widget)
            if isinstance(widget, ttk.Combobox):
                widget.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
            elif isinstance(widget, ttk.Entry):
                widget.bind("<Return>", lambda _e: self.refresh())
        ttk.Button(controls, text=_("Update"), style="Primary.TButton", command=self.refresh).grid(
            row=1, column=len(fields), padx=(6, 8))
        ttk.Button(controls, text=_("Save image"), command=self._save).grid(row=1, column=len(fields) + 1)

        self.canvas = tk.Label(self.window, bg=theme.VIDEO_BG, fg=theme.VIDEO_TEXT, text="")
        self.canvas.pack(fill="both", expand=True, padx=12)
        self.canvas.bind("<Configure>", lambda _e: self._show())
        self.info = tk.StringVar()
        footer = ttk.Frame(self.window, padding=(12, 8))
        footer.pack(side="bottom", fill="x", before=self.canvas)
        ttk.Label(footer, textvariable=self.info).pack(side="left")
        ramp = cv2.applyColorMap(np.tile(np.linspace(0, 255, 180).astype(np.uint8), (14, 1)), COLORMAP)
        self._ramp = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(ramp, cv2.COLOR_BGR2RGB)), master=self.window)
        ttk.Label(footer, text=_("Many")).pack(side="right")
        ttk.Label(footer, image=self._ramp).pack(side="right", padx=8)
        ttk.Label(footer, text=_("Few")).pack(side="right")
        self._pending = None
        self.window.after(50, self.refresh)

    def _options(self) -> HeatmapOptions:
        mode = self.modes[self.mode.get()]
        number = lambda text: float(text) if text.strip() else None  # noqa: E731
        classes = tuple(filter(None, (self.classes[self.vehicle_class.get()],)))
        return HeatmapOptions(mode=mode, classes=classes, start_s=number(self.start.get()),
                              end_s=number(self.end.get()), opacity=float(self.opacity.get()),
                              slow_speed=float(self.slow_speed.get() or TUNING.heatmap.slow_speed))

    def _schedule(self) -> None:
        # The opacity slider fires continuously; recompute once it settles.
        if self._pending:
            self.window.after_cancel(self._pending)
        self._pending = self.window.after(250, self.refresh)

    def refresh(self) -> None:
        self._pending = None
        try:
            options = self._options()
            for widget in self._slow_widgets:  # Only this map has a speed limit to choose.
                widget.grid() if options.mode == "slow" else widget.grid_remove()
            self.window.config(cursor="watch")
            self.window.update_idletasks()
            result, image = build_heatmap(self.store, self.session_id, options, legend=False)
        except Exception as exc:
            messagebox.showerror(_("Heatmap"), error_text(str(exc)), parent=self.window)
            return
        finally:
            self.window.config(cursor="")
        self.image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        stats = result.stats
        self.info.set(_("{count} vehicles", count=stats["tracks"]) if stats["points"] else _("No vehicles"))
        self._show()

    def _show(self) -> None:
        if self.image is None:
            return
        width, height = self.canvas.winfo_width() - 8, self.canvas.winfo_height() - 8
        if width < 20 or height < 20:
            return
        shown = self.image.copy()
        shown.thumbnail((width, height), Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(shown, master=self.window)
        self.canvas.configure(image=self._photo, text="")

    def _save(self) -> None:
        if self.image is None:
            return
        mode = self._options().mode
        path = filedialog.asksaveasfilename(parent=self.window, title=_("Save image"), defaultextension=".png",
                                            initialfile=f"heatmap_{self.session_id}_{mode}.png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            # The saved file also carries its scale, because it leaves this window.
            _result, image = build_heatmap(self.store, self.session_id, self._options())
            Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(Path(path))
            self.info.set(f"{_('Saved')}: {path}")
