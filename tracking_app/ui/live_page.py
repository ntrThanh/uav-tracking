"""The Analyze page: choose a source, draw the line, start, and watch."""
from __future__ import annotations

import io
import tkinter as tk
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from tracking_app.config import TUNING
from tracking_app.counting import CountLine
from tracking_app.i18n import _, class_label
from tracking_app.rendering import draw_count_line

from . import theme
from .context import AppContext
from .line_dialog import LineDialog
from .source_frames import grab_frame, video_file_types
from .speed_calibration import SpeedCalibrationDialog
from .timing_panel import TimingPanel
from .widgets import QUIET, Segments, card, figure, fit, text

SOURCE_KINDS = {"video": "Video file", "rtsp": "IP camera", "usb": "USB camera"}
EMPTY_ADDRESS = {"video": "", "rtsp": "rtsp://", "usb": "0"}
FULL_BAR = 1.0001  # A bar at its exact maximum is drawn empty.


class LivePage:
    title = "Analyze"

    def __init__(self, context: AppContext, on_started: Callable[[str], None], on_results: Callable[[], None]) -> None:
        self._context = context
        self._on_started, self._on_results = on_started, on_results
        self.kind = tk.StringVar(value="video")
        self.uri = tk.StringVar()
        self._vehicle_count = tk.StringVar(value="0")
        self._directions = (tk.StringVar(value="-"), tk.StringVar(value="-"))
        self._class_counts = tk.StringVar()
        self._progress = tk.DoubleVar(value=0.0)
        self._progress_text = tk.StringVar()
        self._speed_status = tk.StringVar()
        self._timings = TimingPanel()
        self._source_image: np.ndarray | None = None  # First frame of the video, shown before the session starts.
        self._shown_image: Image.Image | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._last_preview: bytes | None = None
        self._cleared_session: str | None = None
        context.form.on_saved(self._show_speed_status)

    # ---------------------------------------------------------------- widgets
    def build(self, page: tk.Frame) -> None:
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        self._build_steps(page)
        self._build_middle(page)
        self._build_progress(page)
        self._show_speed_status()
        self.refresh_source()

    def on_show(self) -> None:
        pass

    def on_hide(self) -> None:
        pass

    def _build_steps(self, page: tk.Frame) -> None:
        steps = card(page, 16)
        steps.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        for column in range(3):
            steps.columnconfigure(column, weight=1, uniform="steps")
        self._kinds = Segments(steps, {key: _(label) for key, label in SOURCE_KINDS.items()}, self.kind.get(),
                               self.choose_kind, QUIET, pady=6, font=theme.font())
        self._kinds.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
        extras = tk.Frame(steps, bg=theme.WHITE)
        extras.grid(row=0, column=2, sticky="e", pady=(0, 12))
        ttk.Button(extras, text=_("Details"), command=self._timings.toggle).pack(side="right")
        ttk.Button(extras, textvariable=self._speed_status, command=self.calibrate_speed).pack(side="right", padx=8)
        self._record_check = ttk.Checkbutton(extras, text=_("Record video"), onvalue="True", offvalue="False",
                                             variable=self._context.form.vars["record_camera"])
        self._browse_button = ttk.Button(steps, text=_("1. Choose video"), command=self._browse)
        self._camera_box = tk.Frame(steps, bg=theme.WHITE)
        self._camera_label = text(self._camera_box, "", weight="bold")
        self._camera_label.pack(anchor="w")
        ttk.Entry(self._camera_box, textvariable=self.uri).pack(fill="x")
        self._line_button = ttk.Button(steps, text=_("2. Draw line"), style="Step.TButton", command=self.draw_line)
        self._line_button.grid(row=1, column=1, sticky="nsew", padx=12)
        self._start_button = ttk.Button(steps, command=self._start_or_stop)
        self._start_button.grid(row=1, column=2, sticky="nsew")

    def _build_middle(self, page: tk.Frame) -> None:
        middle = tk.Frame(page, bg=theme.BG)
        middle.grid(row=1, column=0, sticky="nsew")
        middle.columnconfigure(0, weight=1)
        middle.rowconfigure(0, weight=1)
        self._preview = tk.Label(middle, bg=theme.VIDEO_BG, fg=theme.VIDEO_TEXT, font=theme.font(14))
        self._preview.grid(row=0, column=0, sticky="nsew")
        self._preview.bind("<Configure>", lambda _event: self._show_preview())
        self._timings.build(self._preview)
        side = card(middle, 16)
        side.grid(row=0, column=1, sticky="ns", padx=(14, 0))
        side.columnconfigure(0, weight=1, minsize=190)
        figure(side, _("Vehicles"), self._vehicle_count).grid(row=0, column=0, sticky="ew")
        for direction, value in enumerate(self._directions, 1):
            figure(side, _(f"Direction {direction}"), value, theme.DIRECTIONS[direction]).grid(
                row=direction, column=0, sticky="ew", pady=(8, 0))
        text(side, self._class_counts, justify="left").grid(row=3, column=0, sticky="w", pady=(12, 0))

    def _build_progress(self, page: tk.Frame) -> None:
        bottom = card(page, (16, 12))
        bottom.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        bottom.columnconfigure(0, weight=1)
        ttk.Progressbar(bottom, maximum=FULL_BAR, variable=self._progress).grid(row=0, column=0, sticky="ew",
                                                                                padx=(0, 14))
        text(bottom, self._progress_text, width=30).grid(row=0, column=1, padx=(0, 14))
        self._results_button = ttk.Button(bottom, text=_("See results"), command=self._on_results)
        self._results_button.grid(row=0, column=2)

    # ---------------------------------------------------------------- source
    def choose_kind(self, kind: str) -> None:
        if self._context.runner.is_active or kind == self.kind.get():
            return
        self.kind.set(kind)
        self.uri.set(EMPTY_ADDRESS[kind])
        self._source_image = self._shown_image = None
        self._clear_figures()
        self.refresh_source()

    def _browse(self) -> None:
        path = filedialog.askopenfilename(title=_("Choose video"), filetypes=video_file_types())
        if path:
            self.choose_video(path)

    def choose_video(self, path: str) -> None:
        try:
            self._source_image = grab_frame("video", path)
        except Exception as exc:
            self._context.show_error(_("Video"), exc)
            return
        self.uri.set(path)
        self._context.say(Path(path).name)
        self._clear_figures()
        self._show_source_image()
        self.refresh_source()

    def _clear_figures(self) -> None:
        """Forget the last run's figures once another source is chosen."""
        self._cleared_session = self._context.runner.session_id
        self._progress_text.set("")
        self._progress.set(0.0)

    def refresh_source(self) -> None:
        """Show the controls of the chosen source and highlight the next step."""
        kind, runner = self.kind.get(), self._context.runner
        active, ready = runner.is_active, bool(self.uri.get().strip()) or kind != "video"
        self._kinds.select(kind)
        if kind == "video":
            self._camera_box.grid_remove()
            self._browse_button.grid(row=1, column=0, sticky="nsew")
            self._record_check.pack_forget()
        else:
            self._browse_button.grid_remove()
            self._camera_box.grid(row=1, column=0, sticky="nsew")
            self._camera_label.configure(text=_("1. Camera address") if kind == "rtsp" else _("1. Camera number"))
            self._record_check.pack(side="right")
        self._browse_button.configure(style="Step.TButton" if ready else "StepPrimary.TButton",
                                      state="disabled" if active else "normal")
        self._line_button.configure(state="disabled" if active or not ready else "normal")
        start_style = "StepPrimary.TButton" if ready else "Step.TButton"
        can_press = (active or ready) and runner.snapshot()["status"] != "stopping"
        self._start_button.configure(text=_("Stop") if active else _("3. Start"),
                                     style="StepStop.TButton" if active else start_style,
                                     state="normal" if can_press else "disabled")
        if self._shown_image is None:
            self._preview.configure(image="", text=_("Choose a video to begin") if kind == "video"
                                    else _("Press Start to see the camera"))

    # ---------------------------------------------------------------- line and speed zone
    def _grab(self) -> np.ndarray | None:
        """A frame of the chosen source for a dialog, or None after telling the user what is missing."""
        uri, kind = self.uri.get().strip(), self.kind.get()
        if not uri:
            self._context.say(_("Choose a source first"))
        elif self._context.runner.is_active and kind == "usb":
            self._context.say(_("Stop the session first"))
        else:
            try:
                return grab_frame(kind, uri)
            except Exception as exc:
                self._context.show_error(_("Error"), exc)
        return None

    def _store(self, key: str, value) -> bool:
        try:
            self._context.form.store({key: value.to_json() if value else ""})
        except Exception as exc:
            self._context.show_error(_("Settings"), exc)
            return False
        return True

    def draw_line(self) -> None:
        image = self._grab()
        if image is not None:
            LineDialog(self._context.root, image, CountLine.from_json(self._context.form.saved.count_line),
                       self._save_line)

    def _save_line(self, line: CountLine | None) -> None:
        if self._store("count_line", line):
            self._context.say(_("Counting line saved") if line else _("Counting line removed"))
            self._show_source_image()
            self.refresh_source()

    def calibrate_speed(self) -> None:
        image = self._grab()
        if image is not None:
            SpeedCalibrationDialog(self._context.root, image, self._context.form.saved.speed_calibration,
                                   lambda calibration: self._store("speed_calibration", calibration),
                                   source=(self.kind.get(), self.uri.get().strip()))

    def _show_speed_status(self) -> None:
        self._speed_status.set(_("Speed: on") if self._context.form.saved.speed_calibration else _("Speed: off"))

    # ---------------------------------------------------------------- session
    def _start_or_stop(self) -> None:
        if self._context.runner.is_active:
            self._context.runner.stop()
            self.refresh_source()
        else:
            self.start()

    def start(self) -> None:
        uri, kind = self.uri.get().strip(), self.kind.get()
        label = {"video": Path(uri).name, "usb": f"Camera USB {uri}", "rtsp": "Camera RTSP"}[kind]
        try:
            session_id = self._context.runner.start(kind, uri, self._context.form.save_all(), label)
        except Exception as exc:
            self._context.show_error(_("Error"), exc)
            return
        self._context.say(label)
        self._on_started(session_id)
        self.refresh_source()

    def update(self, state: dict) -> None:
        """Show the figures and the last frame of the running session."""
        cleared = self._cleared_session is not None and self._cleared_session == state["session_id"]
        vehicles = Counter() if cleared else state["vehicles"]
        directions = None if cleared else state["directions"]
        self._vehicle_count.set(str(sum(vehicles.values())))
        for index, variable in enumerate(self._directions):
            variable.set(str(directions[index]) if directions else "-")
        self._class_counts.set("\n".join(f"{class_label(name)}: {count}"
                                         for name, count in vehicles.most_common(TUNING.ui.class_lines)))
        self._timings.update(state["stage_timings"])
        if state["status"] in ("running", "stopping") and state["frames"]:
            speed, done = _("{fps} frames/s", fps=f"{state['processing_fps']:.1f}"), state["progress"]
            self._progress.set(done or 0.0)
            self._progress_text.set(f"{done:.0%}   {speed}" if done is not None else speed)
        preview = self._context.runner.preview
        if preview and preview is not self._last_preview:
            self._last_preview = preview
            self._shown_image = Image.open(io.BytesIO(preview))
            self._show_preview()

    def show_finished(self) -> None:
        self._progress.set(1.0)
        self._progress_text.set("100%")

    def set_results(self, available: bool, highlight: bool) -> None:
        self._results_button.configure(state="normal" if available else "disabled",
                                       style="Primary.TButton" if highlight else "TButton")

    # ---------------------------------------------------------------- preview
    def _show_source_image(self) -> None:
        if self._source_image is None or self._context.runner.is_active:
            return
        image, line = self._source_image.copy(), CountLine.from_json(self._context.form.saved.count_line)
        if line:
            draw_count_line(image, line.pixels(image.shape[1], image.shape[0]))
        self._shown_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self._show_preview()

    def _show_preview(self) -> None:
        width, height = self._preview.winfo_width() - 4, self._preview.winfo_height() - 4
        if self._shown_image is None or width < 40 or height < 40:
            return
        self._photo = ImageTk.PhotoImage(fit(self._shown_image, width, height, Image.Resampling.BILINEAR))
        self._preview.configure(image=self._photo, text="")
