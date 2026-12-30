"""Tkinter desktop interface for local inference sessions."""
from __future__ import annotations

import io
import tkinter as tk
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox

from PIL import Image, ImageTk

from tracking_app import i18n
from tracking_app.config import DATA_DIR, Settings, load_settings, save_settings
from tracking_app.counting import CountLine, native_error
from tracking_app.i18n import _, class_label, error_text
from tracking_app.overlay import draw_count_line
from tracking_app.runner import TIMING_STAGES, SessionRunner
from tracking_app.storage import SessionStore, read_image
from tracking_app.plugins import load_plugins

LANGUAGE_FILE = DATA_DIR / "language.txt"
STREET_CLASSES = Settings.vehicle_classes
SCENES = {"street": {"vehicle_model": "coco_yolo11n_onnx", "vehicle_classes": STREET_CLASSES},
          "drone": {"vehicle_model": "visdrone_yolo11m_onnx",
                    "vehicle_classes": "bicycle,car,van,truck,tricycle,awning-tricycle,bus,motor"}}
STRIDES = {"fast": "3", "thorough": "1"}


def load_language() -> str:
    try:
        code = LANGUAGE_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        code = ""
    return code if code in i18n.LANGUAGES else "vi"


STATUS_LABELS = {"idle": "Ready", "starting": "Starting", "running": "Running", "stopping": "Stopping",
                 "stopped": "Stopped", "completed": "Completed", "failed": "Error"}


class DesktopApp:
    def __init__(self, root: tk.Tk) -> None:
        load_plugins()
        self.root = root
        i18n.set_language(load_language())
        self.root.title(_("Traffic monitor"))
        width, height = min(1440, root.winfo_screenwidth() - 40), min(900, root.winfo_screenheight() - 90)
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(min(1040, width), min(660, height))
        self.root.configure(bg="#F4F6F5")
        self._style()
        self.store = SessionStore(DATA_DIR / "sessions.sqlite3")
        self.runner = SessionRunner(self.store)
        self.settings = load_settings()
        self.vars = {name: tk.StringVar(value=str(value)) for name, value in asdict(self.settings).items()}
        self.kind = tk.StringVar(value="video")
        self.uri = tk.StringVar()
        self.search = tk.StringVar()
        self.session = tk.StringVar()
        self.status = tk.StringVar(value=_("Ready"))
        self.vehicle_count = tk.StringVar(value="0")
        self.direction_values = [tk.StringVar(value="-"), tk.StringVar(value="-")]
        self.class_counts = tk.StringVar()
        self.progress_text = tk.StringVar()
        self.stage_values = {name: {field: tk.StringVar(value="-" if field != "calls" else "0")
                                    for field in ("last", "average", "calls")}
                             for name in TIMING_STAGES}
        self._details_visible = False
        self.message = tk.StringVar(value="")
        self.speeding_only = tk.BooleanVar(value=False)
        self.speed_status = tk.StringVar(value=self._speed_status_text(self.settings))
        self._page, self._view = "live", "flow"
        self._advanced = False
        self._source_image = None  # first frame of the chosen video, shown before the session starts
        self._shown_image: Image.Image | None = None
        self._flow_key: tuple | None = None
        self._export_dialog = None
        self._session_ids: list[str] = []
        self._selected_session_id: str | None = None
        self._last_preview: bytes | None = None
        self._photo = None
        self._selected_points: list[dict] = []
        self._evidence_images: dict[str, Image.Image] = {}
        self._evidence_photos: dict[str, ImageTk.PhotoImage] = {}
        self._evidence_tokens: dict[str, tuple] = {}
        self._evidence_key: tuple[str, int] | None = None
        self._trajectory_image: Image.Image | None = None
        self._trajectory_photo: ImageTk.PhotoImage | None = None
        self._rebuilding_table = False
        self._last_status = ""
        self._cleared_session = None
        self._last_frame_count = -1
        self._last_warning: str | None = None
        self._ticks = 0
        self._build()
        self.search.trace_add("write", lambda *_args: self._refresh_tracks())
        self._refresh_sessions()
        if native_error():
            self.message.set(error_text(native_error()))
        self.root.after(300, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _style(self) -> None:
        from .layout import apply_style
        apply_style(self.root)

    def _build(self) -> None:
        from .layout import build
        build(self)

    def _change_language(self, code: str) -> None:
        if code == i18n.language():
            return
        i18n.set_language(code)
        LANGUAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        LANGUAGE_FILE.write_text(code, encoding="utf-8")
        self.root.title(_("Traffic monitor"))
        progress = self.progress_bar["value"]
        self.shell.destroy()
        self.message.set("")
        self.speed_status.set(self._speed_status_text(self.settings))
        self._flow_key = None
        self._evidence_key = None
        self._last_warning = None
        self._build()
        self.progress_bar["value"] = progress
        self._refresh_sessions()
        self._update_results_button()

    def _toggle_inference_details(self) -> None:
        self._details_visible = not self._details_visible
        self._place_details()

    def _place_details(self) -> None:
        if self._details_visible:
            self.inference_details_panel.place(relx=1, x=-12, y=12, anchor="ne")
            self.inference_details_panel.lift()
        else:
            self.inference_details_panel.place_forget()

    # ---------------------------------------------------------------- settings
    def _toggle_advanced(self) -> None:
        self._advanced = not self._advanced
        self._place_advanced()

    def _place_advanced(self) -> None:
        self.advanced_button.configure(text=_("Hide advanced") if self._advanced else _("Show advanced"))
        if self._advanced:
            self.advanced_frame.grid(row=2, column=0, sticky="ew")
        else:
            self.advanced_frame.grid_remove()

    def _simple_value(self, name: str) -> str:
        """The simple choice that matches the current values, or "" when advanced settings differ from all."""
        if name == "scene":
            return next((key for key, values in SCENES.items()
                         if self.vars["vehicle_model"].get() == values["vehicle_model"]), "")
        return next((key for key, stride in STRIDES.items() if self.vars["stride"].get() == stride), "")

    def _choose_simple(self, name: str, value: str) -> None:
        from .layout import select_segment
        values = SCENES[value] if name == "scene" else {"stride": STRIDES[value]}
        for key, new in values.items():
            self.vars[key].set(new)
        select_segment(self._simple_buttons[name], value)

    def _save_simple(self) -> None:
        keys = ("vehicle_model", "vehicle_classes", "stride", "speed_limit_kmh")
        if self._store_settings({key: self.vars[key].get() for key in keys}):
            self.message.set(_("Settings saved"))

    def _store_settings(self, changes: dict) -> bool:
        """Save these fields only; unsaved edits elsewhere stay unsaved."""
        try:
            settings = Settings.from_dict({**asdict(self.settings), **changes})
            save_settings(settings)
        except Exception as exc:
            messagebox.showerror(_("Settings"), error_text(str(exc)), parent=self.root)
            return False
        self.settings = settings
        for key in changes:
            self.vars[key].set(str(getattr(settings, key)))
        self.speed_status.set(self._speed_status_text(settings))
        return True

    def _save_group(self, group: str) -> bool:
        from .layout import GROUP_FIELDS
        try:
            values = asdict(self.settings)
            values.update({key: self.vars[key].get() for key in GROUP_FIELDS[group]})
            settings = Settings.from_dict(values)
            save_settings(settings)
            self.settings = settings
            for key in GROUP_FIELDS[group]:
                self.vars[key].set(str(getattr(settings, key)))
            if group == "speed":
                self.speed_status.set(self._speed_status_text(settings))
            self.message.set(_("Settings saved"))
            return True
        except Exception as exc:
            messagebox.showerror(_("Settings"), error_text(str(exc)), parent=self.root)
            return False

    def _reset_group(self, group: str) -> None:
        from .layout import GROUP_FIELDS
        defaults = Settings()
        for key in GROUP_FIELDS[group]:
            self.vars[key].set(str(getattr(defaults, key)))
        self.message.set(_("Defaults restored. Press Save to keep them."))

    @staticmethod
    def _speed_status_text(settings: Settings) -> str:
        return _("Speed: on") if settings.speed_calibration else _("Speed: off")

    # ---------------------------------------------------------------- source, line and speed zone
    def _active(self) -> bool:
        return self.runner.snapshot()["status"] in ("starting", "running", "stopping")

    def _grab(self):
        """A frame of the chosen source for a dialog, or None after telling the user what is missing."""
        uri, kind = self.uri.get().strip(), self.kind.get()
        if not uri:
            self.message.set(_("Choose a source first"))
        elif self._active() and kind == "usb":
            self.message.set(_("Stop the session first"))
        else:
            from .speed_calibration import grab_frame
            try:
                return grab_frame(kind, uri)
            except Exception as exc:
                messagebox.showerror(_("Error"), error_text(str(exc)), parent=self.root)
        return None

    def _draw_line(self) -> None:
        image = self._grab()
        if image is None:
            return
        from .line_dialog import LineDialog

        def save(line: CountLine | None) -> None:
            if self._store_settings({"count_line": line.to_json() if line else ""}):
                self.message.set(_("Counting line saved") if line else _("Counting line removed"))
                self._show_source_image()
                self._update_source()

        LineDialog(self.root, image, CountLine.from_json(self.settings.count_line), save)

    def _calibrate_speed(self) -> None:
        image = self._grab()
        if image is None:
            return
        from .speed_calibration import SpeedCalibrationDialog

        def save(calibration) -> None:
            self._store_settings({"speed_calibration": calibration.to_json() if calibration else ""})

        SpeedCalibrationDialog(self.root, image, self.settings.speed_calibration, save,
                               source=(self.kind.get(), self.uri.get().strip()))

    def _choose_kind(self, kind: str) -> None:
        if self._active() or kind == self.kind.get():
            return
        self.kind.set(kind)
        self.uri.set({"video": "", "rtsp": "rtsp://", "usb": "0"}[kind])
        self._source_image = self._shown_image = None
        self._clear_live()
        self._update_source()

    def _clear_live(self) -> None:
        """Forget the last run's figures once another source is chosen."""
        self._cleared_session = self.runner.session_id
        self.progress_text.set("")
        self.progress_bar["value"] = 0

    def _update_source(self) -> None:
        """Show the controls of the chosen source and highlight the next step."""
        from .layout import select_segment
        kind, uri, active = self.kind.get(), self.uri.get().strip(), self._active()
        select_segment(self._kind_buttons, kind)
        if kind == "video":
            self.camera_box.grid_remove()
            self.browse_button.grid(row=1, column=0, sticky="nsew")
            self.record_check.pack_forget()
        else:
            self.browse_button.grid_remove()
            self.camera_box.grid(row=1, column=0, sticky="nsew")
            self.camera_label.configure(text=_("1. Camera address") if kind == "rtsp" else _("1. Camera number"))
            self.record_check.pack(side="right")
        ready = bool(uri) or kind != "video"
        self.browse_button.configure(style="Step.TButton" if ready else "StepPrimary.TButton",
                                     state="disabled" if active else "normal")
        self.line_button.configure(style="Step.TButton", state="disabled" if active or not ready else "normal")
        stopping = self.runner.snapshot()["status"] == "stopping"
        self.start_button.configure(text=_("Stop") if active else _("3. Start"),
                                    style="StepStop.TButton" if active else
                                    "StepPrimary.TButton" if ready else "Step.TButton",
                                    state="normal" if (active or ready) and not stopping else "disabled")
        if self._shown_image is None:
            self.preview_label.configure(image="", text=_("Choose a video to begin") if kind == "video"
                                         else _("Press Start to see the camera"))

    def _browse(self) -> None:
        path = filedialog.askopenfilename(title=_("Choose video"), filetypes=[
            (_("Video"), "*.mp4 *.avi *.mov *.mkv *.webm"), (_("All files"), "*.*")])
        if path:
            self._choose_video(path)

    def _choose_video(self, path: str) -> None:
        from .speed_calibration import grab_frame
        try:
            self._source_image = grab_frame("video", path)
        except Exception as exc:
            messagebox.showerror(_("Video"), error_text(str(exc)), parent=self.root)
            return
        self.uri.set(path)
        self.message.set(Path(path).name)
        self._clear_live()
        self._show_source_image()
        self._update_source()

    def _show_source_image(self) -> None:
        if self._source_image is None or self._active():
            return
        import cv2
        image = self._source_image.copy()
        line = CountLine.from_json(self.settings.count_line)
        if line:
            draw_count_line(image, line.pixels(image.shape[1], image.shape[0]))
        self._shown_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self._show_preview()

    def _show_preview(self) -> None:
        if self._shown_image is None:
            return
        width, height = self.preview_label.winfo_width() - 4, self.preview_label.winfo_height() - 4
        if width < 40 or height < 40:
            return
        source = self._shown_image
        scale = min(width / source.width, height / source.height)
        shown = source.resize((max(1, round(source.width * scale)), max(1, round(source.height * scale))),
                              Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(shown)
        self.preview_label.configure(image=self._photo, text="")

    def _show_speeding_snapshot(self) -> None:
        image = self._evidence_images.get("speeding")
        if image is None:
            return
        window = tk.Toplevel(self.root)
        window.title(_("Speeding snapshot"))
        shown = image.copy()
        shown.thumbnail((1400, 860))
        window._photo = ImageTk.PhotoImage(shown, master=window)
        tk.Label(window, image=window._photo).pack(padx=10, pady=10)

    def _start_or_stop(self) -> None:
        if self._active():
            self._stop()
        else:
            self._start()

    def _start(self) -> None:
        try:
            settings = Settings.from_dict({key: var.get() for key, var in self.vars.items()})
            save_settings(settings)
            self.settings = settings
            uri = self.uri.get().strip()
            kind = self.kind.get()
            label = Path(uri).name if kind == "video" else (f"Camera USB {uri}" if kind == "usb" else "Camera RTSP")
            self._selected_session_id = self.runner.start(kind, uri, settings, label)
            self.message.set(label)
            self._refresh_sessions()
            self._update_source()
        except Exception as exc:
            messagebox.showerror(_("Error"), error_text(str(exc)), parent=self.root)

    def _stop(self) -> None:
        self.runner.stop()
        self._update_source()

    # ---------------------------------------------------------------- results
    def _refresh_sessions(self) -> None:
        rows = self.store.sessions()
        selected = self._selected_session_id
        self._session_ids = [row["id"] for row in rows]
        self.session_box.configure(values=[self._session_title(row) for row in rows])
        if selected in self._session_ids:
            self.session_box.current(self._session_ids.index(selected))
        elif rows:
            self.session_box.current(0)
            self._selected_session_id = rows[0]["id"]
        self._refresh_results()

    @staticmethod
    def _session_title(row: dict) -> str:
        started = datetime.fromisoformat(row["started_at"].replace("Z", "+00:00")).astimezone()
        return f"{row['source_label']}   {started:%d/%m/%Y %H:%M}   {_(STATUS_LABELS.get(row['status'], row['status']))}"

    def _refresh_results(self) -> None:
        if self._page != "history":
            return
        self.export_button.configure(state="normal" if self._current_session() else "disabled")
        if self._view == "flow":
            self._refresh_flow()
        else:
            self._refresh_tracks()

    def _choose_view(self, view: str) -> None:
        from .layout import select_segment
        self._view = view
        select_segment(self._view_buttons, view)
        self._views[view].tkraise()
        self._refresh_results()

    def _refresh_flow(self) -> None:
        session_id = self._current_session()
        if not session_id or native_error():
            return
        running = self.runner.snapshot()
        live = running["session_id"] == session_id and self._active()
        # A live session is recounted from all its points, so not at every tick.
        key = (session_id, self.store.session(session_id)["status"], str(self.store.count_line(session_id)),
               self._ticks // 20 if live else -1)
        if key == self._flow_key:
            return
        self._flow_key = key
        from tracking_app.exports import flow
        try:
            summary = flow(self.store, session_id)
        except Exception as exc:
            self.message.set(error_text(str(exc)))
            return
        shown = lambda cell: (cell[0], *((cell[1], cell[2]) if summary.line else ("-", "-")))  # noqa: E731
        for variable, value in zip(self.flow_values, shown(summary.total)):
            variable.set(str(value))
        self.edit_line_button.configure(text=_("Edit line") if summary.line else _("Draw line"))
        self.flow_table.delete(*self.flow_table.get_children())
        for name, *cell in sorted(summary.totals, key=lambda row: -row[1]):
            self.flow_table.insert("", "end", values=(class_label(name), *shown(cell)))
        self.flow_chart.show(summary)

    def _edit_session_line(self) -> None:
        """Recount a finished session with another line, without running the video again."""
        session_id = self._current_session()
        if not session_id:
            return
        if self.runner.snapshot()["session_id"] == session_id and self._active():
            self.message.set(_("Stop the session first"))
            return
        import numpy as np
        from .line_dialog import LineDialog
        image, (width, height) = self.store.heatmap_background(session_id)
        if image is None:
            image = np.full((height, width, 3), 60, np.uint8)

        def save(line: CountLine | None) -> None:
            self.store.set_count_line(session_id, line)
            self._refresh_flow()

        LineDialog(self.root, image, self.store.count_line(session_id), save)

    def _session_changed(self, _event=None) -> None:
        self._selected_session_id = self._current_session()
        self._selected_points = []
        self._clear_evidence()
        self._draw_trajectory()
        self._refresh_results()

    def _current_session(self) -> str | None:
        index = self.session_box.current()
        return self._session_ids[index] if 0 <= index < len(self._session_ids) else None

    def _refresh_tracks(self) -> None:
        session_id = self._current_session()
        if not session_id:
            return
        selected = self.table.selection()
        selected_id = selected[0] if selected else None
        if self._evidence_key and self._evidence_key[0] != session_id:
            selected_id = None
        rows = self.store.tracks(session_id, self.search.get().upper().strip(), self.speeding_only.get())
        self._rebuilding_table = True
        try:
            self.table.delete(*self.table.get_children())
            for row in rows:
                track_id = str(row["track_id"])
                speed = f"{row['max_speed_kmh']:.0f} km/h" if row["max_speed_kmh"] is not None else "-"
                self.table.insert("", "end", iid=track_id, tags=("speeding",) if row["speeding"] else (),
                                  values=(f"#{track_id}", row["plate"] or "-", class_label(row["class_name"]), speed,
                                          self._time_span(row["first_time"], row["last_time"])))
            if selected_id and self.table.exists(selected_id):
                self.table.selection_set(selected_id)
        finally:
            self._rebuilding_table = False
        self._select_track()

    @staticmethod
    def _time_span(first: float, last: float) -> str:
        from .chart import clock
        if first > 1e9:  # Cameras store wall clock time.
            return " - ".join(f"{datetime.fromtimestamp(value):%H:%M:%S}" for value in (first, last))
        return f"{clock(first)} - {clock(last)}"

    def _select_track(self) -> None:
        if self._rebuilding_table:
            return
        selected = self.table.selection()
        session_id = self._current_session()
        if selected and session_id:
            track_id = int(selected[0])
            self._selected_points = self.store.points(session_id, track_id)
            self._draw_trajectory()
            self._load_evidence(session_id, track_id)
        else:
            self._selected_points = []
            self._draw_trajectory()
            self._clear_evidence()

    def _clear_evidence(self) -> None:
        self._evidence_key = None
        self._evidence_tokens.clear()
        self._evidence_images.clear()
        self._evidence_photos.clear()
        self._trajectory_image = None
        self._trajectory_photo = None
        for kind, empty in (("vehicle", _("Select a vehicle")), ("plate", _("No image")),
                            ("speeding", _("Not speeding"))):
            getattr(self, f"{kind}_evidence_label").configure(image="", text=empty)
            getattr(self, f"{kind}_evidence_info").set("")

    def _load_evidence(self, session_id: str, track_id: int) -> None:
        key = (session_id, track_id)
        if key != self._evidence_key:
            self._clear_evidence()
            self._evidence_key = key
        records = self.store.evidence(session_id, track_id)
        trajectory = records.get("trajectory")
        trajectory_token = (key, trajectory["frame_id"]) if trajectory else (key, None)
        if self._evidence_tokens.get("trajectory") != trajectory_token:
            self._evidence_tokens["trajectory"] = trajectory_token
            path = trajectory["path"] if trajectory else None
            self._trajectory_image = None
            if path and path.is_file():
                try:
                    with Image.open(path) as source:
                        self._trajectory_image = source.copy()
                except OSError:
                    pass
            self._draw_trajectory()
        for kind in ("vehicle", "plate", "speeding"):
            record = records.get(kind)
            token = (key, record["frame_id"]) if record else (key, None)
            if self._evidence_tokens.get(kind) == token:
                continue
            self._evidence_tokens[kind] = token
            path = record["path"] if record else None
            if path and path.is_file():
                try:
                    with Image.open(path) as source:
                        self._evidence_images[kind] = source.copy()
                    getattr(self, f"{kind}_evidence_info").set(
                        self._time_span(record["video_time"], record["video_time"]).split(" - ")[0])
                    self._render_evidence(kind)
                    continue
                except OSError:
                    pass
            self._evidence_images.pop(kind, None)
            self._evidence_photos.pop(kind, None)
            getattr(self, f"{kind}_evidence_label").configure(
                image="", text={"vehicle": _("No image"), "plate": _("No image"),
                                "speeding": _("Not speeding")}[kind])
            getattr(self, f"{kind}_evidence_info").set("")

    def _render_evidence(self, kind: str) -> None:
        source = self._evidence_images.get(kind)
        if source is None:
            return
        label = getattr(self, f"{kind}_evidence_label")
        width, height = label.winfo_width() - 12, label.winfo_height() - 12
        if width < 20 or height < 20:
            return
        scale = min(width / source.width, height / source.height)
        image = source.resize((max(1, round(source.width * scale)),
                               max(1, round(source.height * scale))), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self._evidence_photos[kind] = photo
        label.configure(image=photo, text="")

    def _show_plate_preprocessing(self) -> None:
        selected = self.table.selection()
        session_id = self._current_session()
        if not selected or not session_id:
            self.message.set(_("Select a vehicle"))
            return
        track_id = int(selected[0])
        evidence = self.store.evidence(session_id, track_id).get("plate")
        if not evidence or not evidence["path"].is_file():
            self.message.set(_("This vehicle has no plate image"))
            return
        try:
            import cv2
            import numpy as np
            from tracking_app.ocr.preprocess import (PreprocessStage, StandardPlatePreprocessor,
                                                     create_preprocessor)
            from .plate_preprocessing import show_plate_preprocessing

            saved = self.store.session_settings(session_id) or {}
            ocr_fields = ("ocr_upscale", "ocr_preprocess_mode", "ocr_clahe_clip", "ocr_sharpen")
            settings = replace(Settings(), **{key: saved[key] for key in ocr_fields if key in saved})
            with Image.open(evidence["path"]) as source:
                crop = cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
            processor = create_preprocessor(settings)
            if isinstance(processor, StandardPlatePreprocessor):
                stages = list(processor.stages(crop))
            else:
                stages = [PreprocessStage("Original crop", crop)]
                stages.extend(PreprocessStage(f"OCR input {index}", image, index)
                              for index, image in enumerate(processor.variants(crop), 1))
            show_plate_preprocessing(self.root, stages, track_id, evidence)
        except Exception as exc:
            messagebox.showerror(_("Error"), error_text(str(exc)), parent=self.root)

    def _draw_trajectory(self) -> None:
        canvas = self.path_canvas
        canvas.delete("all")
        source = self._trajectory_image
        if source is None:
            message = _("No image") if self._selected_points else _("Select a vehicle")
            canvas.create_text(18, 20, anchor="nw", text=message, fill="#75857a",
                               width=max(canvas.winfo_width() - 36, 100))
            return
        width, height = max(canvas.winfo_width() - 8, 1), max(canvas.winfo_height() - 8, 1)
        scale = min(width / source.width, height / source.height)
        image = source.resize((max(1, round(source.width * scale)),
                               max(1, round(source.height * scale))), Image.Resampling.LANCZOS)
        self._trajectory_photo = ImageTk.PhotoImage(image)
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                            image=self._trajectory_photo)

    def _export(self) -> None:
        session_id = self._current_session()
        if not session_id:
            self.message.set(_("No results yet"))
        elif self.runner.snapshot()["session_id"] == session_id and self._active():
            self.message.set(_("Stop the session first"))
        elif native_error():
            messagebox.showerror(_("Export files"), error_text(native_error()), parent=self.root)
        else:
            from .export_dialog import ExportDialog
            if self._export_dialog is not None and self._export_dialog.window.winfo_exists():
                self._export_dialog.window.lift()
            else:
                self._export_dialog = ExportDialog(self.root, self.store, session_id)

    def _show_heatmap(self) -> None:
        session_id = self._current_session()
        if not session_id:
            self.message.set(_("No results yet"))
            return
        from .heatmap_window import HeatmapWindow
        HeatmapWindow(self.root, self.store, session_id, self.session_box.get() or session_id)

    def _retry_ocr(self) -> None:
        selected = self.table.selection()
        session_id = self._current_session()
        if not selected or not session_id:
            self.message.set(_("Select a vehicle"))
            return
        state = self.runner.snapshot()
        if state["session_id"] == session_id and state["status"] in ("starting", "running", "stopping"):
            self.message.set(_("Stop the session first"))
            return
        track_id = int(selected[0])
        evidence = self.store.evidence(session_id, track_id).get("plate")
        if not evidence or not evidence["path"].is_file():
            self.message.set(_("This vehicle has no plate image"))
            return
        try:
            from tracking_app.ocr import create_reader

            settings = Settings.from_dict({key: var.get() for key, var in self.vars.items()})
            crop = read_image(evidence["path"])
            if crop is None:
                raise ValueError("Could not open the saved plate image")
            result = create_reader(settings).read(crop)
            if not result:
                self.message.set(_("Could not read the plate"))
                return
            self.store.set_plate(session_id, track_id, result[0], result[1], evidence["frame_id"])
            self._refresh_tracks()
            self.message.set(_("Plate: {plate}", plate=result[0]))
        except Exception as exc:
            messagebox.showerror(_("Read plate again"), error_text(str(exc)), parent=self.root)

    def _update_results_button(self) -> None:
        finished = self.runner.snapshot()["status"] in ("completed", "stopped")
        self.results_button.configure(state="normal" if self._session_ids else "disabled",
                                      style="Primary.TButton" if finished else "TButton")

    def _poll(self) -> None:
        state = self.runner.snapshot()
        status = state["status"]
        self.status.set(_(STATUS_LABELS.get(status, status)))
        background, foreground = {"failed": ("#FDE8E5", "#A33D31"), "starting": ("#FFF1D7", "#8B5A12"),
                                  "stopping": ("#FFF1D7", "#8B5A12")}.get(status, ("#E1F1E8", "#126B52"))
        self.status_label.configure(bg=background, fg=foreground)
        cleared = self._cleared_session is not None and self._cleared_session == state["session_id"]
        vehicles = Counter() if cleared else state["vehicles"]
        directions = None if cleared else state["directions"]
        self.vehicle_count.set(str(sum(vehicles.values())))
        for index, variable in enumerate(self.direction_values):
            variable.set(str(directions[index]) if directions else "-")
        self.class_counts.set("\n".join(f"{class_label(name)}: {count}" for name, count in vehicles.most_common(6)))
        for name, values in self.stage_values.items():
            timing = state["stage_timings"][name]
            values["last"].set(f"{timing['last_ms']:.1f} ms" if timing["last_calls"] else "-")
            values["average"].set(f"{timing['avg_ms']:.1f} ms" if timing["calls"] else "-")
            values["calls"].set(str(timing["calls"]))
        if status in ("running", "stopping") and state["frames"]:
            speed = _("{fps} frames/s", fps=f"{state['processing_fps']:.1f}")
            done = state["progress"]
            self.progress_bar["value"] = done or 0
            self.progress_text.set(f"{done:.0%}   {speed}" if done is not None else speed)
        if state["error"]:
            self.message.set(error_text(state["error"]))
        elif state["warning"] and state["warning"] != self._last_warning:
            self.message.set(error_text(state["warning"]))
        self._last_warning = state["warning"]
        if state["frames"] != self._last_frame_count:
            self._last_frame_count = state["frames"]
            with self.runner.lock:
                preview = self.runner.preview
            if preview and preview is not self._last_preview:
                self._last_preview = preview
                self._shown_image = Image.open(io.BytesIO(preview))
                self._show_preview()
        self._ticks += 1
        if status != self._last_status:
            finished = status == "completed" and self._last_status not in ("", "completed")
            self._last_status = status
            self._update_source()
            self._refresh_sessions()
            self._update_results_button()
            if finished:
                self.progress_bar["value"] = 1.0
                self.progress_text.set("100%")
                if not state["warning"]:
                    self.message.set(_("Done. {count} vehicles.", count=sum(vehicles.values())))
        elif self._ticks % 4 == 0 and self._active():
            self._refresh_results()
        self.root.after(500, self._poll)

    CLOSE_TIMEOUT_S = 10.0

    def _close(self) -> None:
        # Let the session thread flush buffered points and evidence and mark the session
        # finished; destroying the window first would kill it mid-write.
        if self._export_dialog is not None:
            self._export_dialog.stop()
        self.runner.stop()
        if self.runner.snapshot()["status"] in ("starting", "running", "stopping"):
            self.message.set(_("Saving the session..."))
            self.root.config(cursor="watch")
            self.root.update_idletasks()
            if not self.runner.join(self.CLOSE_TIMEOUT_S):
                print("Session did not stop within "
                      f"{self.CLOSE_TIMEOUT_S:g} s; closing anyway, it may be left unfinished.")
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    DesktopApp(root)
    root.mainloop()
