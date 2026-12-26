"""Tkinter desktop interface for local inference sessions."""
from __future__ import annotations

import io
import tkinter as tk
from dataclasses import asdict, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from tracking_app.check import check
from tracking_app.config import DATA_DIR, Settings, load_settings, save_settings
from tracking_app.runner import TIMING_STAGES, SessionRunner
from tracking_app.storage import SessionStore
from tracking_app.plugins import load_plugins

from .visuals import icon

STATUS_NAMES = {"idle": "Sẵn sàng", "starting": "Đang khởi động", "running": "Đang theo dõi",
                "stopping": "Đang dừng", "stopped": "Đã dừng", "completed": "Hoàn tất", "failed": "Lỗi"}
VEHICLE_NAMES = {"car": "Ô tô", "motorcycle": "Xe máy", "bicycle": "Xe đạp", "bus": "Xe buýt",
                 "truck": "Xe tải"}


class DesktopApp:
    def __init__(self, root: tk.Tk) -> None:
        load_plugins()
        self.root = root
        self.root.title("Vehicle Tracking")
        self._style()
        self.store = SessionStore(DATA_DIR / "sessions.sqlite3")
        self.runner = SessionRunner(self.store)
        self._idle_metrics = self.runner.snapshot()
        self.settings = load_settings()
        self.vars = {name: tk.StringVar(value=str(value)) for name, value in asdict(self.settings).items()}
        self.kind = tk.StringVar(value="video")
        self._source_kind = None
        self.uri = tk.StringVar()
        self.search = tk.StringVar()
        self.session = tk.StringVar()
        self.status = tk.StringVar()
        self.counts = tk.StringVar()
        self.fps_value = tk.StringVar()
        self.inference_frame_value = tk.StringVar()
        self.inference_total_value = tk.StringVar()
        self.stage_values = {name: {field: tk.StringVar(value="-" if field != "calls" else "0")
                                    for field in ("last", "average", "calls")}
                             for name in TIMING_STAGES}
        self._details_visible = False
        self.message = tk.StringVar()
        self.speeding_only = tk.BooleanVar(value=False)
        self.speed_status = tk.StringVar(value=self._speed_status_text(self.settings))
        self._session_ids: list[str] = []
        self._selected_session_id: str | None = None
        self._selected_points: list[dict] = []
        self._evidence_images: dict[str, Image.Image] = {}
        self._evidence_photos: dict[str, ImageTk.PhotoImage] = {}
        self._evidence_tokens: dict[str, tuple] = {}
        self._evidence_key: tuple[str, int] | None = None
        self._trajectory_image: Image.Image | None = None
        self._trajectory_photo: ImageTk.PhotoImage | None = None
        self._rebuilding_table = False
        self._last_status = ""
        self._last_frame_count = -1
        self._last_warning: str | None = None
        self._ticks = 0
        self._build()
        self.uri.trace_add("write", self._source_changed)
        self._source_mode()
        self._refresh_sessions()
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _style(self) -> None:
        from .layout import apply_style
        apply_style(self.root)

    def _build(self) -> None:
        from .layout import build
        build(self)

    def _toggle_inference_details(self) -> None:
        self._details_visible = not self._details_visible
        if self._details_visible:
            self.inference_details_panel.place(relx=1, x=-12, y=12, anchor="ne")
            self.inference_details_panel.lift()
            self.details_button.configure(text="  Ẩn chi tiết")
        else:
            self.inference_details_panel.place_forget()
            self.details_button.configure(text="  Chi tiết")

    def _save_group(self, group: str) -> bool:
        from .layout import GROUP_FIELDS, GROUP_LABELS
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
            self.message.set(f"Đã lưu cài đặt cho mục {GROUP_LABELS[group]}.")
            return True
        except Exception as exc:
            messagebox.showerror("Không thể lưu cài đặt", str(exc), parent=self.root)
            return False

    def _reset_group(self, group: str) -> None:
        from .layout import GROUP_FIELDS, GROUP_LABELS
        defaults = Settings()
        for key in GROUP_FIELDS[group]:
            self.vars[key].set(str(getattr(defaults, key)))
        self.message.set(f"Đã khôi phục mặc định cho mục {GROUP_LABELS[group]}. Nhấn Lưu để giữ thay đổi.")

    @staticmethod
    def _speed_status_text(settings: Settings) -> str:
        if not settings.speed_calibration:
            return "Đo tốc độ đang tắt"
        return f"Giới hạn {settings.speed_limit_kmh:g} km/h"

    def _calibrate_speed(self) -> None:
        uri, kind = self.uri.get().strip(), self.kind.get()
        if not uri:
            messagebox.showinfo("Hiệu chỉnh tốc độ", "Hãy chọn video hoặc camera trước.", parent=self.root)
            return
        if self.runner.snapshot()["status"] in ("starting", "running", "stopping") and kind == "usb":
            messagebox.showinfo("Hiệu chỉnh tốc độ", "Hãy dừng phiên trước khi dùng camera.", parent=self.root)
            return
        try:
            from .speed_calibration import SpeedCalibrationDialog, grab_frame
            image = grab_frame(kind, uri)
        except Exception as exc:
            messagebox.showerror("Hiệu chỉnh tốc độ", str(exc), parent=self.root)
            return

        def save(calibration) -> None:
            self.vars["speed_calibration"].set(calibration.to_json())
            if self._save_group("speed"):
                self.message.set("Đã lưu hiệu chỉnh tốc độ cho các phiên tiếp theo.")

        SpeedCalibrationDialog(self.root, image, self.vars["speed_calibration"].get(), save, source=(kind, uri))

    def _show_speeding_snapshot(self) -> None:
        image = self._evidence_images.get("speeding")
        if image is None:
            return
        window = tk.Toplevel(self.root)
        window.title("Ảnh xe quá tốc độ")
        shown = image.copy()
        shown.thumbnail((1400, 860))
        window._photo = ImageTk.PhotoImage(shown, master=window)
        tk.Label(window, image=window._photo).pack(padx=10, pady=10)

    def _source_mode(self) -> None:
        kind = self.kind.get()
        if self._source_kind == kind:
            return
        self._source_kind = kind
        self.source_hint.configure(text={
            "video": "Chọn tệp hoặc nhập đường dẫn video.",
            "rtsp": "Địa chỉ camera bắt đầu bằng rtsp://",
            "usb": "Nhập số camera từ 0 đến 32.",
        }[kind])
        if kind == "video":
            self.browse_button.grid()
        else:
            self.browse_button.grid_remove()
        self.uri.set("0" if kind == "usb" else "")

    def _source_changed(self, *_):
        # A completed runner still holds its last frame. Show only the new source.
        if (self._last_status == "idle" and self.preview_label.image is None
                and self.preview_label.source == self.kind.get()):
            return
        self.preview_label.reset(self.kind.get())
        self._set_status("idle")
        self._set_metrics(self._idle_metrics)
        self.message.set("Chọn nguồn và mô hình, sau đó nhấn Bắt đầu.")

    def _browse(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Chọn video",
                                          filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.webm"),
                                                     ("Tất cả tệp", "*.*")])
        if not path:
            return
        self.uri.set(path)
        self.uri_entry.xview_moveto(1)
        try:
            import cv2
            from .speed_calibration import grab_frame
            frame = grab_frame("video", path, seconds=0)
            self.preview_label.show(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.message.set(f"Đã chọn {Path(path).name}. Nhấn Bắt đầu để theo dõi xe.")
        except (OSError, ValueError, cv2.error) as exc:
            self.message.set(f"Không thể xem trước video. {exc}")

    def _start(self) -> None:
        if not self.uri.get().strip():
            if self.kind.get() == "video":
                self._browse()
            else:
                self.uri_entry.focus_set()
                self.message.set(self.source_hint.cget("text"))
            if not self.uri.get().strip():
                return
        try:
            settings = Settings.from_dict({key: var.get() for key, var in self.vars.items()})
            problems = check(settings)
            if problems:
                raise ValueError("\n".join(problems))
            save_settings(settings)
            self.settings = settings
            uri = self.uri.get().strip()
            kind = self.kind.get()
            label = Path(uri).name if kind == "video" else (f"Camera USB {uri}" if kind == "usb" else "Camera RTSP")
            session_id = self.runner.start(kind, uri, settings, label)
            self._selected_session_id = session_id
            if self.preview_label.image is None or self._last_status != "idle":
                self.preview_label.reset("loading")
            self._last_frame_count = -1
            self._last_warning = None
            self.speed_status.set(self._speed_status_text(settings))
            self._set_status("starting")
            self.message.set("Đang khởi động mô hình…")
            self._refresh_sessions()
            self._poll()
        except Exception as exc:
            messagebox.showerror("Không thể bắt đầu theo dõi", str(exc), parent=self.root)

    def _stop(self) -> None:
        self.runner.stop()
        self._set_status("stopping")
        self.message.set("Đang dừng phiên…")

    def _refresh_sessions(self) -> None:
        rows = self.store.sessions()
        selected = self._selected_session_id
        self._session_ids = [row["id"] for row in rows]
        self.session_box.configure(values=[
            f"{row['started_at'][:19].replace('T', ' ')}  ·  {row['source_label']}  ·  "
            f"{STATUS_NAMES.get(row['status'], row['status'])}" for row in rows])
        if selected in self._session_ids:
            self.session_box.current(self._session_ids.index(selected))
        elif rows:
            self.session_box.current(0)
            self._selected_session_id = rows[0]["id"]
        self._refresh_tracks()

    def _session_changed(self, _event=None) -> None:
        self._selected_session_id = self._current_session()
        self._selected_points = []
        self._clear_evidence()
        self._draw_trajectory()
        self._refresh_tracks()

    def _current_session(self) -> str | None:
        index = self.session_box.current()
        return self._session_ids[index] if 0 <= index < len(self._session_ids) else None

    def _refresh_tracks(self) -> None:
        session_id = self._current_session()
        if not session_id:
            self.empty_history.configure(text="Chưa có phiên nào. Mở Giám sát và nhấn Bắt đầu để ghi nhận xe.")
            self.empty_history.place(relx=.5, rely=.6, anchor="center")
            return
        selected = self.table.selection()
        selected_id = selected[0] if selected else None
        if self._evidence_key and self._evidence_key[0] != session_id:
            selected_id = None
        rows = self.store.tracks(session_id, self.search.get().upper().strip(), self.speeding_only.get())
        if rows:
            self.empty_history.place_forget()
        else:
            self.empty_history.configure(text="Không tìm thấy xe phù hợp.")
            self.empty_history.place(relx=.5, rely=.6, anchor="center")
        self._rebuilding_table = True
        try:
            self.table.delete(*self.table.get_children())
            for row in rows:
                track_id = str(row["track_id"])
                speed = f"{row['max_speed_kmh']:.0f} km/h" if row["max_speed_kmh"] is not None else "-"
                if row["speeding"]:
                    speed += " ⚠"
                vehicle = VEHICLE_NAMES.get(row["class_name"], row["class_name"])
                self.table.insert("", "end", iid=track_id, tags=("speeding",) if row["speeding"] else (),
                                  values=(f"#{track_id}", row["plate"] or "-", vehicle, speed,
                                          f"{row['first_time']:.1f}-{row['last_time']:.1f} s", row["points"]))
            if selected_id and self.table.exists(selected_id):
                self.table.selection_set(selected_id)
        finally:
            self._rebuilding_table = False
        self._select_track()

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
        self.trajectory_info.set("")
        for kind, empty in (("vehicle", "Chọn xe trong bảng"), ("plate", "Chưa có ảnh biển số"),
                            ("speeding", "Chưa có ảnh quá tốc độ")):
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
                    self.trajectory_info.set(
                        f"Khung {trajectory['frame_id']} | {trajectory['video_time']:.1f} s"
                        f" | {len(self._selected_points)} điểm")
                except OSError:
                    self.trajectory_info.set("")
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
                        f"Khung {record['frame_id']} | {record['video_time']:.1f} s")
                    self._render_evidence(kind)
                    continue
                except OSError:
                    pass
            self._evidence_images.pop(kind, None)
            self._evidence_photos.pop(kind, None)
            getattr(self, f"{kind}_evidence_label").configure(
                image="", text={"vehicle": "Chưa có ảnh xe", "plate": "Không thấy biển số",
                                "speeding": "Chưa có ảnh quá tốc độ"}[kind])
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
            self.message.set("Hãy chọn xe có ảnh biển số.")
            return
        track_id = int(selected[0])
        evidence = self.store.evidence(session_id, track_id).get("plate")
        if not evidence or not evidence["path"].is_file():
            self.message.set("Xe này chưa có ảnh biển số.")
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
            messagebox.showerror("Không thể xem các bước xử lý ảnh", str(exc), parent=self.root)

    def _draw_trajectory(self) -> None:
        canvas = self.path_canvas
        canvas.delete("all")
        source = self._trajectory_image
        if source is None:
            message = ("Chưa có ảnh quỹ đạo của xe này."
                       if self._selected_points else "Chọn xe để xem quỹ đạo.")
            canvas.create_text(canvas.winfo_width() // 2, canvas.winfo_height() // 2,
                               text=message, fill="#586B87", justify="center",
                               width=max(canvas.winfo_width() - 24, 100))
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
            messagebox.showinfo("Xuất Excel", "Chưa có phiên để xuất dữ liệu.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(title="Lưu báo cáo", defaultextension=".xlsx",
                                            initialfile=f"tracking_{session_id}.xlsx", filetypes=[("Excel", "*.xlsx")])
        if path:
            try:
                self.store.export_excel(session_id, Path(path))
                self.message.set(f"Đã lưu báo cáo tại {path}")
            except Exception as exc:
                messagebox.showerror("Không thể xuất Excel", str(exc), parent=self.root)

    def _show_heatmap(self) -> None:
        session_id = self._current_session()
        if not session_id:
            messagebox.showinfo("Bản đồ nhiệt", "Chưa có dữ liệu phiên.", parent=self.root)
            return
        from .heatmap_window import HeatmapWindow
        HeatmapWindow(self.root, self.store, session_id, self.session_box.get() or session_id)

    def _retry_ocr(self) -> None:
        selected = self.table.selection()
        session_id = self._current_session()
        if not selected or not session_id:
            self.message.set("Hãy chọn xe có ảnh biển số.")
            return
        state = self.runner.snapshot()
        if state["session_id"] == session_id and state["status"] in ("starting", "running", "stopping"):
            self.message.set("Dừng phiên trước khi đọc lại biển số.")
            return
        track_id = int(selected[0])
        evidence = self.store.evidence(session_id, track_id).get("plate")
        if not evidence or not evidence["path"].is_file():
            self.message.set("Xe này chưa có ảnh biển số.")
            return
        try:
            import cv2
            from tracking_app.ocr import create_reader

            settings = Settings.from_dict({key: var.get() for key, var in self.vars.items()})
            crop = cv2.imread(str(evidence["path"]))
            if crop is None:
                raise ValueError("Không mở được ảnh biển số đã lưu")
            result = create_reader(settings).read(crop)
            if not result:
                self.message.set(f"Không đọc được biển số của xe #{track_id}.")
                return
            self.store.set_plate(session_id, track_id, result[0], result[1], evidence["frame_id"])
            self._refresh_tracks()
            self.message.set(f"Xe #{track_id} có biển số {result[0]} (độ tin cậy OCR {result[1]:.2f}).")
        except Exception as exc:
            messagebox.showerror("Không thể đọc lại biển số", str(exc), parent=self.root)

    def _set_status(self, status: str) -> None:
        self._last_status = status
        self.status.set("  " + STATUS_NAMES.get(status, status))
        color = {"failed": "#FF8293", "starting": "#FBBF53", "stopping": "#FBBF53",
                 "stopped": "#A8BBD3", "running": "#63B5FF"}.get(status, "#50DBAD")
        self.status_label.configure(image=icon(self.root, "dot", color, 14))
        active = status in ("starting", "running", "stopping")
        for selector in self.model_selectors:
            selector.configure(state="disabled" if active else "readonly")
        for widget in (*self.source_buttons, self.uri_entry, self.browse_button, self.calibrate_button,
                       self.ocr_toggle, self.start_button, self.preview_label.open_button):
            widget.configure(state="disabled" if active else "normal")
        can_stop = status in ("starting", "running")
        self.stop_button.configure(state="normal" if can_stop else "disabled",
                                   image=icon(self.root, "stop", "#BD3349", 15) if can_stop else "",
                                   text="  Dừng" if can_stop else "Dừng")

    def _set_metrics(self, state) -> None:
        if not state["frames"] and self._details_visible:
            self._toggle_inference_details()
        self.details_button.configure(state="normal" if state["frames"] else "disabled")
        self.counts.set(f"{state['frames']} khung hình    ·    {state['plates']} biển số")
        self.fps_value.set(f"{state['processing_fps']:.1f} FPS")
        self.inference_frame_value.set(f"{state['avg_inference_ms']:.0f} ms")
        self.inference_total_value.set(f"{state['inference_total_s']:.1f} s")
        for name, values in self.stage_values.items():
            timing = state["stage_timings"][name]
            values["last"].set(f"{timing['last_ms']:.1f} ms" if timing["last_calls"] else "-")
            values["average"].set(f"{timing['avg_ms']:.1f} ms" if timing["calls"] else "-")
            values["calls"].set(str(timing["calls"]))

    def _poll(self) -> None:
        state = self.runner.snapshot()
        status = state["status"]
        changed = status != self._last_status
        if changed:
            self._set_status(status)
            messages = {
                "running": "Đường màu xanh dương thể hiện quỹ đạo di chuyển của mỗi xe.",
                "completed": "Đã xử lý xong video. Mở Lịch sử để xem kết quả hoặc xuất Excel.",
                "stopped": "Đã dừng phiên. Kết quả đã lưu trong Lịch sử.",
                "failed": "Không thể xử lý nguồn đã chọn.",
            }
            if status in messages:
                self.message.set(state["error"] or messages[status])
            if status in ("failed", "stopped", "completed") and not state["frames"]:
                self.preview_label.reset(self.kind.get())
        if state.get("warning") and not state["error"] and state["warning"] != self._last_warning:
            self.message.set(state["warning"])
        self._last_warning = state.get("warning")
        if state["frames"] != self._last_frame_count:
            self._last_frame_count = state["frames"]
            self._set_metrics(state)
            with self.runner.lock:
                preview = self.runner.preview
            if preview:
                self.preview_label.show(Image.open(io.BytesIO(preview)))
        self._ticks += 1
        if changed or self._ticks % 4 == 0:
            self._refresh_sessions()
        if status not in ("completed", "failed", "stopped"):
            self.root.after(300, self._poll)

    CLOSE_TIMEOUT_S = 10.0

    def _close(self) -> None:
        # Let the session thread flush buffered points and evidence and mark the session
        # finished; destroying the window first would kill it mid-write.
        self.runner.stop()
        if self.runner.snapshot()["status"] in ("starting", "running", "stopping"):
            self.message.set("Đang lưu phiên trước khi đóng…")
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
