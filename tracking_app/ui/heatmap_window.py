"""Heatmap analysis window for one recorded session."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from tracking_app.heatmap import MODES, HeatmapOptions

ALL_CLASSES = "Tất cả xe"
MODE_LABELS = {"occupancy": "Thời gian hiện diện", "flow": "Lưu lượng xe", "slow": "Đi chậm hoặc dừng"}


class HeatmapWindow:
    def __init__(self, root: tk.Tk, store, session_id: str, title: str) -> None:
        self.store = store
        self.session_id = session_id
        self.image = None
        self._photo = None
        self.window = tk.Toplevel(root)
        self.window.title(f"Bản đồ nhiệt  ·  {title}")
        self.window.geometry(f"{min(1180, root.winfo_screenwidth()-48)}x{min(800, root.winfo_screenheight()-112)}")
        self.window.minsize(960, 520)
        self.window.configure(bg="white")

        controls = ttk.Frame(self.window, padding=12)
        controls.pack(fill="x")
        self.mode = tk.StringVar(value=MODE_LABELS["occupancy"])
        self.vehicle_class = tk.StringVar(value=ALL_CLASSES)
        self.start = tk.StringVar()
        self.end = tk.StringVar()
        self.opacity = tk.DoubleVar(value=0.65)
        self.slow_speed = tk.StringVar(value="0.3")
        fields = (
            ("Phân tích", ttk.Combobox(controls, textvariable=self.mode, state="readonly", width=19,
                                      values=[MODE_LABELS[m] for m in MODES])),
            ("Loại xe", ttk.Combobox(controls, textvariable=self.vehicle_class, state="readonly", width=11,
                                           values=[ALL_CLASSES, *store.session_classes(session_id)])),
            ("Từ (s)", ttk.Entry(controls, textvariable=self.start, width=6)),
            ("Đến (s)", ttk.Entry(controls, textvariable=self.end, width=6)),
            ("Ngưỡng chậm (h/s)", ttk.Entry(controls, textvariable=self.slow_speed, width=6)),
            ("Độ đậm", ttk.Scale(controls, variable=self.opacity, from_=0.2, to=1.0, length=90,
                                  command=lambda _v: self._schedule())),
        )
        for column, (label, widget) in enumerate(fields):
            ttk.Label(controls, text=label, style="Muted.TLabel").grid(row=0, column=column, sticky="w", padx=(0, 10))
            widget.grid(row=1, column=column, sticky="w", padx=(0, 10))
            if isinstance(widget, ttk.Combobox):
                widget.bind("<<ComboboxSelected>>", lambda _e: self.refresh())
            elif isinstance(widget, ttk.Entry):
                widget.bind("<Return>", lambda _e: self.refresh())
        ttk.Button(controls, text="Cập nhật", padding=(10, 8), style="Primary.TButton", command=self.refresh).grid(
            row=1, column=len(fields), padx=(6, 8))
        ttk.Button(controls, text="Lưu ảnh", command=self._save).grid(row=1, column=len(fields) + 1)

        self.canvas = tk.Label(self.window, bg="#0B1323", fg="#A8BBD3", text="Đang tính bản đồ nhiệt…")
        self.canvas.pack(fill="both", expand=True, padx=12)
        self.canvas.bind("<Configure>", lambda _e: self._show())
        self.info = tk.StringVar()
        ttk.Label(self.window, textvariable=self.info, style="Muted.TLabel", padding=(12, 8)).pack(fill="x")
        self._pending = None
        self.window.after(50, self.refresh)

    def _options(self) -> HeatmapOptions:
        mode = next(m for m in MODES if MODE_LABELS[m] == self.mode.get())
        number = lambda text: float(text) if text.strip() else None  # noqa: E731
        classes = () if self.vehicle_class.get() == ALL_CLASSES else (self.vehicle_class.get(),)
        return HeatmapOptions(mode=mode, classes=classes, start_s=number(self.start.get()),
                              end_s=number(self.end.get()), opacity=float(self.opacity.get()),
                              slow_speed=float(self.slow_speed.get() or 0.3))

    def _schedule(self) -> None:
        # The opacity slider fires continuously; recompute once it settles.
        if self._pending:
            self.window.after_cancel(self._pending)
        self._pending = self.window.after(250, self.refresh)

    def refresh(self) -> None:
        self._pending = None
        try:
            options = self._options()
            self.window.config(cursor="watch")
            self.window.update_idletasks()
            result, image = self.store.build_heatmap(self.session_id, options)
        except Exception as exc:
            messagebox.showerror("Bản đồ nhiệt", str(exc), parent=self.window)
            return
        finally:
            self.window.config(cursor="")
        self.image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        stats = result.stats
        parts = [f"{stats['tracks']} xe", f"{stats['points']} điểm"]
        if stats.get("time_range"):
            parts.append("video {:.1f}-{:.1f} s".format(*stats["time_range"]))
        if "total" in stats:
            parts.append(f"tổng {stats['total']:.1f} giây xe")
        if "peak_xy" in stats:
            parts.append("đỉnh tại ({}, {}) px, {:.1f} {}".format(*stats["peak_xy"], stats["peak_value"],
                                                                     stats["peak_label"]))
        if stats.get("edge_points_dropped"):
            parts.append(f"{stats['edge_points_dropped']} điểm sát mép dưới đã bỏ qua")
        if not stats["points"]:
            parts = ["Không có điểm quỹ đạo phù hợp với bộ lọc."]
        self.info.set("   |   ".join(parts))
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
        path = filedialog.asksaveasfilename(parent=self.window, title="Lưu bản đồ nhiệt", defaultextension=".png",
                                            initialfile=f"heatmap_{self.session_id}_{mode}.png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            self.image.save(Path(path))
            self.info.set(f"Đã lưu tại {path}")
