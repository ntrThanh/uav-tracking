"""Aspect-preserving preview with an interactive empty state for each source."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .visuals import icon


class Preview(tk.Canvas):
    def __init__(self, parent, font, browse):
        super().__init__(parent, bg="#0B1323", highlightthickness=0, width=1, height=1)
        self.font = font
        self.source = "video"
        self.image = None
        self.photo = None
        self._redraw = None
        self.open_button = ttk.Button(self, text="  Chọn video", style="Preview.Primary.TButton", cursor="hand2",
                                      image=icon(self.winfo_toplevel(), "folder", "white"),
                                      compound="left", command=browse)
        self.bind("<Configure>", self._resize)

    def _resize(self, _event):
        if self._redraw is None:
            self._redraw = self.after_idle(self._render)

    def reset(self, source):
        self.source = source
        self.image = None
        self._render()

    def show(self, image: Image.Image):
        self.image = image
        self._render()

    def _render(self):
        if self._redraw is not None:
            self.after_cancel(self._redraw)
            self._redraw = None
        width, height = self.winfo_width(), self.winfo_height()
        if min(width, height) < 2:
            return
        self.delete("all")
        self.open_button.place_forget()
        if self.image is None:
            self.photo = None
            self._empty(width, height)
            return
        scale = min(width / self.image.width, height / self.image.height)
        target = (max(1, round(self.image.width * scale)), max(1, round(self.image.height * scale)))
        self.photo = ImageTk.PhotoImage(self.image.resize(target, Image.Resampling.BILINEAR), master=self)
        self.create_image(width // 2, height // 2, image=self.photo)

    def _empty(self, width, height):
        center, middle = width // 2, height // 2
        # A quiet perspective grid and viewfinder appear only before video is loaded.
        video = self.source == "video"
        horizon = max(round(height * .65), middle + (68 if video else 95))
        for i in range(-14, 15):
            x = center + i * width / 9
            self.create_line(center + (x - center) * .2, horizon, x, height, fill="#14233A")
        for i in range(1, 11):
            y = horizon + (height - horizon) * (i / 10) ** 2
            self.create_line(0, y, width, y, fill="#14233A")
        for x, y, dx, dy in ((22, 20, 1, 1), (width-22, 20, -1, 1),
                             (22, height-20, 1, -1), (width-22, height-20, -1, -1)):
            self.create_line(x+dx*19, y, x, y, x, y+dy*19, width=2, fill="#385270")
        cy = middle - (58 if video else 34)
        for r, fill in ((56, "#0F1D34"), (45, "#122848"), (35, "#193962")):
            self.create_oval(center-r, cy-r, center+r, cy+r, fill=fill, outline="#1E3A5F")
        mark = icon(self.winfo_toplevel(), "car" if video else "camera", "#80C6FF", 42)
        self.create_image(center, cy, image=mark)
        title, hint = {
            "video": ("Chọn video để bắt đầu", "Hỗ trợ MP4, AVI, MOV, MKV và WebM"),
            "usb": ("Camera USB", "Chọn chỉ số camera rồi nhấn Bắt đầu."),
            "rtsp": ("Camera mạng", "Nhập địa chỉ RTSP rồi nhấn Bắt đầu."),
            "loading": ("Đang kết nối", "Đang chờ khung hình đầu tiên…"),
        }[self.source]
        self.create_text(center, cy+81, text=title, fill="#F5F8FF", font=(self.font, -21, "bold"))
        self.create_text(center, cy+110, text=hint, fill="#A8BBD3", font=(self.font, -14))
        if video:
            self.open_button.place(x=center, y=cy+156, anchor="center")
