"""Small widgets shared by the pages."""
from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from tkinter import ttk

from PIL import Image

from . import theme


def card(parent: tk.Misc, padding=20) -> ttk.Frame:
    return ttk.Frame(parent, style="Card.TFrame", padding=padding)


def text(parent: tk.Misc, value: str | tk.Variable, *, size: int = 11, weight: str = "normal",
         color: str = theme.INK, bg: str = theme.WHITE, **options) -> tk.Label:
    key = "textvariable" if isinstance(value, tk.Variable) else "text"
    return tk.Label(parent, bg=bg, fg=color, font=theme.font(size, weight), anchor="w", **{key: value}, **options)


def figure(parent: tk.Misc, title: str, value: tk.Variable, color: str | None = None) -> tk.Frame:
    """A small title over a large number; the color bar matches the direction on the video and the chart."""
    tile = tk.Frame(parent, bg=theme.TILE, highlightbackground=theme.LINE, highlightthickness=1)
    if color:
        tk.Frame(tile, bg=color, width=5).pack(side="left", fill="y")
    inner = tk.Frame(tile, bg=theme.TILE, padx=14, pady=8 if theme.is_roomy(parent) else 3)
    inner.pack(side="left", fill="both", expand=True)
    text(inner, title, color=theme.MUTED, bg=theme.TILE).pack(anchor="w")
    text(inner, value, size=22, weight="bold", bg=theme.TILE).pack(anchor="w")
    return tile


def fit(image: Image.Image, width: int, height: int,
        resample: Image.Resampling = Image.Resampling.LANCZOS) -> Image.Image:
    """The image scaled to fill this space without changing its shape."""
    scale = min(width / image.width, height / image.height)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), resample)


@dataclass(frozen=True)
class SegmentColors:
    on: str = theme.ACCENT
    on_text: str = theme.WHITE
    off: str = theme.WHITE
    off_text: str = theme.INK
    background: str = theme.WHITE


QUIET = SegmentColors(on=theme.SELECTED, on_text=theme.INK, off_text=theme.MUTED)


class Segments(tk.Frame):
    """A row of buttons where one is chosen."""

    def __init__(self, parent: tk.Misc, options: dict[str, str], selected: str, command: Callable[[str], None],
                 colors: SegmentColors = SegmentColors(), **button_options) -> None:
        super().__init__(parent, bg=colors.background)
        self._colors = colors
        self._buttons: dict[str, tk.Button] = {}
        look = {"bd": 0, "relief": "flat", "cursor": "hand2", "padx": 16, "pady": 9, "highlightthickness": 0,
                "font": theme.font(11, "bold"), **button_options}
        for key, label in options.items():
            button = tk.Button(self, text=label, command=lambda value=key: command(value), **look)
            button.pack(side="left", padx=(0, 3))
            self._buttons[key] = button
        self.select(selected)

    def select(self, selected: str) -> None:
        colors = self._colors
        for key, button in self._buttons.items():
            if key == selected:
                button.configure(bg=colors.on, fg=colors.on_text, activebackground=colors.on,
                                 activeforeground=colors.on_text)
            else:
                button.configure(bg=colors.off, fg=colors.off_text, activebackground=theme.LINE,
                                 activeforeground=theme.INK)


class ScrollableFrame(tk.Frame):
    """Put the content into ``inside``."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent, bg=theme.BG)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._canvas = canvas = tk.Canvas(self, bg=theme.BG, highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        bar.grid(row=0, column=1, sticky="ns")
        canvas.configure(yscrollcommand=bar.set)
        self.inside = tk.Frame(canvas, bg=theme.BG)
        window = canvas.create_window((0, 0), window=self.inside, anchor="nw")
        self.inside.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))

    def bind_wheel(self, target: tk.Misc) -> None:
        """Scroll with the mouse wheel anywhere in the window. Undo with ``unbind_wheel``."""
        scroll = self._canvas.yview_scroll
        target.bind_all("<MouseWheel>", lambda event: scroll(-int(event.delta / 120) if event.delta else 0, "units"))
        target.bind_all("<Button-4>", lambda _event: scroll(-1, "units"))
        target.bind_all("<Button-5>", lambda _event: scroll(1, "units"))

    @staticmethod
    def unbind_wheel(target: tk.Misc) -> None:
        for sequence in theme.MOUSE_WHEEL:
            target.unbind_all(sequence)
