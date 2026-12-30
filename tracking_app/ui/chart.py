"""Bar chart of traffic over time on a Tk canvas."""
from __future__ import annotations

import tkinter as tk

from tracking_app.i18n import _

DIRECTION_COLORS = {1: "#257DE0", 2: "#F47230"}
SINGLE_COLOR = DIRECTION_COLORS[1]
INK, MUTED, GRID = "#172622", "#5F6F68", "#E3EAE6"


def duration_label(seconds: float) -> str:
    if seconds >= 3600 and seconds % 3600 == 0:
        return _("{n} h", n=round(seconds / 3600))
    if seconds >= 60 and seconds % 60 == 0:
        return _("{n} min", n=round(seconds / 60))
    return _("{n} s", n=round(seconds))


def clock(seconds: float) -> str:
    seconds = round(seconds)
    hours, minutes, rest = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{hours}:{minutes:02}:{rest:02}" if hours else f"{minutes}:{rest:02}"


def axis_ticks(top: int, count: int = 4) -> list[int]:
    """Whole-number ticks from 0 that cover `top`."""
    step, scale = 1, 1
    while True:
        for factor in (1, 2, 5):
            step = factor * scale
            if step * count >= top:
                return [step * i for i in range(max(1, -(-top // step)) + 1)]
        scale *= 10


class FlowChart:
    def __init__(self, parent, font: str) -> None:
        self.canvas = tk.Canvas(parent, bg="#FFFFFF", highlightthickness=0, height=200, width=10)
        self.font = font
        self.summary = None
        self._slots: list[tuple[float, float, int]] = []
        self._hovered: int | None = None
        self.canvas.bind("<Configure>", lambda _event: self.draw())
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Leave>", lambda _event: self._clear_hover())

    def show(self, summary) -> None:
        self.summary = summary
        self.draw()

    def _series(self, cell) -> list[tuple[int, str]]:
        if self.summary.line:
            return [(cell[1], DIRECTION_COLORS[1]), (cell[2], DIRECTION_COLORS[2])]
        return [(cell[0], SINGLE_COLOR)]

    def draw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        self._slots, self._hovered = [], None
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 120 or height < 100:
            return
        if self.summary is None or not self.summary.bins:
            canvas.create_text(width / 2, height / 2, text=_("No results yet"), fill=MUTED, font=(self.font, 12))
            return
        summary = self.summary
        title = _("Vehicles crossing the line") if summary.line else _("Vehicles in view")
        canvas.create_text(0, 4, anchor="nw", fill=INK, font=(self.font, 12, "bold"),
                           text=f"{title}, {_('per {step}', step=duration_label(summary.bin_s))}")
        if summary.line:
            x = width - 4
            for direction in (2, 1):
                item = canvas.create_text(x, 6, anchor="ne", text=_(f"Direction {direction}"), fill=INK,
                                          font=(self.font, 11))
                x = canvas.bbox(item)[0] - 8
                canvas.create_rectangle(x - 12, 9, x, 21, fill=DIRECTION_COLORS[direction], outline="")
                x -= 28
        ticks = axis_ticks(max(value for _start, cell in summary.bins for value, _color in self._series(cell)))
        left, right, top, bottom = 14 + 9 * len(str(ticks[-1])), width - 4, 40, height - 28
        y_of = lambda value: bottom - (bottom - top) * value / ticks[-1]  # noqa: E731
        for tick in ticks:
            canvas.create_line(left, y_of(tick), right, y_of(tick), fill=GRID)
            canvas.create_text(left - 8, y_of(tick), anchor="e", text=str(tick), fill=MUTED, font=(self.font, 10))
        slot = (right - left) / len(summary.bins)
        series = len(self._series(summary.bins[0][1]))
        bar = min(24.0, max(1.0, (slot * 0.72 - 2 * (series - 1)) / series))
        label_every = max(1, -(-54 // max(1, int(slot))))
        for index, (start, cell) in enumerate(summary.bins):
            x0 = left + index * slot
            x = x0 + (slot - series * bar - 2 * (series - 1)) / 2
            for value, color in self._series(cell):
                if value:
                    self._bar(x, y_of(value), x + bar, bottom, color)
                x += bar + 2
            self._slots.append((x0, x0 + slot, index))
            if index % label_every == 0:
                canvas.create_text(x0 + slot / 2, bottom + 14, text=clock(start), fill=MUTED, font=(self.font, 10))

    def _bar(self, x0: float, y0: float, x1: float, y1: float, color: str) -> None:
        """Rounded at the value end, square on the baseline."""
        canvas, (x0, y0, x1, y1) = self.canvas, map(round, (x0, y0, x1, y1))
        radius = min(4, (x1 - x0) // 2, y1 - y0)
        if radius < 2:
            canvas.create_rectangle(x0, y0, max(x1, x0 + 1), y1, fill=color, outline="")
            return
        size = 2 * radius
        for left in (x0, x1 - size):
            canvas.create_oval(left, y0, left + size - 1, y0 + size - 1, fill=color, outline=color)
        canvas.create_rectangle(x0 + radius, y0, x1 - radius, y1, fill=color, outline="")
        canvas.create_rectangle(x0, y0 + radius, x1, y1, fill=color, outline="")

    def _clear_hover(self) -> None:
        self.canvas.delete("hover")
        self._hovered = None

    def _hover(self, event) -> None:
        index = next((i for x0, x1, i in self._slots if x0 <= event.x < x1), None)
        if index == self._hovered:
            return
        self._clear_hover()
        if index is None:
            return
        self._hovered = index
        start, cell = self.summary.bins[index]
        lines = [f"{clock(start)} - {clock(start + self.summary.bin_s)}"]
        if self.summary.line:
            lines += [f"{_('Direction 1')}: {cell[1]}", f"{_('Direction 2')}: {cell[2]}"]
        else:
            lines.append(f"{_('Vehicles')}: {cell[0]}")
        canvas, x0, x1 = self.canvas, *self._slots[index][:2]
        shade = canvas.create_rectangle(x0, 40, x1, canvas.winfo_height() - 28, fill="#EEF3F0", outline="", tags="hover")
        canvas.tag_lower(shade)
        text = canvas.create_text(x1 + 14, 52, anchor="nw", text="\n".join(lines), fill="#FFFFFF",
                                  font=(self.font, 10), tags="hover")
        box = canvas.bbox(text)
        if box[2] + 8 > canvas.winfo_width():
            canvas.move(text, x0 - 28 - box[2], 0)
            box = canvas.bbox(text)
        canvas.create_rectangle(box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6, fill=INK, outline="", tags="hover")
        canvas.tag_raise(text)
