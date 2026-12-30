"""The four pictures of one vehicle: its path, the vehicle, its plate and the speeding snapshot."""
from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass, field

from PIL import Image, ImageTk

from tracking_app.i18n import _

from . import theme
from .context import AppContext
from .time_text import moment
from .widgets import fit, text

SNAPSHOT_SIZE = (1400, 860)


@dataclass(frozen=True)
class PictureKind:
    name: str
    title: str
    weight: int
    nothing: str  # Shown when the vehicle has no such picture.


PICTURES = (PictureKind("trajectory", "Path", 2, "No image"), PictureKind("vehicle", "Vehicle", 1, "No image"),
            PictureKind("plate", "Plate", 1, "No image"), PictureKind("speeding", "Speeding", 2, "Not speeding"))


@dataclass
class _Picture:
    kind: PictureKind
    info: tk.StringVar = field(default_factory=tk.StringVar)
    label: tk.Label | None = None
    token: tuple | None = None  # What is shown now, so an unchanged picture is not read again.
    image: Image.Image | None = None
    photo: ImageTk.PhotoImage | None = None

    def set(self, image: Image.Image | None, message: str = "") -> None:
        self.image, self.photo = image, None
        self.label.configure(image="", text=message)
        self.draw()

    def draw(self) -> None:
        width, height = self.label.winfo_width() - 12, self.label.winfo_height() - 12
        if self.image is None or width < 20 or height < 20:
            return
        self.photo = ImageTk.PhotoImage(fit(self.image, width, height))
        self.label.configure(image=self.photo, text="")


def _open(record: dict | None) -> Image.Image | None:
    if not record or not record["path"].is_file():
        return None
    try:
        with Image.open(record["path"]) as source:
            return source.copy()
    except OSError:
        return None


class EvidencePanel:
    def __init__(self, context: AppContext, on_plate_click: Callable[[], None]) -> None:
        self._context = context
        self._pictures = [_Picture(kind) for kind in PICTURES]
        self._clicks = {"plate": on_plate_click, "speeding": self._show_snapshot}

    def build(self, parent: tk.Misc) -> None:
        height = 190 if theme.is_roomy(parent) else 130
        for column, picture in enumerate(self._pictures):
            gap = (0, 12) if column < len(self._pictures) - 1 else 0
            parent.columnconfigure(column, weight=picture.kind.weight, minsize=150)
            text(parent, _(picture.kind.title), weight="bold").grid(row=0, column=column, sticky="w", pady=(0, 6))
            holder = tk.Frame(parent, height=height, bg=theme.TILE, highlightbackground=theme.LINE,
                              highlightthickness=1)
            holder.grid(row=1, column=column, sticky="nsew", padx=gap)
            holder.pack_propagate(False)
            picture.label = tk.Label(holder, bg=theme.TILE, fg=theme.MUTED, font=theme.font())
            picture.label.pack(fill="both", expand=True)
            picture.label.bind("<Configure>", lambda _event, item=picture: item.draw())
            if picture.kind.name in self._clicks:
                picture.label.configure(cursor="hand2")
                picture.label.bind("<Button-1>", lambda _event, item=picture: self._clicks[item.kind.name]())
            text(parent, picture.info, size=10, color=theme.MUTED).grid(row=2, column=column, sticky="ew", pady=(4, 0))
        self.clear()

    def clear(self) -> None:
        for picture in self._pictures:
            picture.token = None
            picture.info.set("")
            picture.set(None, _("Select a vehicle"))

    def show(self, session_id: str, track_id: int) -> None:
        records = self._context.store.evidence(session_id, track_id)
        for picture in self._pictures:
            record = records.get(picture.kind.name)
            token = (session_id, track_id, record["frame_id"] if record else None)
            if token == picture.token:
                continue
            picture.token = token
            picture.set(_open(record), _(picture.kind.nothing))
            picture.info.set(moment(record["video_time"]) if picture.image else "")

    def _show_snapshot(self) -> None:
        image = next(picture.image for picture in self._pictures if picture.kind.name == "speeding")
        if image is None:
            return
        window = tk.Toplevel(self._context.root)
        window.title(_("Speeding snapshot"))
        shown = image.copy()
        shown.thumbnail(SNAPSHOT_SIZE)
        window.photo = ImageTk.PhotoImage(shown, master=window)
        tk.Label(window, image=window.photo).pack(padx=10, pady=10)
