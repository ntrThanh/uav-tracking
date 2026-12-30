"""Colors, fonts and widget styles of the window, in one place."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

BG = "#F4F6F5"
WHITE = "#FFFFFF"
INK = "#172622"
MUTED = "#5F6F68"
LINE = "#E3EAE6"
TILE = "#F7FAF8"
HEADING = "#F1F5F2"
CONTROL = "#C9D5CF"
SEGMENT_OFF = "#EDF2EF"
SELECTED = "#CBE8DB"
SELECTED_ROW = "#DDF0E7"
ACCENT, ACCENT_ACTIVE, ACCENT_DISABLED = "#167C61", "#10654F", "#B5CEC4"
STOP, STOP_ACTIVE, STOP_DISABLED = "#A33D31", "#87301F", "#D9B4AE"
SPEEDING_TEXT = "#B42318"
SIDEBAR, SIDEBAR_ACTIVE, SIDEBAR_SELECTED, SIDEBAR_TEXT = "#15241F", "#244136", "#244536", "#B5C8BD"
SIDEBAR_LANGUAGE = "#2F5F4C"
CHART_HOVER = "#EEF3F0"
VIDEO_BG, VIDEO_TEXT = "#101C18", "#C5D3CB"
DIRECTIONS = {1: "#257DE0", 2: "#F47230"}  # Same blue and orange as on the video.
CALIBRATION_ZONE = "#FFD23F"
CALIBRATION_POINTS = ("#E5484D", "#F5A524", "#30A46C", "#3E63DD")
# Background and text of the status label.
STATUS_COLORS = {"failed": ("#FDE8E5", "#A33D31"), "starting": ("#FFF1D7", "#8B5A12"),
                 "stopping": ("#FFF1D7", "#8B5A12")}
STATUS_NORMAL = ("#E1F1E8", "#126B52")

PREFERRED_FONTS = ("Noto Sans", "DejaVu Sans")
ROOMY_SCREEN_HEIGHT = 850  # Smaller screens get shorter tables and images.
MOUSE_WHEEL = ("<MouseWheel>", "<Button-4>", "<Button-5>")
_family = "sans-serif"


def font(size: int = 11, weight: str = "normal") -> tuple[str, int, str]:
    return _family, size, weight


def is_roomy(widget: tk.Misc) -> bool:
    return widget.winfo_screenheight() >= ROOMY_SCREEN_HEIGHT


def _choose_font(root: tk.Tk) -> None:
    global _family
    available = set(tkfont.families(root))
    _family = next((family for family in PREFERRED_FONTS if family in available),
                   tkfont.nametofont("TkDefaultFont").actual("family"))
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name).configure(family=_family, size=11)


def _border(color: str) -> dict[str, str]:
    return {"bordercolor": color, "lightcolor": color, "darkcolor": color}


def _button(style: ttk.Style, name: str, color: str, active: str, disabled: str, **options) -> None:
    style.configure(name, background=color, foreground=WHITE, **_border(color), **options)
    style.map(name, background=[("active", active), ("disabled", disabled)], foreground=[("disabled", WHITE)])


def apply_style(root: tk.Tk) -> None:
    _choose_font(root)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background=WHITE)
    style.configure("Card.TFrame", background=WHITE)
    style.configure("TLabel", background=WHITE, foreground=INK, font=font())
    style.configure("Muted.TLabel", background=WHITE, foreground=MUTED, font=font(10))
    style.configure("Section.TLabel", background=WHITE, foreground=INK, font=font(12, "bold"))
    style.configure("TEntry", padding=(10, 9), **_border(LINE))
    style.configure("TCombobox", arrowsize=18, padding=(9, 8), fieldbackground=WHITE, background=WHITE,
                    **_border(LINE))
    style.map("TCombobox", fieldbackground=[("readonly", WHITE)])
    style.configure("TButton", padding=(14, 10), background=WHITE, foreground=INK, font=font(), **_border(LINE))
    style.map("TButton", background=[("active", HEADING)])
    _button(style, "Primary.TButton", ACCENT, ACCENT_ACTIVE, ACCENT_DISABLED)
    step = {"padding": (22, 14), "font": font(13, "bold")}
    style.configure("Step.TButton", **step)
    _button(style, "StepPrimary.TButton", ACCENT, ACCENT_ACTIVE, ACCENT_DISABLED, **step)
    _button(style, "StepStop.TButton", STOP, STOP_ACTIVE, STOP_DISABLED, **step)
    # A filled square means on. The default cross reads as "off" to many people.
    style.configure("TCheckbutton", background=WHITE, foreground=INK, font=font(), indicatorsize=18,
                    indicatormargin=(0, 0, 8, 0), indicatorbackground=WHITE, upperbordercolor=MUTED,
                    lowerbordercolor=MUTED)
    style.map("TCheckbutton", background=[("active", WHITE)],
              indicatorbackground=[("selected", ACCENT)], indicatorforeground=[("selected", ACCENT)])
    style.configure("TScrollbar", background=CONTROL, troughcolor=BG, bordercolor=BG, lightcolor=CONTROL,
                    darkcolor=CONTROL, arrowsize=14, gripcount=0)
    style.configure("TScale", background=CONTROL, troughcolor=LINE, bordercolor=LINE, gripcount=0)
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=LINE, bordercolor=LINE,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=8)
    style.configure("Treeview", background=WHITE, fieldbackground=WHITE, foreground=INK, rowheight=36, borderwidth=0,
                    font=font(10), **_border(LINE))
    style.configure("Treeview.Heading", background=HEADING, foreground=MUTED, borderwidth=0, padding=(8, 12),
                    font=font(10, "bold"))
    style.map("Treeview", background=[("selected", SELECTED_ROW)], foreground=[("selected", INK)])
