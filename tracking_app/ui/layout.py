"""Desktop layout and visual styles, separate from session behavior. All text goes through i18n."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from tracking_app import i18n
from tracking_app.config import CATALOG
from tracking_app.engine.models import ModelRegistry
from tracking_app.engine.trackers import available_trackers
from tracking_app.i18n import _
from tracking_app.ocr import available_backends as ocr_backends
from tracking_app.ocr.plate_format import available_formats
from tracking_app.ocr.preprocess import available_preprocessors
from tracking_app.plate import available_backends as plate_backends
from tracking_app.tracking import available_backends as tracker_backends
from tracking_app.vehicle import available_backends as vehicle_backends

from .chart import DIRECTION_COLORS, FlowChart

BG = "#F4F6F5"
WHITE = "#FFFFFF"
INK = "#172622"
MUTED = "#5F6F68"
LINE = "#E3EAE6"
TILE = "#F7FAF8"
ACCENT = "#167C61"
SIDEBAR = "#15241F"
SELECTED = "#CBE8DB"
FONT_FAMILY = "sans-serif"

DETECTION_FIELDS = (
    ("vehicle_backend", "Vehicle backend"),
    ("vehicle_model", "Vehicle model"),
    ("vehicle_classes", "Vehicle classes"),
    ("confidence", "Vehicle confidence"),
    ("iou", "Vehicle overlap (IoU)"),
    ("plate_backend", "Plate backend"),
    ("plate_model", "Plate model"),
    ("plate_confidence", "Plate confidence"),
    ("plate_iou", "Plate overlap (IoU)"),
    ("plate_interval", "Look for plates every N frames"),
    ("plate_max_per_frame", "Vehicles per plate search"),
    ("plate_min_vehicle_size", "Smallest vehicle for plates (px)"),
    ("plate_settle_reads", "Stop after N equal reads (0 = never)"),
    ("device", "Device"),
)
TRACKING_FIELDS = (
    ("tracker_backend", "Tracking backend"),
    ("tracker", "Tracking method"),
    ("track_threshold", "New track threshold"),
    ("frame_rate", "Frame rate (0 = automatic)"),
    ("stride", "Process every Nth frame"),
)
OCR_FIELDS = (
    ("ocr_backend", "OCR backend"),
    ("ocr_detection_model_name", "Text detection model"),
    ("ocr_model_name", "Text recognition model"),
    ("ocr_detection_dir", "Text detection folder"),
    ("ocr_model_dir", "Text recognition folder"),
    ("ocr_confidence", "OCR confidence"),
    ("plate_format", "Plate format"),
)
OCR_PREPROCESS_FIELDS = (
    ("plate_margin", "Margin (0-0.5)"),
    ("ocr_upscale", "Enlarge (1-4)"),
    ("ocr_preprocess_mode", "Contrast"),
    ("ocr_clahe_clip", "Contrast limit"),
    ("ocr_sharpen", "Sharpen (0-2)"),
)
OCR_DETECTION_FIELDS = (
    ("ocr_text_threshold", "Text pixel threshold"),
    ("ocr_box_threshold", "Text box threshold"),
    ("ocr_unclip_ratio", "Text box expansion"),
)
DISPLAY_FIELDS = (("preview_width", "Preview width"), ("record_camera", "Record camera (True/False)"))
SPEED_FIELDS = (("speed_limit_kmh", "Speed limit (km/h)"), ("speed_calibration", "Speed zone"))
COUNT_FIELDS = (("count_line", "Counting line"),)

SETTINGS_GROUPS = (
    ("detection", "Detection", DETECTION_FIELDS, 0),
    ("ocr", "License plate OCR", OCR_FIELDS, 0),
    ("tracking", "Tracking", TRACKING_FIELDS, 1),
    ("preprocess", "Plate image", OCR_PREPROCESS_FIELDS, 1),
    ("text_detection", "Text detection", OCR_DETECTION_FIELDS, 1),
    ("speed", "Speed measurement", SPEED_FIELDS, 1),
    ("counting", "Counting line", COUNT_FIELDS, 1),
    ("display", "Display", DISPLAY_FIELDS, 1),
)
GROUP_FIELDS = {group: tuple(key for key, _label in fields) for group, _title, fields, _column in SETTINGS_GROUPS}
SOURCE_KINDS = {"video": "Video file", "rtsp": "IP camera", "usb": "USB camera"}
STAGES = (("vehicle_detection", "Vehicle detection"), ("tracking", "Tracking"), ("plate_detection", "Plate detection"),
          ("ocr", "Read plates"), ("speed", "Speed"), ("other", "Other"))
PAGES = {"live": "Analyze", "history": "Results", "settings": "Settings"}


def apply_style(root: tk.Tk) -> None:
    global FONT_FAMILY
    available = set(tkfont.families(root))
    FONT_FAMILY = next((family for family in ("Noto Sans", "DejaVu Sans")
                        if family in available), tkfont.nametofont("TkDefaultFont").actual("family"))
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name).configure(family=FONT_FAMILY, size=11)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background=WHITE)
    style.configure("Card.TFrame", background=WHITE)
    style.configure("TLabel", background=WHITE, foreground=INK, font=(FONT_FAMILY, 11))
    style.configure("Muted.TLabel", background=WHITE, foreground=MUTED, font=(FONT_FAMILY, 10))
    style.configure("Section.TLabel", background=WHITE, foreground=INK, font=(FONT_FAMILY, 12, "bold"))
    style.configure("TEntry", padding=(10, 9), bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
    style.configure("TCombobox", arrowsize=18, padding=(9, 8), fieldbackground=WHITE, background=WHITE,
                    bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
    style.map("TCombobox", fieldbackground=[("readonly", WHITE)])
    style.configure("TButton", padding=(14, 10), background=WHITE, foreground=INK,
                    bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, font=(FONT_FAMILY, 11))
    style.map("TButton", background=[("active", "#F1F5F2")])
    style.configure("Primary.TButton", background=ACCENT, foreground=WHITE,
                    bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT)
    style.map("Primary.TButton", background=[("active", "#10654F"), ("disabled", "#B5CEC4")],
              foreground=[("disabled", WHITE)])
    style.configure("Step.TButton", padding=(22, 14), font=(FONT_FAMILY, 13, "bold"))
    style.configure("StepPrimary.TButton", padding=(22, 14), font=(FONT_FAMILY, 13, "bold"), background=ACCENT,
                    foreground=WHITE, bordercolor=ACCENT, lightcolor=ACCENT, darkcolor=ACCENT)
    style.map("StepPrimary.TButton", background=[("active", "#10654F"), ("disabled", "#B5CEC4")],
              foreground=[("disabled", WHITE)])
    style.configure("StepStop.TButton", padding=(22, 14), font=(FONT_FAMILY, 13, "bold"), background="#A33D31",
                    foreground=WHITE, bordercolor="#A33D31", lightcolor="#A33D31", darkcolor="#A33D31")
    style.map("StepStop.TButton", background=[("active", "#87301F"), ("disabled", "#D9B4AE")])
    style.configure("TCheckbutton", background=WHITE, foreground=INK, font=(FONT_FAMILY, 11))
    # A filled square means on. The default cross reads as "off" to many people.
    style.configure("TCheckbutton", indicatorsize=18, indicatormargin=(0, 0, 8, 0), indicatorbackground=WHITE,
                    upperbordercolor=MUTED, lowerbordercolor=MUTED)
    style.map("TCheckbutton", background=[("active", WHITE)],
              indicatorbackground=[("selected", ACCENT)], indicatorforeground=[("selected", ACCENT)])
    style.configure("TScrollbar", background="#C9D5CF", troughcolor=BG, bordercolor=BG, lightcolor="#C9D5CF",
                    darkcolor="#C9D5CF", arrowsize=14, gripcount=0)
    style.configure("TScale", background="#C9D5CF", troughcolor=LINE, bordercolor=LINE, gripcount=0)
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=LINE, bordercolor=LINE,
                    lightcolor=ACCENT, darkcolor=ACCENT, thickness=8)
    style.configure("Treeview", background=WHITE, fieldbackground=WHITE, foreground=INK,
                    rowheight=36, borderwidth=0, bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, font=(FONT_FAMILY, 10))
    style.configure("Treeview.Heading", background="#F1F5F2", foreground=MUTED,
                    borderwidth=0, padding=(8, 12), font=(FONT_FAMILY, 10, "bold"))
    style.map("Treeview", background=[("selected", "#DDF0E7")], foreground=[("selected", INK)])


def _card(parent, padding=20) -> ttk.Frame:
    return ttk.Frame(parent, style="Card.TFrame", padding=padding)


def _text(parent, value, *, size=11, weight="normal", color=INK, bg=WHITE, **options) -> tk.Label:
    key = "textvariable" if isinstance(value, tk.Variable) else "text"
    return tk.Label(parent, bg=bg, fg=color, font=(FONT_FAMILY, size, weight), anchor="w", **{key: value}, **options)


def _segments(parent, options: dict, selected: str, command, *, bg=BG, on=ACCENT, off=WHITE, off_text=INK) -> dict:
    """A row of buttons where one is chosen. Returns the buttons; restyle them with select_segment."""
    frame = tk.Frame(parent, bg=bg)
    buttons = {}
    for key, label in options.items():
        button = tk.Button(frame, text=label, bd=0, relief="flat", cursor="hand2", padx=16, pady=9, highlightthickness=0,
                           font=(FONT_FAMILY, 11, "bold"), command=lambda value=key: command(value))
        button.pack(side="left", padx=(0, 3))
        button.colors = (on, off, off_text)
        buttons[key] = button
    buttons_frame = {"frame": frame, **buttons}
    select_segment(buttons_frame, selected)
    return buttons_frame


def select_segment(buttons: dict, selected: str) -> None:
    for key, button in buttons.items():
        if key != "frame":
            on, off, off_text = button.colors
            active = key == selected
            on_text = INK if on == SELECTED else WHITE
            button.configure(bg=on if active else off, fg=on_text if active else off_text,
                             activebackground=on if active else LINE, activeforeground=on_text if active else INK)


def build(app) -> None:
    """Create every widget. Called again after a language change, so it must not add traces or timers."""
    app.shell = shell = tk.Frame(app.root, bg=BG)
    shell.pack(fill="both", expand=True)
    shell.columnconfigure(1, weight=1)
    shell.rowconfigure(0, weight=1)

    sidebar = tk.Frame(shell, bg=SIDEBAR, width=212)
    sidebar.grid(row=0, column=0, sticky="ns")
    sidebar.grid_propagate(False)
    sidebar.pack_propagate(False)
    _text(sidebar, _("Traffic monitor"), size=17, weight="bold", color=WHITE, bg=SIDEBAR, wraplength=170,
          justify="left").pack(anchor="w", padx=22, pady=(30, 32))
    app._nav_buttons = {}
    for key, label in PAGES.items():
        button = tk.Button(sidebar, text=_(label), anchor="w", padx=18, pady=14, bd=0, highlightthickness=0,
                           activebackground="#244136", activeforeground=WHITE, font=(FONT_FAMILY, 13, "bold"),
                           relief="flat", cursor="hand2", command=lambda page=key: show_page(app, page))
        button.pack(fill="x", padx=10, pady=2)
        app._nav_buttons[key] = button
    languages = _segments(sidebar, i18n.LANGUAGES, i18n.language(), app._change_language, bg=SIDEBAR,
                          on="#2F5F4C", off=SIDEBAR, off_text="#B5C8BD")
    for key in i18n.LANGUAGES:
        languages[key].configure(padx=9, font=(FONT_FAMILY, 10, "bold"))
    languages["frame"].pack(side="bottom", padx=8, pady=20)

    content = tk.Frame(shell, bg=BG)
    content.grid(row=0, column=1, sticky="nsew", padx=22, pady=18)
    content.columnconfigure(0, weight=1)
    content.rowconfigure(0, weight=1)
    app._pages = {}
    for name, fill in (("live", _live_page), ("history", _history_page), ("settings", _settings_page)):
        page = tk.Frame(content, bg=BG)
        page.grid(row=0, column=0, sticky="nsew")
        app._pages[name] = page
        fill(app, page)
    footer = tk.Frame(content, bg=BG)
    footer.grid(row=1, column=0, sticky="ew", pady=(12, 0))
    app.status_label = tk.Label(footer, textvariable=app.status, bg="#E1F1E8", fg="#126B52", padx=12, pady=5,
                                font=(FONT_FAMILY, 11, "bold"))
    app.status_label.pack(side="left")
    _text(footer, app.message, color=INK, bg=BG).pack(side="left", padx=(12, 0))
    show_page(app, app._page)


def show_page(app, name: str) -> None:
    app._page = name
    app._pages[name].tkraise()
    for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        app.root.unbind_all(sequence)
    if name == "settings":
        scroll = app._settings_canvas.yview_scroll
        app.root.bind_all("<MouseWheel>", lambda event: scroll(-int(event.delta / 120) if event.delta else 0, "units"))
        app.root.bind_all("<Button-4>", lambda _event: scroll(-1, "units"))
        app.root.bind_all("<Button-5>", lambda _event: scroll(1, "units"))
    for key, button in app._nav_buttons.items():
        button.configure(bg="#244536" if key == name else SIDEBAR, fg=WHITE if key == name else "#B5C8BD")
    if name == "history":
        app._refresh_results()


def _figure(parent, title, value, color=None) -> tk.Frame:
    """A small title over a large number; the color bar matches the direction on the video and the chart."""
    tile = tk.Frame(parent, bg=TILE, highlightbackground=LINE, highlightthickness=1)
    if color:
        tk.Frame(tile, bg=color, width=5).pack(side="left", fill="y")
    inner = tk.Frame(tile, bg=TILE, padx=14, pady=8 if parent.winfo_screenheight() >= 850 else 3)
    inner.pack(side="left", fill="both", expand=True)
    _text(inner, title, color=MUTED, bg=TILE).pack(anchor="w")
    _text(inner, value, size=22, weight="bold", bg=TILE).pack(anchor="w")
    return tile


def _live_page(app, page) -> None:
    page.columnconfigure(0, weight=1)
    page.rowconfigure(1, weight=1)
    steps = _card(page, 16)
    steps.grid(row=0, column=0, sticky="ew", pady=(0, 14))
    for column in range(3):
        steps.columnconfigure(column, weight=1, uniform="steps")
    app._kind_buttons = _segments(steps, {key: _(label) for key, label in SOURCE_KINDS.items()}, app.kind.get(),
                                  app._choose_kind, bg=WHITE, on=SELECTED, off=WHITE, off_text=MUTED)
    for key in SOURCE_KINDS:
        app._kind_buttons[key].configure(pady=6, font=(FONT_FAMILY, 11))
    app._kind_buttons["frame"].grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
    extras = tk.Frame(steps, bg=WHITE)
    extras.grid(row=0, column=2, sticky="e", pady=(0, 12))
    ttk.Button(extras, text=_("Details"), command=app._toggle_inference_details).pack(side="right")
    app.speed_button = ttk.Button(extras, textvariable=app.speed_status, command=app._calibrate_speed)
    app.speed_button.pack(side="right", padx=8)
    app.record_check = ttk.Checkbutton(extras, text=_("Record video"), variable=app.vars["record_camera"],
                                       onvalue="True", offvalue="False")
    app.browse_button = ttk.Button(steps, text=_("1. Choose video"), command=app._browse)
    app.camera_box = tk.Frame(steps, bg=WHITE)
    app.camera_label = _text(app.camera_box, "", weight="bold")
    app.camera_label.pack(anchor="w")
    ttk.Entry(app.camera_box, textvariable=app.uri).pack(fill="x")
    app.line_button = ttk.Button(steps, text=_("2. Draw line"), command=app._draw_line)
    app.line_button.grid(row=1, column=1, sticky="nsew", padx=12)
    app.start_button = ttk.Button(steps, text=_("3. Start"), command=app._start_or_stop)
    app.start_button.grid(row=1, column=2, sticky="nsew")

    middle = tk.Frame(page, bg=BG)
    middle.grid(row=1, column=0, sticky="nsew")
    middle.columnconfigure(0, weight=1)
    middle.rowconfigure(0, weight=1)
    app.preview_label = tk.Label(middle, bg="#101C18", fg="#C5D3CB", font=(FONT_FAMILY, 14))
    app.preview_label.grid(row=0, column=0, sticky="nsew")
    app.preview_label.bind("<Configure>", lambda _event: app._show_preview())
    _timing_panel(app)

    side = _card(middle, 16)
    side.grid(row=0, column=1, sticky="ns", padx=(14, 0))
    side.columnconfigure(0, weight=1, minsize=190)
    _figure(side, _("Vehicles"), app.vehicle_count).grid(row=0, column=0, sticky="ew")
    for direction in (1, 2):
        _figure(side, _(f"Direction {direction}"), app.direction_values[direction - 1],
                DIRECTION_COLORS[direction]).grid(row=direction, column=0, sticky="ew", pady=(8, 0))
    _text(side, app.class_counts, color=INK, justify="left").grid(row=3, column=0, sticky="w", pady=(12, 0))

    bottom = _card(page, (16, 12))
    bottom.grid(row=2, column=0, sticky="ew", pady=(14, 0))
    bottom.columnconfigure(0, weight=1)
    app.progress_bar = ttk.Progressbar(bottom, maximum=1.0001)  # a bar at its exact maximum is drawn empty
    app.progress_bar.grid(row=0, column=0, sticky="ew", padx=(0, 14))
    _text(bottom, app.progress_text, width=30).grid(row=0, column=1, padx=(0, 14))
    app.results_button = ttk.Button(bottom, text=_("See results"), command=lambda: show_page(app, "history"))
    app.results_button.grid(row=0, column=2)
    app._update_source()


def _timing_panel(app) -> None:
    details = tk.Frame(app.preview_label, bg=WHITE, padx=12, pady=8, highlightbackground=LINE, highlightthickness=1)
    app.inference_details_panel = details
    for column, title in enumerate(("Step", "Last frame", "Average", "Calls")):
        _text(details, _(title), size=10, weight="bold", color=MUTED).grid(row=0, column=column, sticky="w", padx=(0, 12))
    for row, (name, title) in enumerate(STAGES, start=1):
        _text(details, _(title), size=10).grid(row=row, column=0, sticky="w", padx=(0, 12))
        for column, field in enumerate(("last", "average", "calls"), start=1):
            _text(details, app.stage_values[name][field], size=10).grid(row=row, column=column, sticky="w", padx=(0, 12))
    app._place_details()


def _history_page(app, page) -> None:
    page.columnconfigure(0, weight=1)
    page.rowconfigure(1, weight=1)
    top = _card(page, 16)
    top.grid(row=0, column=0, sticky="ew", pady=(0, 14))
    top.columnconfigure(0, weight=1)
    app.session_box = ttk.Combobox(top, textvariable=app.session, state="readonly", font=(FONT_FAMILY, 11))
    app.session_box.grid(row=0, column=0, columnspan=2, sticky="ew", padx=(0, 12))
    app.session_box.bind("<<ComboboxSelected>>", app._session_changed)
    app.export_button = ttk.Button(top, text=_("Export files"), style="Primary.TButton", command=app._export)
    app.export_button.grid(row=0, column=2)
    app._view_buttons = _segments(top, {"flow": _("Traffic flow"), "vehicles": _("Vehicle list")}, app._view,
                                  app._choose_view, bg=WHITE, on=SELECTED, off=WHITE, off_text=MUTED)
    app._view_buttons["frame"].grid(row=1, column=0, sticky="w", pady=(12, 0))
    ttk.Button(top, text=_("Heatmap"), command=app._show_heatmap).grid(row=1, column=2, sticky="ew", pady=(12, 0))
    app._views = {}
    for name, fill in (("flow", _flow_view), ("vehicles", _vehicles_view)):
        view = _card(page, 18)
        view.grid(row=1, column=0, sticky="nsew")
        app._views[name] = view
        fill(app, view)
    app._choose_view(app._view)


def _flow_view(app, view) -> None:
    view.columnconfigure(0, weight=1)
    view.rowconfigure(1, weight=1)
    tiles = tk.Frame(view, bg=WHITE)
    tiles.grid(row=0, column=0, sticky="ew", pady=(0, 14))
    app.flow_values = [tk.StringVar(value="-") for _index in range(3)]
    for column, title in enumerate(("Vehicles", "Direction 1", "Direction 2")):
        tiles.columnconfigure(column, weight=1, uniform="tiles")
        _figure(tiles, _(title), app.flow_values[column], DIRECTION_COLORS.get(column)).grid(
            row=0, column=column, sticky="ew", padx=(0, 10))
    app.edit_line_button = ttk.Button(tiles, text=_("Draw line"), command=app._edit_session_line)
    app.edit_line_button.grid(row=0, column=3, sticky="ns")
    app.flow_chart = FlowChart(view, FONT_FAMILY)
    app.flow_chart.canvas.grid(row=1, column=0, sticky="nsew")
    columns = ("class", "vehicles", "first", "second")
    app.flow_table = ttk.Treeview(view, columns=columns, show="headings", height=5 if app.root.winfo_screenheight() >= 850 else 3, selectmode="none")
    for key, title in zip(columns, ("Vehicle type", "Vehicles", "Direction 1", "Direction 2")):
        app.flow_table.heading(key, text=_(title), anchor="w" if key == "class" else "e")
        app.flow_table.column(key, width=120, anchor="w" if key == "class" else "e")
    app.flow_table.grid(row=2, column=0, sticky="nsew", pady=(12, 0))


def _vehicles_view(app, view) -> None:
    app.evidence_height = 190 if app.root.winfo_screenheight() >= 850 else 130
    view.columnconfigure(0, weight=1)
    view.rowconfigure(1, weight=1)
    filters = tk.Frame(view, bg=WHITE)
    filters.grid(row=0, column=0, sticky="ew", pady=(0, 12))
    _text(filters, _("Find a plate")).pack(side="left", padx=(0, 8))
    ttk.Entry(filters, textvariable=app.search, width=16).pack(side="left", padx=(0, 16))
    ttk.Checkbutton(filters, text=_("Speeding only"), variable=app.speeding_only,
                    command=app._refresh_tracks).pack(side="left")
    ttk.Button(filters, text=_("Read plate again"), command=app._retry_ocr).pack(side="right")
    columns = ("track", "plate", "class", "speed", "time")
    holder = tk.Frame(view, bg=WHITE)
    holder.grid(row=1, column=0, sticky="nsew")
    holder.columnconfigure(0, weight=1)
    holder.rowconfigure(0, weight=1)
    app.table = ttk.Treeview(holder, columns=columns, show="headings", height=5)
    for key, title in zip(columns, ("Number", "Plate", "Vehicle type", "Speed", "Time")):
        app.table.heading(key, text=_(title), anchor="w")
        app.table.column(key, width=130, anchor="w")
    app.table.tag_configure("speeding", foreground="#B42318")
    app.table.grid(row=0, column=0, sticky="nsew")
    bar = ttk.Scrollbar(holder, orient="vertical", command=app.table.yview)
    bar.grid(row=0, column=1, sticky="ns")
    app.table.configure(yscrollcommand=bar.set)
    app.table.bind("<<TreeviewSelect>>", lambda _event: app._select_track())
    details = tk.Frame(view, bg=WHITE)
    details.grid(row=2, column=0, sticky="ew", pady=(14, 0))
    for column, weight in enumerate((2, 1, 1, 2)):
        details.columnconfigure(column, weight=weight, minsize=150)
    for column, title in enumerate(("Path", "Vehicle", "Plate", "Speeding")):
        _text(details, _(title), weight="bold").grid(row=0, column=column, sticky="w", pady=(0, 6))
    app.path_canvas = tk.Canvas(details, height=app.evidence_height, width=10, bg=TILE, highlightbackground=LINE, highlightthickness=1)
    app.path_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
    app.path_canvas.bind("<Configure>", lambda _event: app._draw_trajectory())
    for column, kind in ((1, "vehicle"), (2, "plate"), (3, "speeding")):
        holder = tk.Frame(details, height=app.evidence_height, bg=TILE, highlightbackground=LINE, highlightthickness=1)
        holder.grid(row=1, column=column, sticky="nsew", padx=(0, 12) if column < 3 else 0)
        holder.pack_propagate(False)
        label = tk.Label(holder, bg=TILE, fg=MUTED, font=(FONT_FAMILY, 11))
        label.pack(fill="both", expand=True)
        label.bind("<Configure>", lambda _event, image_kind=kind: app._render_evidence(image_kind))
        if kind != "vehicle":
            label.configure(cursor="hand2")
            label.bind("<Button-1>", lambda _event, image_kind=kind: (
                app._show_plate_preprocessing() if image_kind == "plate" else app._show_speeding_snapshot()))
        setattr(app, f"{kind}_evidence_label", label)
        info = tk.StringVar()
        setattr(app, f"{kind}_evidence_info", info)
        _text(details, info, size=10, color=MUTED).grid(row=2, column=column, sticky="ew", pady=(4, 0))


def _settings_page(app, page) -> None:
    page.columnconfigure(0, weight=1)
    page.rowconfigure(0, weight=1)
    canvas = tk.Canvas(page, bg=BG, highlightthickness=0)
    app._settings_canvas = canvas
    canvas.grid(row=0, column=0, sticky="nsew")
    bar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
    bar.grid(row=0, column=1, sticky="ns")
    canvas.configure(yscrollcommand=bar.set)
    inside = tk.Frame(canvas, bg=BG)
    window = canvas.create_window((0, 0), window=inside, anchor="nw")
    inside.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
    inside.columnconfigure(0, weight=1)

    simple = _card(inside, 24)
    simple.grid(row=0, column=0, sticky="ew")
    simple.columnconfigure(1, weight=1)
    rows = (("Scene", "scene", {"street": "Street camera", "drone": "Drone"}),
            ("Processing", "processing", {"fast": "Fast", "thorough": "Thorough"}))
    app._simple_buttons = {}
    for row, (title, name, options) in enumerate(rows):
        _text(simple, _(title), size=12, weight="bold").grid(row=row, column=0, sticky="w", padx=(0, 28), pady=10)
        buttons = _segments(simple, {key: _(label) for key, label in options.items()}, app._simple_value(name),
                            lambda value, key=name: app._choose_simple(key, value), bg=WHITE, off="#EDF2EF")
        buttons["frame"].grid(row=row, column=1, sticky="w")
        app._simple_buttons[name] = buttons
    _text(simple, _("Speed limit (km/h)"), size=12, weight="bold").grid(row=2, column=0, sticky="w", padx=(0, 28), pady=10)
    ttk.Entry(simple, textvariable=app.vars["speed_limit_kmh"], width=8).grid(row=2, column=1, sticky="w")
    ttk.Button(simple, text=_("Save"), style="Primary.TButton", command=app._save_simple).grid(
        row=3, column=0, sticky="w", pady=(14, 0))
    app.advanced_button = ttk.Button(inside, command=app._toggle_advanced)
    app.advanced_button.grid(row=1, column=0, sticky="w", pady=16)
    app.advanced_frame = tk.Frame(inside, bg=BG)
    _advanced_settings(app, app.advanced_frame)
    app._place_advanced()


def _advanced_settings(app, inside) -> None:
    registry = ModelRegistry.from_json(CATALOG)
    models = registry._models.values()
    choices = {
        "vehicle_backend": vehicle_backends(),
        "vehicle_model": [m.model_id for m in models if m.task == "object_detection"],
        "plate_backend": plate_backends(),
        "plate_model": [m.model_id for m in models if m.task == "license_plate_detection"],
        "tracker_backend": tracker_backends(),
        "tracker": available_trackers(),
        "device": ("auto", "cpu", "cuda"),
        "ocr_backend": ocr_backends(),
        "ocr_preprocess_mode": available_preprocessors(),
        "plate_format": available_formats(),
        "record_camera": ("True", "False"),
    }
    columns = []
    for column in range(2):
        inside.columnconfigure(column, weight=1, uniform="settings")
        frame = tk.Frame(inside, bg=BG)
        frame.grid(row=0, column=column, sticky="new", padx=(0, 12) if column == 0 else 0)
        columns.append(frame)
    for group, title, fields, column in SETTINGS_GROUPS:
        card = _card(columns[column])
        card.pack(fill="x", pady=(0, 14))
        card.columnconfigure(0, weight=1)
        _text(card, _(title), size=13, weight="bold").grid(row=0, column=0, sticky="w")
        for index, (key, label) in enumerate(fields, 1):
            _text(card, _(label), size=10, color=MUTED).grid(row=2 * index - 1, column=0, sticky="w", pady=(10, 4))
            if key in choices:
                state = "normal" if key in ("vehicle_model", "plate_model", "tracker") else "readonly"
                entry = ttk.Combobox(card, textvariable=app.vars[key], values=choices[key], state=state)
            else:
                entry = ttk.Entry(card, textvariable=app.vars[key])
            entry.grid(row=2 * index, column=0, sticky="ew")
        actions = tk.Frame(card, bg=WHITE)
        actions.grid(row=2 * len(fields) + 1, column=0, sticky="w", pady=(14, 0))
        ttk.Button(actions, text=_("Save"), style="Primary.TButton",
                   command=lambda key=group: app._save_group(key)).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text=_("Defaults"), command=lambda key=group: app._reset_group(key)).pack(side="left")
