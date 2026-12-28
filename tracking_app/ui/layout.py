"""Desktop layout and visual styles, separate from session behavior."""
from __future__ import annotations

import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from tracking_app.engine.models import ModelRegistry
from tracking_app.engine.trackers import available_trackers

from tracking_app.config import CATALOG, CCTV_MODELS, CCTV_TRACKERS
from tracking_app.ocr import available_backends as ocr_backends
from tracking_app.ocr.plate_format import available_formats
from tracking_app.ocr.preprocess import available_preprocessors
from tracking_app.plate import available_backends as plate_backends
from tracking_app.tracking import available_backends as tracker_backends
from tracking_app.vehicle import available_backends as vehicle_backends

from .preview import Preview
from .visuals import icon, surface, toggle

BG = "#F0F4FA"
PALE = "#F6F9FD"
WHITE = "#FFFFFF"
INK = "#182741"
MUTED = "#586B87"
LINE = "#D3DDEB"
ACCENT = "#2865ED"
NAVY = "#101C34"
FONT_FAMILY = "sans-serif"

DETECTION_FIELDS = (
    ("vehicle_backend", "Bộ xử lý phát hiện xe"),
    ("vehicle_model", "Mô hình phát hiện xe"),
    ("vehicle_classes", "Các loại xe"),
    ("confidence", "Ngưỡng tin cậy khi phát hiện xe"),
    ("iou", "Ngưỡng IoU của xe (YOLO)"),
    ("plate_interval", "Đọc biển số sau mỗi N khung hình (0 = tắt)"),
    ("plate_backend", "Bộ xử lý phát hiện biển số"),
    ("plate_model", "Mô hình phát hiện biển số"),
    ("plate_confidence", "Ngưỡng tin cậy khi phát hiện biển số"),
    ("plate_iou", "Ngưỡng IoU của biển số"),
    ("plate_max_per_frame", "Số xe tối đa mỗi lượt đọc biển số"),
    ("plate_min_vehicle_size", "Kích thước xe tối thiểu để đọc biển số (px)"),
    ("plate_settle_reads", "Dừng sau N lần đọc trùng khớp (0 = không dừng)"),
    ("device", "Thiết bị xử lý"),
)
TRACKING_FIELDS = (
    ("tracker_backend", "Bộ xử lý theo dõi"),
    ("tracker", "Thuật toán theo dõi"),
    ("track_threshold", "Ngưỡng theo dõi"),
    ("frame_rate", "Tốc độ khung hình (0 = tự động)"),
    ("stride", "Xử lý một lần mỗi N khung hình"),
)
OCR_FIELDS = (
    ("ocr_backend", "Bộ xử lý OCR"),
    ("ocr_detection_model_name", "Mô hình phát hiện chữ"),
    ("ocr_model_name", "Mô hình nhận dạng chữ"),
    ("ocr_detection_dir", "Thư mục ONNX phát hiện chữ"),
    ("ocr_model_dir", "Thư mục ONNX nhận dạng chữ"),
    ("ocr_confidence", "Ngưỡng tin cậy OCR"),
    ("plate_format", "Hiệu chỉnh định dạng biển số"),
)
OCR_PREPROCESS_FIELDS = (
    ("plate_margin", "Lề khi cắt biển số (0–0.5)"),
    ("ocr_upscale", "Hệ số phóng to ảnh biển số (1–4)"),
    ("ocr_preprocess_mode", "Chế độ tương phản"),
    ("ocr_clahe_clip", "Giới hạn tương phản CLAHE"),
    ("ocr_sharpen", "Độ sắc nét (0–2)"),
)
OCR_DETECTION_FIELDS = (
    ("ocr_text_threshold", "Ngưỡng điểm ảnh của chữ"),
    ("ocr_box_threshold", "Ngưỡng tin cậy của vùng chữ"),
    ("ocr_unclip_ratio", "Tỉ lệ mở rộng vùng chữ"),
)
DISPLAY_FIELDS = (("preview_width", "Chiều rộng ảnh xem trước (px)"),)
SPEED_FIELDS = (
    ("speed_limit_kmh", "Giới hạn tốc độ (km/h)"),
    ("speed_calibration", "Vùng đo đã hiệu chỉnh ở trang Giám sát (để trống để tắt)"),
)

SETTINGS_GROUPS = (
    ("detection", "Phát hiện xe và biển số", DETECTION_FIELDS, 0),
    ("ocr", "Đọc biển số (OCR)", OCR_FIELDS, 0),
    ("preprocess", "Tiền xử lý ảnh biển số", OCR_PREPROCESS_FIELDS, 0),
    ("tracking", "Theo dõi xe", TRACKING_FIELDS, 1),
    ("text_detection", "Phát hiện chữ (ONNX)", OCR_DETECTION_FIELDS, 1),
    ("speed", "Đo tốc độ", SPEED_FIELDS, 1),
    ("display", "Hiển thị", DISPLAY_FIELDS, 1),
)
GROUP_FIELDS = {group: tuple(key for key, _ in fields) for group, _, fields, _ in SETTINGS_GROUPS}
GROUP_LABELS = {group: title for group, title, _, _ in SETTINGS_GROUPS}


def apply_style(root: tk.Tk) -> None:
    global FONT_FAMILY
    available = set(tkfont.families(root))
    FONT_FAMILY = next((f for f in ("Segoe UI", "Noto Sans", "DejaVu Sans") if f in available),
                       tkfont.nametofont("TkDefaultFont").actual("family"))
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        tkfont.nametofont(name).configure(family=FONT_FAMILY, size=-14)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=WHITE, foreground=INK, font=(FONT_FAMILY, -14))
    style.configure("Muted.TLabel", foreground=MUTED, font=(FONT_FAMILY, -13))
    style.configure("Section.TLabel", font=(FONT_FAMILY, -17, "bold"))
    style.configure("Vertical.TScrollbar", background="#C8D6EB", troughcolor=BG, arrowcolor=MUTED,
                    bordercolor=BG, lightcolor=BG, darkcolor=BG, arrowsize=12)
    for field in ("TEntry", "TCombobox"):
        style.configure(field, padding=(9, 7), fieldbackground=WHITE, background=WHITE,
                        bordercolor=LINE, lightcolor=WHITE, darkcolor=WHITE, arrowcolor=MUTED,
                        arrowsize=16, insertcolor=INK)
        style.map(field, fieldbackground=[("disabled", "#F5F7FB"), ("readonly", WHITE)],
                  foreground=[("disabled", MUTED), ("readonly", INK)],
                  selectbackground=[("readonly", WHITE)], selectforeground=[("readonly", INK)],
                  bordercolor=[("focus", ACCENT), ("active", "#9FB5D6")])
    root.option_add("*TCombobox*Listbox.font", (FONT_FAMILY, -14))
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    # Draw rounded backgrounds with native ttk states and focus traversal.
    def rounded(name, fill, edge, *states, radius=8):
        element = name + ".surface"
        style.element_create(element, "image", surface(root, fill, edge, radius),
                             *((state, surface(root, bg, border, radius)) for state, bg, border in states),
                             border=radius+1, padding=0, sticky="nswe")
        if name.endswith("TFrame"):
            content = [("Frame.padding", {"sticky": "nswe"})]
        else:
            content = [("Button.padding", {"sticky": "nswe", "children": [
                ("Button.label", {"sticky": "nswe"})]})]
        style.layout(name, [(element, {"sticky": "nswe", "children": content})])

    rounded("Card.TFrame", WHITE, "#DBE3EF", radius=13)
    style.configure("Card.TFrame", background=BG)
    rounded("TButton", WHITE, LINE, ("disabled", "#F2F5F9", "#E4EAF2"),
            ("focus", "#F0F6FF", ACCENT), ("active", "#EFF5FF", "#B2C9FF"))
    style.configure("TButton", padding=(13, 8), anchor="center", font=(FONT_FAMILY, -14, "bold"),
                    background=WHITE, width=0)
    style.map("TButton", background=[("disabled", WHITE), ("active", WHITE)],
              foreground=[("disabled", "#8999B2"), ("active", ACCENT)])
    rounded("Primary.TButton", ACCENT, ACCENT, ("disabled", "#99B5F5", "#99B5F5"),
            ("focus", "#1D50C7", "#91C2FF"), ("active", "#194FC8", "#194FC8"))
    style.configure("Primary.TButton", padding=(18, 11), foreground=WHITE)
    style.map("Primary.TButton", foreground=[("disabled", WHITE), ("active", WHITE)])
    style.configure("Preview.Primary.TButton", background="#0B1323")
    style.map("Preview.Primary.TButton", background=[("active", "#0B1323")])
    style.configure("Stop.TButton", foreground="#BD3349", padding=(15, 8), width=8)
    style.map("Stop.TButton", foreground=[("disabled", "#8999B2"), ("active", "#BD3349")])
    rounded("Nav.TButton", NAVY, NAVY, ("focus", "#20375E", "#7FAAFF"),
            ("selected", ACCENT, ACCENT), ("active", "#1F3355", "#1F3355"))
    style.configure("Nav.TButton", background=NAVY, foreground="#CFDBEF", padding=(17, 10))
    style.map("Nav.TButton", background=[("active", NAVY)],
              foreground=[("selected", WHITE), ("active", WHITE)])
    rounded("Source.TRadiobutton", "#F1F5FC", "#F1F5FC", ("focus", "#E4F0FF", ACCENT),
            ("selected", "#E8F0FF", "#96B6FF"), ("active", "#E4EDFC", "#CCDFFF"))
    style.configure("Source.TRadiobutton", anchor="center", padding=(9, 7),
                    font=(FONT_FAMILY, -13, "bold"), foreground=MUTED)
    style.map("Source.TRadiobutton", foreground=[("disabled", MUTED), ("selected", "#164DC5")])
    style.configure("Treeview", background=WHITE, fieldbackground=WHITE, foreground=INK,
                    rowheight=34, borderwidth=0, bordercolor=LINE, lightcolor=LINE, darkcolor=LINE)
    style.configure("Treeview.Heading", background="#EFF4FC", foreground=MUTED,
                    borderwidth=0, padding=(5, 9), font=(FONT_FAMILY, -13, "bold"))
    style.map("Treeview", background=[("selected", "#DDEBFF")], foreground=[("selected", INK)])


def _card(parent, padding=16):
    return ttk.Frame(parent, style="Card.TFrame", padding=padding)


def _text(parent, value, *, size=14, weight="normal", color=INK, bg=WHITE):
    return tk.Label(parent, text=value, bg=bg, fg=color, padx=0, pady=0,
                    font=(FONT_FAMILY, -size, weight), anchor="w")


def _title(parent, name, title):
    label = _text(parent, "  " + title, size=17, weight="bold")
    label.configure(image=icon(parent.winfo_toplevel(), name, ACCENT, 21), compound="left")
    return label


def build(app) -> None:
    root = app.root
    root.configure(bg=BG)
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(1360, screen_w - 48), min(810, screen_h - 112)
    root.minsize(980, 630)
    root.geometry(f"{w}x{h}+{(screen_w-w)//2}+{max(0, (screen_h-h)//2-16)}")
    root.iconphoto(True, icon(root, "car", WHITE, 48, ACCENT))
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    bar = tk.Frame(root, bg=NAVY, padx=22, pady=13)
    bar.grid(row=0, column=0, sticky="ew")
    logo = _text(bar, "  Vehicle Tracking", size=20, weight="bold", color=WHITE, bg=NAVY)
    logo.configure(image=icon(root, "car", WHITE, 38, ACCENT), compound="left")
    logo.pack(side="left", padx=(0, 42))
    app._nav_buttons = {}
    for key, name, label in (("live", "monitor", "Giám sát"), ("history", "history", "Lịch sử"),
                             ("settings", "settings", "Cài đặt")):
        button = ttk.Button(bar, text="  " + label, image=icon(root, name, "#E2ECFF"),
                            compound="left", style="Nav.TButton", cursor="hand2",
                            command=lambda page=key: show_page(app, page))
        button.pack(side="left", padx=3)
        app._nav_buttons[key] = button
    app.status_label = tk.Label(bar, textvariable=app.status, bg=NAVY, fg="#E3EAF8",
                                image=icon(root, "dot", "#50DBAD", 14), compound="left",
                                padx=5, font=(FONT_FAMILY, -14, "bold"))
    app.status_label.pack(side="right")

    stack = tk.Frame(root, bg=BG)
    stack.grid(row=1, column=0, sticky="nsew", padx=20, pady=(18, 0))
    stack.columnconfigure(0, weight=1)
    stack.rowconfigure(0, weight=1)
    app._pages = {}
    for name, builder in (("live", _live_page), ("history", _history_page), ("settings", _settings_page)):
        page = tk.Frame(stack, bg=BG)
        page.grid(row=0, column=0, sticky="nsew")
        page.grid_propagate(False)
        app._pages[name] = page
        builder(app, page)
    tk.Label(root, textvariable=app.message, bg=BG, fg=MUTED, width=1, anchor="w",
             font=(FONT_FAMILY, -13)).grid(row=2, column=0, sticky="ew", padx=22, pady=8)
    show_page(app, "live")


def show_page(app, name: str) -> None:
    for key, page in app._pages.items():
        if key == name:
            page.grid()
        else:
            page.grid_remove()
        app._nav_buttons[key].state(["selected" if key == name else "!selected"])
    for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        app.root.unbind(event)
    if name == "settings":
        canvas = app._settings_canvas
        app.root.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-int(e.delta / 120), "units"))
        app.root.bind("<Button-4>", lambda _e: canvas.yview_scroll(-1, "units"))
        app.root.bind("<Button-5>", lambda _e: canvas.yview_scroll(1, "units"))


def _live_page(app, page) -> None:
    page.columnconfigure(0, weight=1)
    page.rowconfigure(0, weight=1)
    preview = _card(page, (16, 12, 16, 16))
    preview.grid(row=0, column=0, sticky="nsew")
    preview.columnconfigure(0, weight=1)
    preview.rowconfigure(1, weight=1)
    top = ttk.Frame(preview)
    top.grid(row=0, column=0, sticky="ew", pady=(0, 12))
    _title(top, "camera", "Xem trước").pack(side="left")
    app.details_button = ttk.Button(top, text="  Chi tiết", image=icon(app.root, "chart", ACCENT),
                                    compound="left", cursor="hand2", command=app._toggle_inference_details)
    app.details_button.pack(side="right", padx=(16, 0))
    ttk.Label(top, textvariable=app.counts, style="Muted.TLabel").pack(side="right")
    app.preview_label = Preview(preview, FONT_FAMILY, app._browse)
    app.preview_label.grid(row=1, column=0, sticky="nsew")
    _timing_details(app)

    metrics = tk.Frame(page, bg=BG)
    metrics.grid(row=1, column=0, sticky="ew", pady=(14, 0))
    for col, (name, title, value, color, tint) in enumerate((
        ("gauge", "Tốc độ xử lý", app.fps_value, "#2662E8", "#E7F0FF"),
        ("bolt", "Suy luận / khung", app.inference_frame_value, "#7949D9", "#F0EBFF"),
        ("clock", "Tổng suy luận", app.inference_total_value, "#008E7A", "#DDF7F1"),
    )):
        metrics.columnconfigure(col, weight=1, uniform="metric")
        tile = _card(metrics, (15, 12))
        tile.grid(row=0, column=col, sticky="ew", padx=(0, 12) if col < 2 else 0)
        ttk.Label(tile, image=icon(app.root, name, color, 42, tint)).grid(row=0, column=0, rowspan=2, padx=(0, 12))
        _text(tile, title, color=MUTED, size=13).grid(row=0, column=1, sticky="w")
        ttk.Label(tile, textvariable=value, font=(FONT_FAMILY, -21, "bold")).grid(row=1, column=1, sticky="w")

    controls = _card(page, (20, 17))
    controls.grid(row=0, column=1, rowspan=2, sticky="nsew", padx=(16, 0))
    controls.columnconfigure(0, minsize=296, weight=1)
    _session_controls(app, controls)


def _timing_details(app):
    details = tk.Frame(app.preview_label, bg=WHITE, padx=13, pady=10,
                       highlightbackground=LINE, highlightthickness=1)
    app.inference_details_panel = details
    for col, title in enumerate(("Công đoạn", "Khung cuối", "TB / lượt", "Số lượt")):
        _text(details, title, size=13, weight="bold", color=MUTED).grid(
            row=0, column=col, sticky="w", padx=(0, 16) if col < 3 else 0, pady=(0, 5))
    stages = (("vehicle_detection", "Phát hiện xe"), ("tracking", "Theo dõi"),
              ("plate_detection", "Tìm biển số"), ("ocr", "Đọc biển số"),
              ("speed", "Đo tốc độ"), ("other", "Khác"))
    for row, (name, title) in enumerate(stages, start=1):
        _text(details, title, size=13).grid(row=row, column=0, sticky="w", pady=2)
        for col, field in enumerate(("last", "average", "calls"), start=1):
            ttk.Label(details, textvariable=app.stage_values[name][field],
                      font=(FONT_FAMILY, -13)).grid(row=row, column=col, sticky="w", pady=2)


def _session_controls(app, panel):
    _title(panel, "settings", "Thiết lập phiên").grid(row=0, column=0, sticky="w")
    # Let the whitespace absorb changes in window height, keeping actions visible.
    for row in (1, 5, 7, 9, 10, 12):
        panel.rowconfigure(row, weight=1)
    _text(panel, "Nguồn video", weight="bold").grid(row=1, column=0, sticky="sw", pady=(12, 6))
    sources = ttk.Frame(panel)
    sources.grid(row=2, column=0, sticky="ew")
    app.source_buttons = []
    for col, (kind, title) in enumerate((("video", "Video"), ("rtsp", "RTSP"), ("usb", "USB"))):
        sources.columnconfigure(col, weight=1, uniform="source")
        button = ttk.Radiobutton(sources, variable=app.kind, value=kind, text=title,
                                 style="Source.TRadiobutton", command=app._source_mode, cursor="hand2")
        button.grid(row=0, column=col, sticky="ew", padx=(0, 5) if col < 2 else 0)
        app.source_buttons.append(button)
    source = ttk.Frame(panel)
    source.grid(row=3, column=0, sticky="ew", pady=(8, 0))
    source.columnconfigure(0, weight=1)
    app.uri_entry = ttk.Entry(source, textvariable=app.uri, width=12)
    app.uri_entry.grid(row=0, column=0, sticky="ew")
    app.browse_button = ttk.Button(source, image=icon(app.root, "folder", ACCENT),
                                   compound="left", text="  Chọn tệp", cursor="hand2", command=app._browse)
    app.browse_button.grid(row=0, column=1, sticky="ew", padx=(7, 0))
    app.source_hint = ttk.Label(panel, style="Muted.TLabel")
    app.source_hint.grid(row=4, column=0, sticky="w", pady=(4, 0))
    app.model_selectors = []
    _model_selector(app, panel, 5, "vehicle_model", "Phát hiện xe  ·  Detector", CCTV_MODELS)
    _model_selector(app, panel, 7, "tracker", "Theo dõi xe  ·  Tracker", CCTV_TRACKERS)
    tk.Frame(panel, height=1, bg=LINE).grid(row=9, column=0, sticky="sew", pady=(12, 0))
    plate = ttk.Frame(panel)
    plate.grid(row=10, column=0, sticky="sew", pady=(9, 0))
    _text(plate, "Đọc biển số (OCR)", weight="bold").pack(side="left")
    app.ocr_toggle = _ocr_switch(app, plate)
    app.ocr_toggle.pack(side="right")
    speed = ttk.Frame(panel)
    speed.grid(row=11, column=0, sticky="ew", pady=(10, 0))
    app.calibrate_button = ttk.Button(speed, text="Hiệu chỉnh tốc độ", command=app._calibrate_speed,
                                      cursor="hand2", padding=(9, 6))
    app.calibrate_button.pack(side="right")
    ttk.Label(speed, textvariable=app.speed_status, style="Muted.TLabel").pack(side="left")

    actions = ttk.Frame(panel)
    actions.grid(row=12, column=0, sticky="sew", pady=(14, 0))
    actions.columnconfigure(0, weight=1)
    app.start_button = ttk.Button(actions, text="  Bắt đầu", style="Primary.TButton",
                                  image=icon(app.root, "play", WHITE, 15), compound="left",
                                  cursor="hand2", command=app._start)
    app.start_button.grid(row=0, column=0, sticky="ew")
    app.stop_button = ttk.Button(actions, text="Dừng", style="Stop.TButton", compound="left",
                                 cursor="hand2", command=app._stop, state="disabled")
    app.stop_button.grid(row=0, column=1, sticky="nsew", padx=(9, 0))


def _ocr_switch(app, parent):
    interval = app.vars["plate_interval"]
    last_enabled = 5
    enabled = tk.BooleanVar(master=parent)
    switch = tk.Checkbutton(parent, variable=enabled, indicatoron=False, image=toggle(app.root, False),
                            selectimage=toggle(app.root, True), bg=WHITE, activebackground=WHITE,
                            selectcolor=WHITE, borderwidth=0, cursor="hand2", highlightbackground=WHITE,
                            highlightcolor=ACCENT, command=lambda: interval.set(str(last_enabled if enabled.get() else 0)))

    def sync(*_):
        nonlocal last_enabled
        try:
            value = int(interval.get())
        except ValueError:  # The advanced field can be temporarily empty while editing.
            value = 0
        if value > 0:
            last_enabled = value
        enabled.set(value > 0)

    interval.trace_add("write", sync)
    sync()
    return switch


def _model_selector(app, parent, row, key, label, options):
    """Both pages edit the same settings. Keep optional model IDs visible when selected."""
    value = app.vars[key]
    _text(parent, label, weight="bold").grid(row=row, column=0, sticky="sw", pady=(10, 5))
    selector = ttk.Combobox(parent, values=list(options.values()), width=20, state="readonly")
    selector.grid(row=row+1, column=0, sticky="ew")
    selector.bind("<<ComboboxSelected>>", lambda _: value.set(list(options)[selector.current()]))

    def refresh(*_):
        selector.set(options.get(value.get(), value.get()))

    value.trace_add("write", refresh)
    refresh()
    app.model_selectors.append(selector)


def _history_page(app, page) -> None:
    page.columnconfigure(0, weight=1)
    page.rowconfigure(0, weight=1)
    panel = _card(page, 18)
    panel.grid(row=0, column=0, sticky="nsew")
    panel.columnconfigure(0, weight=1)
    panel.rowconfigure(2, weight=3)
    panel.rowconfigure(3, weight=2)
    top = ttk.Frame(panel)
    top.grid(row=0, column=0, sticky="ew", pady=(0, 12))
    _title(top, "history", "Lịch sử theo dõi").pack(side="left")
    ttk.Button(top, text="Xuất Excel", style="Primary.TButton", command=app._export).pack(side="right")
    ttk.Button(top, text="Bản đồ nhiệt", command=app._show_heatmap).pack(side="right", padx=(0, 10))
    ttk.Button(top, text="Đọc lại biển số", command=app._retry_ocr).pack(side="right", padx=(0, 10))

    filters = ttk.Frame(panel)
    filters.grid(row=1, column=0, sticky="ew", pady=(0, 14))
    filters.columnconfigure(0, weight=2)
    filters.columnconfigure(1, weight=1)
    _text(filters, "Phiên theo dõi", weight="bold").grid(row=0, column=0, sticky="w", pady=(0, 5))
    _text(filters, "Tìm biển số", weight="bold").grid(row=0, column=1, sticky="w", pady=(0, 5))
    ttk.Checkbutton(filters, text="Chỉ xe quá tốc độ", variable=app.speeding_only,
                    command=app._refresh_tracks).grid(row=1, column=2, sticky="e", padx=(12, 0))
    app.session_box = ttk.Combobox(filters, textvariable=app.session, state="readonly", width=40)
    app.session_box.grid(row=1, column=0, sticky="ew", padx=(0, 12))
    app.session_box.bind("<<ComboboxSelected>>", app._session_changed)
    ttk.Entry(filters, textvariable=app.search).grid(row=1, column=1, sticky="ew")
    app.search.trace_add("write", lambda *_: app._refresh_tracks())

    results = ttk.Frame(panel)
    results.grid(row=2, column=0, sticky="nsew")
    columns = ("track", "plate", "class", "speed", "time", "points")
    app.table = ttk.Treeview(results, columns=columns, show="headings", height=3)
    for key, title, width in (("track", "ID xe", 85), ("plate", "Biển số", 150),
                              ("class", "Loại xe", 120), ("speed", "Tốc độ tối đa", 130),
                              ("time", "Thời gian", 150), ("points", "Số điểm", 94)):
        app.table.heading(key, text=title)
        app.table.column(key, width=width, stretch=key in ("plate", "time"), anchor="center")
    app.table.tag_configure("speeding", foreground="#B42318")
    scroll = ttk.Scrollbar(results, orient="vertical", command=app.table.yview)
    app.table.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    app.table.pack(fill="both", expand=True)
    app.table.bind("<<TreeviewSelect>>", lambda _e: app._select_track())
    app.empty_history = ttk.Label(app.table, style="Muted.TLabel")

    details = ttk.Frame(panel)
    details.grid(row=3, column=0, sticky="nsew", pady=(16, 0))
    details.rowconfigure(1, weight=1)
    for col, title in enumerate(("Quỹ đạo di chuyển", "Ảnh xe", "Ảnh biển số", "Ảnh quá tốc độ")):
        details.columnconfigure(col, weight=(3, 2, 2, 3)[col], uniform="evidence")
        _text(details, title, weight="bold").grid(row=0, column=col, sticky="w", pady=(0, 8))
    app.path_canvas = tk.Canvas(details, height=90, width=1, bg=PALE, highlightbackground=LINE, highlightthickness=1)
    app.path_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
    app.path_canvas.bind("<Configure>", lambda _e: app._draw_trajectory())
    app.trajectory_info = tk.StringVar(value="")
    ttk.Label(details, textvariable=app.trajectory_info, style="Muted.TLabel", width=1).grid(
        row=2, column=0, sticky="ew", pady=(6, 0))
    for col, kind in enumerate(("vehicle", "plate", "speeding"), start=1):
        holder = tk.Frame(details, bg=PALE, highlightbackground=LINE, highlightthickness=1)
        holder.grid(row=1, column=col, sticky="nsew", padx=(0, 12) if col < 3 else 0)
        holder.pack_propagate(False)
        label = tk.Label(holder, bg=PALE, fg=MUTED, font=(FONT_FAMILY, -13))
        label.pack(fill="both", expand=True)
        label.bind("<Configure>", lambda _event, image_kind=kind: app._render_evidence(image_kind))
        if kind == "plate":
            label.configure(cursor="hand2")
            label.bind("<Button-1>", lambda _event: app._show_plate_preprocessing())
        if kind == "speeding":
            label.configure(cursor="hand2")
            label.bind("<Button-1>", lambda _event: app._show_speeding_snapshot())
        setattr(app, f"{kind}_evidence_label", label)
        info = tk.StringVar(value="")
        setattr(app, f"{kind}_evidence_info", info)
        ttk.Label(details, textvariable=info, style="Muted.TLabel", width=1).grid(
            row=2, column=col, sticky="ew", pady=(6, 0))
    app._clear_evidence()


def _settings_page(app, page) -> None:
    page.columnconfigure(0, weight=1)
    page.rowconfigure(0, weight=1)
    canvas = tk.Canvas(page, bg=BG, highlightthickness=0)
    app._settings_canvas = canvas
    canvas.grid(row=0, column=0, sticky="nsew")
    bar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
    bar.grid(row=0, column=1, sticky="ns", padx=(7, 0))
    canvas.configure(yscrollcommand=bar.set)
    inside = tk.Frame(canvas, bg=BG)
    window = canvas.create_window((0, 0), window=inside, anchor="nw")
    inside.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
    inside.columnconfigure(0, weight=1, uniform="settings")
    inside.columnconfigure(1, weight=1, uniform="settings")
    registry = ModelRegistry.from_json(CATALOG)
    choices = {
        "vehicle_backend": vehicle_backends(),
        "vehicle_model": [m.model_id for m in registry._models.values() if m.task == "object_detection"
                          and (registry.base_dir / m.weights).is_file()],
        "plate_backend": plate_backends(),
        "plate_model": [m.model_id for m in registry._models.values() if m.task == "license_plate_detection"
                        and (registry.base_dir / m.weights).is_file()],
        "tracker_backend": tracker_backends(),
        "tracker": sorted(available_trackers(), key=lambda name: name not in CCTV_TRACKERS),
        "device": ("auto", "cpu", "cuda"),
        "ocr_backend": ocr_backends(),
        "ocr_preprocess_mode": available_preprocessors(),
        "plate_format": available_formats(),
    }
    columns = []
    for column in range(2):
        column_frame = tk.Frame(inside, bg=BG)
        column_frame.grid(row=0, column=column, sticky="new", padx=(0, 12) if column == 0 else 0)
        columns.append(column_frame)
    for group, title, fields, column in SETTINGS_GROUPS:
        card = _card(columns[column], 18)
        card.pack(fill="x", pady=(0, 14))
        card.columnconfigure(0, weight=1)
        header = ttk.Frame(card)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        header.columnconfigure(0, weight=1)
        _text(header, title, size=16, weight="bold").grid(row=0, column=0, sticky="w")
        actions = ttk.Frame(header)
        actions.grid(row=0, column=1, sticky="e")
        ttk.Button(actions, text="Lưu", padding=(14, 7), style="Primary.TButton",
                   command=lambda key=group: app._save_group(key)).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Mặc định", padding=(10, 7),
                   command=lambda key=group: app._reset_group(key)).pack(side="left")
        for index, (key, label) in enumerate(fields, 1):
            _text(card, label, size=13, color=MUTED).grid(row=2*index-1, column=0, sticky="w", pady=(10, 5))
            if key in choices:
                state = "normal" if key in ("vehicle_model", "plate_model", "tracker") else "readonly"
                entry = ttk.Combobox(card, textvariable=app.vars[key], values=choices[key], state=state)
            else:
                entry = ttk.Entry(card, textvariable=app.vars[key])
            entry.grid(row=2*index, column=0, sticky="ew")
