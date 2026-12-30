"""The Settings page: a few simple choices, the models, and the advanced cards."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk

from tracking_app import ocr, plate, tracking, vehicle
from tracking_app.config import Settings, choices
from tracking_app.i18n import _

from . import theme
from .context import AppContext
from .fields import ADVANCED_GROUPS, MODEL_KEYS, SIMPLE_KEYS, FieldGroup
from .model_choices import MODEL_CHOICES, ModelChoice
from .settings_form import PROCESSING, SCENE
from .widgets import ScrollableFrame, SegmentColors, Segments, card, text

PRESETS = ((SCENE, "Scene", {"street": "Street camera", "drone": "Drone"}),
           (PROCESSING, "Processing", {"fast": "Fast", "thorough": "Thorough"}))
ROW_GAP = {"padx": (0, 28), "sticky": "w", "column": 0}


def _field_choices() -> dict[str, tuple[str, ...]]:
    """Settings with a fixed list of values."""
    return {"vehicle_backend": vehicle.available_backends(), "plate_backend": plate.available_backends(),
            "tracker_backend": tracking.available_backends(), "device": choices("device"),
            "ocr_preprocess_mode": ocr.available_preprocessors(), "plate_format": ocr.available_formats(),
            "record_camera": ("True", "False")}


class SettingsPage:
    title = "Settings"

    def __init__(self, context: AppContext) -> None:
        self._context = context
        self._form = context.form
        self._advanced = False

    # ---------------------------------------------------------------- widgets
    def build(self, page: tk.Frame) -> None:
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        self._scroll = ScrollableFrame(page)
        self._scroll.grid(row=0, column=0, sticky="nsew")
        inside = self._scroll.inside
        inside.columnconfigure(0, weight=1)
        simple = card(inside, 24)
        simple.grid(row=0, column=0, sticky="ew")
        self._build_simple(simple)
        self._advanced_button = ttk.Button(inside, command=self.toggle_advanced)
        self._advanced_button.grid(row=1, column=0, sticky="w", pady=16)
        self._advanced_frame = tk.Frame(inside, bg=theme.BG)
        self._build_advanced(self._advanced_frame)
        self._place_advanced()

    def on_show(self) -> None:
        self._scroll.bind_wheel(self._context.root)

    def on_hide(self) -> None:
        self._scroll.unbind_wheel(self._context.root)

    def _build_simple(self, simple: ttk.Frame) -> None:
        simple.columnconfigure(1, weight=1)
        self._presets: dict[str, Segments] = {}
        for row, (name, title, options) in enumerate(PRESETS):
            text(simple, _(title), size=12, weight="bold").grid(row=row, pady=10, **ROW_GAP)
            self._presets[name] = Segments(
                simple, {key: _(label) for key, label in options.items()}, self._form.preset(name),
                lambda option, preset=name: self._choose_preset(preset, option), SegmentColors(off=theme.SEGMENT_OFF))
            self._presets[name].grid(row=row, column=1, sticky="w")
        row = len(PRESETS)
        text(simple, _("Speed limit (km/h)"), size=12, weight="bold").grid(row=row, pady=10, **ROW_GAP)
        ttk.Entry(simple, textvariable=self._form.vars["speed_limit_kmh"], width=8).grid(row=row, column=1, sticky="w")
        self._model_boxes: dict[str, ttk.Combobox] = {}
        first_choice_row = row + 1
        for row, choice in enumerate(MODEL_CHOICES, first_choice_row):
            text(simple, _(choice.title), size=12, weight="bold").grid(row=row, pady=6, **ROW_GAP)
            self._model_boxes[choice.name] = self._build_model_row(simple, row, choice)
        actions = tk.Frame(simple, bg=theme.WHITE)
        actions.grid(row=row + 1, column=0, columnspan=2, sticky="w", pady=(14, 0))
        ttk.Button(actions, text=_("Save"), style="Primary.TButton",
                   command=lambda: self.save(SIMPLE_KEYS)).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text=_("Default models"), command=self.reset_models).pack(side="left")
        self._show_models()

    def _build_model_row(self, parent: tk.Misc, row: int, choice: ModelChoice) -> ttk.Combobox:
        line = tk.Frame(parent, bg=theme.WHITE)
        line.grid(row=row, column=1, sticky="w")
        box = ttk.Combobox(line, state="readonly", width=34, font=theme.font())
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda _event: self._choose_model(choice))
        for sequence in theme.MOUSE_WHEEL:  # Scrolling the page must not change a model.
            box.bind(sequence, lambda _event: "break")
        if choice.add:
            ttk.Button(line, text=_("Add model..."), command=lambda: self._add_model(choice)).pack(
                side="left", padx=(8, 0))
        return box

    def _build_advanced(self, parent: tk.Frame) -> None:
        columns = []
        for column in range(2):
            parent.columnconfigure(column, weight=1, uniform="settings")
            frame = tk.Frame(parent, bg=theme.BG)
            frame.grid(row=0, column=column, sticky="new", padx=(0, 12) if column == 0 else 0)
            columns.append(frame)
        fixed = _field_choices()
        for group in ADVANCED_GROUPS:
            self._build_group(columns[group.column], group, fixed)

    def _build_group(self, parent: tk.Frame, group: FieldGroup, fixed: dict[str, tuple[str, ...]]) -> None:
        box = card(parent)
        box.pack(fill="x", pady=(0, 14))
        box.columnconfigure(0, weight=1)
        text(box, _(group.title), size=13, weight="bold").grid(row=0, column=0, sticky="w")
        for index, (key, label) in enumerate(group.fields, 1):
            text(box, _(label), size=10, color=theme.MUTED).grid(row=2 * index - 1, column=0, sticky="w", pady=(10, 4))
            variable = self._form.vars[key]
            entry = (ttk.Combobox(box, textvariable=variable, values=fixed[key], state="readonly") if key in fixed
                     else ttk.Entry(box, textvariable=variable))
            entry.grid(row=2 * index, column=0, sticky="ew")
        actions = tk.Frame(box, bg=theme.WHITE)
        actions.grid(row=2 * len(group.fields) + 1, column=0, sticky="w", pady=(14, 0))
        ttk.Button(actions, text=_("Save"), style="Primary.TButton",
                   command=lambda: self.save(group.keys)).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text=_("Defaults"), command=lambda: self.reset(group.keys)).pack(side="left")

    # ---------------------------------------------------------------- actions
    def toggle_advanced(self) -> None:
        self._advanced = not self._advanced
        self._place_advanced()

    def _place_advanced(self) -> None:
        self._advanced_button.configure(text=_("Hide advanced") if self._advanced else _("Show advanced"))
        if self._advanced:
            self._advanced_frame.grid(row=2, column=0, sticky="ew")
        else:
            self._advanced_frame.grid_remove()

    def save(self, keys: tuple[str, ...]) -> None:
        try:
            self._form.save(keys)
        except Exception as exc:
            self._context.show_error(_("Settings"), exc)
            return
        self._context.say(_("Settings saved"))

    def reset(self, keys: tuple[str, ...]) -> None:
        self._form.reset(keys)
        self._context.say(_("Defaults restored. Press Save to keep them."))

    def reset_models(self) -> None:
        self.reset(MODEL_KEYS)
        self._use({"vehicle_model": Settings.vehicle_model})

    def _choose_preset(self, name: str, option: str) -> None:
        self._form.choose_preset(name, option)
        self._show_models()

    def _choose_model(self, choice: ModelChoice) -> None:
        self._use(choice.options(self._form).get(self._model_boxes[choice.name].get(), {}))

    def _use(self, values: dict[str, str]) -> None:
        self._form.fill(values)
        self._show_models()

    def _show_models(self) -> None:
        """Fill the lists and mark the choices that match the values in the form."""
        for name, buttons in self._presets.items():
            buttons.select(self._form.preset(name))
        for choice in MODEL_CHOICES:
            box = self._model_boxes[choice.name]
            box.configure(values=list(choice.options(self._form)))
            box.set(choice.current(self._form))

    def _add_model(self, choice: ModelChoice) -> None:
        path = filedialog.askopenfilename(parent=self._context.root, title=_("Choose an ONNX model"),
                                          filetypes=[("ONNX", "*.onnx")])
        if not path:
            return
        try:
            with self._context.busy():
                values = choice.add(path)
        except Exception as exc:
            self._context.show_error(_("Add model..."), exc)
            return
        self._use(values)
        self._context.say(_("Model added. Press Save to use it."))
