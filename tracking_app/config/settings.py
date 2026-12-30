"""Validated, editable runtime settings.

Default values and limits are data (``defaults/settings.json`` and ``defaults/limits.json``). Rules that need to know
about models, trackers or plate readers belong to those modules, which pass them in as ``SettingsRules``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from typing import Any

from tracking_app.common.files import read_json

from . import paths

Values = dict[str, Any]


def _load_defaults() -> Values:
    values = read_json(paths.DEFAULTS / "settings.json")
    for key in ("ocr_model_dir", "ocr_detection_dir"):  # The file names folders bundled with the app.
        values[key] = str(paths.OCR_MODELS / values[key])
    return values


_DEFAULTS = _load_defaults()
_LIMITS: dict[str, dict] = read_json(paths.DEFAULTS / "limits.json")


@dataclass(frozen=True)
class Settings:
    vehicle_backend: str = _DEFAULTS["vehicle_backend"]
    vehicle_model: str = _DEFAULTS["vehicle_model"]
    vehicle_classes: str = _DEFAULTS["vehicle_classes"]
    plate_backend: str = _DEFAULTS["plate_backend"]
    plate_model: str = _DEFAULTS["plate_model"]
    tracker_backend: str = _DEFAULTS["tracker_backend"]
    tracker: str = _DEFAULTS["tracker"]
    device: str = _DEFAULTS["device"]
    # Low on purpose: ByteTrack-style trackers recover occluded vehicles from boxes between
    # their low threshold and track_threshold. New tracks still need track_threshold.
    confidence: float = _DEFAULTS["confidence"]
    plate_confidence: float = _DEFAULTS["plate_confidence"]
    iou: float = _DEFAULTS["iou"]
    plate_iou: float = _DEFAULTS["plate_iou"]
    track_threshold: float = _DEFAULTS["track_threshold"]
    # 0 = source FPS divided by stride.
    frame_rate: int = _DEFAULTS["frame_rate"]
    stride: int = _DEFAULTS["stride"]
    plate_interval: int = _DEFAULTS["plate_interval"]
    plate_max_per_frame: int = _DEFAULTS["plate_max_per_frame"]
    plate_min_vehicle_size: int = _DEFAULTS["plate_min_vehicle_size"]
    plate_settle_reads: int = _DEFAULTS["plate_settle_reads"]
    plate_margin: float = _DEFAULTS["plate_margin"]
    plate_format: str = _DEFAULTS["plate_format"]
    ocr_backend: str = _DEFAULTS["ocr_backend"]
    ocr_model_name: str = _DEFAULTS["ocr_model_name"]
    ocr_detection_model_name: str = _DEFAULTS["ocr_detection_model_name"]
    ocr_model_dir: str = _DEFAULTS["ocr_model_dir"]
    ocr_detection_dir: str = _DEFAULTS["ocr_detection_dir"]
    ocr_confidence: float = _DEFAULTS["ocr_confidence"]
    ocr_upscale: float = _DEFAULTS["ocr_upscale"]
    ocr_preprocess_mode: str = _DEFAULTS["ocr_preprocess_mode"]
    ocr_clahe_clip: float = _DEFAULTS["ocr_clahe_clip"]
    ocr_sharpen: float = _DEFAULTS["ocr_sharpen"]
    ocr_text_threshold: float = _DEFAULTS["ocr_text_threshold"]
    ocr_box_threshold: float = _DEFAULTS["ocr_box_threshold"]
    ocr_unclip_ratio: float = _DEFAULTS["ocr_unclip_ratio"]
    preview_width: int = _DEFAULTS["preview_width"]
    # Empty = speed estimation off. JSON written by the calibration dialog, see SpeedCalibration.
    speed_calibration: str = _DEFAULTS["speed_calibration"]
    speed_limit_kmh: float = _DEFAULTS["speed_limit_kmh"]
    # Empty = no counting. JSON written by the counting line dialog, see CountLine.
    count_line: str = _DEFAULTS["count_line"]
    # Keep an annotated video of camera sessions; files can be read again instead.
    record_camera: bool = _DEFAULTS["record_camera"]


@dataclass(frozen=True)
class SettingsRules:
    """What one module knows about its own settings. Both functions change the values in place."""

    validate: Callable[[Values], None]  # Raise ValueError, or tidy the value up.
    repair: Callable[[Values], None] = lambda values: None  # Replace saved values that no longer work.


def _coerce(value: Any, default: Any) -> Any:
    """Forms and JSON files give text; the default tells the real type."""
    if isinstance(default, bool):
        return str(value).strip().lower() in ("true", "1")
    if isinstance(default, str):
        return str(value).strip()
    return type(default)(value)


def _check_limit(key: str, value: Any, limit: dict) -> None:
    choices, above, low, high = (limit.get(name) for name in ("choices", "above", "min", "max"))
    if choices is not None and value not in choices:
        raise ValueError(f"Unsupported {key}")
    if above is not None and high is not None and not above < value <= high:
        raise ValueError(f"{key} must be in the range ({above}, {high}]")
    if low is not None and high is not None and not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}")
    if above is not None and not value > above:
        raise ValueError(f"{key} must be greater than {above}")
    if low is not None and not value >= low:
        raise ValueError(f"{key} must be {low} or greater")


def choices(key: str) -> tuple[str, ...]:
    """The allowed values of a setting with a fixed list."""
    return tuple(_LIMITS[key]["choices"])


def parse_settings(raw: Values, rules: Iterable[SettingsRules] = ()) -> Settings:
    """Check user input against the limits, then against the rules of each module."""
    defaults = asdict(Settings())
    if not isinstance(raw, dict) or set(raw) - set(defaults):
        raise ValueError("Settings contain an invalid field")
    values = {key: _coerce(raw.get(key, default), default) for key, default in defaults.items()}
    for key, limit in _LIMITS.items():
        _check_limit(key, values[key], limit)
    for rule in rules:
        rule.validate(values)
    return Settings(**values)
