"""Which settings appear on the Settings page, in which card, and under which name."""
from __future__ import annotations

from dataclasses import dataclass

Fields = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class FieldGroup:
    name: str
    title: str
    column: int
    fields: Fields

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(key for key, _label in self.fields)


ADVANCED_GROUPS = (
    FieldGroup("detection", "Detection", 0, (
        ("vehicle_backend", "Vehicle backend"),
        ("vehicle_classes", "Vehicle classes"),
        ("confidence", "Vehicle confidence"),
        ("iou", "Vehicle overlap (IoU)"),
        ("plate_backend", "Plate backend"),
        ("plate_confidence", "Plate confidence"),
        ("plate_iou", "Plate overlap (IoU)"),
        ("plate_interval", "Look for plates every N frames"),
        ("plate_max_per_frame", "Vehicles per plate search"),
        ("plate_min_vehicle_size", "Smallest vehicle for plates (px)"),
        ("plate_settle_reads", "Stop after N equal reads (0 = never)"),
        ("device", "Device"))),
    FieldGroup("ocr", "License plate OCR", 0, (
        ("ocr_confidence", "OCR confidence"),
        ("plate_format", "Plate format"))),
    FieldGroup("tracking", "Tracking", 1, (
        ("tracker_backend", "Tracking backend"),
        ("track_threshold", "New track threshold"),
        ("frame_rate", "Frame rate (0 = automatic)"),
        ("stride", "Process every Nth frame"))),
    FieldGroup("preprocess", "Plate image", 1, (
        ("plate_margin", "Margin (0-0.5)"),
        ("ocr_upscale", "Enlarge (1-4)"),
        ("ocr_preprocess_mode", "Contrast"),
        ("ocr_clahe_clip", "Contrast limit"),
        ("ocr_sharpen", "Sharpen (0-2)"))),
    FieldGroup("text_detection", "Text detection", 1, (
        ("ocr_text_threshold", "Text pixel threshold"),
        ("ocr_box_threshold", "Text box threshold"),
        ("ocr_unclip_ratio", "Text box expansion"))),
    FieldGroup("speed", "Speed measurement", 1, (
        ("speed_limit_kmh", "Speed limit (km/h)"),
        ("speed_calibration", "Speed zone"))),
    FieldGroup("counting", "Counting line", 1, (("count_line", "Counting line"),)),
    FieldGroup("display", "Display", 1, (
        ("preview_width", "Preview width"),
        ("record_camera", "Record camera (True/False)"))),
)
# Chosen by name in the main card, see model_choices.py.
MODEL_KEYS = ("vehicle_model", "plate_model", "tracker", "ocr_backend", "ocr_model_name", "ocr_model_dir",
              "ocr_detection_model_name", "ocr_detection_dir")
SIMPLE_KEYS = (*MODEL_KEYS, "vehicle_classes", "stride", "speed_limit_kmh")
