"""Typed view of ``defaults/tuning.json``: technical values that are not shown in the app."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import get_type_hints

from tracking_app.common.files import read_json

from . import paths


@dataclass(frozen=True)
class SessionTuning:
    point_batch: int  # Rows buffered before one database transaction.
    evidence_gain: float  # A new snapshot must be this much better than the saved one.
    evidence_queue: int  # Images waiting to be written; beyond that the session waits for the disk.
    preview_quality: int
    preview_trail_points: int
    fps_window: int  # Frames behind the shown processing speed.
    recording_qp: int
    recording_min_free_bytes: int
    disk_check_frames: int
    max_usb_index: int


@dataclass(frozen=True)
class TrackingTuning:
    default_frame_rate: int


@dataclass(frozen=True)
class SpeedTuning:
    min_span_s: float
    min_samples: int
    max_kmh: float  # Anything faster is a tracking error.
    forget_after_s: float
    window: int
    # Measurement a track needs inside the zone before it can be flagged as speeding.
    flag_min_span_s: float
    flag_min_samples: int


@dataclass(frozen=True)
class OcrTuning:
    min_plate_length: int
    max_plate_length: int
    max_text_lines: int
    invalid_format_penalty: float
    max_upscaled_side: int
    clahe_grid: int
    consensus_window: int
    consensus_min_switch_reads: int
    consensus_switch_margin: float


@dataclass(frozen=True)
class StorageTuning:
    busy_timeout_s: float
    session_limit: int
    row_chunk: int
    image_quality: int


@dataclass(frozen=True)
class ReportTuning:
    flow_steps_s: tuple[int, ...]
    flow_max_bins: int
    video_trail_points: int
    fallback_fps: float
    min_fps: float
    max_fps: float
    progress_frames: int
    image_quality: int


@dataclass(frozen=True)
class HeatmapTuning:
    cell_px: int
    slow_speed: float
    opacity: float
    area_px: int  # Occupancy and slow maps are reported per area_px x area_px pixels.
    edge_fraction: float  # A box ending this close to the bottom edge is cut off: contact point unknown.
    max_gap_s: float  # A longer gap between two points of a track is a lost track, not presence.
    zone_columns: int
    zone_rows: int


@dataclass(frozen=True)
class RemoteTuning:
    host: str
    port: int
    device: str
    timeout_s: float
    start_timeout_s: float  # Loading the models takes longer than one frame.
    idle_timeout_s: float
    max_message_bytes: int
    min_token_length: int
    vehicle_quality: int  # Lower quality changes which faint vehicles are found.
    plate_quality: int


@dataclass(frozen=True)
class UpdateTuning:
    releases_url: str
    tag_prefix: str
    packages: dict[str, str]  # sys.platform -> file name in the release.
    check_on_start: bool
    timeout_s: float
    chunk_bytes: int
    space_factor: float  # Free space needed, as a multiple of the download: archive, unpacked copy, new files.
    close_timeout_s: float
    retry_s: float
    retry_pause_s: float


@dataclass(frozen=True)
class UiTuning:
    default_language: str
    scenes: dict[str, str]  # Scene -> vehicle model.
    strides: dict[str, int]
    poll_ms: int
    live_refresh_ticks: int
    live_flow_ticks: int
    close_timeout_s: float
    class_lines: int


@dataclass(frozen=True)
class Tuning:
    session: SessionTuning
    tracking: TrackingTuning
    speed: SpeedTuning
    ocr: OcrTuning
    storage: StorageTuning
    report: ReportTuning
    heatmap: HeatmapTuning
    remote: RemoteTuning
    updates: UpdateTuning
    ui: UiTuning


def _section(cls: type, data: dict):
    return cls(**{key: tuple(value) if isinstance(value, list) else value for key, value in data.items()})


def load_tuning() -> Tuning:
    data, sections = read_json(paths.DEFAULTS / "tuning.json"), get_type_hints(Tuning)
    return Tuning(**{field.name: _section(sections[field.name], data[field.name]) for field in fields(Tuning)})


TUNING = load_tuning()
APP_VERSION: str = read_json(paths.DEFAULTS / "version.json")["version"]  # Equal to the release tag.
