"""The Excel report in the current language, with its images in a folder beside it."""
from __future__ import annotations

from pathlib import Path
from shutil import copy2

from tracking_app.common.files import write_bytes
from tracking_app.common.images import encode_jpeg
from tracking_app.common.native import native_error
from tracking_app.config import TUNING
from tracking_app.i18n import _, class_label
from tracking_app.storage import SessionStore

from .flow import summarize_flow
from .heatmap import MODE_LABELS, MODES, HeatmapOptions, zone_table
from .session_heatmap import build_heatmap
from .xlsx import write_xlsx

Rows = list[list]
IMAGE_KINDS = ("trajectory", "vehicle", "plate", "speeding")  # Also the order of the image columns.


def _speed(value: float | None) -> float | None:
    return round(value, 1) if value is not None else None


class _Workbook:
    def __init__(self, store: SessionStore, session_id: str, target: Path) -> None:
        self.store, self.session_id, self.target = store, session_id, target
        self.images = target.with_name(f"{target.stem}_evidence")
        self.tracks = store.tracks(session_id)
        self.evidence = {item["track_id"]: store.evidence(session_id, item["track_id"]) for item in self.tracks}

    def write(self) -> Path:
        paths = {track_id: self._copy_images(records) for track_id, records in self.evidence.items()}
        return write_xlsx(self.target, [
            (_("Vehicles"), self._vehicles(paths)), (_("Speeding"), self._speeding(paths)),
            (_("Trajectory"), self._trajectories()), (_("Heatmap"), self._heatmaps()), (_("Flow"), self._flow())])

    def _relative(self, path: Path) -> str:
        return str(path.relative_to(self.target.parent))

    def _copy_images(self, records: dict[str, dict]) -> dict[str, str | None]:
        copied: dict[str, str | None] = dict.fromkeys(IMAGE_KINDS)
        for kind in IMAGE_KINDS:
            source = records.get(kind, {}).get("path")
            if source and source.is_file():
                self.images.mkdir(parents=True, exist_ok=True)
                copied[kind] = self._relative(copy2(source, self.images / source.name))
        return copied

    def _vehicles(self, paths: dict[int, dict]) -> Rows:
        rows: Rows = [[_("Track ID"), _("License plate"), _("OCR confidence"), _("Vehicle type"), _("Start (s)"),
                       _("End (s)"), _("Points"), _("Speed (km/h)"), _("Max speed (km/h)"), _("Speeding"),
                       _("Trajectory image"), _("Vehicle image"), _("Plate image"), _("Speeding image")]]
        return rows + [[item["track_id"], item["plate"], item["plate_confidence"], class_label(item["class_name"]),
                        item["first_time"], item["last_time"], item["points"], _speed(item["speed_kmh"]),
                        _speed(item["max_speed_kmh"]), _("Yes") if item["speeding"] else None,
                        *paths[item["track_id"]].values()] for item in self.tracks]

    def _speeding(self, paths: dict[int, dict]) -> Rows:
        rows: Rows = [[_("Track ID"), _("License plate"), _("Vehicle type"), _("Max speed (km/h)"), _("Limit (km/h)"),
                       _("Frame"), _("Time (s)"), _("Speeding image"), _("Plate image")]]
        for item in self.tracks:
            if item["speeding"]:
                track_id = item["track_id"]
                record = self.evidence[track_id].get("speeding", {})
                rows.append([track_id, item["plate"], class_label(item["class_name"]), _speed(item["max_speed_kmh"]),
                             item["limit_kmh"], record.get("frame_id"), record.get("video_time"),
                             paths[track_id]["speeding"], paths[track_id]["plate"]])
        return rows

    def _trajectories(self) -> Rows:
        columns = ("x", "y", "x1", "y1", "x2", "y2")
        rows: Rows = [[_("Track ID"), _("License plate"), _("Frame"), _("Time (s)"),
                       *(name.upper() for name in columns), _("Vehicle type"), _("Confidence")]]
        for item in self.tracks:
            for point in self.store.points(self.session_id, item["track_id"]):
                rows.append([item["track_id"], item["plate"], point["frame_id"], point["video_time"],
                             *(point[name] for name in columns), class_label(point["class_name"]),
                             point["confidence"]])
        return rows

    def _heatmaps(self) -> Rows:
        """One image per analysis mode next to the workbook, and each map summed over a coarse
        grid of the frame so zones can be compared or charted in the spreadsheet."""
        if not self.tracks:
            return [[_("No trajectory points")]]
        rows: Rows = [[_("Mode"), _("Unit"), _("Tracks"), _("Points"), _("Total"), _("Peak X"), _("Peak Y"),
                       _("Image")]]
        tables: Rows = []
        for mode in MODES:
            result, image = build_heatmap(self.store, self.session_id, HeatmapOptions(mode=mode))
            path = write_bytes(self.images / f"heatmap_{mode}.jpg", encode_jpeg(image, TUNING.report.image_quality))
            stats = result.stats
            rows.append([_(MODE_LABELS[mode]), _(stats["unit"]), stats["tracks"], stats["points"],
                         round(stats["total"], 1) if "total" in stats else None,
                         *stats.get("peak_xy", (None, None)), self._relative(path)])
            unit = _("max vehicles in zone") if mode == "flow" else _("vehicle-seconds in zone")
            tables += [[], [f"{_(MODE_LABELS[mode])}: {unit}"], *zone_table(result)]
        return rows + tables

    def _flow(self) -> Rows:
        if native_error():
            return [[native_error()]]
        summary = summarize_flow(self.store, self.session_id)
        columns = 3 if summary.line else 1  # Without a line there are no directions.
        names = [_("Vehicles"), _("Direction 1"), _("Direction 2")][:columns]
        return [[_("Vehicle type"), *names],
                *([class_label(name), *cell[:columns]] for name, *cell in summary.totals),
                [_("Total"), *summary.total[:columns]], [], [_("Time (s)"), *names],
                *([start, *cell[:columns]] for start, cell in summary.bins)]


def export_workbook(store: SessionStore, session_id: str, target: Path) -> Path:
    return _Workbook(store, session_id, target).write()
