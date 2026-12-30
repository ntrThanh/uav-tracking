"""Vehicles per direction, type and time of one stored session. The counting runs in Rust."""
from __future__ import annotations

import math
from dataclasses import dataclass

from tracking_app.common.native import native
from tracking_app.config import TUNING
from tracking_app.config.tuning import ReportTuning
from tracking_app.counting import CountLine
from tracking_app.storage import SessionStore

Cell = tuple[int, int, int]  # vehicles, direction 1, direction 2


@dataclass(frozen=True)
class FlowSummary:
    line: CountLine | None
    bin_s: float
    totals: list[tuple[str, int, int, int]]  # class, vehicles, direction 1, direction 2
    bins: list[tuple[float, Cell]]  # start in seconds since the session start, all classes together

    @property
    def total(self) -> Cell:
        return tuple(sum(row[i] for row in self.totals) for i in (1, 2, 3))


def start_time(store: SessionStore, session_id: str) -> float:
    """Video times start at 0; camera times are wall clock, so they are shown from the first detection."""
    if store.session(session_id)["source_kind"] == "video":
        return 0.0
    span = store.time_range(session_id)
    return span[0] if span else 0.0


def line_pixels(store: SessionStore, session_id: str) -> tuple[float, float, float, float] | None:
    line = store.count_line(session_id)
    return line.pixels(*store.background(session_id)[1]) if line else None


def summarize_flow(store: SessionStore, session_id: str, tuning: ReportTuning = TUNING.report) -> FlowSummary:
    origin, span = start_time(store, session_id), store.time_range(session_id)
    duration = max(0.0, span[1] - origin) if span else 0.0
    bin_s = next((step for step in tuning.flow_steps_s if duration / step < tuning.flow_max_bins),
                 math.ceil(duration / tuning.flow_max_bins))
    reader = native().Flow(store.session_classes(session_id), line_pixels(store, session_id), origin, float(bin_s))
    for rows in store.rows(session_id):
        reader.push(rows)
    totals, bins, _crossings = reader.finish()
    cells = [(start, tuple(sum(cell[i] for cell in classes) for i in range(3))) for start, classes in bins]
    return FlowSummary(store.count_line(session_id), bin_s, totals, cells)
