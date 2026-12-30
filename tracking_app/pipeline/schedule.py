"""Which vehicles get a plate search in a frame."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

from tracking_app.config import Settings
from tracking_app.engine.schema import TrackingResult

from .plates import PlateRead

MAX_REMEMBERED = 2048  # Entries kept before vehicles that left are forgotten.


@dataclass(frozen=True)
class PlateBudget:
    """0 switches a limit off."""

    interval: int = 1
    max_per_frame: int = 0
    min_vehicle_size: int = 0
    settle_reads: int = 0


class PlateSchedule:
    """Plate detection and OCR on a budget.

    A plate pass runs every ``interval`` processed frames. It skips vehicles smaller than ``min_vehicle_size``
    pixels and vehicles whose last ``settle_reads`` reads agreed, then visits at most ``max_per_frame`` vehicles,
    least recently visited first, so every vehicle gets a turn when the scene is crowded.
    """

    def __init__(self, budget: PlateBudget) -> None:
        self.budget = budget
        self._processed = 0
        self._last_visit: dict[int, int] = {}
        self._streak: dict[int, tuple[str, int]] = {}

    @classmethod
    def from_settings(cls, settings: Settings) -> PlateSchedule:
        return cls(PlateBudget(settings.plate_interval, settings.plate_max_per_frame,
                               settings.plate_min_vehicle_size, settings.plate_settle_reads))

    def select(self, tracks: TrackingResult) -> TrackingResult:
        """The vehicles to search in this frame. Call once per processed frame."""
        turn = self._processed % self.budget.interval == 0
        self._processed += 1
        self._forget_departed(tracks)
        selected = [track for track in tracks.tracks if self._needs_search(track)] if turn else []
        limit = self.budget.max_per_frame
        if limit and len(selected) > limit:
            # Least recently visited first; larger vehicles break ties because their plates read better.
            selected.sort(key=lambda t: (self._last_visit.get(t.track_id, -1),
                                         -(t.bbox[2] - t.bbox[0]) * (t.bbox[3] - t.bbox[1])))
            selected = selected[:limit]
        for track in selected:
            self._last_visit[track.track_id] = self._processed
        return replace(tracks, tracks=tuple(selected))

    def remember(self, reads: Iterable[PlateRead]) -> None:
        for read in reads:
            # Only reads that passed the plate format count toward settling: repeated invalid
            # fallback reads must not stop the search for a valid plate.
            if read.text and read.valid:
                previous, count = self._streak.get(read.track_id, ("", 0))
                self._streak[read.track_id] = (read.text, count + 1 if read.text == previous else 1)

    def _needs_search(self, track) -> bool:
        x1, y1, x2, y2 = track.bbox
        if min(x2 - x1, y2 - y1) < self.budget.min_vehicle_size:
            return False
        settle = self.budget.settle_reads
        return not settle or self._streak.get(track.track_id, ("", 0))[1] < settle

    def _forget_departed(self, tracks: TrackingResult) -> None:
        if len(self._last_visit) + len(self._streak) < MAX_REMEMBERED:
            return
        current = {track.track_id for track in tracks.tracks}
        self._last_visit = {k: v for k, v in self._last_visit.items() if k in current}
        self._streak = {k: v for k, v in self._streak.items() if k in current}
