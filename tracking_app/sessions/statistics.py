"""Figures of the running session, written by its thread and read by the interface."""
from __future__ import annotations

import threading
from collections import Counter, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from time import perf_counter

from tracking_app.config import TUNING
from tracking_app.pipeline import TIMING_STAGES


@dataclass
class _StageFigures:
    last_ms: float = 0.0
    last_calls: int = 0
    total_ms: float = 0.0
    calls: int = 0

    def start_frame(self) -> None:
        self.last_ms, self.last_calls = 0.0, 0

    def add(self, milliseconds: float) -> None:
        self.last_ms += milliseconds
        self.last_calls += 1
        self.total_ms += milliseconds
        self.calls += 1

    def snapshot(self) -> dict:
        return {"last_ms": self.last_ms, "last_calls": self.last_calls, "calls": self.calls,
                "avg_ms": self.total_ms / self.calls if self.calls else 0.0}


class SessionStatistics:
    def __init__(self, total_frames: int = 0, counting: bool = False,
                 fps_window: int = TUNING.session.fps_window) -> None:
        self._lock = threading.Lock()
        self._total_frames = total_frames  # 0 = unknown, as for cameras.
        self._counting = counting
        self._frames = self._plates = 0
        self._last_frame_id = -1
        self._classes: dict[int, str] = {}
        self._directions = (0, 0)
        self._last_inference_ms = self._inference_ms = 0.0
        self._finished_at: deque[float] = deque(maxlen=fps_window)
        self._stages = {name: _StageFigures() for name in TIMING_STAGES}

    def begin(self, total_frames: int, counting: bool) -> None:
        with self._lock:
            self._total_frames, self._counting = total_frames, counting

    def add_frame(self, frame_id: int, tracks: Iterable, plates: int, directions: Sequence[int],
                  inference_ms: float, timings: Iterable[tuple[str, float]]) -> None:
        with self._lock:
            self._frames += 1
            self._plates = plates
            self._last_frame_id = frame_id
            self._classes.update((track.track_id, track.class_name) for track in tracks)
            self._directions = tuple(directions)
            self._finished_at.append(perf_counter())
            self._last_inference_ms = inference_ms
            self._inference_ms += inference_ms
            self._add_timings(inference_ms, timings)

    def _add_timings(self, inference_ms: float, timings: Iterable[tuple[str, float]]) -> None:
        for stage in self._stages.values():
            stage.start_frame()
        named_ms = 0.0
        for name, milliseconds in timings:
            self._stages.setdefault(name, _StageFigures()).add(milliseconds)
            named_ms += milliseconds
        self._stages["other"].add(max(0.0, inference_ms - named_ms))

    def _fps(self) -> float:
        if len(self._finished_at) < 2:
            return 0.0
        elapsed = self._finished_at[-1] - self._finished_at[0]
        return (len(self._finished_at) - 1) / elapsed if elapsed > 0 else 0.0

    def snapshot(self) -> dict:
        with self._lock:
            progress = min(1.0, (self._last_frame_id + 1) / self._total_frames) if self._total_frames else None
            return {"frames": self._frames, "plates": self._plates, "progress": progress,
                    "vehicles": Counter(self._classes.values()),
                    "directions": self._directions if self._counting else None,
                    "processing_fps": self._fps(),
                    "last_inference_ms": self._last_inference_ms,
                    "avg_inference_ms": self._inference_ms / self._frames if self._frames else 0.0,
                    "inference_total_s": self._inference_ms / 1000,
                    "stage_timings": {name: stage.snapshot() for name, stage in self._stages.items()}}
