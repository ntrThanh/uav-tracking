"""Snapshots of vehicles and plates: which ones are worth keeping, and writing them in the background."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from tracking_app.config import TUNING


class BackgroundWriter:
    """Encode and write images off the inference thread, in submission order.

    At most ``max_pending`` jobs wait at once; beyond that the caller blocks, so held frames
    cannot pile up when the disk is slower than inference.
    """

    def __init__(self, max_pending: int = TUNING.session.evidence_queue) -> None:
        self._max_pending = max_pending
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence")
        self._pending: deque[Future] = deque()
        self._closed = False

    def submit(self, function: Callable, *args) -> None:
        while self._pending and (self._pending[0].done() or len(self._pending) >= self._max_pending):
            self._pending.popleft().result()  # Re-raises a failed write in the session thread.
        self._pending.append(self._executor.submit(function, *args))

    def close(self, raise_errors: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        errors = [f.exception() for f in self._pending if f.exception() is not None]
        self._pending.clear()
        if errors and raise_errors:
            raise errors[0]


class BestShots:
    """Remembers the quality of the snapshot saved per track, so only clearly better ones replace it."""

    def __init__(self, gain: float = TUNING.session.evidence_gain) -> None:
        self._gain = gain
        self._quality: dict[int, float] = {}

    def is_better(self, track_id: int, quality: float) -> bool:
        return track_id not in self._quality or quality > self._quality[track_id] * self._gain

    def keep(self, track_id: int, quality: float) -> None:
        self._quality[track_id] = quality

    def forget(self, track_id: int) -> None:
        self._quality.pop(track_id, None)
