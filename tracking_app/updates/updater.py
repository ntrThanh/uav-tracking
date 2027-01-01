"""Check and download in the background; the window reads ``state``."""
from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace

from tracking_app.config import APP_VERSION

from .installation import Installation, UpdateCancelledError, UpdateError
from .release import Release, ReleaseFeed

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class UpdateState:
    status: str = "idle"  # idle, checking, current, available, downloading, ready, failed
    release: Release | None = None
    fraction: float = 0.0
    error: str | None = None


class Updater:
    def __init__(self, feed: ReleaseFeed, installation: Installation | None, version: str = APP_VERSION) -> None:
        self.version = version
        self.state = UpdateState()
        self._feed, self._installation = feed, installation
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def can_install(self) -> bool:
        return self._installation is not None

    @property
    def is_busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def check(self) -> None:
        self._run("checking", self._check)

    def download(self) -> None:
        if self.can_install and self.state.release:
            self._run("downloading", self._download)

    def restart(self) -> None:
        """Start the replacement; the caller must close the program now."""
        self._installation.start_finishing()

    def stop(self, timeout_s: float) -> None:
        self._cancel.set()
        if self._thread is not None:
            self._thread.join(timeout_s)

    def _run(self, status: str, work: Callable[[], UpdateState]) -> None:
        if self.is_busy:
            return
        self._cancel.clear()
        before = self.state = replace(self.state, status=status, fraction=0.0, error=None)

        def run() -> None:
            try:
                self.state = work()
            except UpdateCancelledError:
                self.state = replace(before, status="available")
            except UpdateError as exc:
                self.state = replace(before, status="failed", error=str(exc))
            except Exception:  # No network, a changed answer, a full disk: the app itself must keep working.
                log.warning("Update step %s failed", status, exc_info=True)
                self.state = replace(before, status="failed", error="Could not reach the update server")

        self._thread = threading.Thread(target=run, daemon=True, name="update")
        self._thread.start()

    def _check(self) -> UpdateState:
        release = self._feed.newer_than(self.version)
        return UpdateState("available" if release else "current", release)

    def _download(self) -> UpdateState:
        release = self.state.release
        self._installation.prepare(
            release, lambda fraction: setattr(self, "state", replace(self.state, fraction=fraction)), self._cancel)
        return UpdateState("ready", release, 1.0)
