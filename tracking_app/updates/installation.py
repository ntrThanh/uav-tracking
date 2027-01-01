"""The program folder and how its files are replaced.

A running program cannot overwrite itself, so an update has three steps:

1. The old program unpacks the new one into ``.update/new`` inside its own folder and starts it from there.
2. That copy waits until the old program has closed, moves the old files to ``.update/old``, copies itself into
   place and starts the installed program. If anything fails, the old files go back.
3. The installed program deletes ``.update``.

Only files that belong to the package are replaced; anything else the user keeps in the folder stays.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from threading import Event

from tracking_app.config import TUNING, paths

from .process import wait_for_exit
from .release import Release, open_url

log = logging.getLogger(__name__)
FINISH, UPDATED, FAILED = "--finish-update", "--updated", "--update-failed"


class UpdateError(Exception):
    """The update cannot go on; the installed program is unchanged."""


class UpdateCancelledError(UpdateError):
    pass


def _retry(action: Callable[[], object]) -> None:
    """Windows and virus scanners can hold a file for a moment after its program has closed."""
    deadline = time.monotonic() + TUNING.updates.retry_s
    while True:
        try:
            action()
            return
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(TUNING.updates.retry_pause_s)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _copy(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target, symlinks=True)
    else:
        shutil.copy2(source, target)


def _replace_files(new: Path, program: Path, old: Path) -> None:
    """Put every entry of ``new`` into ``program``. After an error ``program`` is as it was before."""
    done: list[str] = []
    try:
        for entry in sorted(new.iterdir()):
            target = program / entry.name
            if target.exists():
                _retry(lambda target=target: target.rename(old / target.name))
            done.append(entry.name)
            _copy(entry, target)
    except OSError:
        for name in reversed(done):
            _retry(lambda name=name: _remove(program / name))
            if (old / name).exists():
                _retry(lambda name=name: (old / name).rename(program / name))
        raise


class Installation:
    def __init__(self, program: Path, executable: str) -> None:
        self.program = program
        self._executable = executable
        self._staging = program / ".update"
        self._new = self._staging / "new"
        self._old = self._staging / "old"

    # ---------------------------------------------------------------- step 1, in the old program
    def prepare(self, release: Release, progress: Callable[[float], None], cancel: Event) -> None:
        """Download, verify and unpack. Nothing outside ``.update`` changes."""
        try:
            self.clean()
            self._new.mkdir(parents=True)
        except OSError as exc:
            raise UpdateError(f"Cannot write in the program folder: {self.program}") from exc
        try:
            if shutil.disk_usage(self.program).free < release.size * TUNING.updates.space_factor:
                raise UpdateError("Not enough free disk space for the update")
            archive = self._staging / release.url.rsplit("/", 1)[-1]
            self._download(release, archive, progress, cancel)
            self._unpack(archive)
            archive.unlink()
            if not (self._new / paths.PACKAGE_NAME / self._executable).is_file():
                raise UpdateError("The downloaded update is damaged")
        except BaseException:
            shutil.rmtree(self._staging, ignore_errors=True)
            raise

    def _download(self, release: Release, target: Path, progress: Callable[[float], None], cancel: Event) -> None:
        digest, received = hashlib.sha256(), 0
        with open_url(release.url) as response, target.open("wb") as file:
            while chunk := response.read(TUNING.updates.chunk_bytes):
                if cancel.is_set():
                    raise UpdateCancelledError
                file.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                progress(min(1.0, received / release.size))
        if digest.hexdigest() != release.sha256:
            raise UpdateError("The downloaded update is damaged")

    def _unpack(self, archive: Path) -> None:
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as package:
                package.extractall(self._new)
        else:
            with tarfile.open(archive) as package:
                package.extractall(self._new, filter="data")

    def start_finishing(self) -> None:
        """Start the unpacked copy; the caller must close the program now."""
        self._start(self._new / paths.PACKAGE_NAME / self._executable, FINISH, str(self.program), str(os.getpid()))

    # ---------------------------------------------------------------- step 2, in the unpacked copy
    def finish(self, old_process: int) -> None:
        if not wait_for_exit(old_process, TUNING.updates.close_timeout_s):
            raise UpdateError("The old program is still running")
        outcome = (UPDATED, str(os.getpid()))
        try:
            self._old.mkdir(exist_ok=True)
            _replace_files(self._new / paths.PACKAGE_NAME, self.program, self._old)
        except OSError:
            log.exception("The update was undone")
            outcome = (FAILED, str(os.getpid()))
        self._start(self.program / self._executable, *outcome)

    # ---------------------------------------------------------------- step 3, in the installed program
    def clean_after(self, finisher: int) -> None:
        wait_for_exit(finisher, TUNING.updates.close_timeout_s)
        try:
            _retry(self.clean)
        except OSError:  # The next update removes it.
            log.warning("Could not delete %s", self._staging, exc_info=True)

    def clean(self) -> None:
        if self._staging.exists():
            shutil.rmtree(self._staging)

    def _start(self, executable: Path, *arguments: str) -> None:
        # Settings of the running PyInstaller program must not reach the next one.
        environment = {**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"}
        libraries = environment.pop("LD_LIBRARY_PATH_ORIG", None)
        environment.pop("LD_LIBRARY_PATH", None)
        if libraries:
            environment["LD_LIBRARY_PATH"] = libraries
        subprocess.Popen([str(executable), *arguments], cwd=self.program, env=environment, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def current_installation() -> Installation | None:
    """None when the app runs from source: that copy is updated with git."""
    if not getattr(sys, "frozen", False):
        return None
    executable = Path(sys.executable)
    return Installation(executable.parent, executable.name)
