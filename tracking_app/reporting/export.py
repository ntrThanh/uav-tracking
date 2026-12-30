"""Write the chosen files of one session into a new folder."""
from __future__ import annotations

import shutil
import threading
from collections.abc import Callable, Collection
from pathlib import Path

from tracking_app.storage import SessionStore

from .text_files import write_text_files
from .video import ExportCancelledError, ExportJob, SourceVideoMissingError, write_video
from .workbook import export_workbook

__all__ = ["ExportCancelledError", "FORMATS", "SourceVideoMissingError", "export_session"]

FILENAMES = {"mp4": "video.mp4", "xlsx": "report.xlsx", "csv": "flow.csv", "json": "tracks.json",
             "mot": "tracks_mot.txt"}
FORMATS = tuple(FILENAMES)


def _write_text(job: ExportJob, paths: dict[str, Path]) -> None:
    write_text_files(job.store, job.session_id, paths.get("csv"), paths.get("mot"), paths.get("json"))


def _write_workbook(job: ExportJob, paths: dict[str, Path]) -> None:
    export_workbook(job.store, job.session_id, paths["xlsx"])


def _write_video(job: ExportJob, paths: dict[str, Path]) -> None:
    write_video(job, paths["mp4"])


# Formats written together -> the function that writes them, fastest first. Add a format here and in FILENAMES.
_WRITERS: tuple[tuple[tuple[str, ...], Callable[[ExportJob, dict[str, Path]], None]], ...] = (
    (("csv", "mot", "json"), _write_text), (("xlsx",), _write_workbook), (("mp4",), _write_video))


def export_session(store: SessionStore, session_id: str, folder: Path, formats: Collection[str],
                   source: Path | None = None, progress: Callable[[float], None] = lambda _fraction: None,
                   cancel: threading.Event | None = None) -> list[Path]:
    """Write the chosen formats into a new folder. A failed export leaves nothing behind."""
    if store.time_range(session_id) is None:
        raise ValueError("This session has no vehicles to export")
    job = ExportJob(store, session_id, source, progress, cancel or threading.Event())
    folder.mkdir(parents=True, exist_ok=False)
    paths = {name: folder / filename for name, filename in FILENAMES.items() if name in formats}
    try:
        for names, write in _WRITERS:
            if any(name in paths for name in names):
                write(job, paths)
    except BaseException:
        # The folder was created above, so everything in it belongs to this failed export.
        shutil.rmtree(folder, ignore_errors=True)
        raise
    progress(1.0)
    return list(paths.values())
