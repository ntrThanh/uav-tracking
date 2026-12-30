"""One active session at a time, in its own thread, independent from the interface."""
from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from tracking_app.common.native import native_error
from tracking_app.config import Settings
from tracking_app.counting import CountLine
from tracking_app.engine.sources import FrameSource
from tracking_app.pipeline import InferencePipeline, create_pipeline
from tracking_app.storage import SessionStore

from .context import SessionContext
from .evidence import BackgroundWriter
from .processor import SessionProcessor
from .recorder import CameraRecorder
from .sources import RTSP, VIDEO, check_source
from .statistics import SessionStatistics

log = logging.getLogger(__name__)
ACTIVE_STATUSES = ("starting", "running", "stopping")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionRunner:
    def __init__(self, store: SessionStore, pipeline_factory: Callable[[Settings], InferencePipeline] = create_pipeline,
                 source_factory: Callable[..., FrameSource] = FrameSource) -> None:
        self._store = store
        self._pipeline_factory = pipeline_factory
        self._source_factory = source_factory
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source: FrameSource | None = None
        self._reset(None, "idle")

    def _reset(self, session_id: str | None, status: str) -> None:
        self._session_id, self._status = session_id, status
        self._error: str | None = None
        self._warning: str | None = None
        self._preview: bytes | None = None
        self._statistics = SessionStatistics()

    # ---------------------------------------------------------------- used by the interface
    @property
    def session_id(self) -> str | None:
        with self._lock:
            return self._session_id

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._status in ACTIVE_STATUSES

    @property
    def preview(self) -> bytes | None:
        """The last analyzed frame as a JPEG."""
        with self._lock:
            return self._preview

    def is_running(self, session_id: str) -> bool:
        with self._lock:
            return self._session_id == session_id and self.is_active

    def snapshot(self) -> dict:
        with self._lock:
            return {"session_id": self._session_id, "status": self._status, "error": self._error,
                    "warning": self._warning, **self._statistics.snapshot()}

    def start(self, kind: str, uri: str, settings: Settings, label: str) -> str:
        check_source(kind, uri)
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("An AI session is already running; stop it before starting another")
            session_id = uuid.uuid4().hex[:16]
            # Camera addresses can hold a password, so only the path of a video is stored.
            self._store.start(session_id, kind, label, _now(), json.dumps(asdict(settings)),
                              str(Path(uri).resolve()) if kind == VIDEO else None)
            self._stop.clear()
            self._reset(session_id, "starting")
            self._thread = threading.Thread(target=self.run, args=(session_id, kind, uri, settings), daemon=True)
            self._thread.start()
            return session_id

    def stop(self) -> None:
        with self._lock:
            self._stop.set()
            source = self._source
            if self._status in ("starting", "running"):
                self._status = "stopping"
        if source:
            source.close()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the session thread, which also drains the evidence writer and marks the
        session finished in the database. Return True when nothing is left running."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    # ---------------------------------------------------------------- session thread
    def run(self, session_id: str, kind: str, uri: str, settings: Settings) -> None:
        """Analyze a stored session from start to end in the calling thread."""
        try:
            self._analyze(session_id, kind, uri, settings)
            status, error = ("stopped" if self._stop.is_set() else "completed"), None
        except Exception as exc:
            log.exception("Session %s failed", session_id)
            status, error = "failed", str(exc)
        self._store.finish(session_id, status, _now(), error)
        with self._lock:
            self._status, self._error = status, error

    def _analyze(self, session_id: str, kind: str, uri: str, settings: Settings) -> None:
        source, recorder, writer = None, None, BackgroundWriter()
        try:
            source = self._source_factory(uri, session_id, kind, stride=settings.stride, reconnect=kind == RTSP)
            rate = source.fps / settings.stride
            if settings.frame_rate == 0:
                # The tracker keeps lost tracks for a number of processed frames, so it needs the processed rate.
                settings = replace(settings, frame_rate=max(1, round(rate)))
            line, records = CountLine.from_json(settings.count_line), settings.record_camera and kind != VIDEO
            if (line or records) and native_error():
                self._warn(native_error())
                line, records = None, False
            if records:
                recorder = CameraRecorder(self._store.recording_path(session_id), rate)
            pipeline = self._pipeline_factory(settings)
            context = SessionContext(session_id, settings, self._store, writer, self._warn)
            processor = SessionProcessor(context, pipeline, self._statistics, line, recorder)
            self._statistics.begin(source.frame_count, counting=line is not None)
            self._started(session_id, source)
            try:
                with pipeline, source:
                    self._loop(source, processor)
            finally:
                processor.finish()
            writer.close()
        finally:
            with self._lock:
                self._source = None
            writer.close(raise_errors=False)
            if recorder is not None:
                recorder.discard()  # Does nothing to a finished recording.
            if source is not None:
                source.close()

    def _started(self, session_id: str, source: FrameSource) -> None:
        with self._lock:
            self._source = source
            if not self._stop.is_set():
                self._status = "running"
        self._store.running(session_id)

    def _loop(self, source: FrameSource, processor: SessionProcessor) -> None:
        for frame in source:
            if self._stop.is_set():
                break
            preview = processor.process(frame)
            with self._lock:
                self._preview = preview

    def _warn(self, message: str) -> None:
        log.warning(message)
        with self._lock:
            self._warning = message
