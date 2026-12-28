"""One active inference session, independent from UI and storage adapters."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from tracking_app.engine.sources import FrameSource

from .config import Settings
from .evidence import draw_speeding, draw_trajectory
from .ocr.consensus import PlateConsensus
from .pipeline import InferencePipeline, create_pipeline
from .speed import SpeedCalibration, SpeedEstimator, SpeedReading
from .storage import SessionStore

log = logging.getLogger(__name__)

def now() -> str:
    return datetime.now(timezone.utc).isoformat()


TIMING_STAGES = ("vehicle_detection", "tracking", "plate_detection", "ocr", "speed", "other")


class SessionRunner:
    POINT_BATCH = 256  # rows buffered before one SQLite transaction
    # Measurement a track needs inside the zone before it can be flagged as speeding.
    SPEEDING_MIN_SPAN_S = 0.4
    SPEEDING_MIN_SAMPLES = 6

    def __init__(self, store: SessionStore,
                 pipeline_factory: Callable[[Settings], InferencePipeline] = create_pipeline) -> None:
        self.store = store
        self.pipeline_factory = pipeline_factory
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.source: FrameSource | None = None
        self.session_id: str | None = None
        self.status = "idle"
        self.error: str | None = None
        self.warning: str | None = None
        self.frame_count = 0
        self.plate_count = 0
        self.processing_fps = 0.0
        self.last_inference_ms = 0.0
        self.inference_total_s = 0.0
        self._frame_times: deque[float] = deque(maxlen=30)
        self._stage_stats = {name: {"last_ms": 0.0, "last_calls": 0, "total_ms": 0.0, "calls": 0}
                             for name in TIMING_STAGES}
        self.preview: bytes | None = None

    def snapshot(self) -> dict:
        with self.lock:
            return {"session_id": self.session_id, "status": self.status, "error": self.error,
                    "warning": self.warning,
                    "frames": self.frame_count, "plates": self.plate_count,
                    "processing_fps": self.processing_fps,
                    "last_inference_ms": self.last_inference_ms,
                    "avg_inference_ms": self.inference_total_s * 1000 / self.frame_count if self.frame_count else 0.0,
                    "inference_total_s": self.inference_total_s,
                    "stage_timings": {
                        name: {"last_ms": stats["last_ms"], "last_calls": stats["last_calls"],
                               "avg_ms": stats["total_ms"] / stats["calls"] if stats["calls"] else 0.0,
                               "calls": stats["calls"]}
                        for name, stats in self._stage_stats.items()}}

    def start(self, kind: str, uri: str, settings: Settings, label: str) -> str:
        if kind not in ("video", "rtsp", "usb"):
            raise ValueError("Source must be a video, RTSP stream, or USB camera")
        if kind == "rtsp" and not uri.lower().startswith("rtsp://"):
            raise ValueError("RTSP URL must start with rtsp://")
        if kind == "usb" and (not uri.isdigit() or int(uri) > 32):
            raise ValueError("USB camera index must be between 0 and 32")
        if kind == "video" and not Path(uri).is_file():
            raise ValueError("Video file not found")
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("An AI session is already running; stop it before starting another")
            session_id = uuid.uuid4().hex[:16]
            self.store.start(session_id, kind, label, now(), json.dumps(asdict(settings)))
            self.stop_event.clear()
            self.session_id, self.status, self.error, self.warning = session_id, "starting", None, None
            self.frame_count = self.plate_count = 0
            self.processing_fps = self.last_inference_ms = self.inference_total_s = 0.0
            self._frame_times.clear()
            self._stage_stats = {name: {"last_ms": 0.0, "last_calls": 0, "total_ms": 0.0, "calls": 0}
                                 for name in TIMING_STAGES}
            self.preview = None
            self.thread = threading.Thread(target=self._run, args=(session_id, kind, uri, settings), daemon=True)
            self.thread.start()
            return session_id

    def stop(self) -> None:
        with self.lock:
            self.stop_event.set()
            source = self.source
            if self.status in ("starting", "running"):
                self.status = "stopping"
        if source:
            source.close()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the session thread, which also drains the evidence writer and marks the
        session finished in SQLite. Return True when nothing is left running."""
        with self.lock:
            thread = self.thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def _warn(self, message: str) -> None:
        log.warning(message)
        with self.lock:
            self.warning = message

    def _run(self, session_id: str, kind: str, uri: str, settings: Settings) -> None:
        source = None
        writer = _EvidenceWriter(self.store)
        try:
            source = FrameSource(uri, session_id, kind, stride=settings.stride, reconnect=kind == "rtsp")
            if settings.frame_rate == 0:
                # The tracker keeps lost tracks for a number of processed frames, so it needs the processed rate.
                settings = replace(settings, frame_rate=max(1, round(source.fps / settings.stride)))
            pipeline = self.pipeline_factory(settings)
            trajectories: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=200))
            known_plates: dict[int, tuple[str, float]] = {}
            plate_consensus: dict[int, PlateConsensus] = defaultdict(PlateConsensus)
            best_vehicle_scores: dict[int, float] = {}
            best_plate_scores: dict[int, float] = {}
            best_unread_plate_scores: dict[int, float] = {}
            last_seen: dict[int, tuple] = {}
            pending_points: list[tuple] = []
            calibration = (SpeedCalibration.from_json(settings.speed_calibration)
                           if settings.speed_calibration else None)
            speed_estimator = SpeedEstimator(calibration) if calibration else None
            calibration_checked = calibration is None
            speeds: dict[int, tuple[SpeedReading, int, float]] = {}  # reading, frame, time
            speeding_ids: set[int] = set()

            def save_speed(track_id: int) -> None:
                if track_id in speeds:
                    reading, frame_id, video_time = speeds[track_id]
                    self.store.set_speed(session_id, track_id, reading.kmh, reading.max_kmh,
                                         settings.speed_limit_kmh, track_id in speeding_ids, frame_id, video_time)

            def flush_points() -> None:
                self.store.add_point_rows(pending_points)
                pending_points.clear()

            def save_trajectory(track_id: int, snapshot: tuple) -> None:
                flush_points()
                writer.submit(self._save_trajectory, session_id, track_id, snapshot)
            with self.lock:
                self.source = source
                self.status = "running"
            self.store.running(session_id)
            try:
                background_saved = False
                with pipeline, source:
                    for frame in source:
                        if self.stop_event.is_set():
                            break
                        if not background_saved:
                            # Clean full frame for session-level views such as heatmaps.
                            writer.submit(self.store.save_session_image, session_id, "background", frame.image)
                            background_saved = True
                        inference_started = time.perf_counter()
                        tracking, reads = pipeline.process(frame)
                        inference_ms = (time.perf_counter() - inference_started) * 1000
                        stage_timings = getattr(pipeline, "last_timings", ())
                        tracks = tracking.tracks
                        if not calibration_checked:
                            # The calibration is in pixels of the frame it was clicked on.
                            calibration_checked = True
                            applies, warning = calibration.check_frame_size(frame.meta.original_width,
                                                                            frame.meta.original_height)
                            if warning:
                                self._warn(warning)
                            if not applies:
                                calibration = speed_estimator = None
                        if speed_estimator is not None:
                            speed_started = time.perf_counter()
                            for track_id, reading in speed_estimator.update(frame.meta, tracks).items():
                                speeds[track_id] = (reading, frame.meta.frame_id, frame.meta.timestamp)
                            speed_ms = (time.perf_counter() - speed_started) * 1000
                            stage_timings = (*stage_timings, ("speed", speed_ms))
                            inference_ms += speed_ms
                        pending_points.extend(self.store.point_rows(session_id, frame.meta.frame_id,
                                                                    frame.meta.timestamp, tracks))
                        if len(pending_points) >= self.POINT_BATCH:
                            flush_points()
                        current_ids = {track.track_id for track in tracks}
                        for departed_id in last_seen.keys() - current_ids:
                            save_speed(departed_id)
                            save_trajectory(departed_id, last_seen.pop(departed_id))
                        # Frames are never drawn on in place, so evidence can share the decoded image.
                        for track in tracks:
                            last_seen[track.track_id] = (frame.image, frame.meta.frame_id,
                                                          frame.meta.timestamp, track.confidence)
                        for track in tracks:
                            x1, _, x2, y2 = track.bbox
                            trajectories[track.track_id].append((int((x1+x2)/2), int(y2)))
                            vehicle_crop = self._crop(frame.image, track.bbox)
                            if vehicle_crop is not None:
                                quality = track.confidence * vehicle_crop.shape[0] * vehicle_crop.shape[1]
                                if (track.track_id not in best_vehicle_scores or
                                        quality > best_vehicle_scores[track.track_id] * 1.2):
                                    writer.submit(self.store.save_evidence, session_id, track.track_id, "vehicle",
                                                  vehicle_crop, frame.meta.frame_id, frame.meta.timestamp,
                                                  track.confidence)
                                    best_vehicle_scores[track.track_id] = quality
                        for read in reads:
                            consensus = plate_consensus[read.track_id]
                            previous = consensus.selection
                            selected = consensus.observe(read.text, read.confidence, frame.meta.frame_id)
                            selection_changed = selected is not None and selected != previous
                            if selection_changed:
                                known_plates[read.track_id] = (selected.text, selected.confidence)
                                self.store.set_plate(session_id, read.track_id, selected.text,
                                                     selected.confidence, selected.frame_id)
                                if previous is not None and previous.text != selected.text:
                                    best_plate_scores.pop(read.track_id, None)
                            plate_crop = self._crop(frame.image, read.bbox) if read.bbox else None
                            if plate_crop is not None:
                                unread_quality = read.detection_confidence * plate_crop.shape[0] * plate_crop.shape[1]
                                accepted_read = bool(read.text and selected and read.text == selected.text)
                                plate_quality = read.confidence * plate_crop.shape[0] * plate_crop.shape[1]
                                save_plate = ((accepted_read and
                                               (selection_changed or read.track_id not in best_plate_scores or
                                                plate_quality > best_plate_scores[read.track_id] * 1.2)) or
                                              (not read.text and selected is None and
                                               (read.track_id not in best_unread_plate_scores or
                                                unread_quality > best_unread_plate_scores[read.track_id] * 1.2)))
                                if save_plate:
                                    writer.submit(self.store.save_evidence, session_id, read.track_id, "plate",
                                                  plate_crop, frame.meta.frame_id, frame.meta.timestamp,
                                                  read.confidence if read.text else read.detection_confidence)
                                    if accepted_read:
                                        best_plate_scores[read.track_id] = plate_quality
                                    else:
                                        best_unread_plate_scores[read.track_id] = unread_quality
                        for track in tracks:
                            entry = speeds.get(track.track_id)
                            if (entry is None or track.track_id in speeding_ids or entry[1] != frame.meta.frame_id
                                    or entry[0].span_s < self.SPEEDING_MIN_SPAN_S
                                    or entry[0].samples < self.SPEEDING_MIN_SAMPLES
                                    or entry[0].kmh <= settings.speed_limit_kmh):
                                continue
                            speeding_ids.add(track.track_id)
                            snapshot = draw_speeding(frame.image, tracks, track, entry[0].kmh,
                                                     settings.speed_limit_kmh,
                                                     known_plates.get(track.track_id, ("", 0))[0],
                                                     calibration.image_points, frame.meta.timestamp)
                            writer.submit(self.store.save_evidence, session_id, track.track_id, "speeding",
                                          snapshot, frame.meta.frame_id, frame.meta.timestamp, track.confidence)
                            save_speed(track.track_id)
                        preview = self._render(frame.image, tracks, trajectories, known_plates, settings.preview_width,
                                               {k: v[0].kmh for k, v in speeds.items()}, speeding_ids,
                                               calibration.image_points if calibration else None)
                        with self.lock:
                            completed_at = time.perf_counter()
                            self._frame_times.append(completed_at)
                            if len(self._frame_times) >= 2:
                                elapsed = self._frame_times[-1] - self._frame_times[0]
                                self.processing_fps = (len(self._frame_times) - 1) / elapsed if elapsed > 0 else 0.0
                            self.last_inference_ms = inference_ms
                            self.inference_total_s += inference_ms / 1000
                            for stats in self._stage_stats.values():
                                stats["last_ms"] = 0.0
                                stats["last_calls"] = 0
                            recorded_ms = 0.0
                            for name, duration_ms in stage_timings:
                                stats = self._stage_stats.setdefault(name, {"last_ms": 0.0, "last_calls": 0,
                                                                            "total_ms": 0.0, "calls": 0})
                                stats["last_ms"] += duration_ms
                                stats["last_calls"] += 1
                                stats["total_ms"] += duration_ms
                                stats["calls"] += 1
                                recorded_ms += duration_ms
                            other_ms = max(0.0, inference_ms - recorded_ms)
                            other = self._stage_stats["other"]
                            other["last_ms"] = other_ms
                            other["last_calls"] = 1
                            other["total_ms"] += other_ms
                            other["calls"] += 1
                            self.preview = preview
                            self.frame_count += 1
                            self.plate_count = len(known_plates)
            finally:
                try:
                    flush_points()
                    for track_id in speeds:
                        save_speed(track_id)
                    for track_id, snapshot in last_seen.items():
                        writer.submit(self._save_trajectory, session_id, track_id, snapshot)
                    writer.close()
                finally:
                    with self.lock:
                        self.source = None
            status = "stopped" if self.stop_event.is_set() else "completed"
            self.store.finish(session_id, status, now())
            with self.lock:
                self.status = status
        except Exception as exc:
            message = str(exc)
            self.store.finish(session_id, "failed", now(), message)
            with self.lock:
                self.error, self.status = message, "failed"
        finally:
            writer.close(raise_errors=False)
            if source:
                source.close()

    @staticmethod
    def _crop(image, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        return image[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None

    def _save_trajectory(self, session_id: str, track_id: int, snapshot: tuple) -> None:
        image, frame_id, video_time, confidence = snapshot
        points = self.store.points(session_id, track_id)
        if points:
            overlaid = draw_trajectory(image, points, track_id)
            self.store.save_evidence(session_id, track_id, "trajectory", overlaid,
                                     frame_id, video_time, confidence)

    @staticmethod
    def _render(image, tracks, trajectories, plates, width: int, speeds=None, speeding=frozenset(),
                zone=None) -> bytes:
        # Shrink first: drawing and JPEG encoding then touch only preview-sized pixels.
        scale = min(1.0, width / image.shape[1])
        if scale < 1:
            canvas = cv2.resize(image, (width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        else:
            canvas = image.copy()
        if zone:
            cv2.polylines(canvas, [np.array([(x * scale, y * scale) for x, y in zone], np.int32)], True,
                          (0, 215, 255), 1, cv2.LINE_AA)
        speeds = speeds or {}
        for track in tracks:
            color = (63, 64, 245) if track.track_id in speeding else (146, 222, 42)
            x1, y1, x2, y2 = (int(v * scale) for v in track.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"#{track.track_id} {plates.get(track.track_id, ('', 0))[0]}".strip()
            if track.track_id in speeds:
                label += f" {speeds[track.track_id]:.0f} km/h"
            # A dark backing keeps the ID readable over bright roads and vehicle paint.
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(label, font, 0.5, 1)
            left = max(0, min(x1, canvas.shape[1] - tw - 9))
            top = max(0, y1 - th - baseline - 5)
            cv2.rectangle(canvas, (left, top), (left + tw + 8, top + th + baseline + 4), (52, 28, 16), -1)
            cv2.putText(canvas, label, (left + 4, top + th + 2), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            path = [(int(x * scale), int(y * scale)) for x, y in trajectories[track.track_id]]
            if len(path) > 1:
                cv2.polylines(canvas, [np.array(path, np.int32)], False, (255, 180, 60), 2)
        ok, buffer = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise RuntimeError("Could not encode the preview frame")
        return buffer.tobytes()


class _EvidenceWriter:
    """Encode and write evidence images off the inference thread, in submission order.

    At most MAX_PENDING jobs wait at once; beyond that the caller blocks, so held frames
    cannot pile up when the disk is slower than inference.
    """

    MAX_PENDING = 32

    def __init__(self, store: SessionStore) -> None:
        self.store = store
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evidence")
        self._pending: deque[Future] = deque()
        self._closed = False

    def submit(self, function, *args) -> None:
        while self._pending and (self._pending[0].done() or len(self._pending) >= self.MAX_PENDING):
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
