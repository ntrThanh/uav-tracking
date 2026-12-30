"""Image, video file, USB and RTSP frame sources with bounded buffering.

Decoding runs on a background thread so it overlaps inference. Video files keep every
selected frame (the reader waits when the queue is full); USB and RTSP keep only the
newest frames, so a slow pipeline sees the present instead of a growing backlog.
"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator

import cv2

from .schema import Frame, FrameMetadata

_END = object()
# An unreachable RTSP camera must fail instead of blocking the caller indefinitely.
RTSP_OPEN_TIMEOUT_MS = 5000
RTSP_READ_TIMEOUT_MS = 5000


def open_rtsp_capture(uri: str) -> cv2.VideoCapture:
    """Open an RTSP stream through FFmpeg with open and read timeouts when OpenCV supports them."""
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        try:
            return cv2.VideoCapture(uri, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_OPEN_TIMEOUT_MS,
                                                          cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_READ_TIMEOUT_MS])
        except (TypeError, cv2.error):
            pass
    return cv2.VideoCapture(uri)


class FrameSource:
    def __init__(self, uri: str, source_id: str, kind: str = "video", stride: int = 1,
                 buffer_size: int = 1, reconnect: bool = True, prefetch: int = 4) -> None:
        if kind not in {"image", "video", "usb", "rtsp"} or stride < 1 or buffer_size < 1 or prefetch < 1:
            raise ValueError("invalid source kind, stride, buffer or prefetch size")
        self.uri, self.source_id, self.kind = uri, source_id, kind
        self.stride, self.buffer_size, self.reconnect = stride, buffer_size, reconnect
        self.prefetch = prefetch if kind == "video" else 1
        self.dropped = 0
        self._capture = None
        self._closed = False
        self._stop = threading.Event()
        self._fps: float | None = None
        self._reader: threading.Thread | None = None

    def _open(self) -> None:
        value = int(self.uri) if self.kind == "usb" else self.uri
        if self.kind == "rtsp":
            cap = open_rtsp_capture(value)
        else:
            cap = cv2.VideoCapture(value)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
        if not cap.isOpened():
            cap.release()
            raise OSError(f"cannot open {self.kind} source")
        self._capture = cap

    @property
    def fps(self) -> float:
        """Frames per second reported by the source, or 25 when it reports nothing plausible."""
        if self._fps is None:
            if self.kind == "image":
                self._fps = 25.0
            else:
                if self._capture is None:
                    self._open()
                value = float(self._capture.get(cv2.CAP_PROP_FPS) or 0)
                # Some cameras and RTSP servers report 0 or the 90 kHz RTP clock.
                self._fps = value if 1 <= value <= 240 else 25.0
        return self._fps

    @property
    def frame_count(self) -> int:
        """Frames in a video file, or 0 when unknown."""
        if self.kind != "video":
            return 0
        if self._capture is None:
            self._open()
        return max(0, int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

    def __iter__(self) -> Iterator[Frame]:
        if self._closed:
            raise RuntimeError("source is closed")
        if self.kind == "image":
            image = cv2.imread(self.uri)
            if image is None:
                raise FileNotFoundError(self.uri)
            h, w = image.shape[:2]
            yield Frame(image, FrameMetadata(self.source_id, 0, time.time(), w, h))
            return
        fps = self.fps
        frames: queue.Queue = queue.Queue(maxsize=self.prefetch)
        reader = threading.Thread(target=self._read_loop, args=(frames, fps), daemon=True,
                                  name=f"frames-{self.source_id}")
        self._reader = reader
        reader.start()
        try:
            while True:
                try:
                    item = frames.get(timeout=0.5)
                except queue.Empty:
                    if reader.is_alive():
                        continue
                    break
                if item is _END:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self._stop.set()
            # Unblock a reader waiting on a full queue, then let it release the capture.
            while reader.is_alive():
                try:
                    frames.get_nowait()
                except queue.Empty:
                    reader.join(0.05)

    def _put(self, frames: queue.Queue, item) -> None:
        if self.kind == "video" or item is _END or isinstance(item, BaseException):
            while not self._stop.is_set():
                try:
                    frames.put(item, timeout=0.1)
                    return
                except queue.Full:
                    continue
            if item is _END or isinstance(item, BaseException):
                try:
                    frames.put_nowait(item)
                except queue.Full:
                    pass
            return
        # Live sources replace stale frames instead of queueing behind a slow consumer.
        while True:
            try:
                frames.put_nowait(item)
                return
            except queue.Full:
                try:
                    frames.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def _read_loop(self, frames: queue.Queue, fps: float) -> None:
        index, retries = 0, 0
        try:
            while not self._stop.is_set():
                if self._capture is None:
                    if self._stop.wait(min(2 ** retries, 30)):
                        break
                    retries += 1
                    try:
                        self._open()
                    except OSError:
                        continue
                cap = self._capture
                selected = index % self.stride == 0
                # Skipped frames are grabbed without decoding.
                if selected:
                    ok, image = cap.read()
                else:
                    ok, image = cap.grab(), None
                if not ok or (selected and image is None):
                    if self.kind != "rtsp" or not self.reconnect:
                        break
                    cap.release()
                    self._capture = None
                    continue
                retries = 0
                if not selected:
                    self.dropped += 1
                    index += 1
                    continue
                h, w = image.shape[:2]
                timestamp = index / fps if self.kind == "video" else time.time()
                self._put(frames, Frame(image, FrameMetadata(self.source_id, index, timestamp, w, h)))
                index += 1
            self._put(frames, _END)
        except BaseException as exc:  # Surface decoder errors in the consuming thread.
            self._put(frames, exc)
        finally:
            if self._capture is not None:
                self._capture.release()
                self._capture = None

    def close(self) -> None:
        """Stop reading. The reader thread releases the capture itself, so a blocking
        read in OpenCV is never interrupted from another thread."""
        self._closed = True
        self._stop.set()
        if self._reader is None and self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
