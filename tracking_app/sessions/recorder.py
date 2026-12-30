"""Annotated recording of a camera, which cannot be read again later."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from tracking_app.common.native import native
from tracking_app.config import TUNING
from tracking_app.config.tuning import SessionTuning


class CameraRecorder:
    """The file gets its final name only when complete."""

    def __init__(self, target: Path, fps: float, tuning: SessionTuning = TUNING.session) -> None:
        self._target, self._fps, self._tuning = target, fps, tuning
        self._temporary = target.with_suffix(".part")
        self._video = None
        self._started = 0.0
        self._frames = 0

    def disk_is_full(self) -> bool:
        """Checked now and then; the folder of the recording may not exist yet."""
        if self._frames % self._tuning.disk_check_frames:
            return False
        self._target.parent.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self._target.parent).free < self._tuning.recording_min_free_bytes

    def write(self, frame: np.ndarray, timestamp: float) -> None:
        if self._video is None:
            self._target.parent.mkdir(parents=True, exist_ok=True)
            self._video = native().VideoWriter(str(self._temporary), frame.shape[1], frame.shape[0], self._fps,
                                               qp=self._tuning.recording_qp)
            self._started = timestamp
        self._video.write(frame, timestamp - self._started)
        self._frames += 1

    def finish(self) -> None:
        if self._video is not None:
            self._video.finish()
            self._video = None
            self._temporary.replace(self._target)

    def discard(self) -> None:
        self._video = None
        self._temporary.unlink(missing_ok=True)
