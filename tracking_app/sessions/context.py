"""What every part of a session needs to know about it."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tracking_app.config import Settings
from tracking_app.engine.schema import FrameMetadata
from tracking_app.storage import SessionStore

from .evidence import BackgroundWriter


@dataclass(frozen=True)
class SessionContext:
    session_id: str
    settings: Settings
    store: SessionStore
    writer: BackgroundWriter
    warn: Callable[[str], None]

    def save_evidence(self, track_id: int, kind: str, image: np.ndarray, frame: FrameMetadata,
                      confidence: float) -> None:
        self.writer.submit(self.store.save_evidence, self.session_id, track_id, kind, image, frame.frame_id,
                           frame.timestamp, confidence)
