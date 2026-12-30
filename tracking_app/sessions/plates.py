"""The plate chosen for each vehicle from repeated reads, and its best image."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from tracking_app.common.images import crop
from tracking_app.engine.schema import Frame
from tracking_app.ocr import PlateConsensus
from tracking_app.pipeline import PlateRead

from .context import SessionContext
from .evidence import BestShots


class PlateBook:
    def __init__(self, context: SessionContext) -> None:
        self._context = context
        self._consensus: dict[int, PlateConsensus] = defaultdict(PlateConsensus)
        self._read_shots, self._unread_shots = BestShots(), BestShots()
        self.texts: dict[int, str] = {}

    def update(self, frame: Frame, reads: Iterable[PlateRead]) -> None:
        for read in reads:
            changed = self._observe(frame.meta.frame_id, read)
            self._save_image(frame, read, changed)

    def _observe(self, frame_id: int, read: PlateRead) -> bool:
        """Add one read; True when it changed the chosen plate or its evidence."""
        consensus = self._consensus[read.track_id]
        previous = consensus.selection
        selected = consensus.observe(read.text, read.confidence, frame_id)
        if selected is None or selected == previous:
            return False
        self.texts[read.track_id] = selected.text
        self._context.store.set_plate(self._context.session_id, read.track_id, selected.text, selected.confidence,
                                      selected.frame_id)
        if previous is not None and previous.text != selected.text:
            self._read_shots.forget(read.track_id)
        return True

    def _save_image(self, frame: Frame, read: PlateRead, changed: bool) -> None:
        image = crop(frame.image, read.bbox) if read.bbox else None
        if image is None:
            return
        area = image.shape[0] * image.shape[1]
        chosen = self.texts.get(read.track_id)
        if read.text and read.text == chosen:
            shots, confidence, wanted = self._read_shots, read.confidence, changed
        elif not read.text and chosen is None:
            # A picture is useful even when nothing could be read from it.
            shots, confidence, wanted = self._unread_shots, read.detection_confidence, False
        else:
            return
        if wanted or shots.is_better(read.track_id, confidence * area):
            self._context.save_evidence(read.track_id, "plate", image, frame.meta, confidence)
            shots.keep(read.track_id, confidence * area)
