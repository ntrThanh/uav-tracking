"""CSV, MOTChallenge and JSON files. Rust writes them row by row, so long sessions stay out of memory."""
from __future__ import annotations

import json
from pathlib import Path

from tracking_app.catalog import registry
from tracking_app.common.native import native
from tracking_app.config import Settings
from tracking_app.storage import SessionStore

from .flow import line_pixels, start_time


def _class_ids(settings: dict) -> dict[str, int]:
    try:
        model = registry().get(settings.get("vehicle_model", Settings.vehicle_model))
    except KeyError:
        return {}
    return {name: int(index) for index, name in model.classes.items()}


def write_text_files(store: SessionStore, session_id: str, csv: Path | None = None, mot: Path | None = None,
                     trajectories: Path | None = None) -> None:
    """All three come from one pass over the points, so they are written together."""
    origin, session = start_time(store, session_id), store.session(session_id)
    line = line_pixels(store, session_id)
    reader = native().Flow(store.session_classes(session_id), line, origin, 1.0, str(csv) if csv else None,
                           str(mot) if mot else None, _class_ids(json.loads(session["settings_json"])))
    for rows in store.rows(session_id):
        reader.push(rows)
    _totals, _bins, crossings = reader.finish()
    if trajectories is None:
        return
    width, height = store.background(session_id)[1]
    header = {"video": {"name": session["source_label"], "W": width, "H": height}, "line": line,
              "crossings": [{"frame": frame, "time_s": round(time, 3), "id": track, "class": name, "direction": way}
                            for frame, time, track, name, way in crossings]}
    writer = native().TrajectoryJson(str(trajectories), json.dumps(header, ensure_ascii=False),
                                     store.plates(session_id), origin)
    for rows in store.rows(session_id, by_track=True):
        writer.push(rows)
    writer.finish()
