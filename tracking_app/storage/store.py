"""SQLite persistence of sessions, with their images in a folder next to the database."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from tracking_app.common.files import write_bytes
from tracking_app.common.images import encode_jpeg, read_image
from tracking_app.config import TUNING
from tracking_app.config.tuning import StorageTuning
from tracking_app.counting import CountLine

EVIDENCE_KINDS = ("vehicle", "plate", "trajectory", "speeding")
EVIDENCE_FOLDER = "evidence"
MIN_FRAME_SIDE = 64
_SCHEMA = Path(__file__).resolve().parent / "schema.sql"


class SessionStore:
    def __init__(self, path: Path, tuning: StorageTuning = TUNING.storage) -> None:
        self.path = path
        self._tuning = tuning
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA.read_text(encoding="utf-8"))
            if "source_uri" not in {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}:
                db.execute("ALTER TABLE sessions ADD COLUMN source_uri TEXT")

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """Commit on success, roll back on error, and always close: Windows cannot move or delete an open file."""
        db = sqlite3.connect(self.path, timeout=self._tuning.busy_timeout_s)
        try:
            db.row_factory = sqlite3.Row
            # Fewer fsyncs; a crash can lose the last transaction but cannot corrupt the database.
            db.execute("PRAGMA synchronous=NORMAL")
            with db:
                yield db
        finally:
            db.close()

    def start(self, session_id: str, kind: str, label: str, started: str, settings_json: str,
              source_uri: str | None = None) -> None:
        """source_uri is the video path, needed to export the annotated video. Camera URLs hold passwords: pass None."""
        with self._db() as db:
            db.execute("INSERT INTO sessions(id,source_kind,source_label,started_at,status,settings_json,source_uri) "
                       "VALUES(?,?,?,?,?,?,?)",
                       (session_id, kind, label, started, "starting", settings_json, source_uri))

    def finish(self, session_id: str, status: str, ended: str, error: str | None = None) -> None:
        with self._db() as db:
            db.execute("UPDATE sessions SET status=?,ended_at=?,error=? WHERE id=?", (status, ended, error, session_id))

    def running(self, session_id: str) -> None:
        with self._db() as db:
            db.execute("UPDATE sessions SET status='running' WHERE id=?", (session_id,))

    @staticmethod
    def point_rows(session_id: str, frame_id: int, timestamp: float, tracks: tuple) -> list[tuple]:
        rows = []
        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            rows.append((session_id, track.track_id, frame_id, timestamp, (x1+x2)/2, y2,
                         x1, y1, x2, y2, track.class_name, track.confidence))
        return rows

    def add_points(self, session_id: str, frame_id: int, timestamp: float, tracks: tuple) -> None:
        self.add_point_rows(self.point_rows(session_id, frame_id, timestamp, tracks))

    def add_point_rows(self, rows: list[tuple]) -> None:
        """Insert many frames of points in one transaction."""
        if rows:
            with self._db() as db:
                db.executemany("INSERT OR REPLACE INTO points VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def add_plate(self, session_id: str, track_id: int, plate: str, confidence: float, frame_id: int) -> None:
        with self._db() as db:
            db.execute("""INSERT INTO plates VALUES(?,?,?,?,?) ON CONFLICT(session_id,track_id) DO UPDATE SET
                plate=excluded.plate, confidence=excluded.confidence
                WHERE excluded.confidence > plates.confidence""",
                       (session_id, track_id, plate, confidence, frame_id))

    def set_plate(self, session_id: str, track_id: int, plate: str, confidence: float, frame_id: int) -> None:
        """Replace a plate chosen by live consensus or an explicit OCR retry."""
        with self._db() as db:
            db.execute("""INSERT INTO plates VALUES(?,?,?,?,?) ON CONFLICT(session_id,track_id) DO UPDATE SET
                plate=excluded.plate, confidence=excluded.confidence, first_frame=excluded.first_frame""",
                       (session_id, track_id, plate, confidence, frame_id))

    def set_speed(self, session_id: str, track_id: int, speed_kmh: float, max_speed_kmh: float,
                  limit_kmh: float, speeding: bool, frame_id: int, video_time: float) -> None:
        """Store a track's speed summary; a track flagged as speeding stays flagged."""
        with self._db() as db:
            db.execute("""INSERT INTO speeds VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(session_id,track_id) DO UPDATE SET
                speed_kmh=excluded.speed_kmh, max_speed_kmh=MAX(speeds.max_speed_kmh, excluded.max_speed_kmh),
                limit_kmh=excluded.limit_kmh, speeding=MAX(speeds.speeding, excluded.speeding),
                frame_id=CASE WHEN speeds.speeding THEN speeds.frame_id ELSE excluded.frame_id END,
                video_time=CASE WHEN speeds.speeding THEN speeds.video_time ELSE excluded.video_time END""",
                       (session_id, track_id, speed_kmh, max_speed_kmh, limit_kmh, int(speeding),
                        frame_id, video_time))

    def save_evidence(self, session_id: str, track_id: int, kind: str, image: np.ndarray,
                      frame_id: int, video_time: float, confidence: float) -> Path:
        if kind not in EVIDENCE_KINDS or track_id <= 0 or not session_id.isalnum():
            raise ValueError("Invalid evidence identifier")
        if image.size == 0:
            raise ValueError("Cannot save an empty evidence image")
        relative = Path(EVIDENCE_FOLDER) / session_id / f"{track_id}_{kind}.jpg"
        target = write_bytes(self.path.parent / relative, encode_jpeg(image, self._tuning.image_quality))
        with self._db() as db:
            db.execute("""INSERT INTO evidence(session_id,track_id,kind,frame_id,video_time,confidence,path)
                VALUES(?,?,?,?,?,?,?) ON CONFLICT(session_id,track_id,kind) DO UPDATE SET
                frame_id=excluded.frame_id, video_time=excluded.video_time,
                confidence=excluded.confidence, path=excluded.path""",
                       (session_id, track_id, kind, frame_id, video_time, confidence, str(relative)))
        return target

    def evidence(self, session_id: str, track_id: int) -> dict[str, dict]:
        with self._db() as db:
            rows = db.execute("SELECT kind,frame_id,video_time,confidence,path FROM evidence "
                              "WHERE session_id=? AND track_id=?", (session_id, track_id)).fetchall()
        return {row["kind"]: {**dict(row), "path": self.path.parent / row["path"]} for row in rows}

    def sessions(self) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM sessions ORDER BY started_at DESC LIMIT ?",
                              (self._tuning.session_limit,)).fetchall()
        return [dict(row) for row in rows]

    def session_settings(self, session_id: str) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT settings_json FROM sessions WHERE id=?", (session_id,)).fetchone()
        return json.loads(row["settings_json"]) if row else None

    def session(self, session_id: str) -> dict:
        with self._db() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            raise ValueError("Session not found")
        return dict(row)

    def count_line(self, session_id: str) -> CountLine | None:
        return CountLine.from_json((self.session_settings(session_id) or {}).get("count_line", ""))

    def set_count_line(self, session_id: str, line: CountLine | None) -> None:
        """Counts are always computed from the stored points, so a session can be recounted with another line."""
        settings = self.session_settings(session_id) or {}
        settings["count_line"] = line.to_json() if line else ""
        with self._db() as db:
            db.execute("UPDATE sessions SET settings_json=? WHERE id=?", (json.dumps(settings), session_id))

    def time_range(self, session_id: str) -> tuple[float, float] | None:
        """First and last time in the session's own clock, or None without points."""
        with self._db() as db:
            row = db.execute("SELECT MIN(video_time), MAX(video_time) FROM points WHERE session_id=?",
                             (session_id,)).fetchone()
        return None if row[0] is None else (row[0], row[1])

    def rows(self, session_id: str, by_track: bool = False) -> Iterator[list[tuple]]:
        """Chunks of (frame, time, track, x1, y1, x2, y2, class, confidence), so long sessions stay out of memory."""
        order = "track_id, frame_id" if by_track else "frame_id, track_id"
        with self._db() as db:
            cursor = db.cursor()
            cursor.row_factory = None
            cursor.execute(f"""SELECT frame_id,video_time,track_id,x1,y1,x2,y2,class_name,confidence
                FROM points WHERE session_id=? ORDER BY {order}""", (session_id,))
            while rows := cursor.fetchmany(self._tuning.row_chunk):
                yield rows

    def plates(self, session_id: str) -> dict[int, str]:
        with self._db() as db:
            return {row["track_id"]: row["plate"] for row in
                    db.execute("SELECT track_id,plate FROM plates WHERE session_id=?", (session_id,))}

    def recording_path(self, session_id: str) -> Path:
        """Annotated video recorded live from a camera, which cannot be read again later."""
        return self.session_image_path(session_id, "recording").with_suffix(".mp4")

    def tracks(self, session_id: str, plate_filter: str = "", speeding_only: bool = False) -> list[dict]:
        query = """SELECT p.track_id, MIN(p.video_time) AS first_time, MAX(p.video_time) AS last_time,
            COUNT(*) AS points, MAX(p.class_name) AS class_name, l.plate, l.confidence AS plate_confidence,
            s.speed_kmh, s.max_speed_kmh, s.limit_kmh, COALESCE(s.speeding, 0) AS speeding
            FROM points p LEFT JOIN plates l ON l.session_id=p.session_id AND l.track_id=p.track_id
            LEFT JOIN speeds s ON s.session_id=p.session_id AND s.track_id=p.track_id
            WHERE p.session_id=? AND COALESCE(l.plate,'') LIKE ? AND (? = 0 OR s.speeding = 1)
            GROUP BY p.track_id ORDER BY first_time"""
        with self._db() as db:
            rows = db.execute(query, (session_id, f"%{plate_filter}%", int(speeding_only))).fetchall()
        return [dict(row) for row in rows]

    def points(self, session_id: str, track_id: int) -> list[dict]:
        with self._db() as db:
            rows = db.execute("""SELECT frame_id,video_time,x,y,x1,y1,x2,y2,class_name,confidence
                FROM points WHERE session_id=? AND track_id=? ORDER BY frame_id""", (session_id, track_id)).fetchall()
        return [dict(row) for row in rows]

    def last_frame(self, session_id: str) -> int:
        """The last frame with a vehicle, 0 without any."""
        with self._db() as db:
            row = db.execute("SELECT MAX(frame_id) FROM points WHERE session_id=?", (session_id,)).fetchone()
        return row[0] or 0

    def contact_rows(self, session_id: str) -> list[tuple]:
        """(track, time, x, y, box height, class) of every point; x and y are where the vehicle touches the road."""
        with self._db() as db:
            rows = db.execute("""SELECT track_id, video_time, x, y, y2 - y1, class_name FROM points
                WHERE session_id=? ORDER BY track_id, frame_id""", (session_id,)).fetchall()
        return [tuple(row) for row in rows]

    def session_image_path(self, session_id: str, name: str) -> Path:
        """Session-level image (not tied to a track), e.g. the background frame or a saved heatmap."""
        if not session_id.isalnum() or not name.replace("_", "").isalnum():
            raise ValueError("Invalid session image identifier")
        return self.path.parent / EVIDENCE_FOLDER / session_id / f"{name}.jpg"

    def save_session_image(self, session_id: str, name: str, image: np.ndarray) -> Path:
        return write_bytes(self.session_image_path(session_id, name),
                           encode_jpeg(image, self._tuning.image_quality))

    def session_classes(self, session_id: str) -> list[str]:
        with self._db() as db:
            rows = db.execute("SELECT DISTINCT class_name FROM points WHERE session_id=? ORDER BY class_name",
                              (session_id,)).fetchall()
        return [row["class_name"] for row in rows]

    def background(self, session_id: str) -> tuple[np.ndarray | None, tuple[int, int]]:
        """A full frame of the session to draw on, or None, and the frame size (width, height).

        Sessions save their first frame as ``background.jpg``. Older sessions fall back to the
        most recent trajectory image (a full frame with one track drawn on it), and sessions
        with no image at all to a blank canvas sized from the largest box coordinates."""
        candidates = [self.session_image_path(session_id, "background")]
        with self._db() as db:
            rows = db.execute("""SELECT path FROM evidence WHERE session_id=? AND kind='trajectory'
                ORDER BY frame_id DESC LIMIT 1""", (session_id,)).fetchall()
            extent = db.execute("SELECT MAX(x2), MAX(y2) FROM points WHERE session_id=?", (session_id,)).fetchone()
        candidates += [self.path.parent / row["path"] for row in rows]
        for path in candidates:
            if path.is_file():
                image = read_image(path)
                if image is not None:
                    return image, (image.shape[1], image.shape[0])
        width, height = (int(np.ceil(v)) if v else 0 for v in extent)
        return None, (max(width, MIN_FRAME_SIDE), max(height, MIN_FRAME_SIDE))
