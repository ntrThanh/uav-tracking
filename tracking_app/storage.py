"""SQLite persistence and Excel export for sessions, tracks and plate reads."""
from __future__ import annotations

import json
import sqlite3
from shutil import copy2
from pathlib import Path

import cv2
import numpy as np


EVIDENCE_KINDS = ("vehicle", "plate", "trajectory", "speeding")


class SessionStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, source_kind TEXT NOT NULL, source_label TEXT NOT NULL,
                    started_at TEXT NOT NULL, ended_at TEXT, status TEXT NOT NULL,
                    error TEXT, settings_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS points (
                    session_id TEXT NOT NULL, track_id INTEGER NOT NULL, frame_id INTEGER NOT NULL,
                    video_time REAL NOT NULL, x REAL NOT NULL, y REAL NOT NULL,
                    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                    class_name TEXT NOT NULL, confidence REAL NOT NULL,
                    PRIMARY KEY (session_id, track_id, frame_id)
                );
                CREATE TABLE IF NOT EXISTS plates (
                    session_id TEXT NOT NULL, track_id INTEGER NOT NULL, plate TEXT NOT NULL,
                    confidence REAL NOT NULL, first_frame INTEGER NOT NULL,
                    PRIMARY KEY (session_id, track_id)
                );
                CREATE TABLE IF NOT EXISTS evidence (
                    session_id TEXT NOT NULL, track_id INTEGER NOT NULL, kind TEXT NOT NULL,
                    frame_id INTEGER NOT NULL, video_time REAL NOT NULL, confidence REAL NOT NULL,
                    path TEXT NOT NULL,
                    PRIMARY KEY (session_id, track_id, kind)
                );
                CREATE TABLE IF NOT EXISTS speeds (
                    session_id TEXT NOT NULL, track_id INTEGER NOT NULL,
                    speed_kmh REAL NOT NULL, max_speed_kmh REAL NOT NULL, limit_kmh REAL NOT NULL,
                    speeding INTEGER NOT NULL, frame_id INTEGER NOT NULL, video_time REAL NOT NULL,
                    PRIMARY KEY (session_id, track_id)
                );
                CREATE INDEX IF NOT EXISTS idx_points_session ON points(session_id, frame_id);
            """)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        # Fewer fsyncs; a crash can lose the last transaction but cannot corrupt the database.
        db.execute("PRAGMA synchronous=NORMAL")
        return db

    def start(self, session_id: str, kind: str, label: str, started: str, settings_json: str) -> None:
        with self._db() as db:
            db.execute("INSERT INTO sessions(id,source_kind,source_label,started_at,status,settings_json) VALUES(?,?,?,?,?,?)",
                       (session_id, kind, label, started, "starting", settings_json))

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
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Could not encode evidence image")
        relative = Path("evidence") / session_id / f"{track_id}_{kind}.jpg"
        target = self.path.parent / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(target)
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
            rows = db.execute("SELECT * FROM sessions ORDER BY started_at DESC LIMIT 100").fetchall()
        return [dict(row) for row in rows]

    def session_settings(self, session_id: str) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT settings_json FROM sessions WHERE id=?", (session_id,)).fetchone()
        return json.loads(row["settings_json"]) if row else None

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

    def export_excel(self, session_id: str, target: Path) -> Path:
        from .excel import write_xlsx
        summary = [["Track ID", "License plate", "OCR confidence", "Vehicle type", "Start (s)",
                    "End (s)", "Points", "Speed (km/h)", "Max speed (km/h)", "Speeding",
                    "Trajectory image", "Vehicle image", "Plate image", "Speeding image"]]
        violations = [["Track ID", "License plate", "Vehicle type", "Max speed (km/h)", "Limit (km/h)",
                       "Frame", "Time (s)", "Speeding image", "Plate image"]]
        tracks = self.tracks(session_id)
        evidence_target = target.with_name(f"{target.stem}_evidence")
        for item in tracks:
            images = self.evidence(session_id, item["track_id"])
            image_paths = []
            for kind in ("trajectory", "vehicle", "plate", "speeding"):
                source = images.get(kind, {}).get("path")
                if source and source.is_file():
                    destination = evidence_target / source.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    copy2(source, destination)
                    image_paths.append(str(destination.relative_to(target.parent)))
                else:
                    image_paths.append(None)
            speed = lambda value: round(value, 1) if value is not None else None  # noqa: E731
            summary.append([item["track_id"], item["plate"], item["plate_confidence"], item["class_name"],
                            item["first_time"], item["last_time"], item["points"],
                            speed(item["speed_kmh"]), speed(item["max_speed_kmh"]),
                            "Yes" if item["speeding"] else None, *image_paths])
            if item["speeding"]:
                record = images.get("speeding", {})
                violations.append([item["track_id"], item["plate"], item["class_name"],
                                   speed(item["max_speed_kmh"]), item["limit_kmh"], record.get("frame_id"),
                                   record.get("video_time"), image_paths[3], image_paths[2]])
        detail = [["Track ID", "License plate", "Frame", "Time (s)", "X", "Y", "X1", "Y1", "X2", "Y2", "Vehicle type", "Confidence"]]
        for item in tracks:
            for point in self.points(session_id, item["track_id"]):
                detail.append([item["track_id"], item["plate"], point["frame_id"], point["video_time"],
                               point["x"], point["y"], point["x1"], point["y1"], point["x2"], point["y2"],
                               point["class_name"], point["confidence"]])
        return write_xlsx(target, [("Vehicles", summary), ("Speeding", violations), ("Trajectory", detail)])
