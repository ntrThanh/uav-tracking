"""SQLite persistence and Excel export for sessions, tracks and plate reads."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from shutil import copy2
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .counting import CountLine
from .i18n import _, class_label

EVIDENCE_KINDS = ("vehicle", "plate", "trajectory", "speeding")


def read_image(path: str | Path) -> np.ndarray | None:
    """cv2.imread cannot open paths with Vietnamese characters on Windows, so read the bytes first."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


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
            if "source_uri" not in {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}:
                db.execute("ALTER TABLE sessions ADD COLUMN source_uri TEXT")

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """Commit on success, roll back on error, and always close: Windows cannot move or delete an open file."""
        db = sqlite3.connect(self.path, timeout=10)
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
                       "VALUES(?,?,?,?,?,?,?)", (session_id, kind, label, started, "starting", settings_json, source_uri))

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

    def rows(self, session_id: str, by_track: bool = False, chunk: int = 4096) -> Iterator[list[tuple]]:
        """Chunks of (frame, time, track, x1, y1, x2, y2, class, confidence), so long sessions stay out of memory."""
        order = "track_id, frame_id" if by_track else "frame_id, track_id"
        with self._db() as db:
            cursor = db.cursor()
            cursor.row_factory = None
            cursor.execute(f"""SELECT frame_id,video_time,track_id,x1,y1,x2,y2,class_name,confidence
                FROM points WHERE session_id=? ORDER BY {order}""", (session_id,))
            while rows := cursor.fetchmany(chunk):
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

    # ------------------------------------------------------------------ session images and heatmaps
    def session_image_path(self, session_id: str, name: str) -> Path:
        """Session-level image (not tied to a track), e.g. the background frame or a saved heatmap."""
        if not session_id.isalnum() or not name.replace("_", "").isalnum():
            raise ValueError("Invalid session image identifier")
        return self.path.parent / "evidence" / session_id / f"{name}.jpg"

    def save_session_image(self, session_id: str, name: str, image: np.ndarray) -> Path:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError("Could not encode session image")
        target = self.session_image_path(session_id, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(encoded.tobytes())
        temporary.replace(target)
        return target

    def session_classes(self, session_id: str) -> list[str]:
        with self._db() as db:
            rows = db.execute("SELECT DISTINCT class_name FROM points WHERE session_id=? ORDER BY class_name",
                              (session_id,)).fetchall()
        return [row["class_name"] for row in rows]

    def heatmap_points(self, session_id: str):
        from .heatmap import TrackPoints
        with self._db() as db:
            rows = db.execute("""SELECT track_id, video_time, x, y, y2 - y1, class_name FROM points
                WHERE session_id=? ORDER BY track_id, frame_id""", (session_id,)).fetchall()
        return TrackPoints.from_rows([tuple(row) for row in rows])

    def heatmap_background(self, session_id: str) -> tuple[np.ndarray | None, tuple[int, int]]:
        """A full frame of the session to draw on, and the frame size (width, height).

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
        return None, (max(width, 64), max(height, 64))

    def build_heatmap(self, session_id: str, options, legend: bool = True):
        """Compute and render one heatmap of a session; returns (HeatmapResult, BGR image)."""
        from .heatmap import compute, render
        background, size = self.heatmap_background(session_id)
        result = compute(self.heatmap_points(session_id), size, options, drop_bottom_edge=background is not None)
        return result, render(result, background, legend)

    def export_excel(self, session_id: str, target: Path) -> Path:
        from .excel import write_xlsx
        summary = [[_("Track ID"), _("License plate"), _("OCR confidence"), _("Vehicle type"), _("Start (s)"),
                    _("End (s)"), _("Points"), _("Speed (km/h)"), _("Max speed (km/h)"), _("Speeding"),
                    _("Trajectory image"), _("Vehicle image"), _("Plate image"), _("Speeding image")]]
        violations = [[_("Track ID"), _("License plate"), _("Vehicle type"), _("Max speed (km/h)"), _("Limit (km/h)"),
                       _("Frame"), _("Time (s)"), _("Speeding image"), _("Plate image")]]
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
            summary.append([item["track_id"], item["plate"], item["plate_confidence"], class_label(item["class_name"]),
                            item["first_time"], item["last_time"], item["points"],
                            speed(item["speed_kmh"]), speed(item["max_speed_kmh"]),
                            _("Yes") if item["speeding"] else None, *image_paths])
            if item["speeding"]:
                record = images.get("speeding", {})
                violations.append([item["track_id"], item["plate"], class_label(item["class_name"]),
                                   speed(item["max_speed_kmh"]), item["limit_kmh"], record.get("frame_id"),
                                   record.get("video_time"), image_paths[3], image_paths[2]])
        detail = [[_("Track ID"), _("License plate"), _("Frame"), _("Time (s)"), "X", "Y", "X1", "Y1", "X2", "Y2", _("Vehicle type"), _("Confidence")]]
        for item in tracks:
            for point in self.points(session_id, item["track_id"]):
                detail.append([item["track_id"], item["plate"], point["frame_id"], point["video_time"],
                               point["x"], point["y"], point["x1"], point["y1"], point["x2"], point["y2"],
                               class_label(point["class_name"]), point["confidence"]])
        heatmaps = self._heatmap_sheet(session_id, target, evidence_target) if tracks else [[_("No trajectory points")]]
        return write_xlsx(target, [(_("Vehicles"), summary), (_("Speeding"), violations), (_("Trajectory"), detail),
                                   (_("Heatmap"), heatmaps), (_("Flow"), self._flow_sheet(session_id))])

    def _flow_sheet(self, session_id: str) -> list[list]:
        from .counting import native_error
        from .exports import flow
        if native_error():
            return [[native_error()]]
        summary = flow(self, session_id)
        counts = lambda cell: [cell[0], cell[1], cell[2]] if summary.line else [cell[0]]  # noqa: E731
        names = [_("Vehicles"), _("Direction 1"), _("Direction 2")][:3 if summary.line else 1]
        rows: list[list] = [[_("Vehicle type"), *names]]
        rows += [[class_label(name), *counts(cell)] for name, *cell in summary.totals]
        rows += [[_("Total"), *counts(summary.total)], [], [_("Time (s)"), *names]]
        return rows + [[start, *counts(cell)] for start, cell in summary.bins]

    def _heatmap_sheet(self, session_id: str, target: Path, folder: Path) -> list[list]:
        """One image per analysis mode next to the workbook, and each map summed over a coarse
        grid of the frame so zones can be compared or charted in the spreadsheet."""
        from .heatmap import MODE_LABELS, MODES, HeatmapOptions, zone_table
        rows: list[list] = [[_("Mode"), _("Unit"), _("Tracks"), _("Points"), _("Total"), _("Peak X"), _("Peak Y"), _("Image")]]
        tables = []
        folder.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            result, image = self.build_heatmap(session_id, HeatmapOptions(mode=mode))
            destination = folder / f"heatmap_{mode}.jpg"
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                destination.write_bytes(encoded.tobytes())
            stats = result.stats
            peak = stats.get("peak_xy", (None, None))
            total = round(stats["total"], 1) if "total" in stats else None
            rows.append([_(MODE_LABELS[mode]), _(stats["unit"]), stats["tracks"], stats["points"], total,
                         peak[0], peak[1], str(destination.relative_to(target.parent)) if ok else None])
            tables.append((mode, zone_table(result)))
        for mode, table in tables:
            unit = _("max vehicles in zone") if mode == "flow" else _("vehicle-seconds in zone")
            rows += [[], [f"{_(MODE_LABELS[mode])}: {unit}"], *table]
        return rows
