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
