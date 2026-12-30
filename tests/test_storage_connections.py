import sqlite3

import pytest

from tracking_app.storage import SessionStore


def test_connections_are_closed_after_use(tmp_path):
    """Windows refuses to delete or move a file that is still open."""
    store = SessionStore(tmp_path / "sessions.sqlite3")
    with store._db() as db:
        db.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")


def test_failed_write_is_rolled_back_and_closed(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    with pytest.raises(RuntimeError):
        with store._db() as db:
            db.execute("INSERT INTO sessions(id,source_kind,source_label,started_at,status,settings_json) "
                       "VALUES('a','video','v','now','starting','{}')")
            raise RuntimeError
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")
    assert store.sessions() == []
