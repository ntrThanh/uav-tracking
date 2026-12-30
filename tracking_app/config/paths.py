"""Where the program and its data live. Read ``paths.DATA_DIR`` when it is needed instead of copying it."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
CATALOG = APP_DIR / "models.json"
OCR_MODELS = APP_DIR / "models/ocr"
DEFAULTS = Path(__file__).resolve().parent / "defaults"
PACKAGE_NAME = "GiamSatGiaoThong"  # Same name as in installer/app.spec.


def data_dir() -> Path:
    """Source runs keep results in the repo. The packaged app uses the per-user folder, because the
    program folder may be read-only or replaced by a newer version."""
    if not getattr(sys, "frozen", False):
        return ROOT / "outputs/tracking_app"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / PACKAGE_NAME


DATA_DIR = data_dir()


def settings_file() -> Path:
    return DATA_DIR / "settings.json"


def user_models_file() -> Path:
    return DATA_DIR / "models.json"


def sessions_file() -> Path:
    return DATA_DIR / "sessions.sqlite3"


def language_file() -> Path:
    return DATA_DIR / "language.txt"
