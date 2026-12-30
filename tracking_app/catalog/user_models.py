"""The list of models the user added, kept in the data folder."""
from __future__ import annotations

from tracking_app.common.files import read_json, write_json
from tracking_app.config import paths

KINDS = ("models", "ocr")


def read() -> dict[str, list]:
    try:
        data = read_json(paths.user_models_file())
        return {kind: list(data.get(kind, [])) for kind in KINDS}
    except (OSError, ValueError, AttributeError, TypeError):  # No list yet, or a damaged one: keep the bundled models.
        return {kind: [] for kind in KINDS}


def add(kind: str, item: dict) -> None:
    data = read()
    data[kind].append(item)
    write_json(paths.user_models_file(), data)
