"""Translate interface text, class names and error messages into the chosen language."""
from __future__ import annotations

import re
from pathlib import Path

from tracking_app.common.files import read_json

SOURCE_LANGUAGE = "en"
_CLASS_LABELS = "class_labels"
_FOLDER = Path(__file__).resolve().parent
_CATALOGS: dict[str, dict] = {path.stem: read_json(path) for path in sorted(_FOLDER.glob("*.json"))
                              if path.stem != _CLASS_LABELS}
CLASSES: dict[str, str] = read_json(_FOLDER / f"{_CLASS_LABELS}.json")
LANGUAGES = {**{code: catalog["name"] for code, catalog in _CATALOGS.items()}, SOURCE_LANGUAGE: "English"}
_language = SOURCE_LANGUAGE


def set_language(code: str) -> None:
    global _language
    if code not in LANGUAGES:
        raise ValueError(f"Unknown language: {code}")
    _language = code


def language() -> str:
    return _language


def translations(code: str) -> dict[str, str]:
    """English text -> text in this language; empty for English."""
    return _CATALOGS.get(code, {}).get("text", {})


def _(text: str, **values) -> str:
    text = translations(_language).get(text, text)
    return text.format(**values) if values else text


def class_label(name: str) -> str:
    """Display name of a detector class; files for other programs keep the original name."""
    return _(CLASSES[name]) if name in CLASSES else name


def error_text(message: str) -> str:
    """Translate a message raised by code that knows nothing about languages."""
    if message in translations(_language):
        return _(message)
    for pattern, template in _CATALOGS.get(_language, {}).get("errors", []):
        match = re.fullmatch(pattern, message, re.DOTALL)
        if match:
            return template.format(*match.groups())
    return message
