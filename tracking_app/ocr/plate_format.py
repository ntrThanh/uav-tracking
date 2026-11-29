"""Plate syntax rules that fix OCR confusions by character position.

OCR models confuse visually similar glyphs (0/O/D, 8/B, 5/S). A plate format knows
which positions hold digits and which hold letters, so it can repair those reads and
tell the caller whether the result is a plausible plate.
"""
from __future__ import annotations

import re
from typing import Callable

# Vietnamese plates: 2-digit province code, a series of one or two letters or a letter
# followed by a digit, then 4 or 5 serial digits. Examples: 51A12345, 59X112345, 30LD1234.
_VN_PATTERN = re.compile(r"^\d{2}(?:[A-Z]{1,2}|[A-Z]\d)\d{4,5}$")
_TO_DIGIT = str.maketrans("ODQUILJZSBGTA", "0000111258674")
# Vietnamese series letters never use I, O, Q, W, J or R.
_TO_LETTER = str.maketrans("0OQ852467", "DDDBSZAGT")
# Position 3 holds a letter or a digit; letters never used in a series must be digits.
_UNUSED_LETTER_TO_DIGIT = str.maketrans("IOQJ", "1001")
# Two-letter series that exist on Vietnamese plates (MPS circulars 58/2020, 24/2023):
# LD foreign-invested enterprises and leased foreign vehicles, DA foreign-invested
# projects, KT military-run economic enterprises, HC vehicles limited to restricted areas,
# MD (MĐ) electric motorbikes, TD (TĐ) domestically assembled vehicles on trial,
# NG diplomatic, NN foreign organisations and residents, QT international organisations,
# CV technical and administrative staff of foreign missions. Đ is read as D by
# ``normalize_plate``. Any other letter pair at positions 3-4 is treated as an OCR misread
# of a digit at position 4 (51AS2345 -> 51A52345). Extend this set when a deployment
# sees other real series (for example two-letter moped series in some provinces).
VN_TWO_LETTER_SERIES = frozenset({"LD", "DA", "KT", "HC", "MD", "TD", "NG", "NN", "QT", "CV"})

Formatter = Callable[[str], tuple[str, bool]]


def no_format(text: str) -> tuple[str, bool]:
    return text, True


def vietnam_format(text: str) -> tuple[str, bool]:
    """Return the repaired text and whether it matches the Vietnamese plate syntax."""
    if not 7 <= len(text) <= 9:
        return text, False
    series = text[2].translate(_TO_LETTER)
    fourth = text[3].translate(_UNUSED_LETTER_TO_DIGIT)
    if fourth.isalpha() and series + fourth not in VN_TWO_LETTER_SERIES:
        fourth = fourth.translate(_TO_DIGIT)
    fixed = text[:2].translate(_TO_DIGIT) + series + fourth + text[4:].translate(_TO_DIGIT)
    if not _VN_PATTERN.match(fixed) or (fixed[3].isalpha() and fixed[2:4] not in VN_TWO_LETTER_SERIES):
        return text, False
    return fixed, True


_FORMATS: dict[str, Formatter] = {"none": no_format, "vn": vietnam_format}


def register_format(name: str, formatter: Formatter) -> None:
    if name in _FORMATS:
        raise ValueError(f"Plate format already registered: {name}")
    _FORMATS[name] = formatter


def available_formats() -> tuple[str, ...]:
    return tuple(sorted(_FORMATS))


def get_format(name: str) -> Formatter:
    try:
        return _FORMATS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown plate format: {name}") from exc
