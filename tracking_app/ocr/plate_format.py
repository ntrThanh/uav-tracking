"""Plate syntax rules that fix OCR confusions by character position.

OCR models confuse visually similar glyphs (0/O/D, 8/B, 5/S). A plate format knows
which positions hold digits and which hold letters, so it can repair those reads and
tell the caller whether the result is a plausible plate.
"""
from __future__ import annotations

import re
from typing import Callable

# Layouts, after Ministry of Public Security circulars 58/2020 (appendix 04), 24/2023 and 79/2024. Older plates stay
# valid, so all of them are on the road:
#   30F 256.58       car: province, letter, 5 digits (4 on old plates)
#   29-K6 447.43     motorbike: province, letter + digit 1-9, 5 digits (4 on old plates)
#   29-AB 123.45     motorbike since 2023, moped before: province, two letters, 5 digits
#   20LD 226.22      special series, see _SPECIAL_SERIES
#   29-MĐ5 123.45    electric motorbike MĐ1-MĐ9, tractor MK1-MK9: 5 digits
#   80-441-NG-02     foreign car: province, 3-digit country, group, 2 digits (3 on motorbikes)
#   TM 12-34         army: two-letter unit, 4 digits
# Đ is read as D by ``normalize_plate``.

# Circular 51/2025 lists the codes per province; the ones left out below were never assigned or are out of use.
VN_PROVINCES = frozenset(str(code) for code in range(11, 100)) - {"13", "42", "44", "45", "46", "87", "91", "96"}
_SERIES_LETTERS = frozenset("ABCDEFGHKLMNPSTUVXYZ")
# KT army enterprises, LD foreign-invested companies, DA foreign-funded projects, HC limited to restricted areas,
# TD (TĐ) trial vehicles, CD special-purpose machines, RM trailers, MD and MK as written before 2020.
# NG, QT, CV, NN are the foreign groups in the order used by circular 36/2010.
_SPECIAL_SERIES = frozenset({"KT", "LD", "DA", "HC", "TD", "CD", "RM", "MD", "MK", "NG", "QT", "CV", "NN"})
_FOREIGN_GROUPS = frozenset({"NG", "QT", "CV", "NN"})
_ARMY_UNITS = frozenset(
    "AA AB AC AD AN AP AT AV BC BH BK BL BP BS BT BV CA CB CC CH CM CP CV DB HA HB HC HD HE HH HN HQ HT "
    "KA KB KC KD KK KN KP KT KV ND PA PK PM PP PQ PT PX PY QA QB QH TC TH TK TM TN TT VB VK VT".split())

_TO_DIGIT = str.maketrans("ODQUILJZSBGTA", "0000111258674")
_TO_LETTER = str.maketrans("0OQ852467", "DDDBSZAGT")
# Letters that OCR often returns for a digit after the first series letter (29-B5 read as 29-BS).
_DIGIT_LOOKALIKES = frozenset("LZSBGTA")


Formatter = Callable[[str], tuple[str, bool]]


def no_format(text: str) -> tuple[str, bool]:
    return text, True


def vietnam_format(text: str) -> tuple[str, bool]:
    """Return the repaired text and whether it matches a Vietnamese plate layout."""
    fixed = _foreign(text) or _numbered_special(text) or _domestic(text) or _army(text)
    return (fixed, True) if fixed else (text, False)


def _digits(text: str) -> str | None:
    text = text.translate(_TO_DIGIT)
    return text if text.isdigit() else None


def _province(text: str) -> str | None:
    code = _digits(text)
    return code if code in VN_PROVINCES else None


def _foreign(text: str) -> str | None:
    if len(text) not in (9, 10) or text[5:7] not in _FOREIGN_GROUPS:
        return None
    province, country, number = _province(text[:2]), _digits(text[2:5]), _digits(text[7:])
    return province + country + text[5:7] + number if province and country and number else None


def _numbered_special(text: str) -> str | None:
    # MĐ5 and MK5 are the only series with three characters, so a look-alike M (H, N) can be repaired.
    if len(text) != 10 or text[2] not in "MHN" or text[3] not in "DKOQ0":
        return None
    province, number = _province(text[:2]), _digits(text[4:])
    if not province or not number or number[0] == "0":
        return None
    return province + ("MK" if text[3] == "K" else "MD") + number


def _domestic(text: str) -> str | None:
    if not 7 <= len(text) <= 9:
        return None
    province, number = _province(text[:2]), _digits(text[4:])
    if not province or not number:
        return None
    if text[2:4] in _SPECIAL_SERIES and len(number) >= 4:
        return province + text[2:4] + number
    first, second = text[2].translate(_TO_LETTER), text[3]
    if first not in _SERIES_LETTERS and not (first in "RT" and len(number) < 5):  # R, T: trailers, temporary plates.
        return None
    if len(number) < 5:
        # Car with 4 or 5 digits, or motorbike with 4: the character after the letter is always a digit.
        second = _digits(second)
        return province + first + second + number if second else None
    # Nine characters: a motorbike. Its series digit is never 0, so 0 is a misread D.
    if second in "0OQ":
        second = "D"
    elif second.isalpha() and (second not in _SERIES_LETTERS or (second in _DIGIT_LOOKALIKES and first not in "AB")):
        # Two-letter series are issued from AA on, so after a later first letter a look-alike is a digit.
        second = _digits(second)
    return province + first + second + number if second else None


def _army(text: str) -> str | None:
    # Short and without a province code, so allow one repaired digit at most: other words must not become plates.
    if len(text) != 6 or text[:2] not in _ARMY_UNITS or sum(char.isdigit() for char in text[2:]) < 3:
        return None
    number = _digits(text[2:])
    return text[:2] + number if number else None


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
