"""Times as people read them."""
from __future__ import annotations

from datetime import datetime

from tracking_app.i18n import _

WALL_CLOCK_FROM = 1e9  # Cameras store wall clock time, videos the seconds since their start.


def duration_label(seconds: float) -> str:
    if seconds >= 3600 and seconds % 3600 == 0:
        return _("{n} h", n=round(seconds / 3600))
    if seconds >= 60 and seconds % 60 == 0:
        return _("{n} min", n=round(seconds / 60))
    return _("{n} s", n=round(seconds))


def clock(seconds: float) -> str:
    seconds = round(seconds)
    hours, minutes, rest = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{hours}:{minutes:02}:{rest:02}" if hours else f"{minutes}:{rest:02}"


def moment(seconds: float) -> str:
    return f"{datetime.fromtimestamp(seconds):%H:%M:%S}" if seconds > WALL_CLOCK_FROM else clock(seconds)


def time_span(first: float, last: float) -> str:
    return f"{moment(first)} - {moment(last)}"
