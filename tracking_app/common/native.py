"""Access to the Rust module that counts, writes text files and encodes video."""
from __future__ import annotations

try:
    from tracking_app import traffic_core
except ImportError as exc:  # Not built yet, or built for another system.
    traffic_core = None
    _reason = str(exc)


def native_error() -> str | None:
    if traffic_core is None:
        return f"The Rust module is not built. Run: python -m tracking_app.build_native ({_reason})"
    return None


def native():
    if traffic_core is None:
        raise RuntimeError(native_error())
    return traffic_core
