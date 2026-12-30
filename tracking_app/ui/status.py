"""Names of the session states."""
from __future__ import annotations

from tracking_app.i18n import _

STATUS_LABELS = {"idle": "Ready", "starting": "Starting", "running": "Running", "stopping": "Stopping",
                 "stopped": "Stopped", "completed": "Completed", "failed": "Error"}
FINISHED = ("completed", "stopped")


def status_text(status: str) -> str:
    return _(STATUS_LABELS.get(status, status))
