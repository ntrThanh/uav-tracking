"""Version and update button at the bottom of the sidebar."""
from __future__ import annotations

import tkinter as tk
import webbrowser
from collections.abc import Callable
from tkinter import messagebox

from tracking_app.config import TUNING
from tracking_app.i18n import _
from tracking_app.updates import Updater, UpdateState

from . import theme
from .context import AppContext
from .widgets import text

MEGABYTE = 1_000_000


class UpdatePanel:
    def __init__(self, context: AppContext, updater: Updater, close: Callable[[], None]) -> None:
        self._context, self._updater, self._close = context, updater, close
        self._shown: UpdateState | None = None
        self._asked = False  # The user pressed the button, so failures are worth a message.
        if TUNING.updates.check_on_start and updater.can_install:
            updater.check()

    def build(self, parent: tk.Misc) -> tk.Frame:
        frame = tk.Frame(parent, bg=theme.SIDEBAR)
        self._button = tk.Button(frame, anchor="w", padx=14, pady=8, bd=0, highlightthickness=0, relief="flat",
                                 cursor="hand2", font=theme.font(10, "bold"), wraplength=160, justify="left",
                                 activebackground=theme.SIDEBAR_ACTIVE, activeforeground=theme.WHITE,
                                 disabledforeground=theme.SIDEBAR_TEXT, command=self._pressed)
        self._button.pack(fill="x")
        text(frame, _("Version {version}", version=self._updater.version), size=9, color=theme.SIDEBAR_TEXT,
             bg=theme.SIDEBAR).pack(anchor="w", padx=14, pady=(4, 0))
        self._shown = None
        self.update()
        return frame

    def update(self) -> None:
        state = self._updater.state
        if state == self._shown:
            return
        before, self._shown = self._shown, state
        highlighted = state.status in ("available", "ready") or (state.status == "failed" and state.release)
        self._button.configure(text=self._label(state), bg=theme.ACCENT if highlighted else theme.SIDEBAR,
                               fg=theme.WHITE if highlighted else theme.SIDEBAR_TEXT,
                               state="disabled" if state.status in ("checking", "downloading") else "normal")
        if before is not None and before.status != state.status:
            self._finished(state)

    def _label(self, state: UpdateState) -> str:
        if state.status == "checking":
            return _("Checking...")
        if state.status == "downloading":
            return _("Downloading {percent}%", percent=int(state.fraction * 100))
        if state.status == "ready":
            return _("Restart to update")
        if state.release:
            return _("Update to {version}", version=state.release.version)
        return _("Check for updates")

    def _finished(self, state: UpdateState) -> None:
        if state.status == "failed" and self._asked:
            self._context.show_error(_("Update"), state.error)
        elif state.status == "current" and self._asked:
            self._context.say(_("You have the latest version."))
        elif state.status == "ready":
            self._restart()
        if state.status not in ("checking", "downloading"):
            self._asked = False

    def _pressed(self) -> None:
        state = self._updater.state
        self._asked = True
        if state.status == "ready":
            self._restart()
        elif state.release is None:
            self._updater.check()
        elif not self._updater.can_install:
            webbrowser.open(state.release.page)
        elif messagebox.askokcancel(_("Update"), _("Download version {version} ({size} MB)?",
                                                   version=state.release.version,
                                                   size=round(state.release.size / MEGABYTE)),
                                    parent=self._context.root):
            self._updater.download()

    def _restart(self) -> None:
        question = (_("A video is being analyzed. Stop it and restart to finish the update?")
                    if self._context.runner.is_active else _("Restart now to finish the update?"))
        if not messagebox.askyesno(_("Update"), question, parent=self._context.root):
            return
        try:
            self._updater.restart()
        except OSError as exc:
            self._context.show_error(_("Update"), exc)
            return
        self._close()
