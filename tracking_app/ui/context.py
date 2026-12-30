"""What the pages share. Pages talk to each other only through the window that owns them."""
from __future__ import annotations

import tkinter as tk
from collections.abc import Iterator
from contextlib import contextmanager
from tkinter import messagebox

from tracking_app.bootstrap import Services
from tracking_app.i18n import error_text

from .settings_form import SettingsForm


class AppContext:
    def __init__(self, root: tk.Tk, services: Services, form: SettingsForm) -> None:
        self.root = root
        self.store = services.store
        self.runner = services.runner
        self.form = form
        self.message = tk.StringVar(root)

    def say(self, message: str) -> None:
        self.message.set(message)

    def show_error(self, title: str, error: BaseException | str) -> None:
        messagebox.showerror(title, error_text(str(error)), parent=self.root)

    @contextmanager
    def busy(self) -> Iterator[None]:
        """Show a waiting cursor while a slow step runs."""
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            yield
        finally:
            self.root.configure(cursor="")
