"""The main window: navigation, language, status line, and the clock that keeps the pages up to date."""
from __future__ import annotations

import logging
import tkinter as tk

from tracking_app import i18n
from tracking_app.bootstrap import Services, create_services, load_settings
from tracking_app.common.native import native_error
from tracking_app.config import TUNING, paths
from tracking_app.i18n import _, error_text

from . import theme
from .context import AppContext
from .live_page import LivePage
from .results_page import ResultsPage
from .settings_form import SettingsForm
from .settings_page import SettingsPage
from .status import FINISHED, status_text
from .update_panel import UpdatePanel
from .widgets import SegmentColors, Segments, text

log = logging.getLogger(__name__)
LARGEST_WINDOW, SMALLEST_WINDOW = (1440, 900), (1040, 660)
SCREEN_MARGIN = (40, 90)


def load_language() -> str:
    try:
        code = paths.language_file().read_text(encoding="utf-8").strip()
    except OSError:
        code = ""
    return code if code in i18n.LANGUAGES else TUNING.ui.default_language


def save_language(code: str) -> None:
    path = paths.language_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")


class DesktopApp:
    def __init__(self, root: tk.Tk, services: Services) -> None:
        i18n.set_language(load_language())
        self.root = root
        self._size_window()
        theme.apply_style(root)
        self.context = AppContext(root, services, SettingsForm(load_settings()))
        self.live = LivePage(self.context, on_started=self._session_started,
                             on_results=lambda: self.show_page("results"))
        self.results = ResultsPage(self.context)
        self.settings = SettingsPage(self.context)
        self.updater = services.updater
        self.update_panel = UpdatePanel(self.context, services.updater, self.close)
        self._pages = {"live": self.live, "results": self.results, "settings": self.settings}
        self._page = "live"
        self._status = tk.StringVar()
        self._last_status = ""
        self._last_warning: str | None = None
        self._ticks = 0
        self._closed = False
        self._build()
        if native_error():
            self.context.say(error_text(native_error()))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(TUNING.ui.poll_ms, self._poll)

    def _size_window(self) -> None:
        screen = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width, height = (min(largest, side - margin)
                         for largest, side, margin in zip(LARGEST_WINDOW, screen, SCREEN_MARGIN))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(min(SMALLEST_WINDOW[0], width), min(SMALLEST_WINDOW[1], height))
        self.root.configure(bg=theme.BG)

    # ---------------------------------------------------------------- widgets
    def _build(self) -> None:
        """Create every widget. Called again after a language change; the pages keep their state."""
        self.root.title(_("Traffic monitor"))
        self._shell = shell = tk.Frame(self.root, bg=theme.BG)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(1, weight=1)
        shell.rowconfigure(0, weight=1)
        self._build_sidebar(shell)
        content = tk.Frame(shell, bg=theme.BG)
        content.grid(row=0, column=1, sticky="nsew", padx=22, pady=18)
        content.columnconfigure(0, weight=1)
        content.rowconfigure(0, weight=1)
        self._frames = {}
        for name, page in self._pages.items():
            self._frames[name] = frame = tk.Frame(content, bg=theme.BG)
            frame.grid(row=0, column=0, sticky="nsew")
            page.build(frame)
        footer = tk.Frame(content, bg=theme.BG)
        footer.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        self._status_label = tk.Label(footer, textvariable=self._status, padx=12, pady=5, font=theme.font(11, "bold"))
        self._status_label.pack(side="left")
        text(footer, self.context.message, bg=theme.BG).pack(side="left", padx=(12, 0))
        self._show_status(self.context.runner.snapshot()["status"])
        self.show_page(self._page)

    def _build_sidebar(self, shell: tk.Frame) -> None:
        sidebar = tk.Frame(shell, bg=theme.SIDEBAR, width=212)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.pack_propagate(False)
        text(sidebar, _("Traffic monitor"), size=17, weight="bold", color=theme.WHITE, bg=theme.SIDEBAR,
             wraplength=170, justify="left").pack(anchor="w", padx=22, pady=(30, 32))
        self._navigation = {}
        for name, page in self._pages.items():
            button = tk.Button(sidebar, text=_(page.title), anchor="w", padx=18, pady=14, bd=0, highlightthickness=0,
                               activebackground=theme.SIDEBAR_ACTIVE, activeforeground=theme.WHITE,
                               font=theme.font(13, "bold"), relief="flat", cursor="hand2",
                               command=lambda target=name: self.show_page(target))
            button.pack(fill="x", padx=10, pady=2)
            self._navigation[name] = button
        colors = SegmentColors(on=theme.SIDEBAR_LANGUAGE, off=theme.SIDEBAR, off_text=theme.SIDEBAR_TEXT,
                               background=theme.SIDEBAR)
        Segments(sidebar, i18n.LANGUAGES, i18n.language(), self.change_language, colors, padx=9,
                 font=theme.font(10, "bold")).pack(side="bottom", padx=8, pady=(10, 20))
        self.update_panel.build(sidebar).pack(side="bottom", fill="x", padx=10)

    def show_page(self, name: str) -> None:
        self._pages[self._page].on_hide()
        self._page = name
        self._frames[name].tkraise()
        for key, button in self._navigation.items():
            button.configure(bg=theme.SIDEBAR_SELECTED if key == name else theme.SIDEBAR,
                             fg=theme.WHITE if key == name else theme.SIDEBAR_TEXT)
        self._pages[name].on_show()

    def change_language(self, code: str) -> None:
        if code == i18n.language():
            return
        i18n.set_language(code)
        save_language(code)
        self.context.say("")
        self._last_warning = None
        self._shell.destroy()
        self._build()

    # ---------------------------------------------------------------- running session
    def _session_started(self, session_id: str) -> None:
        self.results.select(session_id)

    def _show_status(self, status: str) -> None:
        background, foreground = theme.STATUS_COLORS.get(status, theme.STATUS_NORMAL)
        self._status.set(status_text(status))
        self._status_label.configure(bg=background, fg=foreground)
        self.live.set_results(self.results.has_sessions, highlight=status in FINISHED)

    def _poll(self) -> None:
        self._update(self.context.runner.snapshot())
        self.update_panel.update()
        if not self._closed:
            self.root.after(TUNING.ui.poll_ms, self._poll)

    def _update(self, state: dict) -> None:
        self.live.update(state)
        if state["error"]:
            self.context.say(error_text(state["error"]))
        elif state["warning"] and state["warning"] != self._last_warning:
            self.context.say(error_text(state["warning"]))
        self._last_warning = state["warning"]
        self._ticks += 1
        if state["status"] != self._last_status:
            self._status_changed(state)
        elif self._ticks % TUNING.ui.live_refresh_ticks == 0 and self.context.runner.is_active:
            self.results.refresh()

    def _status_changed(self, state: dict) -> None:
        finished = state["status"] == "completed" and self._last_status != ""
        self._last_status = state["status"]
        self.live.refresh_source()
        self.results.refresh_sessions()
        self._show_status(state["status"])
        if finished:
            self.live.show_finished()
            if not state["warning"]:
                self.context.say(_("Done. {count} vehicles.", count=sum(state["vehicles"].values())))

    def close(self) -> None:
        # Let the session thread flush buffered points and evidence and mark the session
        # finished; destroying the window first would kill it mid-write.
        self._closed = True
        self.results.close()
        self.updater.stop(TUNING.ui.close_timeout_s)
        runner = self.context.runner
        runner.stop()
        if runner.is_active:
            self.context.say(_("Saving the session..."))
            with self.context.busy():
                if not runner.join(TUNING.ui.close_timeout_s):
                    log.warning("Session did not stop within %g s; closing anyway, it may be left unfinished.",
                                TUNING.ui.close_timeout_s)
        self.root.destroy()


def run_app(message: str = "") -> None:
    """``message`` is shown in the status line, for example after an update."""
    root = tk.Tk()
    app = DesktopApp(root, create_services())
    if message:
        app.context.say(_(message))
    root.mainloop()
