"""Entry point of the packaged desktop app. Double-click opens the window; there is no console.

Updates restart the program with --finish-update, --updated or --update-failed.

--self-test VIDEO runs the real pipeline without a window, once per tracker, and writes a report. It is used to
check a built package.
"""
from __future__ import annotations

import logging
import multiprocessing
import sys
import traceback
from pathlib import Path

SAMPLE_PLATE = "51F97022"
# Arguments that tracking_app/updates/installation.py passes to the installed program.
UPDATE_MESSAGES = {"--updated": "Updated to the new version.",
                   "--update-failed": "The update failed. The old version was kept."}


def sample_plate():
    """A drawn one-line plate, so no real plate has to be shipped."""
    import cv2
    import numpy as np

    image = np.full((60, 260, 3), 235, np.uint8)
    cv2.rectangle(image, (2, 2), (257, 57), (20, 20, 20), 2)
    cv2.putText(image, "51F-970.22", (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 3, cv2.LINE_AA)
    return image


def self_test(video: str, report: str) -> int:
    import tempfile
    from dataclasses import replace

    from tracking_app import catalog
    from tracking_app.bootstrap import build_settings
    from tracking_app.config import TUNING, paths
    from tracking_app.counting import CountLine
    from tracking_app.engine.trackers import available_trackers
    from tracking_app.engine.trackers.registry import is_installed
    from tracking_app.ocr import create_reader
    from tracking_app.reporting import FORMATS, export_session
    from tracking_app.sessions import SessionRunner
    from tracking_app.storage import SessionStore

    lines, failed = [f"data folder: {paths.DATA_DIR}"], False
    base = build_settings({})
    runs = [replace(base, tracker=name) for name in available_trackers() if is_installed(name)]
    runs += [replace(base, vehicle_model=model_id, vehicle_classes=catalog.vehicle_classes(model_id))
             for model_id in TUNING.ui.scenes.values() if model_id != base.vehicle_model]
    with tempfile.TemporaryDirectory(prefix="kiểm tra ") as folder:
        store = SessionStore(Path(folder) / "sessions.sqlite3")
        for settings in runs:
            runner = SessionRunner(store)
            session = runner.start("video", video, settings, "self-test")
            finished = runner.join(300)
            state = runner.snapshot()
            tracks = len(store.tracks(session))
            # The drone model often finds nothing in street video, so only the default model must find vehicles.
            good = (finished and not state["error"] and state["frames"] > 0
                    and (tracks > 0 or settings.vehicle_model != base.vehicle_model))
            failed |= not good
            lines.append(f"{'OK  ' if good else 'FAIL'} {settings.vehicle_model} + {settings.tracker}: "
                         f"{state['frames']} frames, {tracks} tracks, {state['error'] or 'no error'}")
        for model in catalog.ocr_models():
            text = (create_reader(replace(base, **model.settings)).read(sample_plate()) or ("",))[0]
            good = text == SAMPLE_PLATE
            failed |= not good
            lines.append(f"{'OK  ' if good else 'FAIL'} plate reader {model.label}: {text or None}")
        session = next(row["id"] for row in store.sessions() if store.time_range(row["id"]))
        store.set_count_line(session, CountLine(0.0, 0.5, 1.0, 0.5))
        for path in export_session(store, session, Path(folder) / "kết quả", FORMATS):
            lines.append(f"OK   {path.name}: {path.stat().st_size} bytes")
        # Written before the folder is deleted: on Windows that fails if the app left a file open.
        Path(report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    import tkinter
    root = tkinter.Tk()
    lines.append(f"OK   Tk {root.tk.call('info', 'patchlevel')}")
    root.destroy()
    Path(report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(failed)


def finish_update(program: str, old_process: str) -> int:
    """Runs in the unpacked new version: put it in place of the old one and start it."""
    from tracking_app.updates import Installation
    Installation(Path(program), Path(sys.executable).name).finish(int(old_process))
    return 0


def after_update(outcome: str, finisher: str) -> str:
    """Delete the leftovers without delaying the window; returns the message to show."""
    import threading

    from tracking_app.updates import current_installation
    threading.Thread(target=current_installation().clean_after, args=(int(finisher),), daemon=True).start()
    return UPDATE_MESSAGES[outcome]


def main() -> int:
    multiprocessing.freeze_support()
    if len(sys.argv) == 4 and sys.argv[1] == "--self-test":
        try:
            return self_test(sys.argv[2], sys.argv[3])
        except Exception:
            with open(sys.argv[3], "a", encoding="utf-8") as report:
                report.write(traceback.format_exc())
            return 1
    log_path = None
    try:
        from tracking_app.config import paths
        paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
        log_path = paths.DATA_DIR / "app.log"
        logging.basicConfig(filename=log_path, encoding="utf-8", level=logging.WARNING,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        if len(sys.argv) == 4 and sys.argv[1] == "--finish-update":
            return finish_update(*sys.argv[2:])
        message = after_update(*sys.argv[1:]) if len(sys.argv) == 3 and sys.argv[1] in UPDATE_MESSAGES else ""
        from tracking_app.ui import run_app
        run_app(message)
        return 0
    except Exception as exc:
        logging.exception("The app stopped")
        try:
            import tkinter as tk
            from tkinter import messagebox
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Không mở được ứng dụng",
                                 f"Ứng dụng gặp lỗi và phải dừng:\n{exc}\n\nChi tiết được lưu tại:\n{log_path}")
            root.destroy()
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
