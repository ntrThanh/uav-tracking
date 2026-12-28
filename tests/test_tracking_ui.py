"""Exercise the desktop widgets without cameras, model weights or real session data."""
from __future__ import annotations

import tkinter as tk

import numpy as np
import pytest

from tracking_app import config
from tracking_app.ui import desktop, speed_calibration


@pytest.fixture
def app(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(desktop, "DATA_DIR", tmp_path)
    try:
        yield desktop.DesktopApp(root)
    finally:
        root.destroy()


def test_live_controls_share_values_with_settings(app):
    for box, options, key in zip(app.model_selectors, (config.CCTV_MODELS, config.CCTV_TRACKERS),
                                 ("vehicle_model", "tracker"), strict=True):
        for i, (model_id, display) in enumerate(options.items()):
            box.current(i)
            box.event_generate("<<ComboboxSelected>>")
            assert app.vars[key].get() == model_id
            assert box.get() == display
        app.vars[key].set(next(iter(options)))
        assert box.get() == next(iter(options.values()))

    interval = app.vars["plate_interval"]
    app.ocr_toggle.invoke()
    assert interval.get() == "5"
    interval.set("")
    interval.set("7")
    app.ocr_toggle.invoke()
    assert interval.get() == "0"
    app.ocr_toggle.invoke()
    assert interval.get() == "7"


def test_first_frame_and_session_controls_follow_source(app, monkeypatch):
    reads = []

    def read_frame(kind, path, seconds):
        reads.append((kind, path, seconds))
        return np.full((36, 64, 3), (10, 20, 30), dtype=np.uint8)

    monkeypatch.setattr(speed_calibration, "grab_frame", read_frame)
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kwargs: "street.mp4")
    app.preview_label.open_button.invoke()
    assert app.preview_label.image.getpixel((0, 0)) == (30, 20, 10)
    app.source_buttons[0].invoke()
    assert app.uri.get() == "street.mp4"

    app._set_status("running")
    assert app.start_button.instate(["disabled"])
    assert app.stop_button.instate(["!disabled"])
    assert all(box.instate(["disabled"]) for box in app.model_selectors)
    app.source_buttons[1].invoke()
    assert app.kind.get() == "video"

    app._set_status("completed")
    app.source_buttons[1].invoke()
    assert app.uri.get() == "" and app.preview_label.image is None
    assert app.preview_label.source == "rtsp"
    app.source_buttons[2].invoke()
    assert app.kind.get() == "usb" and app.uri.get() == "0"
    assert reads == [("video", "street.mp4", 0)]
    assert app.start_button.instate(["!disabled"])
    assert app.stop_button.instate(["disabled"])
    assert all(box.instate(["readonly", "!disabled"]) for box in app.model_selectors)
