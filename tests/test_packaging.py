"""Behaviour the double-click package relies on."""
import json
from pathlib import Path

import cv2
import numpy as np

from tracking_app.bootstrap import load_settings
from tracking_app.common.images import read_image
from tracking_app.config import Settings, paths
from tracking_app.engine.trackers import Tracker


def test_stale_ocr_folders_fall_back_to_the_bundled_ones(tmp_path, monkeypatch):
    saved = {"ocr_model_dir": str(tmp_path / "moved/rec"), "ocr_detection_dir": str(tmp_path / "moved/det")}
    (tmp_path / "settings.json").write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    settings = load_settings()
    assert settings.ocr_model_dir == Settings.ocr_model_dir
    assert settings.ocr_detection_dir == Settings.ocr_detection_dir


def test_packaged_app_writes_outside_the_program_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paths.sys, "frozen", True, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert paths.data_dir() == tmp_path / "GiamSatGiaoThong"


def test_read_image_accepts_vietnamese_paths(tmp_path: Path):
    path = tmp_path / "biển số.png"
    path.write_bytes(cv2.imencode(".png", np.full((4, 6, 3), 90, np.uint8))[1].tobytes())
    assert read_image(path).shape == (4, 6, 3)
    assert read_image(tmp_path / "không có.png") is None


def test_appearance_trackers_run_without_pytorch():
    frame = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    dets = np.array([[20, 20, 80, 120, 0.9, 1], [-10, -10, -2, -2, 0.9, 1]], dtype=float)
    for name in ("deepsort", "botsort"):
        tracker = Tracker(name, None, (1,))
        features = tracker.front_end.encoder.encode(frame, dets[:, :4])
        assert features.shape == (2, 512)
        assert np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-5)
        for _ in range(4):
            tracks = tracker.update(dets[:1], frame)
        assert len(tracks) == 1
