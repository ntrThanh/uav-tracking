"""Choosing bundled models and adding the user's own ONNX files."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace

import numpy as np
import pytest

from tracking_app import catalog
from tracking_app.bootstrap import add_plate_reader, build_settings, load_settings
from tracking_app.config import CATALOG, OCR_MODELS, Settings, paths, save_settings
from tracking_app.ocr import create_reader

MODELS = CATALOG.parent / "models"


@pytest.fixture(autouse=True)
def _data_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path / "data")


def _copy(tmp_path, name="mô hình của tôi.onnx", source="vehicle/yolo11n.onnx"):
    if not (MODELS / source).is_file():
        pytest.skip("model not downloaded")
    return shutil.copy(MODELS / source, tmp_path / name)


def test_added_vehicle_model_can_be_chosen_and_run(tmp_path):
    from tracking_app.engine.schema import Frame, FrameMetadata
    from tracking_app.vehicle import create_detector
    path = _copy(tmp_path)
    model_id = catalog.add_detector(path, catalog.VEHICLE)
    assert catalog.add_detector(path, catalog.VEHICLE) == model_id  # Adding twice keeps one entry.
    assert catalog.detector_choices(catalog.VEHICLE)["mô hình của tôi"] == model_id
    assert model_id not in catalog.detector_choices(catalog.PLATE).values()
    assert catalog.vehicle_classes(model_id) == Settings.vehicle_classes
    settings = build_settings({"vehicle_model": model_id, "device": "cpu"})
    image = np.zeros((90, 160, 3), np.uint8)
    detector = create_detector(settings)
    assert detector.detect(Frame(image, FrameMetadata("x", 0, 0.0, 160, 90))).model_id == model_id


def test_wrong_files_are_refused(tmp_path):
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="not a working ONNX"):
        catalog.add_detector(broken, catalog.VEHICLE)
    with pytest.raises(ValueError, match="Ultralytics"):
        catalog.add_detector(MODELS / "reid/osnet_x0_25_msmt17.onnx", catalog.VEHICLE)
    with pytest.raises(ValueError, match="license plates"):
        catalog.add_detector(_copy(tmp_path), catalog.PLATE)
    with pytest.raises(ValueError, match="folder needs"):
        add_plate_reader(broken)
    assert not (paths.DATA_DIR / "models.json").exists()


def test_deleted_or_unknown_model_falls_back_to_the_default(tmp_path):
    path = _copy(tmp_path)
    model_id = catalog.add_detector(path, catalog.VEHICLE)
    save_settings(build_settings({"vehicle_model": model_id, "vehicle_classes": "car"}))
    assert load_settings().vehicle_model == model_id
    (tmp_path / "mô hình của tôi.onnx").unlink()
    loaded = load_settings()
    assert (loaded.vehicle_model, loaded.vehicle_classes) == (Settings.vehicle_model, Settings.vehicle_classes)
    assert model_id not in catalog.detector_choices(catalog.VEHICLE).values()
    with pytest.raises(ValueError, match="Model not found"):
        build_settings({"vehicle_model": "nothing"})


def test_tracker_that_needs_a_missing_package_uses_the_built_in_one(monkeypatch):
    from tracking_app.engine.trackers import registry
    monkeypatch.setitem(registry._PACKAGES, "ocsort_lib", ("no_such_package",))
    save_settings(replace(Settings(), tracker="ocsort_lib"))
    assert load_settings().tracker == "ocsort"


def test_damaged_user_list_keeps_the_bundled_models():
    paths.DATA_DIR.mkdir(parents=True)
    for text in ("{", "[]", json.dumps({"models": [{"model_id": "x"}, 3], "ocr": [1]})):
        (paths.DATA_DIR / "models.json").write_text(text, encoding="utf-8")
        assert Settings.vehicle_model in {model.model_id for model in catalog.registry().models()}
        assert len(catalog.ocr_models()) == 3


@pytest.mark.parametrize("model", catalog.ocr_models(), ids=lambda model: model.label)
def test_every_plate_reader_reads_a_drawn_plate(model):
    import cv2
    plate = np.full((110, 470, 3), 255, np.uint8)
    cv2.putText(plate, "30F-256.58", (18, 75), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 7, cv2.LINE_AA)
    settings = build_settings({**asdict(Settings()), **model.settings, "device": "cpu"})
    assert create_reader(settings).read(plate)[0] == "30F25658"


def test_plate_reader_can_be_added_and_moved_program_folder_is_repaired(tmp_path):
    folder = shutil.copytree(OCR_MODELS / "fast_plate_xs", tmp_path / "my reader")
    model = add_plate_reader(folder / "inference.onnx")
    assert (model.label, model.backend) == ("my reader", "fast_plate_ocr")
    assert add_plate_reader(folder / "inference.onnx") == model
    save_settings(replace(Settings(), **model.settings))
    assert load_settings().ocr_model_dir == str(folder)
    shutil.rmtree(folder)
    assert load_settings().ocr_backend == Settings.ocr_backend
    save_settings(replace(Settings(), ocr_backend="fast_plate_ocr", ocr_model_dir="C:\\old\\ocr\\fast_plate_s"))
    loaded = load_settings()
    assert (loaded.ocr_backend, loaded.ocr_model_dir) == ("fast_plate_ocr", str(OCR_MODELS / "fast_plate_s"))
