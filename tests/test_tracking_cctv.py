"""Desktop CCTV model contracts and independent tracking without the plate stage."""
import csv
import sys
from shutil import copyfile
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tracking_app import config
from tracking_app.check import check
from tracking_app.config import CATALOG, CCTV_MODELS, CCTV_TRACKERS, Settings
from tracking_app.engine.detectors import OnnxDetector
from tracking_app.engine.models import ModelRegistry
from tracking_app.engine.schema import Detection, DetectionResult, Frame, FrameMetadata, TrackingResult
from tracking_app.engine.trackers import load_config
from tracking_app.engine.trackers.appearance import OnnxOsnetEncoder
from tracking_app.pipeline import create_pipeline


def frame():
    return Frame(np.zeros((120, 320, 3), np.uint8), FrameMetadata("clip", 0, 0., 320, 120))


@pytest.mark.parametrize("model_id", CCTV_MODELS)
@pytest.mark.parametrize("tracker", CCTV_TRACKERS)
def test_cctv_model_and_tracker_can_run_without_plate_stage(model_id, tracker, monkeypatch):
    settings = Settings.from_dict({"vehicle_model": model_id, "tracker": tracker,
                                   "ocr_model_dir": "missing", "plate_interval": "0"})
    registry = ModelRegistry.from_json(CATALOG)
    assert registry.get(model_id).classes == dict(enumerate(["bicycle", "car", "motorcycle", "bus", "truck"]))
    with create_pipeline(settings) as pipeline:
        assert pipeline.plate is pipeline.reader is None
        assert pipeline.tracker.algorithm == tracker
        monkeypatch.setattr(pipeline.vehicle, "detect", lambda f: DetectionResult(f.meta, (), model_id))
        monkeypatch.setattr(pipeline.tracker, "update", lambda f, _: TrackingResult(f.meta, (), tracker))
        tracks, plates = pipeline.process(frame())
        assert not tracks.tracks and not plates
        assert [stage for stage, _ in pipeline.last_timings] == ["vehicle_detection", "tracking"]


def test_cctv_preflight_checks_only_required_weights(tmp_path, monkeypatch):
    local = tmp_path / CATALOG.name
    copyfile(CATALOG, local)
    monkeypatch.setattr(config, "CATALOG", local)
    registry = ModelRegistry.from_json(local)
    assert len(check(cctv=True)) == 4
    for model_id in CCTV_MODELS:
        path = tmp_path / registry.get(model_id).weights
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert not check(Settings())
    assert "plate interval" in check(Settings(plate_interval=1))[0]
    assert "ReID" in check(Settings(tracker="deepsort"))[0]
    path = tmp_path / load_config("deepsort").reid_weights
    path.parent.mkdir(parents=True)
    path.touch()
    assert not check(cctv=True)
    with pytest.raises(ValueError, match="plate_interval"):
        Settings.from_dict({"plate_interval": -1})


@pytest.mark.parametrize("model_id,input_size,coordinates", [
    ("coco_fasterrcnn_r50_v2_onnx", (120, 320), [80, 30, 240, 90]),
    ("coco_rfdetr_medium_onnx", (576, 576), [144, 144, 432, 432]),
])
def test_non_square_vehicle_boxes(model_id, input_size, coordinates):
    registry = ModelRegistry.from_json(CATALOG)
    detector = OnnxDetector(registry.get(model_id), registry)
    image = frame()
    assert detector.preprocess(image).shape == (1, 3, *input_size)
    result = detector.postprocess([np.array([[*coordinates, .9, 1]])], image)
    assert result.detections[0].class_name == "car"
    np.testing.assert_allclose(result.detections[0].bbox, (80, 30, 240, 90), atol=.001)
    assert not detector.postprocess([np.empty((0, 6))], image).detections


def test_osnet_handles_multiple_batches_and_normalizes_rgb(tmp_path, monkeypatch):
    batches = []

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="image")]

        def run(self, _, inputs):
            batch = inputs["image"]
            assert batch.shape[1:] == (3, 256, 128)
            assert batch[0, 0, 0, 0] > 2 and batch[0, 2, 0, 0] < -1
            batches.append(len(batch))
            return [np.ones((len(batch), 512), dtype=np.float32)]

    monkeypatch.setattr("tracking_app.engine.trackers.appearance.open_onnx", lambda *_: (Session(), None))
    path = tmp_path / "osnet.onnx"
    path.touch()
    encoder = OnnxOsnetEncoder(str(path))
    image = frame().image
    image[:, :, 2] = 255
    features = encoder.encode(image, np.tile([-5., 2., 16., 120.], (33, 1)))
    assert batches == [32, 1]
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1., atol=1e-6)


def test_installed_cctv_models_and_deepsort():
    registry = ModelRegistry.from_json(CATALOG)
    if not any((registry.base_dir / registry.get(name).weights).exists() for name in CCTV_MODELS):
        pytest.skip("Install the local CCTV artifacts to exercise ONNX inference")
    assert check(cctv=True) == []
    for name in CCTV_MODELS:
        with create_pipeline(Settings(vehicle_model=name, device="cpu")) as pipeline:
            pipeline.process(frame())
    encoder = OnnxOsnetEncoder(load_config("deepsort").reid_weights, "cpu")
    features = encoder.encode(frame().image, np.tile([0., 1., 20., 32.], (3, 1)))
    assert features.shape == (3, 512)
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1., atol=1e-5)


def test_reviewed_batch_reuses_detections_and_resets_ids(tmp_path, monkeypatch):
    pytest.importorskip("pycocotools")
    pytest.importorskip("trackeval")
    from src.evaluation import clips_bench

    for name in ("a", "b", "unreviewed"):
        folder = tmp_path / "sequences" / name
        (folder / "img1").mkdir(parents=True)
        (folder / "seqinfo.ini").write_text(
            "[Sequence]\nimWidth=320\nimHeight=120\nframeRate=10\nseqLength=4\n")
        for n in range(1, 5):
            assert cv2.imwrite(str(folder / "img1" / f"{n:06}.jpg"), frame().image)
        if name != "unreviewed":
            labels = tmp_path / "reviewed-tracks" / "sequences" / name / "gt"
            labels.mkdir(parents=True)
            (labels / "gt.txt").write_text("".join(f"{n},1,10,10,50,50,1,1,1\n" for n in range(1, 5)))

    calls = []

    def detect(image):
        calls.append(image.meta.source_id)
        car = Detection((10, 10, 60, 60), .99, 1, "car", "fixture")
        return DetectionResult(image.meta, (car,), "fixture", latency_ms=1.)

    encoder = SimpleNamespace(encode=lambda image, boxes: np.ones((len(boxes), 1)))
    monkeypatch.setattr("tracking_app.check.check", lambda **_: [])
    monkeypatch.setattr("tracking_app.vehicle.create_detector",
                        lambda _: SimpleNamespace(detect=detect, close=lambda: None))
    monkeypatch.setattr("tracking_app.engine.trackers.factory.default_encoder", lambda *_: encoder)
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["clips_bench", "desktop", "--data", str(tmp_path), "--out", str(out)])
    clips_bench.main()
    assert calls == (["a"] * 4 + ["b"] * 4) * 3
    with (out / "tables/track_reviewed.csv").open() as stream:
        results = list(csv.DictReader(stream))
    assert len(results) == 6
    for result in results:
        assert int(result["IDSW"]) == 0
        for name in ("a", "b"):
            rows = clips_bench.load_table(out / "tracks" / result["det"] / result["tracker"] / f"{name}.txt", 10)
            assert set(rows[:, 1]) == {1}
            assert set(rows[:, 7]) == {1}
    with pytest.raises(SystemExit, match="new output"):
        clips_bench.main()
