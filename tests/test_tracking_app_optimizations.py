"""Plate budget, plate syntax, OCR line order, vectorized YOLO decoding and frame prefetch."""
from __future__ import annotations

import types

import cv2
import numpy as np
import pytest

from tracking_app.engine.schema import (
    Detection,
    DetectionResult,
    Frame,
    FrameMetadata,
    ModelMetadata,
    Track,
    TrackingResult,
)
from tracking_app.ocr import PreprocessedReader, reading_order
from tracking_app.ocr.plate_format import vietnam_format
from tracking_app.pipeline import InferencePipeline, LocalPlateStage, PlateBudget, PlateSchedule


@pytest.mark.parametrize("raw, expected", [
    ("51A12345", ("51A12345", True)),
    ("59X112345", ("59X112345", True)),
    ("30LD1234", ("30LD1234", True)),
    ("5I8I2345", ("51B12345", True)),     # I->1 in the province code, 8->B in the series.
    ("51A1234S", ("51A12345", True)),     # S->5 in the serial digits.
    ("O1A12345", ("O1A12345", False)),    # No province has code 01.
    ("51AS2345", ("51A52345", True)),     # Not a real two-letter series: S is a misread 5.
    ("51AA2345", ("51A42345", True)),
    ("29MD12345", ("29MD12345", True)),   # MĐ electric motorbike series.
    ("80NG12312", ("80NG12312", True)),
    ("51AX2345", ("51AX2345", False)),    # X cannot be a digit and AX is not a series.
    ("HELLO", ("HELLO", False)),
    ("ABCDEFGH", ("ABCDEFGH", False)),
])
def test_vietnam_plate_format(raw, expected):
    assert vietnam_format(raw) == expected


def test_normalize_plate_reads_d_with_stroke_as_d():
    from tracking_app.ocr import normalize_plate
    assert normalize_plate("29-MĐ 123.45") == "29MD12345"
    assert vietnam_format(normalize_plate("29-mđ 123.45")) == ("29MD12345", True)


def test_invalid_plate_retries_next_variant_and_is_kept_only_as_fallback():
    class Variants:
        def variants(self, image):
            yield image
            yield image + 1

    class Reader:
        def __init__(self, results): self.results = list(results)
        def read(self, crop): return self.results.pop(0)

    crop = np.zeros((4, 4, 3), np.uint8)
    reader = PreprocessedReader(Reader([("HELLO1", .9), ("51A1234S", .8)]), Variants(), vietnam_format)
    assert reader.read(crop) == ("51A12345", .8)
    reader = PreprocessedReader(Reader([("HELLO1", .9), ("51A1234S", .8)]), Variants(), vietnam_format)
    assert reader.read(crop).valid
    reader = PreprocessedReader(Reader([("HELLO1", .9), None]), Variants(), vietnam_format)
    result = reader.read(crop)
    assert result == ("HELLO1", .45) and not result.valid


def test_reading_order_groups_lines_before_sorting_left_to_right():
    # The right box on the top line starts slightly higher than the left one.
    boxes = [(60, 2, 100, 20), (0, 4, 50, 21), (0, 30, 100, 50)]
    assert reading_order(boxes) == [1, 0, 2]


def _frame(frame_id: int) -> Frame:
    return Frame(np.zeros((200, 300, 3), np.uint8), FrameMetadata("cam", frame_id, frame_id / 10, 300, 200))


class _Vehicle:
    def detect(self, frame): return DetectionResult(frame.meta, (), "fake")
    def close(self): pass


class _Tracker:
    def __init__(self, boxes): self.boxes = boxes
    def update(self, frame, detections):
        tracks = tuple(Track(i, box, .9, 2, "car", "active", frame.meta.timestamp)
                       for i, box in self.boxes.items())
        return TrackingResult(frame.meta, tracks, "fake")
    def close(self): pass


class _Plate:
    def __init__(self): self.visits = []
    def detect(self, frame, tracks):
        self.visits.append(tuple(t.track_id for t in tracks.tracks))
        regions = tuple(Detection((t.bbox[0] + 10, t.bbox[1] + 10, t.bbox[0] + 30, t.bbox[1] + 20), .9, 0,
                                  "plate", "fake", metadata={"parent_track_id": t.track_id})
                        for t in tracks.tracks)
        return DetectionResult(frame.meta, regions, "fake")
    def close(self): pass


class _OCR:
    def __init__(self): self.shapes = []
    def read(self, crop):
        self.shapes.append(crop.shape[:2])
        return "51A12345", .9


def test_plate_pass_skips_small_and_settled_vehicles_and_rotates_the_rest():
    boxes = {1: (0, 0, 100, 100), 2: (100, 0, 160, 50), 3: (200, 100, 280, 190), 4: (0, 150, 20, 170)}
    plate, ocr = _Plate(), _OCR()
    pipeline = InferencePipeline(_Vehicle(), _Tracker(boxes), LocalPlateStage(plate, ocr, margin=0.1),
                                 PlateSchedule(PlateBudget(max_per_frame=2, min_vehicle_size=32, settle_reads=2)))
    for frame_id in range(4):
        pipeline.process(_frame(frame_id))
    # Track 4 is too small. Two vehicles per pass; the unvisited one goes next; settled ones stop.
    assert plate.visits[0] == (1, 3)              # largest unvisited vehicles first
    assert plate.visits[1] == (2, 1)              # the unvisited vehicle goes first
    assert set(plate.visits[2]) == {2, 3}         # track 1 settled after two equal reads
    assert len(plate.visits) == 3                 # every vehicle settled: no fourth pass
    # A 20x10 plate with a 10% margin is read as 24x12.
    assert ocr.shapes[0] == (12, 24)


def test_invalid_fallback_reads_never_settle_a_track():
    from tracking_app.ocr import FormattedRead

    class _InvalidOCR:
        def read(self, crop): return FormattedRead("HELLO1", .45, False)

    plate = _Plate()
    pipeline = InferencePipeline(_Vehicle(), _Tracker({1: (0, 0, 100, 100)}), LocalPlateStage(plate, _InvalidOCR()),
                                 PlateSchedule(PlateBudget(settle_reads=2)))
    for frame_id in range(5):
        pipeline.process(_frame(frame_id))
    assert len(plate.visits) == 5  # still searched every pass: invalid reads do not count


def _yolo(postprocess: dict, classes: dict[int, str]):
    from tracking_app.engine.detectors import OnnxDetector
    model = ModelMetadata(model_id="m", task="object_detection", architecture="ultralytics_yolo",
                          weights="m.onnx", runtime="onnxruntime", input_size=(100, 100), precision="fp32",
                          classes=classes,
                          postprocess={"format": "ultralytics_yolo", "conf": .25, "iou": .5, **postprocess})
    detector = OnnxDetector(model, types.SimpleNamespace())
    frame = Frame(np.zeros((100, 100, 3), np.uint8), FrameMetadata("cam", 0, 0., 100, 100))
    detector.preprocess(frame)
    return detector, frame


def _raw(rows):
    """rows: (cx, cy, w, h, *class_scores) -> YOLO head output (1, 4+C, N)."""
    return [np.array(rows, np.float32).T[None]]


def test_vectorized_yolo_decoding_with_agnostic_nms_and_class_filter():
    classes = {0: "car", 1: "truck", 2: "person"}
    # One vehicle scored as both car and truck, plus a person overlapping it.
    rows = [(50, 50, 40, 40, .9, 0, 0), (51, 50, 40, 40, 0, .8, 0), (50, 52, 40, 40, 0, 0, .95)]
    detector, frame = _yolo({}, classes)
    names = sorted(d.class_name for d in detector.postprocess(_raw(rows), frame).detections)
    assert names == ["car", "person", "truck"]
    detector, frame = _yolo({"agnostic_nms": True, "keep_classes": [0, 1]}, classes)
    result = detector.postprocess(_raw(rows), frame).detections
    assert [(d.class_name, round(d.confidence, 2)) for d in result] == [("car", .9)]
    assert result[0].bbox == pytest.approx((30, 30, 70, 70))


def test_frame_source_prefetches_and_skips_strided_frames(tmp_path):
    from tracking_app.engine.sources import FrameSource
    video = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    for value in range(7):
        writer.write(np.full((24, 32, 3), value * 30, np.uint8))
    writer.release()
    source = FrameSource(str(video), "s", "video", stride=3)
    assert source.fps == pytest.approx(10)
    with source:
        frames = list(source)
    assert [f.meta.frame_id for f in frames] == [0, 3, 6]
    assert [f.meta.timestamp for f in frames] == pytest.approx([0, .3, .6])
    assert source.dropped == 4
    # Stopping early releases the reader thread.
    source = FrameSource(str(video), "s", "video")
    with source:
        for _frame in source:
            break
    assert source._capture is None
