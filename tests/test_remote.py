"""GPU server protocol, checked over a real connection on this computer with CPU models."""
from __future__ import annotations

import http.client
import threading

import cv2
import numpy as np
import pytest

from tracking_app.bootstrap import build_settings
from tracking_app.common.images import encode_jpeg
from tracking_app.config import CATALOG, Settings
from tracking_app.engine.schema import Frame, FrameMetadata, Track, TrackingResult
from tracking_app.remote import create_remote_pipeline
from tracking_app.remote.connection import Connection, ServerError
from tracking_app.remote.protocol import pack, unpack
from tracking_app.remote.server import make_server

TOKEN = "test-token-for-this-computer"


@pytest.fixture(scope="module")
def address():
    server = make_server("127.0.0.1", 0, TOKEN, "cpu")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _frame():
    image = np.full((720, 1280, 3), 90, np.uint8)
    cv2.rectangle(image, (500, 380), (740, 450), (255, 255, 255), -1)
    cv2.putText(image, "30F-256.58", (508, 428), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 4, cv2.LINE_AA)
    return Frame(image, FrameMetadata("test", 0, 0.0, 1280, 720))


def test_message_round_trip_and_damaged_messages():
    header, images = unpack(pack({"a": 1}, [encode_jpeg(np.zeros((8, 9, 3), np.uint8), 90)]))
    assert header["a"] == 1 and images[0].shape == (8, 9, 3)
    for body in (b"", b"\x00\x00\xff\xff{}", pack({}, [b"not a jpeg"]), pack({}, [b"abc"])[:-1]):
        with pytest.raises(ValueError):
            unpack(body)


def test_wrong_token_and_unknown_model_are_refused(address):
    with pytest.raises(ServerError, match="Wrong token"):
        Connection(address, "guess", Settings()).ask("/start")
    connection = Connection(address, TOKEN, Settings(ocr_model_name="../../etc"), timeout=60)
    with pytest.raises(ServerError, match="does not have this model"):
        connection.ask("/start")
    with pytest.raises(SystemExit):
        make_server("127.0.0.1", 0, "short", "cpu")


def test_oversized_message_is_refused(address):
    connection = http.client.HTTPConnection(address, timeout=10)
    connection.request("POST", "/vehicles", b"", {"Authorization": f"Bearer {TOKEN}", "Content-Length": str(10**12)})
    assert connection.getresponse().status == 400


def test_remote_plates_match_local_ones(address):
    from tracking_app.pipeline import StageTimer, create_pipeline
    if not (CATALOG.parent / "models/plate/plate_yolo11s.onnx").is_file():
        pytest.skip("model not downloaded")
    settings, frame = build_settings({"device": "cpu"}), _frame()
    tracks = TrackingResult(frame.meta, (Track(7, (420, 250, 830, 560), .9, 2, "car", "tracked", 0.0),), "t")
    with create_pipeline(settings) as local, create_remote_pipeline(settings, address, TOKEN) as remote:
        expected, found = (pipeline.plates.read(frame, tracks, StageTimer()) for pipeline in (local, remote))
        remote.process(frame)
    assert [read.text for read in found] == [read.text for read in expected]
    assert all(np.abs(np.subtract(a.bbox, b.bbox)).max() <= 3 for a, b in zip(found, expected))
