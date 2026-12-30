"""Tilted text lines and Vietnamese plate rules."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from tracking_app.bootstrap import build_settings
from tracking_app.ocr import create_reader
from tracking_app.ocr.onnx_direct import PaddleONNXReader, _ordered_corners, _sort_lines, _straighten
from tracking_app.ocr.plate_format import vietnam_format


def box(center, size, angle):
    return _ordered_corners(cv2.boxPoints((center, size, angle)))


@pytest.mark.parametrize("angle", [-30, -8, 0, 8, 30])
def test_a_tilted_line_is_cut_out_level(angle):
    level = np.zeros((200, 300, 3), np.uint8)
    cv2.rectangle(level, (70, 85), (149, 114), (255, 0, 0), -1)
    cv2.rectangle(level, (150, 85), (229, 114), (0, 0, 255), -1)
    tilted = cv2.warpAffine(level, cv2.getRotationMatrix2D((150, 100), -angle, 1), (300, 200))
    line = _straighten(tilted, box((150, 100), (150, 24), angle))
    assert abs(line.shape[1] - 150) <= 1 and abs(line.shape[0] - 24) <= 1
    assert line[:, 5:65, 0].min() > 200 and line[:, 85:-5, 2].min() > 200  # Left stays left, no background.


@pytest.mark.parametrize("angle", [-30, 0, 30])
def test_the_top_line_of_a_tilted_plate_comes_first(angle):
    turn = np.radians(angle)
    offset = np.array([-np.sin(turn), np.cos(turn)]) * 20
    center = np.array([100., 100.])
    top, bottom = box(tuple(center - offset), (50, 24), angle), box(tuple(center + offset), (110, 24), angle)
    assert _sort_lines([bottom, top])[0] is top


def test_a_degenerate_line_is_skipped():
    assert _straighten(np.zeros((20, 20, 3), np.uint8), np.zeros((4, 2), np.float32)) is None


@pytest.mark.parametrize(("raw", "expected"), [
    # Examples printed in circular 58/2020, appendix 04.
    ("30F25658", "30F25658"), ("29K644743", "29K644743"), ("29MK100851", "29MK100851"),
    ("80441NG02", "80441NG02"), ("29121NN101", "29121NN101"), ("20LD22622", "20LD22622"),
    # Other real layouts.
    ("28MD512345", "28MD512345"), ("28HD512345", "28MD512345"), ("30K11234", "30K11234"),
    ("29AB12345", "29AB12345"), ("29CE12345", "29CE12345"), ("51RM12345", "51RM12345"), ("51R12345", "51R12345"),
    ("TM1234", "TM1234"), ("QH56I2", "QH5612"),
    # Repairs.
    ("29BF1234I", "29BF12341"), ("29A012345", "29AD12345"), ("29CB12345", "29C812345"), ("79DZ12345", "79D212345"),
    ("51AS2345", "51A52345"), ("8O441NGO2", "80441NG02"),
])
def test_layouts_and_repairs(raw, expected):
    assert vietnam_format(raw) == (expected, True)


@pytest.mark.parametrize("raw", [
    "00A12345", "13A12345", "91B12345",  # Not province codes.
    "30W12345", "30J12345", "HOR41782", "HELLO1", "ZZ1234", "28MD012345", "29E1835870", "80441XX02",
    "", "2", "29", "29A",
])
def test_impossible_plates_are_rejected(raw):
    assert vietnam_format(raw) == (raw, False)


@pytest.mark.parametrize("angle", [-20, 0, 20])
def test_real_models_read_a_drawn_plate_at_an_angle(angle):
    settings = build_settings({"device": "cpu"})
    plate = np.full((120, 320, 3), 40, np.uint8)
    cv2.rectangle(plate, (30, 35), (290, 85), (235, 235, 235), -1)
    cv2.putText(plate, "51A-123.45", (45, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (20, 20, 20), 3, cv2.LINE_AA)
    turn = cv2.getRotationMatrix2D((160, 60), angle, 1)
    turn[:, 2] += (0, 60)
    reader = create_reader(settings)
    assert isinstance(reader.reader, PaddleONNXReader)
    assert reader.read(cv2.warpAffine(plate, turn, (320, 240), borderValue=(40, 40, 40)))[0] == "51A12345"
