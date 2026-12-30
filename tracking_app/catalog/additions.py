"""Check a model file chosen by the user and remember it."""
from __future__ import annotations

import ast
import re
from collections.abc import Callable, Collection
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

from tracking_app.engine.runtime import session_options
from tracking_app.engine.schema import ModelMetadata

from . import user_models
from .library import PLATE, VEHICLE, OcrModel, ocr_files, ocr_models, registry

NOT_WORKING = "This file is not a working ONNX model"
NOT_YOLO = "Only YOLO detection models exported to ONNX by Ultralytics can be added"
NOT_PLATES = "This model does not detect license plates"
WRONG_FOLDER = "The folder needs inference.onnx with inference.yml or plate_config.yaml"
READER_FAILED = "This plate reading model could not run"


def _free(name: str, taken: Collection[str]) -> str:
    number, free = 2, name
    while free in taken:
        free, number = f"{name} ({number})", number + 1
    return free


def _open(path: Path) -> ort.InferenceSession:
    try:
        return ort.InferenceSession(str(path), session_options(), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(NOT_WORKING) from exc


def _read_metadata(session: ort.InferenceSession) -> tuple[dict[int, str], tuple[int, ...]]:
    """Class names and image size that Ultralytics writes into the file."""
    metadata, inputs = session.get_modelmeta().custom_metadata_map, session.get_inputs()
    try:
        names = ast.literal_eval(metadata["names"])
        classes = {int(k): str(v) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
        size = tuple(int(value) for value in ast.literal_eval(metadata["imgsz"]))
    except (KeyError, ValueError, SyntaxError, TypeError) as exc:
        raise ValueError(NOT_YOLO) from exc
    one_image_input = len(inputs) == 1 and inputs[0].type == "tensor(float)"
    if metadata.get("task", "detect") != "detect" or not one_image_input or not classes:
        raise ValueError(NOT_YOLO)
    return classes, size


def _output_format(session: ort.InferenceSession, size: tuple[int, ...], class_count: int) -> str:
    """Run the model once on an empty image; the output shape tells how boxes are written."""
    try:
        shape = session.run(None, {session.get_inputs()[0].name: np.zeros((1, 3, *size), np.float32)})[0].shape
    except Exception as exc:
        raise ValueError(NOT_WORKING) from exc
    if len(shape) == 3 and shape[1] == 4 + class_count:
        return "ultralytics_yolo"
    if len(shape) == 3 and shape[2] == 6:
        return "decoded_nx6"  # NMS-free models such as YOLO26
    raise ValueError(NOT_YOLO)


def _postprocess(output_format: str, task: str, classes: dict[int, str]) -> dict:
    postprocess: dict = {"format": output_format}
    if output_format == "ultralytics_yolo":
        postprocess["agnostic_nms"] = task == VEHICLE
    if task == PLATE and len(classes) > 1:
        plates = [index for index, name in classes.items() if "plate" in name.lower()]
        if not plates:
            raise ValueError(NOT_PLATES)
        postprocess["keep_classes"] = plates
    return postprocess


def add_detector(path: str | Path, task: str) -> str:
    """Check an ONNX detector, remember it, and return its model ID."""
    path, models = Path(path).resolve(), registry()
    for model in models.models():
        if model.task == task and (models.base_dir / model.weights).resolve() == path:
            return model.model_id
    session = _open(path)
    classes, size = _read_metadata(session)
    postprocess = _postprocess(_output_format(session, size, len(classes)), task, classes)
    slug = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_") or "model"
    model = ModelMetadata(_free(f"user_{slug}", {m.model_id for m in models.models()}), task, "ultralytics_yolo",
                          str(path), "onnxruntime", size, "fp32", classes, "user", postprocess=postprocess,
                          label=_free(path.stem, {m.label for m in models.models()}))
    models.register(model)  # Same checks as the bundled catalog.
    user_models.add("models", asdict(model))
    return model.model_id


def add_ocr(path: str | Path, backends: Collection[str], probe: Callable[[OcrModel], None]) -> OcrModel:
    """Remember a plate reader. The files in its folder tell which backend reads it; ``probe`` runs it once."""
    folder, known = Path(path).resolve().parent, ocr_models()
    for model in known:
        if Path(model.folder).resolve() == folder:
            return model
    label = _free(folder.name, {item.label for item in known})
    model = next((candidate for candidate in (OcrModel(label, backend, str(folder)) for backend in backends)
                  if ocr_files(candidate.backend) and candidate.is_complete), None)
    if model is None:
        raise ValueError(WRONG_FOLDER)
    try:
        probe(model)
    except Exception as exc:
        raise ValueError(READER_FAILED) from exc
    user_models.add("ocr", asdict(model))
    return model
